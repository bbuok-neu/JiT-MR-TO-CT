"""
Dataset and Volume-Aware Batch Sampler for No-MIND Two-Stage Zero-Shot MR-to-CT Synthesis.

Expected dataset directory layout (compatible with existing Gold Atlas dataset):
    dataset/
      ct/
        train/  p01ct-001.jpg ... p16ct-065.jpg
        test/   p17ct-001.jpg ... p19ct-082.jpg
      mr/
        test/   p17mr-001.jpg ... p19mr-082.jpg   (MRI only used at test time!)

Stage 1 (Contrastive Structural Encoder Pretraining, CT only):
  - Returns two independent piecewise Bezier intensity-augmented views of each CT slice,
    along with the body foreground mask, patient integer ID, and slice index.
  - VolumeAwareBatchSampler pairs each anchor slice with a distant slice from the SAME
    patient (|z - z'| >= min_slice_distance) inside the same batch so every batch has
    guaranteed same-patient distant-slice negatives and cross-patient negatives.

Stage 2 (Diffusion Reconstruction with Frozen Structural Encoder, CT only for train):
  - Train: returns (ct_target_norm, ct_aug_cond, body_mask), where ct_target_norm is
    (ct - ct_mean) / ct_std and ct_aug_cond is a single piecewise Bezier augmented CT.
  - Test: returns (ct_target_norm, mr_cond, mr_body_mask), where mr_cond has the exact
    same foreground [p0.5, p99.5] -> [0, 1] normalization with background = 0.
"""

import os
import random
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from augmentations_bezier import (
    PiecewiseBezierAugmentation,
    extract_body_mask,
    normalize_foreground,
    synchronized_geometric_augment,
)

_FILENAME_PATTERN = re.compile(r"([A-Za-z]*\d+)[A-Za-z_-]*?(\d+)$")


def parse_patient_and_slice(filename: str, fallback_idx: int = 0) -> Tuple[str, int]:
    """
    Parse patient ID and slice index from filenames like 'p16ct-065.jpg' or 'p17mr-001.png'.
    Falls back cleanly if a filename does not follow the pattern.
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    match = re.match(r"^(p\d+)(?:ct|mr)[-_]?(\d+)$", stem, re.IGNORECASE)
    if match:
        return match.group(1).lower(), int(match.group(2))
    match_generic = _FILENAME_PATTERN.search(stem)
    if match_generic:
        return match_generic.group(1).lower(), int(match_generic.group(2))
    return f"unknown_{fallback_idx}", fallback_idx


class VolumeAwareBatchSampler(Sampler[List[int]]):
    """
    Builds mini-batches where each anchor slice is paired with a same-patient distant slice
    (|slice_a - slice_b| >= min_slice_distance) whenever possible, while mixing patients
    across the batch so both same-patient distant negatives and cross-patient negatives exist.
    """

    def __init__(
        self,
        patient_ids: List[int],
        slice_ids: List[float],
        batch_size: int,
        min_slice_distance: float = 10,
        drop_last: bool = True,
        seed: int = 0,
    ):
        self.patient_ids = patient_ids
        self.slice_ids = slice_ids
        self.batch_size = batch_size
        self.min_slice_distance = min_slice_distance
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        self.by_patient: Dict[int, List[int]] = defaultdict(list)
        for idx, pid in enumerate(patient_ids):
            self.by_patient[pid].append(idx)

        # Precompute valid distant slice partners for each index
        self.distant_partners: Dict[int, List[int]] = {}
        for idx, (pid, z) in enumerate(zip(patient_ids, slice_ids)):
            partners = [
                j for j in self.by_patient[pid]
                if abs(slice_ids[j] - z) >= min_slice_distance
            ]
            self.distant_partners[idx] = partners

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        all_indices = list(range(len(self.patient_ids)))
        rng.shuffle(all_indices)

        # Build disjoint distant same-patient pairs so 1 epoch covers ~1x dataset (instead of 2x)
        # while guaranteeing every slice in every batch has a distant same-patient negative partner.
        if self.batch_size >= 2:
            target_pairs = (len(all_indices) + 1) // 2
            visited = set()
            pairs: List[Tuple[int, int]] = []
            for idx in all_indices:
                if idx in visited:
                    continue
                unvisited_partners = [j for j in self.distant_partners[idx] if j not in visited]
                if unvisited_partners:
                    partner = rng.choice(unvisited_partners)
                elif self.distant_partners[idx]:
                    partner = rng.choice(self.distant_partners[idx])
                else:
                    partner = rng.choice(all_indices)
                visited.add(idx)
                visited.add(partner)
                pairs.append((idx, partner))
                if len(pairs) >= target_pairs:
                    break

            while len(pairs) < target_pairs:
                idx = rng.choice(all_indices)
                partners = self.distant_partners[idx]
                partner = rng.choice(partners) if partners else rng.choice(all_indices)
                pairs.append((idx, partner))

            rng.shuffle(pairs)
            batch: List[int] = []
            for idx, partner in pairs:
                batch.append(idx)
                batch.append(partner)
                if len(batch) >= self.batch_size:
                    yield batch[: self.batch_size]
                    batch = batch[self.batch_size :]
            if batch and not self.drop_last:
                yield batch
        else:
            for idx in all_indices:
                yield [idx]

    def __len__(self):
        if self.batch_size >= 2:
            total = ((len(self.patient_ids) + 1) // 2) * 2
        else:
            total = len(self.patient_ids)
        if self.drop_last:
            return total // self.batch_size
        return (total + self.batch_size - 1) // self.batch_size


class ContrastiveCTDataset(Dataset):
    """Dataset supporting Stage 1 (CT contrastive pretraining) and Stage 2 (CT diffusion / MR test)."""

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        stage: str = "stage1",
        img_size: int = 256,
        ct_mean: float = 0.5,
        ct_std: float = 0.5,
        # Piecewise Bezier augmentation config
        num_segments_range: Tuple[int, int] = (2, 4),
        min_knot_contrast: float = 0.28,
        quantile_breakpoint_prob: float = 0.65,
        bias_field_prob: float = 0.60,
        bias_strength_range: Tuple[float, float] = (0.06, 0.22),
        noise_prob: float = 0.45,
        noise_std_range: Tuple[float, float] = (0.005, 0.025),
        blur_prob: float = 0.20,
        # Synchronized geometric augmentation config
        enable_hflip: bool = True,
        max_rotation_deg: float = 8.0,
        scale_range: Tuple[float, float] = (0.95, 1.05),
    ):
        self.root_dir = root_dir
        self.split = split
        self.stage = stage
        self.img_size = img_size
        self.ct_mean = ct_mean
        self.ct_std = ct_std

        self.enable_hflip = enable_hflip and split == "train"
        self.max_rotation_deg = max_rotation_deg if split == "train" else 0.0
        self.scale_range = scale_range if split == "train" else (1.0, 1.0)

        self.ct_dir = os.path.join(root_dir, "ct", split)
        self.mr_dir = os.path.join(root_dir, "mr", split)
        if not os.path.exists(self.ct_dir):
            raise ValueError(f"CT directory not found: {self.ct_dir}")

        self.ct_files = sorted(
            f for f in os.listdir(self.ct_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        if not self.ct_files:
            raise ValueError(f"No CT images found in: {self.ct_dir}")

        self.mr_files = None
        if split == "test" and stage == "stage2":
            if not os.path.exists(self.mr_dir):
                raise ValueError(f"MR directory not found: {self.mr_dir}")
            self.mr_files = sorted(
                f for f in os.listdir(self.mr_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            if len(self.ct_files) != len(self.mr_files):
                raise ValueError(
                    f"CT ({len(self.ct_files)}) and MR ({len(self.mr_files)}) test counts must match"
                )

        # Parse patient IDs and slice indices for volume-aware cross-slice negative sampling
        patient_name_to_id: Dict[str, int] = {}
        self.patient_ids: List[int] = []
        self.slice_ids: List[int] = []
        for idx, fname in enumerate(self.ct_files):
            pname, sidx = parse_patient_and_slice(fname, fallback_idx=idx)
            if pname not in patient_name_to_id:
                patient_name_to_id[pname] = len(patient_name_to_id)
            self.patient_ids.append(patient_name_to_id[pname])
            self.slice_ids.append(sidx)

        # Per-patient normalized axial height z_norm = (z - z_min) / (z_max - z_min) in [0, 1].
        # All volumes are scanned in the same inferior->superior direction.
        z_min, z_max = {}, {}
        for pid, z in zip(self.patient_ids, self.slice_ids):
            z_min[pid] = min(z, z_min.get(pid, z))
            z_max[pid] = max(z, z_max.get(pid, z))
        self.slice_norm: List[float] = [
            (z - z_min[pid]) / float(max(1, z_max[pid] - z_min[pid]))
            for pid, z in zip(self.patient_ids, self.slice_ids)
        ]
        self.normalize_slice_ids = False  # set True to emit z_norm (float) instead of raw slice index

        self.bezier_aug = PiecewiseBezierAugmentation(
            num_segments_range=num_segments_range,
            min_knot_contrast=min_knot_contrast,
            quantile_breakpoint_prob=quantile_breakpoint_prob,
            bias_field_prob=bias_field_prob,
            bias_strength_range=bias_strength_range,
            noise_prob=noise_prob,
            noise_std_range=noise_std_range,
            blur_prob=blur_prob,
            renormalize_foreground=True,
        )

        print(
            f"[{split.upper()} | {stage}] Loaded {len(self.ct_files)} slices across "
            f"{len(patient_name_to_id)} patients from {root_dir}"
        )

    def __len__(self) -> int:
        return len(self.ct_files)

    def _load_gray01(self, path: str) -> np.ndarray:
        img = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        return np.clip(img, 0.0, 1.0)

    def __getitem__(self, idx: int):
        ct_raw = self._load_gray01(os.path.join(self.ct_dir, self.ct_files[idx]))
        body_mask = extract_body_mask(ct_raw, bg_threshold=0.02)

        if self.stage == "stage1":
            ct_fg_norm, _ = normalize_foreground(ct_raw, body_mask=body_mask, low_pct=0.5, high_pct=99.8)
            if self.split == "train":
                ct_fg_norm, body_mask = synchronized_geometric_augment(
                    (ct_fg_norm, body_mask),
                    enable_hflip=self.enable_hflip,
                    max_rotation_deg=self.max_rotation_deg,
                    scale_range=self.scale_range,
                    is_mask=(False, True),
                )
            view1 = self.bezier_aug(ct_fg_norm, body_mask)
            view2 = self.bezier_aug(ct_fg_norm, body_mask)
            return (
                torch.from_numpy(view1).unsqueeze(0).float(),
                torch.from_numpy(view2).unsqueeze(0).float(),
                torch.from_numpy(body_mask.astype(np.float32)).unsqueeze(0),
                torch.tensor(self.patient_ids[idx], dtype=torch.long),
                (
                    torch.tensor(self.slice_norm[idx], dtype=torch.float32)
                    if self.normalize_slice_ids
                    else torch.tensor(self.slice_ids[idx], dtype=torch.long)
                ),
            )

        # Stage 2
        if self.split == "train":
            ct_raw, body_mask = synchronized_geometric_augment(
                (ct_raw, body_mask),
                enable_hflip=self.enable_hflip,
                max_rotation_deg=self.max_rotation_deg,
                scale_range=self.scale_range,
                is_mask=(False, True),
            )
            ct_target = (ct_raw - self.ct_mean) / self.ct_std
            ct_fg_norm, _ = normalize_foreground(ct_raw, body_mask=body_mask, low_pct=0.5, high_pct=99.8)
            ct_cond = self.bezier_aug(ct_fg_norm, body_mask)
            return (
                torch.from_numpy(ct_target).unsqueeze(0).float(),
                torch.from_numpy(ct_cond).unsqueeze(0).float(),
                torch.from_numpy(body_mask.astype(np.float32)).unsqueeze(0),
            )

        # Stage 2 test: zero-shot MRI -> CT
        mr_raw = self._load_gray01(os.path.join(self.mr_dir, self.mr_files[idx]))
        mr_cond, mr_mask = normalize_foreground(mr_raw, low_pct=0.5, high_pct=99.5)
        ct_target = (ct_raw - self.ct_mean) / self.ct_std
        return (
            torch.from_numpy(ct_target).unsqueeze(0).float(),
            torch.from_numpy(mr_cond).unsqueeze(0).float(),
            torch.from_numpy(mr_mask.astype(np.float32)).unsqueeze(0),
        )


def get_twostage_dataloaders(
    dataset_path: str,
    stage: str = "stage1",
    batch_size: int = 8,
    num_workers: int = 2,
    img_size: int = 256,
    ct_mean: float = 0.5,
    ct_std: float = 0.5,
    min_slice_distance: float = 10,
    normalize_slice_ids: bool = False,
    num_segments_range: Tuple[int, int] = (2, 4),
    min_knot_contrast: float = 0.28,
    bias_field_prob: float = 0.60,
    noise_prob: float = 0.45,
    blur_prob: float = 0.20,
    enable_hflip: bool = True,
    max_rotation_deg: float = 8.0,
    scale_range: Tuple[float, float] = (0.95, 1.05),
    seed: int = 0,
):
    """Create train (and optionally test) dataloaders for Stage 1 or Stage 2."""
    # Stage 2 uses slightly gentler artifacts so organ boundaries stay crisp for diffusion reconstruction
    stage_bias_prob = bias_field_prob if stage == "stage1" else min(bias_field_prob, 0.35)
    stage_noise_prob = noise_prob if stage == "stage1" else min(noise_prob, 0.30)
    stage_blur_prob = blur_prob if stage == "stage1" else min(blur_prob, 0.15)

    train_dataset = ContrastiveCTDataset(
        root_dir=dataset_path,
        split="train",
        stage=stage,
        img_size=img_size,
        ct_mean=ct_mean,
        ct_std=ct_std,
        num_segments_range=num_segments_range,
        min_knot_contrast=min_knot_contrast,
        bias_field_prob=stage_bias_prob,
        noise_prob=stage_noise_prob,
        blur_prob=stage_blur_prob,
        enable_hflip=enable_hflip,
        max_rotation_deg=max_rotation_deg,
        scale_range=scale_range,
    )

    pin_memory = torch.cuda.is_available()
    train_dataset.normalize_slice_ids = bool(normalize_slice_ids) and stage == "stage1"

    if stage == "stage1":
        batch_sampler = VolumeAwareBatchSampler(
            patient_ids=train_dataset.patient_ids,
            slice_ids=train_dataset.slice_norm if normalize_slice_ids else train_dataset.slice_ids,
            batch_size=batch_size,
            min_slice_distance=min_slice_distance,
            drop_last=True,
            seed=seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        # Optional Stage 1 validation loader on ct/test to track contrastive generalization on unseen patients
        test_ct_dir = os.path.join(dataset_path, "ct", "test")
        test_loader = None
        if os.path.exists(test_ct_dir):
            test_dataset = ContrastiveCTDataset(
                root_dir=dataset_path,
                split="test",
                stage="stage1",
                img_size=img_size,
                ct_mean=ct_mean,
                ct_std=ct_std,
                num_segments_range=num_segments_range,
                min_knot_contrast=min_knot_contrast,
                bias_field_prob=stage_bias_prob,
                noise_prob=stage_noise_prob,
                blur_prob=stage_blur_prob,
                enable_hflip=False,
                max_rotation_deg=0.0,
                scale_range=(1.0, 1.0),
            )
            if normalize_slice_ids:
                # Sequential validation batches hold ~16 neighbouring slices (|dz_norm| < 0.25) and would
                # silently have zero cross-slice negatives; use fixed-seed height-aware batches instead.
                test_dataset.normalize_slice_ids = True
                val_sampler = VolumeAwareBatchSampler(
                    patient_ids=test_dataset.patient_ids,
                    slice_ids=test_dataset.slice_norm,
                    batch_size=batch_size,
                    min_slice_distance=min_slice_distance,
                    drop_last=False,
                    seed=1234,
                )
                test_loader = DataLoader(
                    test_dataset,
                    batch_sampler=val_sampler,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                )
            else:
                test_loader = DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                    drop_last=False,
                )
        return train_loader, test_loader

    # Stage 2
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    test_dataset = ContrastiveCTDataset(
        root_dir=dataset_path,
        split="test",
        stage="stage2",
        img_size=img_size,
        ct_mean=ct_mean,
        ct_std=ct_std,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, test_loader

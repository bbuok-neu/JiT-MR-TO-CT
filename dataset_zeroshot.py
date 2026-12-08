
"""
Zero-Shot MR-to-CT Dataset with MIND Features and Intensity Perturbation.

PatchNCE mode can return two independent CT intensity-augmented MIND views from
one slice. The CT target is not intensity-perturbed.
"""

import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

from mind import compute_mind_with_padding, get_mind_channels


class IntensityPerturbation:
    """Configurable CT intensity perturbation for MIND robustness training."""

    def __init__(self,
                 invert_prob=0.3,
                 gamma_prob=0.3,
                 gamma_range=(0.5, 2.0),
                 solarize_prob=0.3,
                 solarize_threshold_range=(0.3, 0.7),
                 solarize_mode_a_prob=0.5):
        self.invert_prob = invert_prob
        self.gamma_prob = gamma_prob
        self.gamma_range = gamma_range
        self.solarize_prob = solarize_prob
        self.solarize_threshold_range = solarize_threshold_range
        self.solarize_mode_a_prob = solarize_mode_a_prob

    def random_invert(self, image):
        return 1.0 - image

    def random_gamma(self, image):
        gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
        return torch.pow(torch.clamp(image, min=1e-8), gamma)

    def random_solarize(self, image, use_mode_a=True):
        threshold = random.uniform(self.solarize_threshold_range[0], self.solarize_threshold_range[1])
        max_val = image.max()
        mask = image > threshold
        result = image.clone()
        if use_mode_a:
            result[mask] = max_val - image[mask]
        else:
            result[mask] = 0.0
        return result

    def __call__(self, image):
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).float()
        if image.dim() == 2:
            image = image.unsqueeze(0)

        result = image.clone()
        if random.random() < self.invert_prob:
            result = self.random_invert(result)
        if random.random() < self.gamma_prob:
            result = self.random_gamma(result)
        if random.random() < self.solarize_prob:
            result = self.random_solarize(result, random.random() < self.solarize_mode_a_prob)
        return torch.clamp(result, 0.0, 1.0)


class ZeroShotMRCTDataset(Dataset):
    """Dataset for ControlNet-based zero-shot MR-to-CT synthesis."""

    def __init__(self, root_dir, split='train',
                 ct_mean=0.0, ct_std=1.0,
                 mr_mean=0.0, mr_std=1.0,
                 transform=None,
                 mind_patch_size=7, mind_neigh_size=7, mind_sigma=0.5,
                 mind_eps=1e-6, mind_neigh4=False,
                 stage='stage1',
                 enable_perturbation=True,
                 invert_prob=0.3,
                 gamma_prob=0.3,
                 gamma_range=(0.5, 2.0),
                 solarize_prob=0.3,
                 solarize_threshold_range=(0.3, 0.7),
                 solarize_mode_a_prob=0.5,
                 enable_patchnce=False,
                 save_augmented_dir='',
                 save_augmented_limit=0):
        self.root_dir = root_dir
        self.split = split
        self.ct_mean = ct_mean
        self.ct_std = ct_std
        self.mr_mean = mr_mean
        self.mr_std = mr_std
        self.transform = transform
        self.stage = stage
        self.enable_patchnce = enable_patchnce and split == 'train' and stage in ['stage2', 'end2end']
        self.save_augmented_dir = save_augmented_dir
        self.save_augmented_limit = save_augmented_limit

        self.mind_patch_size = mind_patch_size
        self.mind_neigh_size = mind_neigh_size
        self.mind_sigma = mind_sigma
        self.mind_eps = mind_eps
        self.mind_neigh4 = mind_neigh4

        self.perturbation = None
        if stage in ['stage2', 'end2end'] and split == 'train' and enable_perturbation:
            self.perturbation = IntensityPerturbation(
                invert_prob=invert_prob,
                gamma_prob=gamma_prob,
                gamma_range=gamma_range,
                solarize_prob=solarize_prob,
                solarize_threshold_range=solarize_threshold_range,
                solarize_mode_a_prob=solarize_mode_a_prob,
            )

        self.ct_dir = os.path.join(root_dir, 'ct', split)
        self.mr_dir = os.path.join(root_dir, 'mr', split)
        if not os.path.exists(self.ct_dir):
            raise ValueError(f"CT directory not found: {self.ct_dir}")

        self.ct_files = sorted([f for f in os.listdir(self.ct_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        self.mr_files = None
        if split == 'test' and stage in ['stage2', 'end2end']:
            if not os.path.exists(self.mr_dir):
                raise ValueError(f"MR directory not found: {self.mr_dir}")
            self.mr_files = sorted([f for f in os.listdir(self.mr_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            if len(self.ct_files) != len(self.mr_files):
                raise ValueError(f"Number of CT ({len(self.ct_files)}) and MR ({len(self.mr_files)}) images must match")

        if self.save_augmented_dir and self.split == 'train':
            os.makedirs(self.save_augmented_dir, exist_ok=True)

        mind_channels = get_mind_channels(mind_neigh_size, mind_neigh4)
        print(f"[{split.upper()}] Loaded {len(self.ct_files)} images, Stage: {stage}")
        if stage in ['stage2', 'end2end']:
            print(f"  MIND features: {mind_channels} channels")
            print(f"  PatchNCE two-view mode: {self.enable_patchnce}")
            if self.perturbation:
                print(f"  Intensity perturbation: Invert={invert_prob:.2f}, Gamma={gamma_prob:.2f}, Solarize={solarize_prob:.2f}")
            if self.save_augmented_dir:
                print(f"  Saving augmented CT previews to: {self.save_augmented_dir} (limit={self.save_augmented_limit})")

    def __len__(self):
        return len(self.ct_files)

    def _load_image(self, path):
        image = Image.open(path).convert('L')
        image = np.array(image, dtype=np.float32)
        if self.transform is not None:
            image = self.transform(image)
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        if image.dim() == 2:
            image = image.unsqueeze(0)
        if image.max() > 1.0:
            image = image / 255.0
        return torch.clamp(image, 0.0, 1.0)

    def _compute_mind(self, image_tensor):
        image_batch = image_tensor.cpu().unsqueeze(0)
        mind_features = compute_mind_with_padding(
            image_batch,
            patch_size=self.mind_patch_size,
            neigh_size=self.mind_neigh_size,
            sigma=self.mind_sigma,
            eps=self.mind_eps,
            neigh4=self.mind_neigh4,
        )
        return mind_features.squeeze(0).float()

    def _augment_for_mind(self, ct):
        ct_for_mind = ct.clone()
        if self.perturbation is not None:
            ct_for_mind = self.perturbation(ct_for_mind)
        return ct_for_mind

    def _save_augmented_preview(self, idx, original, view1, view2=None):
        if not self.save_augmented_dir or self.save_augmented_limit <= 0 or idx >= self.save_augmented_limit:
            return
        stem = os.path.splitext(self.ct_files[idx])[0]
        views = [('original', original), ('view1', view1)]
        if view2 is not None:
            views.append(('view2', view2))
        for name, tensor in views:
            array = tensor.detach().cpu().squeeze(0).numpy()
            array = (np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
            Image.fromarray(array).save(os.path.join(self.save_augmented_dir, f"{idx:05d}_{stem}_{name}.png"))

    def __getitem__(self, idx):
        ct_path = os.path.join(self.ct_dir, self.ct_files[idx])
        ct = self._load_image(ct_path)
        ct_normalized = (ct - self.ct_mean) / self.ct_std

        if self.stage == 'stage1':
            return ct_normalized, None

        if self.split == 'train':
            ct_view1 = self._augment_for_mind(ct)
            mind_view1 = self._compute_mind(ct_view1)
            if self.enable_patchnce:
                ct_view2 = self._augment_for_mind(ct)
                mind_view2 = self._compute_mind(ct_view2)
                self._save_augmented_preview(idx, ct, ct_view1, ct_view2)
                return ct_normalized, mind_view1, mind_view2
            self._save_augmented_preview(idx, ct, ct_view1)
            return ct_normalized, mind_view1

        mr_path = os.path.join(self.mr_dir, self.mr_files[idx])
        mr = self._load_image(mr_path)
        mind_features = self._compute_mind(mr)
        return ct_normalized, mind_features


def get_zeroshot_dataloaders(dataset_path, batch_size=16, num_workers=4,
                             ct_mean=0.5, ct_std=0.5,
                             mr_mean=0.5, mr_std=0.5,
                             img_size=256, distributed=False,
                             mind_patch_size=7, mind_neigh_size=7, mind_sigma=0.5,
                             mind_eps=1e-6, mind_neigh4=False,
                             stage='stage1',
                             enable_perturbation=True,
                             invert_prob=0.3,
                             gamma_prob=0.3,
                             gamma_range=(0.5, 2.0),
                             solarize_prob=0.3,
                             solarize_threshold_range=(0.3, 0.7),
                             solarize_mode_a_prob=0.5,
                             enable_patchnce=False,
                             save_augmented_dir='',
                             save_augmented_limit=0):
    import cv2 as cv2_resize

    def resize_image(img, size):
        if isinstance(img, np.ndarray):
            return cv2_resize.resize(img, (size, size), interpolation=cv2_resize.INTER_LINEAR)
        return img

    transform = lambda img: resize_image(img, img_size)

    train_dataset = ZeroShotMRCTDataset(
        dataset_path, split='train', ct_mean=ct_mean, ct_std=ct_std,
        mr_mean=mr_mean, mr_std=mr_std, transform=transform,
        mind_patch_size=mind_patch_size, mind_neigh_size=mind_neigh_size,
        mind_sigma=mind_sigma, mind_eps=mind_eps, mind_neigh4=mind_neigh4,
        stage=stage, enable_perturbation=enable_perturbation,
        invert_prob=invert_prob, gamma_prob=gamma_prob, gamma_range=gamma_range,
        solarize_prob=solarize_prob, solarize_threshold_range=solarize_threshold_range,
        solarize_mode_a_prob=solarize_mode_a_prob, enable_patchnce=enable_patchnce,
        save_augmented_dir=save_augmented_dir, save_augmented_limit=save_augmented_limit,
    )

    test_dataset = ZeroShotMRCTDataset(
        dataset_path, split='test', ct_mean=ct_mean, ct_std=ct_std,
        mr_mean=mr_mean, mr_std=mr_std, transform=transform,
        mind_patch_size=mind_patch_size, mind_neigh_size=mind_neigh_size,
        mind_sigma=mind_sigma, mind_eps=mind_eps, mind_neigh4=mind_neigh4,
        stage=stage, enable_perturbation=False, enable_patchnce=False,
    )

    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        test_sampler = DistributedSampler(test_dataset, shuffle=False)
        shuffle_train = False
    else:
        train_sampler = None
        test_sampler = None
        shuffle_train = True

    def collate_fn(batch):
        cts = torch.stack([item[0] for item in batch])
        conds = [item[1] for item in batch]
        if conds[0] is None:
            return cts, None
        conds = torch.stack(conds)
        if len(batch[0]) == 3:
            conds_view2 = torch.stack([item[2] for item in batch])
            return cts, conds, conds_view2
        return cts, conds

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=shuffle_train,
        sampler=train_sampler, num_workers=num_workers, pin_memory=True,
        drop_last=True, collate_fn=collate_fn,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        sampler=test_sampler, num_workers=num_workers, pin_memory=True,
        drop_last=False, collate_fn=collate_fn,
    )
    return train_loader, test_loader

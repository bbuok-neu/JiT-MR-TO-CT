
"""
PatchNCE losses for same-slice contrastive ControlNet training.

The loss treats the same feature-map coordinate from two independently intensity-
augmented CT-MIND views as the positive pair. Other coordinates from the same
slice are negatives, except locations inside a configurable spatial radius.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    """Training-only projection head for contrastive feature embeddings."""

    def __init__(self, in_channels, out_channels=128, mode="mlp"):
        super().__init__()
        self.mode = mode
        if mode == "identity":
            self.net = nn.Identity()
        elif mode == "linear":
            self.net = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        elif mode == "mlp":
            hidden_channels = max(in_channels, out_channels)
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
            )
        else:
            raise ValueError(f"Unknown projection head mode: {mode}")

    def forward(self, x):
        return F.normalize(self.net(x).float(), dim=1)

    def project_vectors(self, vecs):
        """Apply exact 1x1 Conv MLP projection via F.linear on sampled vectors (N, C) without cuDNN dynamic-N overhead."""
        if vecs.numel() == 0:
            return vecs.float()
        x = vecs
        if self.mode == "linear":
            x = F.linear(x, self.net.weight.squeeze(-1).squeeze(-1), self.net.bias)
        elif self.mode == "mlp":
            x = F.linear(x, self.net[0].weight.squeeze(-1).squeeze(-1), self.net[0].bias)
            x = F.relu(x, inplace=True)
            x = F.linear(x, self.net[2].weight.squeeze(-1).squeeze(-1), self.net[2].bias)
        return F.normalize(x.float(), dim=1)


class SameSlicePatchNCELoss(nn.Module):
    """PatchNCE with positives at identical coordinates and same-slice negatives."""

    def __init__(self, temperature=0.07, num_patches=256, min_neg_distance=5):
        super().__init__()
        self.temperature = temperature
        self.num_patches = num_patches
        self.min_neg_distance = min_neg_distance

    def forward(self, feat_q, feat_k):
        if feat_q.shape != feat_k.shape:
            raise ValueError(f"PatchNCE feature shape mismatch: {feat_q.shape} vs {feat_k.shape}")

        bsz, channels, height, width = feat_q.shape
        num_locations = height * width
        if num_locations < 2:
            return feat_q.new_tensor(0.0)

        q = feat_q.flatten(2).transpose(1, 2)  # B, HW, C
        k = feat_k.flatten(2).transpose(1, 2)  # B, HW, C

        coords_y, coords_x = torch.meshgrid(
            torch.arange(height, device=feat_q.device),
            torch.arange(width, device=feat_q.device),
            indexing="ij",
        )
        coords = torch.stack([coords_y.reshape(-1), coords_x.reshape(-1)], dim=1).float()

        losses = []
        sample_count = min(self.num_patches, num_locations)
        row_idx = torch.arange(sample_count, device=feat_q.device)
        for batch_idx in range(bsz):
            if sample_count < num_locations:
                anchor_idx = torch.randperm(num_locations, device=feat_q.device)[:sample_count]
            else:
                anchor_idx = torch.arange(num_locations, device=feat_q.device)

            anchor_coords = coords[anchor_idx]  # P, 2
            coord_dist = torch.cdist(anchor_coords, coords, p=2)  # P, HW
            neg_mask = coord_dist >= float(self.min_neg_distance)
            neg_mask[row_idx, anchor_idx] = False

            q_anchor = q[batch_idx, anchor_idx]  # P, C
            k_all = k[batch_idx]                # HW, C
            positive = k_all[anchor_idx]        # P, C

            pos_logits = torch.sum(q_anchor * positive, dim=1, keepdim=True) / self.temperature
            neg_logits = (q_anchor @ k_all.t()) / self.temperature
            neg_logits = neg_logits.masked_fill(~neg_mask, float("-inf"))

            logits = torch.cat([pos_logits, neg_logits], dim=1)
            targets = torch.zeros(logits.size(0), dtype=torch.long, device=feat_q.device)
            losses.append(F.cross_entropy(logits, targets))

        return torch.stack(losses).mean()


class ForegroundCrossSlicePatchNCELoss(nn.Module):
    """
    Symmetric Foreground-Masked Dense PatchNCE with Same-Slice + Cross-Slice Negatives.

    For each foreground anchor coordinate (y, x) on slice s:
      - Positive: identical coordinate (y, x) from the other intensity-augmented view of slice s.
      - Same-slice negatives: other foreground coordinates on slice s with Euclidean distance >= min_neg_distance.
      - Cross-slice negatives: foreground coordinates sampled from other slices s' in the batch
        that come from either a different patient or the same patient at |slice(s) - slice(s')| >= min_slice_distance.
    """

    def __init__(
        self,
        temperature=0.07,
        num_patches=256,
        min_neg_distance=5,
        min_slice_distance=10,
        num_same_negatives=1024,
        num_cross_negatives=512,
        symmetric=True,
        neg_radius_norm=0.0,
        unified_height_filter=False,
    ):
        super().__init__()
        self.temperature = temperature
        self.num_patches = num_patches
        self.min_neg_distance = min_neg_distance
        self.min_slice_distance = min_slice_distance
        self.num_same_negatives = num_same_negatives
        self.num_cross_negatives = num_cross_negatives
        self.symmetric = symmetric
        # neg_radius_norm > 0: unified plane exclusion in normalized image coordinates
        # ((y+0.5)/H, (x+0.5)/W) applied to BOTH same-slice and cross-slice negatives.
        # 0 keeps legacy behavior (grid-unit min_neg_distance on same-slice only).
        self.neg_radius_norm = float(neg_radius_norm)
        # unified_height_filter: cross-slice negatives require |dz| >= min_slice_distance for
        # same-patient AND different-patient slices (use with normalized slice heights).
        self.unified_height_filter = bool(unified_height_filter)

    @staticmethod
    def _sample_subset(idx_tensor, max_count, device):
        n = idx_tensor.numel()
        if max_count is None or max_count <= 0 or n <= max_count:
            return idx_tensor
        perm = torch.randperm(n, device=device)[:max_count]
        return idx_tensor[perm]

    def _build_sampling_plan(self, bsz, fg_indices_list, patient_ids, slice_ids, device):
        """Pre-sample anchor, same-slice negative, and cross-slice negative pixel indices."""
        anchor_list = []
        same_list = []
        cross_specs = []  # per slice b: list of (b_other, pixel_indices)
        needed_per_slice = [[] for _ in range(bsz)]

        for b in range(bsz):
            fg_idx = fg_indices_list[b]
            n_fg = fg_idx.numel()
            if n_fg < 2:
                anchor_list.append(None)
                same_list.append(None)
                cross_specs.append([])
                continue

            a_idx = self._sample_subset(fg_idx, self.num_patches, device)
            s_idx = self._sample_subset(fg_idx, self.num_same_negatives, device)
            anchor_list.append(a_idx)
            same_list.append(s_idx)
            needed_per_slice[b].append(a_idx)
            needed_per_slice[b].append(s_idx)

            p_b = int(patient_ids[b])
            z_b = float(slice_ids[b])
            if self.unified_height_filter:
                valid_others = [
                    b_other
                    for b_other in range(bsz)
                    if b_other != b
                    and fg_indices_list[b_other].numel() > 0
                    and (abs(float(slice_ids[b_other]) - z_b) >= self.min_slice_distance)
                ]
            else:
                valid_others = [
                    b_other
                    for b_other in range(bsz)
                    if b_other != b
                    and fg_indices_list[b_other].numel() > 0
                    and ((int(patient_ids[b_other]) != p_b) or (abs(float(slice_ids[b_other]) - z_b) >= self.min_slice_distance))
                ]

            c_spec = []
            if valid_others and self.num_cross_negatives > 0:
                per_other = max(1, (self.num_cross_negatives + len(valid_others) - 1) // len(valid_others))
                remaining = self.num_cross_negatives
                for b_other in valid_others:
                    if remaining <= 0:
                        break
                    take = min(per_other, remaining)
                    c_idx = self._sample_subset(fg_indices_list[b_other], take, device)
                    c_spec.append((b_other, c_idx))
                    needed_per_slice[b_other].append(c_idx)
                    remaining -= c_idx.numel()
            cross_specs.append(c_spec)

        return anchor_list, same_list, cross_specs, needed_per_slice

    def _gather_and_project(self, q_flat, k_flat, needed_per_slice, projector):
        """Gather unique sampled pixels per slice and apply ProjectionHead once (50x faster on high-res maps)."""
        bsz = q_flat.size(0)
        unique_indices = []
        q_chunks = []
        k_chunks = []
        counts = []

        for b in range(bsz):
            if needed_per_slice[b]:
                u_idx = torch.unique(torch.cat(needed_per_slice[b], dim=0), sorted=True)
                unique_indices.append(u_idx)
                q_chunks.append(q_flat[b, u_idx])
                k_chunks.append(k_flat[b, u_idx])
                counts.append(u_idx.numel())
            else:
                unique_indices.append(None)
                counts.append(0)

        if sum(counts) == 0:
            return unique_indices, [None] * bsz, [None] * bsz

        q_cat = torch.cat(q_chunks, dim=0)
        k_cat = torch.cat(k_chunks, dim=0)
        if projector is not None:
            qk_proj = projector.project_vectors(torch.cat([q_cat, k_cat], dim=0))
            n_tot = q_cat.size(0)
            q_proj_cat, k_proj_cat = qk_proj[:n_tot], qk_proj[n_tot:]
        else:
            q_proj_cat, k_proj_cat = q_cat.float(), k_cat.float()

        q_proj_list, k_proj_list = [], []
        offset = 0
        for cnt in counts:
            if cnt > 0:
                q_proj_list.append(q_proj_cat[offset : offset + cnt])
                k_proj_list.append(k_proj_cat[offset : offset + cnt])
                offset += cnt
            else:
                q_proj_list.append(None)
                k_proj_list.append(None)
        return unique_indices, q_proj_list, k_proj_list

    def _directional_loss_projected(
        self, q_proj_list, k_proj_list, unique_indices, anchor_list, same_list, cross_specs, coords
    ):
        bsz = len(q_proj_list)
        device = coords.device
        losses = []
        pos_sims = []
        same_neg_sims = []
        cross_neg_sims = []

        for b in range(bsz):
            a_idx = anchor_list[b]
            s_idx = same_list[b]
            if a_idx is None or s_idx is None or unique_indices[b] is None:
                continue

            u_b = unique_indices[b]
            a_local = torch.searchsorted(u_b, a_idx)
            s_local = torch.searchsorted(u_b, s_idx)

            q_anchor = q_proj_list[b][a_local]  # (P, D)
            k_pos = k_proj_list[b][a_local]     # (P, D)
            k_same = k_proj_list[b][s_local]    # (M_s, D)

            pos_sim = torch.sum(q_anchor * k_pos, dim=1, keepdim=True)  # (P, 1)
            pos_logits = pos_sim / self.temperature

            # Same-slice foreground negatives masked by 2D Euclidean distance (>= min_neg_distance)
            neg_thr = self.neg_radius_norm if self.neg_radius_norm > 0 else float(self.min_neg_distance)
            same_dist = torch.cdist(coords[a_idx], coords[s_idx], p=2)  # (P, M_s)
            same_mask = same_dist >= neg_thr
            same_sim = q_anchor @ k_same.t()                            # (P, M_s)
            same_logits = (same_sim / self.temperature).masked_fill(~same_mask, float("-inf"))

            c_spec = cross_specs[b]
            if c_spec:
                k_cross_parts = [
                    k_proj_list[b_other][torch.searchsorted(unique_indices[b_other], c_idx)]
                    for b_other, c_idx in c_spec
                ]
                k_cross = torch.cat(k_cross_parts, dim=0)               # (M_c, D)
                cross_sim = q_anchor @ k_cross.t()                      # (P, M_c)
                cross_logits = cross_sim / self.temperature
                if self.neg_radius_norm > 0:
                    # Same plane exclusion for cross-slice / cross-patient negatives
                    c_idx_all = torch.cat([c_idx for _, c_idx in c_spec], dim=0)
                    cross_dist = torch.cdist(coords[a_idx], coords[c_idx_all], p=2)  # (P, M_c)
                    cross_mask = cross_dist >= self.neg_radius_norm
                    cross_logits = cross_logits.masked_fill(~cross_mask, float("-inf"))
                    if cross_mask.any():
                        cross_neg_sims.append(cross_sim.detach()[cross_mask].mean())
                else:
                    cross_neg_sims.append(cross_sim.detach().mean())
                logits = torch.cat([pos_logits, same_logits, cross_logits], dim=1)
            else:
                logits = torch.cat([pos_logits, same_logits], dim=1)

            targets = torch.zeros(a_idx.numel(), dtype=torch.long, device=device)
            losses.append(F.cross_entropy(logits, targets))

            pos_sims.append(pos_sim.detach().mean())
            if same_mask.any():
                same_neg_sims.append(same_sim.detach()[same_mask].mean())

        zero = coords.new_tensor(0.0)
        if not losses:
            return zero, {"pos_sim": zero, "same_neg_sim": zero, "cross_neg_sim": zero}

        stats = {
            "pos_sim": torch.stack(pos_sims).mean() if pos_sims else zero,
            "same_neg_sim": torch.stack(same_neg_sims).mean() if same_neg_sims else zero,
            "cross_neg_sim": torch.stack(cross_neg_sims).mean() if cross_neg_sims else zero,
        }
        return torch.stack(losses).mean(), stats

    def forward(
        self,
        feat_q,
        feat_k,
        fg_mask=None,
        patient_ids=None,
        slice_ids=None,
        projector=None,
        return_stats=False,
    ):
        if feat_q.shape != feat_k.shape:
            raise ValueError(f"PatchNCE feature shape mismatch: {feat_q.shape} vs {feat_k.shape}")

        bsz, _, height, width = feat_q.shape
        num_locations = height * width
        device = feat_q.device
        if num_locations < 2:
            zero = feat_q.new_tensor(0.0)
            if return_stats:
                return zero, {"pos_sim": zero, "same_neg_sim": zero, "cross_neg_sim": zero}
            return zero

        q_flat = feat_q.flatten(2).transpose(1, 2)  # (B, HW, C)
        k_flat = feat_k.flatten(2).transpose(1, 2)  # (B, HW, C)

        # Downsample foreground mask to feature map spatial size
        if fg_mask is not None:
            mask_resized = F.interpolate(fg_mask.float(), size=(height, width), mode="area") > 0.5
            mask_flat = mask_resized.view(bsz, num_locations)
            fg_indices_list = []
            for b in range(bsz):
                idx = torch.nonzero(mask_flat[b], as_tuple=False).squeeze(1)
                if idx.numel() < 4:
                    idx = torch.arange(num_locations, device=device)
                fg_indices_list.append(idx)
        else:
            all_idx = torch.arange(num_locations, device=device)
            fg_indices_list = [all_idx for _ in range(bsz)]

        if patient_ids is None:
            patient_ids = list(range(bsz))
        elif torch.is_tensor(patient_ids):
            patient_ids = patient_ids.detach().cpu().tolist()

        if slice_ids is None:
            slice_ids = [0 for _ in range(bsz)]
        elif torch.is_tensor(slice_ids):
            slice_ids = slice_ids.detach().cpu().tolist()

        coords_y, coords_x = torch.meshgrid(
            torch.arange(height, device=device),
            torch.arange(width, device=device),
            indexing="ij",
        )
        coords = torch.stack([coords_y.reshape(-1), coords_x.reshape(-1)], dim=1).float()
        if self.neg_radius_norm > 0:
            # Map every feature map (256/128/64) back to the same normalized image frame so one
            # radius excludes the same physical region of the ORIGINAL image on every layer.
            coords = torch.stack(
                [(coords[:, 0] + 0.5) / float(height), (coords[:, 1] + 0.5) / float(width)], dim=1
            )

        anchor_list, same_list, cross_specs, needed_per_slice = self._build_sampling_plan(
            bsz, fg_indices_list, patient_ids, slice_ids, device
        )
        unique_indices, q_proj_list, k_proj_list = self._gather_and_project(
            q_flat, k_flat, needed_per_slice, projector
        )

        loss_qk, stats_qk = self._directional_loss_projected(
            q_proj_list, k_proj_list, unique_indices, anchor_list, same_list, cross_specs, coords
        )
        if self.symmetric:
            loss_kq, stats_kq = self._directional_loss_projected(
                k_proj_list, q_proj_list, unique_indices, anchor_list, same_list, cross_specs, coords
            )
            loss = 0.5 * (loss_qk + loss_kq)
            stats = {key: 0.5 * (stats_qk[key] + stats_kq[key]) for key in stats_qk}
        else:
            loss = loss_qk
            stats = stats_qk

        if return_stats:
            return loss, stats
        return loss


class SliceProjectionHead(nn.Module):
    """
    Foreground-masked Global Average Pooling + MLP projection head for slice-level InfoNCE.
    Applied to the deepest global-attention feature map (`mid`) during Stage 1 training only.
    """

    def __init__(self, in_channels, out_channels=128):
        super().__init__()
        hidden = max(in_channels, out_channels)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_channels),
        )

    def forward(self, feat_map, fg_mask=None):
        xf = feat_map.float()
        if fg_mask is not None:
            mask = F.interpolate(fg_mask.float(), size=xf.shape[-2:], mode="area")
            mask = (mask > 0.5).float()
            area = mask.sum(dim=(2, 3))
            # Fallback to uniform pooling if a slice has virtually empty foreground
            empty = area < 1.0
            if empty.any():
                mask = torch.where(empty[:, :, None, None], torch.ones_like(mask), mask)
                area = mask.sum(dim=(2, 3))
            pooled = (xf * mask).sum(dim=(2, 3)) / area.clamp_min(1.0)
        else:
            pooled = xf.mean(dim=(2, 3))
        return F.normalize(self.mlp(pooled), dim=1)


class SliceInfoNCELoss(nn.Module):
    """
    Volume-aware symmetric slice-level InfoNCE loss (SimCLR-style 2B negative pool).

    For each slice s in the batch:
      - Positive: the two augmented views (z1[s], z2[s]) of the same slice s.
      - Negatives: both views (z1[s'], z2[s']) of other slices s' != s that come from either
        a different patient OR the same patient with |slice(s) - slice(s')| >= min_slice_distance.
        Nearby slices from the same patient (|dz| < min_slice_distance) are masked out as false negatives.
    """

    def __init__(self, temperature=0.1, min_slice_distance=10, unified_height_filter=False):
        super().__init__()
        self.temperature = temperature
        self.min_slice_distance = min_slice_distance
        self.unified_height_filter = bool(unified_height_filter)

    def forward(self, z1, z2, patient_ids=None, slice_ids=None, return_stats=False):
        bsz = z1.size(0)
        device = z1.device
        zero = z1.new_tensor(0.0)
        if bsz < 2:
            if return_stats:
                return zero, {"slice_pos_sim": zero, "slice_neg_sim": zero}
            return zero

        if patient_ids is None:
            p_tensor = torch.arange(bsz, device=device)
        elif torch.is_tensor(patient_ids):
            p_tensor = patient_ids.to(device=device, dtype=torch.long)
        else:
            p_tensor = torch.tensor(patient_ids, device=device, dtype=torch.long)

        if slice_ids is None:
            z_tensor = torch.zeros(bsz, device=device, dtype=torch.float32)
        elif torch.is_tensor(slice_ids):
            z_tensor = slice_ids.to(device=device, dtype=torch.float32)
        else:
            z_tensor = torch.tensor(slice_ids, device=device, dtype=torch.float32)

        # Build (B, B) validity mask for cross-slice negatives
        diff_patient = p_tensor.unsqueeze(1) != p_tensor.unsqueeze(0)
        far_slice = (z_tensor.unsqueeze(1) - z_tensor.unsqueeze(0)).abs() >= self.min_slice_distance
        valid_pair = far_slice if self.unified_height_filter else (diff_patient | far_slice)
        valid_pair.fill_diagonal_(False)

        # Combine both views -> (2B, D), positives are (i, i+B) and (i+B, i)
        z_all = torch.cat([z1, z2], dim=0)  # (2B, D)
        sim_matrix = z_all @ z_all.t()      # (2B, 2B)

        # Positive similarity for each of the 2B anchors
        pos_idx = torch.cat([
            torch.arange(bsz, 2 * bsz, device=device),
            torch.arange(0, bsz, device=device),
        ], dim=0)
        row_idx = torch.arange(2 * bsz, device=device)
        pos_sim = sim_matrix[row_idx, pos_idx].unsqueeze(1)  # (2B, 1)

        # Tile (B, B) negative validity mask to (2B, 2B)
        neg_mask = valid_pair.repeat(2, 2)
        neg_logits = (sim_matrix / self.temperature).masked_fill(~neg_mask, float("-inf"))
        pos_logits = pos_sim / self.temperature

        # Keep only anchors that have at least 1 valid distant negative slice
        has_neg = neg_mask.any(dim=1)
        if not has_neg.any():
            if return_stats:
                return zero, {"slice_pos_sim": pos_sim.detach().mean(), "slice_neg_sim": zero}
            return zero

        logits = torch.cat([pos_logits[has_neg], neg_logits[has_neg]], dim=1)
        targets = torch.zeros(logits.size(0), dtype=torch.long, device=device)
        loss = F.cross_entropy(logits, targets)

        if return_stats:
            stats = {
                "slice_pos_sim": pos_sim[has_neg].detach().mean(),
                "slice_neg_sim": sim_matrix[neg_mask].detach().mean(),
            }
            return loss, stats
        return loss

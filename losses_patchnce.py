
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
        num_cross_negatives=512,
        symmetric=True,
    ):
        super().__init__()
        self.temperature = temperature
        self.num_patches = num_patches
        self.min_neg_distance = min_neg_distance
        self.min_slice_distance = min_slice_distance
        self.num_cross_negatives = num_cross_negatives
        self.symmetric = symmetric

    def _directional_loss(self, q, k, fg_indices_list, coords, patient_ids, slice_ids):
        bsz = q.size(0)
        device = q.device
        losses = []
        pos_sims = []
        same_neg_sims = []
        cross_neg_sims = []

        for b in range(bsz):
            fg_idx = fg_indices_list[b]
            n_fg = fg_idx.numel()
            if n_fg < 2:
                continue

            sample_count = min(self.num_patches, n_fg)
            if sample_count < n_fg:
                perm = torch.randperm(n_fg, device=device)[:sample_count]
                anchor_pos_in_fg = perm
                anchor_idx = fg_idx[perm]
            else:
                anchor_pos_in_fg = torch.arange(n_fg, device=device)
                anchor_idx = fg_idx

            q_anchor = q[b, anchor_idx]        # (P, C)
            k_fg = k[b, fg_idx]                # (N_fg, C)
            k_pos = k[b, anchor_idx]           # (P, C)

            pos_sim = torch.sum(q_anchor * k_pos, dim=1, keepdim=True)  # (P, 1)
            pos_logits = pos_sim / self.temperature

            # Same-slice foreground negatives masked by 2D Euclidean distance
            anchor_coords = coords[anchor_idx]  # (P, 2)
            fg_coords = coords[fg_idx]          # (N_fg, 2)
            same_dist = torch.cdist(anchor_coords, fg_coords, p=2)  # (P, N_fg)
            same_mask = same_dist >= float(self.min_neg_distance)
            same_mask[torch.arange(sample_count, device=device), anchor_pos_in_fg] = False

            same_sim = q_anchor @ k_fg.t()      # (P, N_fg)
            same_logits = (same_sim / self.temperature).masked_fill(~same_mask, float("-inf"))

            # Cross-slice foreground negatives: different patient OR same patient with |dz| >= min_slice_distance
            cross_pool = []
            p_b = int(patient_ids[b])
            z_b = int(slice_ids[b])
            for b_other in range(bsz):
                if b_other == b:
                    continue
                p_o = int(patient_ids[b_other])
                z_o = int(slice_ids[b_other])
                if (p_o != p_b) or (abs(z_o - z_b) >= self.min_slice_distance):
                    other_fg = fg_indices_list[b_other]
                    if other_fg.numel() > 0:
                        cross_pool.append(k[b_other, other_fg])

            if cross_pool and self.num_cross_negatives > 0:
                k_cross_all = torch.cat(cross_pool, dim=0)  # (N_cross_total, C)
                if k_cross_all.size(0) > self.num_cross_negatives:
                    c_perm = torch.randperm(k_cross_all.size(0), device=device)[:self.num_cross_negatives]
                    k_cross = k_cross_all[c_perm]
                else:
                    k_cross = k_cross_all
                cross_sim = q_anchor @ k_cross.t()          # (P, M_cross)
                cross_logits = cross_sim / self.temperature
                logits = torch.cat([pos_logits, same_logits, cross_logits], dim=1)
                cross_neg_sims.append(cross_sim.detach().mean())
            else:
                logits = torch.cat([pos_logits, same_logits], dim=1)

            targets = torch.zeros(sample_count, dtype=torch.long, device=device)
            losses.append(F.cross_entropy(logits, targets))

            pos_sims.append(pos_sim.detach().mean())
            if same_mask.any():
                same_neg_sims.append(same_sim.detach()[same_mask].mean())

        if not losses:
            zero = q.new_tensor(0.0)
            return zero, {"pos_sim": zero, "same_neg_sim": zero, "cross_neg_sim": zero}

        zero = q.new_tensor(0.0)
        stats = {
            "pos_sim": torch.stack(pos_sims).mean() if pos_sims else zero,
            "same_neg_sim": torch.stack(same_neg_sims).mean() if same_neg_sims else zero,
            "cross_neg_sim": torch.stack(cross_neg_sims).mean() if cross_neg_sims else zero,
        }
        return torch.stack(losses).mean(), stats

    def forward(self, feat_q, feat_k, fg_mask=None, patient_ids=None, slice_ids=None, return_stats=False):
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

        q = feat_q.flatten(2).transpose(1, 2)  # (B, HW, C)
        k = feat_k.flatten(2).transpose(1, 2)  # (B, HW, C)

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

        loss_qk, stats_qk = self._directional_loss(q, k, fg_indices_list, coords, patient_ids, slice_ids)
        if self.symmetric:
            loss_kq, stats_kq = self._directional_loss(k, q, fg_indices_list, coords, patient_ids, slice_ids)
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

    def __init__(self, temperature=0.1, min_slice_distance=10):
        super().__init__()
        self.temperature = temperature
        self.min_slice_distance = min_slice_distance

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
            z_tensor = torch.zeros(bsz, device=device, dtype=torch.long)
        elif torch.is_tensor(slice_ids):
            z_tensor = slice_ids.to(device=device, dtype=torch.long)
        else:
            z_tensor = torch.tensor(slice_ids, device=device, dtype=torch.long)

        # Build (B, B) validity mask for cross-slice negatives
        diff_patient = p_tensor.unsqueeze(1) != p_tensor.unsqueeze(0)
        far_slice = (z_tensor.unsqueeze(1) - z_tensor.unsqueeze(0)).abs() >= self.min_slice_distance
        valid_pair = diff_patient | far_slice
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

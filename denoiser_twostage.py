"""
Two-Stage Zero-Shot MRI-to-CT Models (No MIND, Built Directly on MONAI ControlNet & DiffusionModelUNet):
  - Stage1ContrastiveModel: Pretrains MONAI-based StructuralControlNet backbone via Foreground Cross-Slice
    PatchNCE + lightweight global Slice-level InfoNCE on `mid`.
  - Stage2DiffusionModel: Freezes Stage-1 StructuralControlNet backbone, trains MONAI ControlNet's
    injection blocks (+ optional FiLM(t)) and MONAI DiffusionModelUNet via Flow Matching to reconstruct
    clean CT from piecewise-Bezier augmented CT.
"""

import torch
import torch.nn as nn
from monai.networks.nets import DiffusionModelUNet

from losses_patchnce import (
    ForegroundCrossSlicePatchNCELoss,
    ProjectionHead,
    SliceInfoNCELoss,
    SliceProjectionHead,
)
from structural_encoder import StructuralControlNet


class Stage1ContrastiveModel(nn.Module):
    """
    Stage 1: Modality-invariant structural representation pretraining on CT only.
    Uses MONAI-based StructuralControlNet with multi-scale Foreground Cross-Slice PatchNCE
    and a lightweight global Slice-level InfoNCE on the self-attended `mid` bottleneck.
    """

    def __init__(self, args):
        super().__init__()
        self.channels = tuple(getattr(args, "encoder_channels", (64, 128, 256, 512)))
        self.num_res_blocks = tuple(getattr(args, "encoder_num_res_blocks", (2, 2, 2, 2)))
        self.attention_levels = tuple(getattr(args, "attention_levels", (False, False, True, True)))
        self.num_head_channels = tuple(getattr(args, "num_head_channels", self.channels))
        self.patchnce_layers = list(getattr(args, "patchnce_layers", ["down0", "down1", "down2"]))
        self.patchnce_dim = int(getattr(args, "patchnce_dim", 128))
        self.patchnce_projection = getattr(args, "patchnce_projection", "mlp")
        self.slice_nce_weight = float(getattr(args, "slice_nce_weight", 0.1))
        self.slice_nce_dim = int(getattr(args, "slice_nce_dim", 128))

        use_flash_attention = torch.cuda.is_available()

        self.structural_encoder = StructuralControlNet(
            in_channels=1,
            channels=self.channels,
            num_res_blocks=self.num_res_blocks,
            attention_levels=self.attention_levels,
            num_head_channels=self.num_head_channels,
            use_flash_attention=use_flash_attention,
            use_instance_norm=bool(getattr(args, "use_instance_norm", True)),
            use_dns=bool(getattr(args, "use_dns", True)),
            dns_groups=int(getattr(args, "dns_groups", 4)),
            use_time_film=bool(getattr(args, "use_time_film", True)),
        )
        # Stage 1 trains ONLY the structural backbone; Stage-2 injection adapter stays frozen/unused
        self.structural_encoder.freeze_adapter()

        channel_map = self.structural_encoder.layer_channel_map()
        self.projectors = nn.ModuleDict()
        for layer_name in self.patchnce_layers:
            if layer_name not in channel_map:
                raise ValueError(f"Unknown PatchNCE layer '{layer_name}'. Available: {sorted(channel_map)}")
            self.projectors[layer_name] = ProjectionHead(
                in_channels=channel_map[layer_name],
                out_channels=self.patchnce_dim,
                mode=self.patchnce_projection,
            )

        self.patchnce_loss = ForegroundCrossSlicePatchNCELoss(
            temperature=float(getattr(args, "patchnce_temperature", 0.07)),
            num_patches=int(getattr(args, "patchnce_num_patches", 256)),
            min_neg_distance=int(getattr(args, "patchnce_min_neg_distance", 5)),
            min_slice_distance=float(getattr(args, "min_slice_distance", 10)),
            num_same_negatives=int(getattr(args, "patchnce_same_negatives", 1024)),
            num_cross_negatives=int(getattr(args, "patchnce_cross_negatives", 512)),
            symmetric=True,
            cross_radius_norm=float(getattr(args, "patchnce_cross_radius_norm", 0.0)),
            unified_height_filter=bool(getattr(args, "unified_height_filter", False)),
        )
        self._extract_fn = self.structural_encoder.extract_features

        self.slice_projector = None
        self.slice_nce_loss = None
        if self.slice_nce_weight > 0.0:
            self.slice_projector = SliceProjectionHead(
                in_channels=channel_map["mid"],
                out_channels=self.slice_nce_dim,
            )
            self.slice_nce_loss = SliceInfoNCELoss(
                temperature=float(getattr(args, "slice_nce_temperature", 0.1)),
                min_slice_distance=float(getattr(args, "min_slice_distance", 10)),
                unified_height_filter=bool(getattr(args, "unified_height_filter", False)),
            )

        backbone_m = sum(p.numel() for p in self.structural_encoder.backbone_parameters()) / 1e6
        proj_m = sum(p.numel() for p in self.projectors.parameters()) / 1e6
        slice_m = sum(p.numel() for p in self.slice_projector.parameters()) / 1e6 if self.slice_projector else 0.0
        print(
            f"[Stage 1] MONAI StructuralControlNet backbone: {backbone_m:.2f}M trainable params "
            f"(FlashAttn={use_flash_attention}, Attn={self.attention_levels}, "
            f"InstanceNorm={self.structural_encoder.use_instance_norm} [{self.structural_encoder.replaced_in_count} layers], "
            f"DNS2D={self.structural_encoder.use_dns})"
        )
        print(
            f"[Stage 1] PatchNCE layers={self.patchnce_layers}, projectors={proj_m:.2f}M | "
            f"SliceInfoNCE weight={self.slice_nce_weight} (proj={slice_m:.2f}M) | "
            f"min_neg_dist={self.patchnce_loss.min_neg_distance}, "
            f"cross_radius_norm={self.patchnce_loss.cross_radius_norm}, "
            f"min_slice_dist={self.patchnce_loss.min_slice_distance}, "
            f"unified_height_filter={self.patchnce_loss.unified_height_filter}"
        )

    def forward(self, view1, view2, fg_mask, patient_ids, slice_ids):
        extract = self._extract_fn if self.training else self.structural_encoder.extract_features
        _, _, feats1 = extract(view1)
        _, _, feats2 = extract(view2)

        losses = []
        stats = {}
        pos_sims, same_sims, cross_sims = [], [], []
        for layer_name in self.patchnce_layers:
            layer_loss, layer_stats = self.patchnce_loss(
                feats1[layer_name],
                feats2[layer_name],
                fg_mask=fg_mask,
                patient_ids=patient_ids,
                slice_ids=slice_ids,
                projector=self.projectors[layer_name],
                return_stats=True,
            )
            losses.append(layer_loss)
            stats[f"loss_{layer_name}"] = layer_loss.detach()
            pos_sims.append(layer_stats["pos_sim"])
            same_sims.append(layer_stats["same_neg_sim"])
            cross_sims.append(layer_stats["cross_neg_sim"])

        loss_patchnce = torch.stack(losses).mean()
        total_loss = loss_patchnce
        stats["loss_patchnce"] = loss_patchnce.detach()
        stats["pos_sim"] = torch.stack(pos_sims).mean()
        stats["same_neg_sim"] = torch.stack(same_sims).mean()
        stats["cross_neg_sim"] = torch.stack(cross_sims).mean()

        if self.slice_projector is not None and self.slice_nce_loss is not None:
            g1 = self.slice_projector(feats1["mid"], fg_mask=fg_mask)
            g2 = self.slice_projector(feats2["mid"], fg_mask=fg_mask)
            loss_slice, slice_stats = self.slice_nce_loss(
                g1, g2, patient_ids=patient_ids, slice_ids=slice_ids, return_stats=True
            )
            total_loss = total_loss + self.slice_nce_weight * loss_slice
            stats["loss_slicence"] = loss_slice.detach()
            stats["slice_pos_sim"] = slice_stats["slice_pos_sim"]
            stats["slice_neg_sim"] = slice_stats["slice_neg_sim"]

        stats["loss"] = total_loss
        return stats


class Stage2DiffusionModel(nn.Module):
    """
    Stage 2: Frozen MONAI StructuralControlNet Backbone + Trainable MONAI ControlNet Injection Blocks
    (+ optional FiLM(t)) + Trainable MONAI DiffusionModelUNet (Flow Matching).
    """

    def __init__(self, args):
        super().__init__()
        self.img_size = args.img_size
        self.channels = tuple(getattr(args, "encoder_channels", (64, 128, 256, 512)))
        self.num_res_blocks = tuple(getattr(args, "encoder_num_res_blocks", (2, 2, 2, 2)))
        self.attention_levels = tuple(getattr(args, "attention_levels", (False, False, True, True)))
        self.num_head_channels = tuple(getattr(args, "num_head_channels", self.channels))
        self.freeze_encoder = bool(getattr(args, "freeze_encoder", True))

        use_flash_attention = torch.cuda.is_available()

        self.structural_encoder = StructuralControlNet(
            in_channels=1,
            channels=self.channels,
            num_res_blocks=self.num_res_blocks,
            attention_levels=self.attention_levels,
            num_head_channels=self.num_head_channels,
            use_flash_attention=use_flash_attention,
            use_instance_norm=bool(getattr(args, "use_instance_norm", True)),
            use_dns=bool(getattr(args, "use_dns", True)),
            dns_groups=int(getattr(args, "dns_groups", 4)),
            use_time_film=bool(getattr(args, "use_time_film", True)),
        )
        self.structural_encoder.unfreeze_adapter()
        if self.freeze_encoder:
            self.structural_encoder.freeze_backbone()

        self.base_model = DiffusionModelUNet(
            spatial_dims=2,
            in_channels=1,
            out_channels=1,
            num_res_blocks=self.num_res_blocks,
            channels=self.channels,
            attention_levels=self.attention_levels,
            norm_num_groups=32,
            num_head_channels=self.num_head_channels,
            with_conditioning=False,
            resblock_updown=True,
            use_flash_attention=use_flash_attention,
        )

        # Flow matching & sampling hyperparameters (matching MIND baseline)
        self.P_mean = args.P_mean
        self.P_std = args.P_std
        self.t_eps = args.t_eps
        self.noise_scale = args.noise_scale
        self.ema_decay1 = args.ema_decay1
        self.ema_decay2 = args.ema_decay2
        self.ema_params1 = None
        self.ema_params2 = None
        self.method = args.sampling_method
        self.steps = args.num_sampling_steps

        total_m = sum(p.numel() for p in self.parameters()) / 1e6
        train_m = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        bb_m = sum(p.numel() for p in self.structural_encoder.backbone_parameters()) / 1e6
        adp_m = sum(p.numel() for p in self.structural_encoder.adapter_parameters()) / 1e6
        unet_m = sum(p.numel() for p in self.base_model.parameters()) / 1e6
        print(
            f"[Stage 2] MONAI StructuralControlNet + DiffusionModelUNet (FlashAttn={use_flash_attention}) | "
            f"Total: {total_m:.2f}M | Trainable: {train_m:.2f}M "
            f"(ControlNet Backbone={bb_m:.2f}M {'FROZEN' if self.freeze_encoder else 'TRAINABLE'}, "
            f"Injection Bridge={adp_m:.2f}M, UNet={unet_m:.2f}M)"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.structural_encoder.set_backbone_eval()
        return self

    def load_stage1_encoder(self, checkpoint_path: str):
        """Load pretrained MONAI StructuralControlNet backbone weights from a Stage 1 checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "structural_encoder_backbone" in ckpt:
            enc_state = ckpt["structural_encoder_backbone"]
        elif "structural_encoder" in ckpt:
            enc_state = ckpt["structural_encoder"]
        elif "model" in ckpt:
            prefix = "structural_encoder."
            enc_state = {
                k[len(prefix) :]: v
                for k, v in ckpt["model"].items()
                if k.startswith(prefix)
            }
            if not enc_state:
                enc_state = ckpt["model"]
        else:
            enc_state = ckpt

        loaded_count = self.structural_encoder.load_backbone_state_dict(enc_state)
        print(f"Loaded Stage 1 MONAI StructuralControlNet backbone ({loaded_count} tensors) from {checkpoint_path}")
        self.structural_encoder.unfreeze_adapter()
        if self.freeze_encoder:
            self.structural_encoder.freeze_backbone()

    def get_param_groups(self, lr: float, encoder_lr_ratio: float = 0.05):
        if self.freeze_encoder:
            return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": lr, "lr_scale": 1.0}]

        bb_params = [p for p in self.structural_encoder.backbone_parameters() if p.requires_grad]
        main_params = [
            p for p in list(self.structural_encoder.adapter_parameters()) + list(self.base_model.parameters())
            if p.requires_grad
        ]
        return [
            {"params": main_params, "lr": lr, "lr_scale": 1.0, "name": "diffusion_and_adapter"},
            {"params": bb_params, "lr": lr * encoder_lr_ratio, "lr_scale": encoder_lr_ratio, "name": "controlnet_backbone"},
        ]

    def sample_t(self, n: int, device=None):
        z = torch.randn(n, device=device) * self.P_std + self.P_mean
        return torch.sigmoid(z)

    def _extract_structure(self, cond_img: torch.Tensor):
        if self.freeze_encoder:
            with torch.no_grad():
                down_states, mid_state, _ = self.structural_encoder.extract_features(cond_img)
            return down_states, mid_state
        down_states, mid_state, _ = self.structural_encoder.extract_features(cond_img)
        return down_states, mid_state

    def forward(self, ct_target: torch.Tensor, cond_img: torch.Tensor):
        t = self.sample_t(ct_target.size(0), device=ct_target.device).view(-1, *([1] * (ct_target.ndim - 1)))
        e = torch.randn_like(ct_target) * self.noise_scale
        zt = t * ct_target + (1.0 - t) * e
        v = (ct_target - zt) / (1.0 - t).clamp_min(self.t_eps)
        t_flat = t.flatten()

        down_states, mid_state = self._extract_structure(cond_img)
        down_res, mid_res = self.structural_encoder.inject_residuals(down_states, mid_state, t_flat)
        ct_pred = self.base_model(
            x=zt,
            timesteps=t_flat,
            down_block_additional_residuals=down_res,
            mid_block_additional_residual=mid_res,
        )
        v_pred = (ct_pred - zt) / (1.0 - t).clamp_min(self.t_eps)
        loss = ((v - v_pred) ** 2).mean(dim=(1, 2, 3)).mean()
        return loss

    @torch.no_grad()
    def _forward_sample_cached(self, z, t, down_states, mid_state):
        t_flat = t.flatten()
        down_res, mid_res = self.structural_encoder.inject_residuals(down_states, mid_state, t_flat)
        ct_pred = self.base_model(
            x=z,
            timesteps=t_flat,
            down_block_additional_residuals=down_res,
            mid_block_additional_residual=mid_res,
        )
        return (ct_pred - z) / (1.0 - t).clamp_min(self.t_eps)

    @torch.no_grad()
    def generate(self, cond_img: torch.Tensor):
        """
        Zero-shot CT generation from normalized MRI (or augmented CT).
        Extracts structural features from MONAI StructuralControlNet ONCE and caches across all ODE steps.
        """
        device = cond_img.device
        bsz = cond_img.size(0)
        down_states, mid_state, _ = self.structural_encoder.extract_features(cond_img)

        z = self.noise_scale * torch.randn(bsz, 1, self.img_size, self.img_size, device=device)
        timesteps = torch.linspace(0.0, 1.0, self.steps + 1, device=device)
        timesteps = timesteps.view(-1, *([1] * z.ndim)).expand(-1, bsz, -1, -1, -1)

        for i in range(self.steps - 1):
            t_cur, t_next = timesteps[i], timesteps[i + 1]
            if self.method == "euler":
                v_pred = self._forward_sample_cached(z, t_cur, down_states, mid_state)
                z = z + (t_next - t_cur) * v_pred
            else:
                v_t = self._forward_sample_cached(z, t_cur, down_states, mid_state)
                z_euler = z + (t_next - t_cur) * v_t
                v_next = self._forward_sample_cached(z_euler, t_next, down_states, mid_state)
                z = z + (t_next - t_cur) * 0.5 * (v_t + v_next)

        t_cur, t_next = timesteps[-2], timesteps[-1]
        v_pred = self._forward_sample_cached(z, t_cur, down_states, mid_state)
        z = z + (t_next - t_cur) * v_pred
        return z

    @torch.no_grad()
    def update_ema(self):
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        if self.ema_params1 is None:
            return
        for targ, src in zip(self.ema_params1, trainable_params):
            targ.detach().mul_(self.ema_decay1).add_(src, alpha=1.0 - self.ema_decay1)
        for targ, src in zip(self.ema_params2, trainable_params):
            targ.detach().mul_(self.ema_decay2).add_(src, alpha=1.0 - self.ema_decay2)

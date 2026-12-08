"""
StructuralControlNet: Direct Subclass of MONAI's Official `monai.networks.nets.ControlNet`
for No-MIND Two-Stage Zero-Shot MRI-to-CT Synthesis.

Modifications made directly on top of MONAI's `ControlNet`:
1. Decoupled from noisy latent `z_t` and diffusion timestep `t` in the structural backbone:
   - The 1-channel input image (augmented CT or normalized MRI) feeds directly into
     `conv_in -> stem_dns -> down_blocks -> middle_block` with a fixed zero timestep embedding.
   - This lets Stage 1 pretrain the MONAI ControlNet backbone standalone via PatchNCE + SliceInfoNCE,
     lets Stage 2 freeze 100% of the Stage-1 backbone, and lets inference run the backbone ONCE per MRI.
2. Two lightweight contrast-invariance inductive biases injected into MONAI ControlNet:
   - InstanceNorm2d replacing GroupNorm inside `down_blocks[0]` and `down_blocks[1]` (shallow/mid levels).
   - GPU-vectorized Differentiable 2D Deep Neighbourhood Self-Similarity (`DNS2D`):
       * non-residual bottleneck right after `conv_in` (blocks raw CT intensity leakage through skips),
       * residual enhancement after `down_blocks[1]` and `down_blocks[2]`.
3. Reuses MONAI ControlNet's native `controlnet_down_blocks` (12 1x1 convs) and `controlnet_mid_block`
   (plus optional lightweight timestep FiLM gating) as the trainable Stage-2 injection bridge into
   MONAI's `DiffusionModelUNet`.
"""

import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets.controlnet import ControlNet, get_timestep_embedding


def replace_groupnorm_with_instancenorm(module: nn.Module) -> int:
    """Recursively replace nn.GroupNorm layers with nn.InstanceNorm2d(affine=True)."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.GroupNorm):
            setattr(
                module,
                name,
                nn.InstanceNorm2d(child.num_channels, eps=child.eps, affine=True),
            )
            replaced += 1
        else:
            replaced += replace_groupnorm_with_instancenorm(child)
    return replaced


class DNS2D(nn.Module):
    """
    GPU-vectorized Differentiable 2D Deep Neighbourhood Self-Similarity module.

    Computes local variance-normalized self-similarity across 8 direct (dilation=1)
    and 8 dilated (dilation=2) spatial neighbours within channel groups, then projects
    back to `channels` dimensions. Fully differentiable and < 1 ms on GPU.
    """

    _OFFSETS = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
        (-2, -2), (-2, 0), (-2, 2),
        (0, -2),           (0, 2),
        (2, -2),  (2, 0),  (2, 2),
    )

    def __init__(self, channels: int, num_groups: int = 4, eps: float = 1e-4, residual: bool = False):
        super().__init__()
        self.channels = channels
        g = min(num_groups, channels)
        while channels % g != 0 and g > 1:
            g -= 1
        self.num_groups = g
        self.eps = eps
        self.residual = residual

        self_sim_channels = self.num_groups * len(self._OFFSETS)
        self.squeeze = nn.Sequential(
            nn.Conv2d(self_sim_channels, channels, kernel_size=1, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        bsz, ch, h, w = xf.shape
        g = self.num_groups
        c_per_g = ch // g

        pad = 2
        x_pad = F.pad(xf, (pad, pad, pad, pad), mode="reflect")
        x_grp = xf.view(bsz, g, c_per_g, h, w)

        dists = []
        for dy, dx in self._OFFSETS:
            y0 = pad + dy
            x0 = pad + dx
            shifted = x_pad[:, :, y0 : y0 + h, x0 : x0 + w].view(bsz, g, c_per_g, h, w)
            diff_sq = (x_grp - shifted).pow(2).mean(dim=2)
            dists.append(diff_sq)

        dist_stack = torch.stack(dists, dim=2)
        local_var = dist_stack.mean(dim=2, keepdim=True) + self.eps
        sim = torch.exp(-dist_stack / local_var)
        sim = sim.view(bsz, g * len(self._OFFSETS), h, w).to(orig_dtype)

        out = self.squeeze(sim)
        if self.residual:
            return x + out
        return out


class SinusoidalTimeEmbedding(nn.Module):
    """Lightweight sinusoidal timestep embedding for Stage-2 FiLM gating."""

    def __init__(self, dim: int = 128):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class StructuralControlNet(ControlNet):
    """
    MONAI `ControlNet` modified with:
      - decoupled image-only structural backbone (no noisy z_t / diffusion t in backbone),
      - InstanceNorm2d in shallow/mid MONAI down_blocks,
      - GPU-vectorized DNS2D self-similarity bottleneck + mid-level enhancement,
      - MONAI's own controlnet_down_blocks / controlnet_mid_block (+ optional timestep FiLM)
        as the trainable Stage-2 injection bridge.
    """

    _BACKBONE_MODULE_NAMES = (
        "conv_in",
        "time_embed",
        "stem_dns",
        "down_blocks",
        "level_dns",
        "middle_block",
    )
    _ADAPTER_MODULE_NAMES = (
        "controlnet_down_blocks",
        "controlnet_mid_block",
        "adapter_time_embed",
        "adapter_down_films",
        "adapter_mid_film",
    )

    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (64, 128, 256, 512),
        num_res_blocks: Sequence[int] = (2, 2, 2, 2),
        attention_levels: Sequence[bool] = (False, False, True, True),
        num_head_channels: Sequence[int] = (64, 128, 256, 512),
        norm_num_groups: int = 32,
        resblock_updown: bool = True,
        use_flash_attention: bool = True,
        use_instance_norm: bool = True,
        instance_norm_levels: Sequence[bool] = (True, True, False, False),
        use_dns: bool = True,
        dns_groups: int = 4,
        use_time_film: bool = True,
        time_emb_dim: int = 128,
        near_zero_adapter_std: float = 1e-2,
    ):
        channels = tuple(channels)
        num_res_blocks = tuple(num_res_blocks)
        attention_levels = tuple(bool(x) for x in attention_levels)
        num_head_channels = tuple(num_head_channels)

        super().__init__(
            spatial_dims=2,
            in_channels=in_channels,
            num_res_blocks=num_res_blocks,
            channels=channels,
            attention_levels=attention_levels,
            norm_num_groups=norm_num_groups,
            resblock_updown=resblock_updown,
            num_head_channels=num_head_channels,
            with_conditioning=False,
            conditioning_embedding_in_channels=in_channels,
            conditioning_embedding_num_channels=(channels[0],),
            use_flash_attention=use_flash_attention,
        )

        # Input image enters directly through conv_in -> stem_dns (no noisy z_t addition)
        self.controlnet_cond_embedding = None

        self.use_instance_norm = use_instance_norm
        self.use_dns = use_dns
        self.use_time_film = use_time_film

        # 1. Inductive bias #1: replace GroupNorm with InstanceNorm2d in shallow/mid MONAI down_blocks
        if len(instance_norm_levels) != len(channels):
            instance_norm_levels = tuple(i < 2 for i in range(len(channels)))
        self.instance_norm_levels = tuple(bool(x) and use_instance_norm for x in instance_norm_levels)
        self.replaced_in_count = 0
        if use_instance_norm:
            for lvl_idx, apply_in in enumerate(self.instance_norm_levels):
                if apply_in:
                    self.replaced_in_count += replace_groupnorm_with_instancenorm(self.down_blocks[lvl_idx])

        # 2. Inductive bias #2: DNS2D structural bottleneck after stem + residual DNS2D on mid levels
        self.stem_dns = DNS2D(channels[0], num_groups=dns_groups, residual=False) if use_dns else nn.Identity()
        self.level_dns = nn.ModuleList([
            DNS2D(ch, num_groups=dns_groups, residual=True) if (use_dns and i in (1, 2)) else nn.Identity()
            for i, ch in enumerate(channels)
        ])

        # 3. Re-initialize MONAI's controlnet_down_blocks / controlnet_mid_block from exact-0 to small near-zero
        #    so Stage 2 (training DiffusionModelUNet from scratch) gets immediate gradient flow into FiLM layers
        if near_zero_adapter_std > 0.0:
            for blk in list(self.controlnet_down_blocks) + [self.controlnet_mid_block]:
                for m in blk.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.normal_(m.weight, mean=0.0, std=near_zero_adapter_std)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)

        # Record channel count of each residual slot (mirrors MONAI ControlNet's exact construction)
        self.residual_channels: List[int] = [channels[0]]
        for i, (ch, n_res) in enumerate(zip(channels, num_res_blocks)):
            self.residual_channels.extend([ch] * n_res)
            if i < len(channels) - 1:
                self.residual_channels.append(ch)
        self.mid_channels = channels[-1]

        # 4. Optional lightweight timestep FiLM gating on MONAI's injection bridge (Stage 2 only)
        if use_time_film:
            self.adapter_time_embed = SinusoidalTimeEmbedding(time_emb_dim)
            self.adapter_down_films = nn.ModuleList([
                self._make_zero_film(time_emb_dim, c) for c in self.residual_channels
            ])
            self.adapter_mid_film = self._make_zero_film(time_emb_dim, self.mid_channels)
        else:
            self.adapter_time_embed = None
            self.adapter_down_films = None
            self.adapter_mid_film = None

    @staticmethod
    def _make_zero_film(time_dim: int, channels: int) -> nn.Linear:
        proj = nn.Linear(time_dim, channels * 2)
        nn.init.zeros_(proj.weight)
        nn.init.zeros_(proj.bias)
        return proj

    def layer_channel_map(self) -> Dict[str, int]:
        mapping = {f"down{i}": ch for i, ch in enumerate(self.block_out_channels)}
        mapping["mid"] = self.mid_channels
        return mapping

    def _named_submodules(self, names: Sequence[str]):
        mods = []
        for name in names:
            mod = getattr(self, name, None)
            if mod is not None:
                mods.append((name, mod))
        return mods

    def backbone_parameters(self):
        params = []
        for _, mod in self._named_submodules(self._BACKBONE_MODULE_NAMES):
            params.extend(mod.parameters())
        return params

    def adapter_parameters(self):
        params = []
        for _, mod in self._named_submodules(self._ADAPTER_MODULE_NAMES):
            params.extend(mod.parameters())
        return params

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        full = self.state_dict()
        prefixes = tuple(f"{n}." for n in self._BACKBONE_MODULE_NAMES)
        return {k: v for k, v in full.items() if k.startswith(prefixes)}

    def load_backbone_state_dict(self, state_dict: Dict[str, torch.Tensor]):
        prefixes = tuple(f"{n}." for n in self._BACKBONE_MODULE_NAMES)
        backbone_only = {k: v for k, v in state_dict.items() if k.startswith(prefixes)}
        if not backbone_only:
            # Allow loading a stripped state_dict directly
            backbone_only = state_dict
        own_backbone_keys = set(self.backbone_state_dict().keys())
        missing_backbone = sorted(own_backbone_keys - set(backbone_only.keys()))
        unexpected_backbone = sorted(set(backbone_only.keys()) - own_backbone_keys)
        if missing_backbone or unexpected_backbone:
            raise RuntimeError(
                f"Backbone state_dict mismatch: missing={missing_backbone[:5]}, unexpected={unexpected_backbone[:5]}"
            )
        self.load_state_dict(backbone_only, strict=False)
        return len(backbone_only)

    def freeze_backbone(self):
        for _, mod in self._named_submodules(self._BACKBONE_MODULE_NAMES):
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()

    def set_backbone_eval(self):
        for _, mod in self._named_submodules(self._BACKBONE_MODULE_NAMES):
            mod.eval()

    def freeze_adapter(self):
        for _, mod in self._named_submodules(self._ADAPTER_MODULE_NAMES):
            for p in mod.parameters():
                p.requires_grad = False

    def unfreeze_adapter(self):
        for _, mod in self._named_submodules(self._ADAPTER_MODULE_NAMES):
            for p in mod.parameters():
                p.requires_grad = True

    def extract_features(
        self, cond_img: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Image-only structural forward pass through MONAI ControlNet's encoder backbone.
        Uses a fixed zero timestep so extracted features are 100% independent of diffusion noise/time.
        """
        bsz = cond_img.size(0)
        dummy_t = torch.zeros(bsz, device=cond_img.device, dtype=cond_img.dtype)
        t_emb = get_timestep_embedding(dummy_t, self.block_out_channels[0]).to(dtype=cond_img.dtype)
        emb = self.time_embed(t_emb)

        h = self.stem_dns(self.conv_in(cond_img))
        down_states: List[torch.Tensor] = [h]
        level_features: Dict[str, torch.Tensor] = {}

        for level_idx, (downsample_block, dns_mod) in enumerate(zip(self.down_blocks, self.level_dns)):
            h, res_samples = downsample_block(hidden_states=h, temb=emb, context=None)
            res_list = list(res_samples)
            h = dns_mod(h)
            res_list[-1] = h
            down_states.extend(res_list)
            level_features[f"down{level_idx}"] = h

        mid_state = self.middle_block(hidden_states=h, temb=emb, context=None)
        level_features["mid"] = mid_state
        return down_states, mid_state, level_features

    def _apply_slot(
        self,
        feat: torch.Tensor,
        controlnet_block: nn.Module,
        film_layer: nn.Module = None,
        t_emb: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.use_time_film and film_layer is not None and t_emb is not None:
            gamma_beta = film_layer(t_emb).to(feat.dtype)
            gamma, beta = gamma_beta.chunk(2, dim=1)
            feat = feat * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return controlnet_block(feat)

    def inject_residuals(
        self,
        down_states: Sequence[torch.Tensor],
        mid_state: torch.Tensor,
        timesteps: torch.Tensor,
        conditioning_scale: float = 1.0,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Project cached structural features via MONAI's controlnet_down_blocks/mid_block + optional FiLM(t)."""
        t_emb = self.adapter_time_embed(timesteps) if self.use_time_film else None

        down_residuals: List[torch.Tensor] = []
        for idx, (feat, cn_block) in enumerate(zip(down_states, self.controlnet_down_blocks)):
            film = self.adapter_down_films[idx] if self.use_time_film else None
            res = self._apply_slot(feat, cn_block, film, t_emb)
            down_residuals.append(res * conditioning_scale if conditioning_scale != 1.0 else res)

        mid_residual = self._apply_slot(mid_state, self.controlnet_mid_block, self.adapter_mid_film, t_emb)
        if conditioning_scale != 1.0:
            mid_residual = mid_residual * conditioning_scale
        return down_residuals, mid_residual

    def forward(
        self,
        x: torch.Tensor = None,
        timesteps: torch.Tensor = None,
        controlnet_cond: torch.Tensor = None,
        conditioning_scale: float = 1.0,
        context: torch.Tensor | None = None,
        class_labels: torch.Tensor | None = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """MONAI-compatible forward signature (ignores noisy x; uses controlnet_cond + timesteps for FiLM)."""
        cond = controlnet_cond if controlnet_cond is not None else x
        if timesteps is None:
            timesteps = torch.zeros(cond.size(0), device=cond.device, dtype=cond.dtype)
        down_states, mid_state, _ = self.extract_features(cond)
        return self.inject_residuals(down_states, mid_state, timesteps, conditioning_scale=conditioning_scale)

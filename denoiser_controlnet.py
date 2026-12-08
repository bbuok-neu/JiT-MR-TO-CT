
"""
ControlNet-based Denoiser for Zero-Shot MR-to-CT Synthesis.

This version uses MONAI's integrated DiffusionModelUNet and ControlNet from
`monai.networks.nets`, and optionally adds same-slice PatchNCE supervision to
selected ControlNet feature levels.
"""

import torch
import torch.nn as nn
from monai.networks.nets import DiffusionModelUNet, ControlNet

from losses_patchnce import ProjectionHead, SameSlicePatchNCELoss
from mind import get_mind_channels


class ControlNetWrapper(nn.Module):
    """Wrapper that combines Base Model and ControlNet for inference."""

    def __init__(self, base_model, controlnet):
        super().__init__()
        self.base_model = base_model
        self.controlnet = controlnet

    def forward(self, x, timesteps, controlnet_cond):
        down_block_res_samples, mid_block_res_sample = self.controlnet(
            x=x,
            timesteps=timesteps,
            controlnet_cond=controlnet_cond,
        )
        return self.base_model(
            x=x,
            timesteps=timesteps,
            down_block_additional_residuals=down_block_res_samples,
            mid_block_additional_residual=mid_block_res_sample,
        )


class Denoiser_ControlNet(nn.Module):
    """Denoiser using ControlNet for MIND-guided CT synthesis."""

    def __init__(self, args):
        super().__init__()

        mind_neigh_size = getattr(args, 'mind_neigh_size', 7)
        mind_neigh4 = getattr(args, 'mind_neigh4', False)
        self.mind_channels = get_mind_channels(mind_neigh_size, mind_neigh4)

        self.stage = getattr(args, 'stage', 'stage1')
        self.img_size = args.img_size
        self.model_channels = tuple(getattr(args, 'controlnet_channels', (64, 128, 256, 512)))
        self.num_res_blocks = tuple(getattr(args, 'controlnet_num_res_blocks', (2, 2, 2, 2)))
        self.attention_levels = tuple(getattr(args, 'controlnet_attention_levels', (False, False, True, True)))
        self.num_head_channels = tuple(getattr(args, 'controlnet_num_head_channels', self.model_channels))

        model_config = {
            'spatial_dims': 2,
            'num_res_blocks': self.num_res_blocks,
            'channels': self.model_channels,
            'attention_levels': self.attention_levels,
            'norm_num_groups': 32,
            'num_head_channels': self.num_head_channels,
            'with_conditioning': False,
            'resblock_updown': True,
        }

        use_flash_attention = False
        try:
            import xformers  # noqa: F401
            if torch.cuda.is_available():
                use_flash_attention = True
                print("Flash attention enabled")
        except ImportError:
            print("xformers not available, using standard attention")

        self.base_model = DiffusionModelUNet(
            in_channels=1,
            out_channels=1,
            use_flash_attention=use_flash_attention,
            **model_config,
        )

        self.controlnet = None
        self.joint_training = getattr(args, 'joint_training', False)
        if self.stage == 'end2end':
            self.joint_training = True

        self.enable_patchnce = bool(getattr(args, 'enable_patchnce', False)) and self.stage in ['stage2', 'end2end']
        self.patchnce_layers = list(getattr(args, 'patchnce_layers', ['down0', 'down1', 'down2']))
        self.patchnce_weight = float(getattr(args, 'patchnce_weight', 0.05))
        self.patchnce_dim = int(getattr(args, 'patchnce_dim', 128))
        self.patchnce_projection = getattr(args, 'patchnce_projection', 'mlp')
        self.patchnce_loss = SameSlicePatchNCELoss(
            temperature=float(getattr(args, 'patchnce_temperature', 0.07)),
            num_patches=int(getattr(args, 'patchnce_num_patches', 256)),
            min_neg_distance=int(getattr(args, 'patchnce_min_neg_distance', 5)),
        )
        self.patchnce_projectors = nn.ModuleDict()
        self._collect_patchnce_features = False
        self._patchnce_feature_cache = {}
        self._patchnce_hook_handles = []

        if self.stage in ['stage2', 'end2end']:
            self.controlnet = ControlNet(
                spatial_dims=2,
                in_channels=1,
                conditioning_embedding_in_channels=self.mind_channels,
                conditioning_embedding_num_channels=(self.model_channels[0],),
                num_res_blocks=self.num_res_blocks,
                channels=self.model_channels,
                attention_levels=self.attention_levels,
                norm_num_groups=32,
                num_head_channels=self.num_head_channels,
                use_flash_attention=use_flash_attention,
                resblock_updown=True,
            )
            self.model = ControlNetWrapper(self.base_model, self.controlnet)

            if self.enable_patchnce:
                self._init_patchnce_projectors()
                self._register_patchnce_hooks()
                print(f"PatchNCE enabled on layers: {', '.join(self.patchnce_layers)}")
                print(f"PatchNCE projection: {self.patchnce_projection}, dim={self.patchnce_dim}, weight={self.patchnce_weight}")

            if self.stage == 'stage2' and not self.joint_training:
                for param in self.base_model.parameters():
                    param.requires_grad = False
                print(f"ControlNet initialized with {self.mind_channels} MIND feature channels")
                print("Base model frozen for Stage 2 training")
            elif self.stage == 'end2end':
                print(f"End-to-end training: Base Model + ControlNet ({self.mind_channels} MIND channels)")
                print("Both models trainable from scratch")
            else:
                print(f"ControlNet initialized with {self.mind_channels} MIND feature channels")
                print("Joint training: Base model and ControlNet both trainable")
        else:
            self.model = self.base_model
            print("Stage 1: Training unconditional Base Model")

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

        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Trainable parameters: {n_params / 1e6:.2f}M")

    def _patchnce_layer_channels(self):
        mapping = {f'down{i}': channels for i, channels in enumerate(self.model_channels)}
        mapping['mid'] = self.model_channels[-1]
        return mapping

    def _get_patchnce_module(self, layer_name):
        if layer_name.startswith('down'):
            idx = int(layer_name.replace('down', ''))
            return self.controlnet.down_blocks[idx]
        if layer_name == 'mid':
            return self.controlnet.middle_block
        raise ValueError(f"Unknown PatchNCE layer '{layer_name}'. Use down0/down1/down2/down3/mid.")

    def _init_patchnce_projectors(self):
        channel_map = self._patchnce_layer_channels()
        for layer_name in self.patchnce_layers:
            if layer_name not in channel_map:
                raise ValueError(f"Unknown PatchNCE layer '{layer_name}'. Available: {sorted(channel_map)}")
            self.patchnce_projectors[layer_name] = ProjectionHead(
                in_channels=channel_map[layer_name],
                out_channels=self.patchnce_dim,
                mode=self.patchnce_projection,
            )

    def _register_patchnce_hooks(self):
        for layer_name in self.patchnce_layers:
            module = self._get_patchnce_module(layer_name)
            self._patchnce_hook_handles.append(module.register_forward_hook(self._make_patchnce_hook(layer_name)))

    def _make_patchnce_hook(self, layer_name):
        def hook(_module, _inputs, output):
            if not self._collect_patchnce_features:
                return
            feature = output[0] if isinstance(output, tuple) else output
            self._patchnce_feature_cache[layer_name] = feature
        return hook

    def _controlnet_forward(self, zt, timesteps, mind_features, collect_features=False):
        self._collect_patchnce_features = collect_features
        self._patchnce_feature_cache = {}
        down_samples, mid_sample = self.controlnet(
            x=zt,
            timesteps=timesteps,
            controlnet_cond=mind_features,
        )
        features = dict(self._patchnce_feature_cache)
        self._collect_patchnce_features = False
        return down_samples, mid_sample, features

    def _compute_patchnce_loss(self, features_1, features_2):
        losses = []
        stats = {}
        for layer_name in self.patchnce_layers:
            if layer_name not in features_1 or layer_name not in features_2:
                raise RuntimeError(f"PatchNCE feature '{layer_name}' was not captured")
            z1 = self.patchnce_projectors[layer_name](features_1[layer_name])
            z2 = self.patchnce_projectors[layer_name](features_2[layer_name])
            layer_loss = self.patchnce_loss(z1, z2)
            losses.append(layer_loss)
            stats[f'loss_patchnce_{layer_name}'] = layer_loss.detach()
        total = torch.stack(losses).mean() if losses else next(self.parameters()).new_tensor(0.0)
        stats['loss_patchnce'] = total.detach()
        return total, stats

    def get_param_groups(self, base_lr, base_lr_ratio=0.1):
        if not self.joint_training or self.stage == 'stage1':
            return [{'params': [p for p in self.parameters() if p.requires_grad], 'lr': base_lr}]

        base_model_params = [p for p in self.base_model.parameters() if p.requires_grad]
        controlnet_params = [p for p in self.controlnet.parameters() if p.requires_grad]
        projector_params = [p for p in self.patchnce_projectors.parameters() if p.requires_grad]
        if projector_params:
            controlnet_params += projector_params

        base_model_lr = base_lr * base_lr_ratio
        print("End-to-end training learning rates:" if self.stage == 'end2end' else "Joint training learning rates:")
        print(f"  ControlNet/projection lr: {base_lr:.2e}")
        print(f"  Base Model lr: {base_model_lr:.2e} (ratio: {base_lr_ratio})")
        return [
            {'params': controlnet_params, 'lr': base_lr, 'name': 'controlnet'},
            {'params': base_model_params, 'lr': base_model_lr, 'name': 'base_model'},
        ]

    def load_base_model_weights(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
        base_model_state = self.base_model.state_dict()
        base_model_keys = set(base_model_state.keys())
        new_state_dict = {}
        loaded_keys = []
        skipped_keys = []

        for key, value in state_dict.items():
            possible_keys = [
                key,
                key.replace('net.', ''),
                key.replace('base_model.', ''),
                key.replace('net.', '').replace('base_model.', ''),
            ]
            matched_key = next((pk for pk in possible_keys if pk in base_model_keys), None)
            if matched_key is not None and value.shape == base_model_state[matched_key].shape:
                new_state_dict[matched_key] = value
                loaded_keys.append(matched_key)
            else:
                reason = "not in base model" if matched_key is None else f"shape mismatch: {value.shape} vs {base_model_state[matched_key].shape}"
                skipped_keys.append((key, reason))

        if new_state_dict:
            self.base_model.load_state_dict(new_state_dict, strict=False)
        print(f"Loaded {len(loaded_keys)} weight tensors to Base Model")
        if skipped_keys:
            print(f"Skipped {len(skipped_keys)} tensors (expected for conv_in mismatch)")
        return loaded_keys, skipped_keys

    def sample_t(self, n: int, device=None):
        z = torch.randn(n, device=device) * self.P_std + self.P_mean
        return torch.sigmoid(z)

    def forward(self, ct, mind_features=None, mind_features_view2=None):
        t = self.sample_t(ct.size(0), device=ct.device).view(-1, *([1] * (ct.ndim - 1)))
        e = torch.randn_like(ct) * self.noise_scale
        zt = t * ct + (1 - t) * e
        v = (ct - zt) / (1 - t).clamp_min(self.t_eps)
        t_flat = t.flatten()

        patchnce_active = self.enable_patchnce and mind_features is not None and mind_features_view2 is not None
        patchnce_stats = {}

        if self.stage == 'stage1' or mind_features is None:
            ct_pred = self.base_model(x=zt, timesteps=t_flat)
        else:
            if patchnce_active:
                down_samples, mid_sample, features_1 = self._controlnet_forward(zt, t_flat, mind_features, collect_features=True)
                ct_pred = self.base_model(
                    x=zt,
                    timesteps=t_flat,
                    down_block_additional_residuals=down_samples,
                    mid_block_additional_residual=mid_sample,
                )
                _, _, features_2 = self._controlnet_forward(zt, t_flat, mind_features_view2, collect_features=True)
            else:
                ct_pred = self.model(x=zt, timesteps=t_flat, controlnet_cond=mind_features)

        v_pred = (ct_pred - zt) / (1 - t).clamp_min(self.t_eps)
        loss_flow = ((v - v_pred) ** 2).mean(dim=(1, 2, 3)).mean()
        loss_total = loss_flow

        if patchnce_active:
            loss_patchnce, patchnce_stats = self._compute_patchnce_loss(features_1, features_2)
            loss_total = loss_flow + self.patchnce_weight * loss_patchnce
            stats = {
                'loss': loss_total,
                'loss_flow': loss_flow.detach(),
                'loss_patchnce': loss_patchnce.detach(),
                **patchnce_stats,
            }
            return stats

        return loss_total

    @torch.no_grad()
    def generate(self, mind_features=None, batch_size=1):
        if mind_features is not None:
            device = mind_features.device
            bsz = mind_features.size(0)
        else:
            device = next(self.parameters()).device
            bsz = batch_size

        z = self.noise_scale * torch.randn(bsz, 1, self.img_size, self.img_size, device=device)
        timesteps = torch.linspace(0.0, 1.0, self.steps + 1, device=device)
        timesteps = timesteps.view(-1, *([1] * z.ndim)).expand(-1, bsz, -1, -1, -1)
        stepper = self._euler_step if self.method == "euler" else self._heun_step
        for i in range(self.steps - 1):
            z = stepper(z, timesteps[i], timesteps[i + 1], mind_features)
        z = self._euler_step(z, timesteps[-2], timesteps[-1], mind_features)
        return z

    @torch.no_grad()
    def _forward_sample(self, z, t, mind_features=None):
        if self.stage == 'stage1' or mind_features is None:
            ct_pred = self.base_model(x=z, timesteps=t.flatten())
        else:
            ct_pred = self.model(x=z, timesteps=t.flatten(), controlnet_cond=mind_features)
        return (ct_pred - z) / (1.0 - t).clamp_min(self.t_eps)

    @torch.no_grad()
    def _euler_step(self, z, t, t_next, mind_features=None):
        v_pred = self._forward_sample(z, t, mind_features)
        return z + (t_next - t) * v_pred

    @torch.no_grad()
    def _heun_step(self, z, t, t_next, mind_features=None):
        v_pred_t = self._forward_sample(z, t, mind_features)
        z_euler = z + (t_next - t) * v_pred_t
        v_pred_next = self._forward_sample(z_euler, t_next, mind_features)
        v_pred = 0.5 * (v_pred_t + v_pred_next)
        return z + (t_next - t) * v_pred

    @torch.no_grad()
    def update_ema(self):
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        if self.ema_params1 is None:
            return
        for targ, src in zip(self.ema_params1, trainable_params):
            targ.detach().mul_(self.ema_decay1).add_(src, alpha=1 - self.ema_decay1)
        for targ, src in zip(self.ema_params2, trainable_params):
            targ.detach().mul_(self.ema_decay2).add_(src, alpha=1 - self.ema_decay2)

"""
Main Training Script for ControlNet-based Zero-Shot MR-to-CT Synthesis

Training modes:
- Stage 1: Train unconditional Base Model on CT (in_channels=1)
- Stage 2: Freeze Base Model, train ControlNet with MIND guidance
- Stage 2 (Joint): Train both Base Model and ControlNet with different learning rates
- End-to-End: Train both Base Model and ControlNet from scratch together

Usage:
    # Stage 1: Train Base Model
    python main_controlnet.py --data_path /path/to/data --stage stage1 --output_dir ./output_stage1

    # Stage 2: Train ControlNet (freeze base model)
    python main_controlnet.py --data_path /path/to/data --stage stage2 \
        --base_model_path ./output_stage1/checkpoint-last.pth --output_dir ./output_stage2
    
    # Stage 2 (Joint): Train both models with different learning rates (finetune)
    python main_controlnet.py --data_path /path/to/data --stage stage2 \
        --base_model_path ./output_stage1/checkpoint-last.pth --output_dir ./output_stage2 \
        --joint_training --base_lr_ratio 0.1
    
    # End-to-End: Train from scratch (no pretrained base model needed)
    python main_controlnet.py --data_path /path/to/data --stage end2end \
        --output_dir ./output_end2end --base_lr_ratio 1.0
"""
import argparse
import datetime
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import util.misc as misc
import copy

from engine_controlnet import train_one_epoch_controlnet, evaluate_controlnet
from denoiser_controlnet import Denoiser_ControlNet
from dataset_zeroshot import get_zeroshot_dataloaders


def get_args_parser():
    parser = argparse.ArgumentParser('ControlNet for Zero-Shot MR-to-CT Synthesis', add_help=False)

    # Architecture
    parser.add_argument('--model', default='ControlNet', type=str,
                        help='Model architecture')
    parser.add_argument('--img_size', default=256, type=int, help='Image size')
    
    # Training stage
    parser.add_argument('--stage', default='stage1', type=str, choices=['stage1', 'stage2', 'end2end'],
                        help='Training stage: stage1 (base model), stage2 (controlnet), or end2end (train both from scratch)')
    parser.add_argument('--base_model_path', default='', type=str,
                        help='Path to Stage 1 checkpoint for loading Base Model weights (Stage 2 only)')
    parser.add_argument('--joint_training', action='store_true',
                        help='Enable joint training of base model and ControlNet in Stage 2')
    parser.add_argument('--base_lr_ratio', type=float, default=0.1,
                        help='Learning rate ratio for base model vs ControlNet (default: 0.1 for stage2 joint, 1.0 for end2end)')

    # Training
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--blr', type=float, default=5e-5,
                        help='Base learning rate')
    parser.add_argument('--min_lr', type=float, default=0.)
    parser.add_argument('--lr_schedule', type=str, default='constant')
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--ema_decay1', type=float, default=0.9999)
    parser.add_argument('--ema_decay2', type=float, default=0.9996)
    parser.add_argument('--P_mean', default=-0.8, type=float)
    parser.add_argument('--P_std', default=0.8, type=float)
    parser.add_argument('--noise_scale', default=1.0, type=float)
    parser.add_argument('--t_eps', default=5e-2, type=float)

    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--start_epoch', default=0, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--pin_mem', action='store_true')
    parser.set_defaults(pin_mem=True)

    # Sampling
    parser.add_argument('--sampling_method', default='heun', type=str)
    parser.add_argument('--num_sampling_steps', default=50, type=int)
    parser.add_argument('--eval_freq', type=int, default=10)
    parser.add_argument('--online_eval', action='store_true')
    parser.add_argument('--evaluate_only', action='store_true')

    # Dataset
    parser.add_argument('--data_path', required=True, type=str,
                        help='Path to dataset root directory')
    parser.add_argument('--ct_mean', type=float, default=0.5)
    parser.add_argument('--ct_std', type=float, default=0.5)
    parser.add_argument('--mr_mean', type=float, default=0.5)
    parser.add_argument('--mr_std', type=float, default=0.5)

    # MIND parameters
    parser.add_argument('--mind_patch_size', type=int, default=7)
    parser.add_argument('--mind_neigh_size', type=int, default=7,
                        help='MIND neighborhood size (channels = neigh_size^2 - 1, or 4 if neigh4)')
    parser.add_argument('--mind_sigma', type=float, default=0.5)
    parser.add_argument('--mind_eps', type=float, default=1e-6)
    parser.add_argument('--mind_neigh4', action='store_true',
                        help='Use 4-connectivity (4 channels) instead of full neighborhood')

    # Intensity perturbation (Stage 2 only)
    parser.add_argument('--enable_perturbation', action='store_true',
                        help='Enable intensity perturbation for MIND robustness (Stage 2)')
    parser.set_defaults(enable_perturbation=True)
    parser.add_argument('--invert_prob', type=float, default=0.3,
                        help='Probability of random invert')
    parser.add_argument('--gamma_prob', type=float, default=0.3,
                        help='Probability of random gamma')
    parser.add_argument('--gamma_range', type=float, nargs=2, default=[0.5, 2.0],
                        help='Range for gamma values')
    parser.add_argument('--solarize_prob', type=float, default=0.3,
                        help='Probability of random solarize')
    parser.add_argument('--solarize_threshold', type=float, nargs=2, default=[0.3, 0.7],
                        help='Threshold range for solarization')
    parser.add_argument('--solarize_mode_a_prob', type=float, default=0.5,
                        help='Probability of solarize Mode A (invert) vs Mode B (zero)')

    parser.add_argument('--disable_perturbation', action='store_true',
                        help='Disable CT intensity perturbation for MIND computation')
    parser.add_argument('--save_augmented_dir', type=str, default='',
                        help='Optional directory to save augmented CT previews for visual inspection')
    parser.add_argument('--save_augmented_limit', type=int, default=0,
                        help='Maximum number of training slices whose augmented CT previews are saved')

    # PatchNCE contrastive ControlNet supervision
    parser.add_argument('--enable_patchnce', action='store_true',
                        help='Enable same-slice PatchNCE on selected ControlNet feature levels')
    parser.add_argument('--patchnce_weight', type=float, default=0.05,
                        help='Weight for PatchNCE loss added to flow matching loss')
    parser.add_argument('--patchnce_layers', nargs='+', default=['down0', 'down1', 'down2'],
                        help='ControlNet feature levels for PatchNCE: down0 down1 down2 down3 mid')
    parser.add_argument('--patchnce_dim', type=int, default=128,
                        help='Projection embedding dimension for PatchNCE')
    parser.add_argument('--patchnce_projection', type=str, default='mlp', choices=['linear', 'mlp', 'identity'],
                        help='Projection head applied to ControlNet features before PatchNCE')
    parser.add_argument('--patchnce_temperature', type=float, default=0.07,
                        help='InfoNCE temperature')
    parser.add_argument('--patchnce_num_patches', type=int, default=256,
                        help='Number of anchor patches sampled per slice per feature level')
    parser.add_argument('--patchnce_min_neg_distance', type=int, default=5,
                        help='Minimum feature-map distance for valid same-slice negatives')

    # Default MONAI UNet/ControlNet shape. Exposed so layer choices remain explicit.
    parser.add_argument('--controlnet_channels', type=int, nargs='+', default=[64, 128, 256, 512],
                        help='MONAI UNet/ControlNet channels per down level')
    parser.add_argument('--controlnet_num_res_blocks', type=int, nargs='+', default=[2, 2, 2, 2],
                        help='Number of residual blocks per ControlNet level')
    parser.add_argument('--controlnet_attention_levels', type=int, nargs='+', default=[0, 0, 1, 1],
                        help='Attention levels as 0/1 flags per ControlNet level')
    parser.add_argument('--controlnet_num_head_channels', type=int, nargs='+', default=[64, 128, 256, 512],
                        help='Attention head channels per ControlNet level')

    # Checkpointing
    parser.add_argument('--output_dir', default='./output_controlnet')
    parser.add_argument('--resume', default='')
    parser.add_argument('--save_last_freq', type=int, default=5)
    parser.add_argument('--log_freq', default=100, type=int)
    parser.add_argument('--device', default='cuda')

    # Distributed
    parser.add_argument('--world_size', default=1, type=int)
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://')

    return parser


def main(args):
    misc.init_distributed_mode(args)
    print('Job directory:', os.path.dirname(os.path.realpath(__file__)))
    print("Arguments:\n{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    args.controlnet_channels = tuple(args.controlnet_channels)
    args.controlnet_num_res_blocks = tuple(args.controlnet_num_res_blocks)
    args.controlnet_attention_levels = tuple(bool(x) for x in args.controlnet_attention_levels)
    args.controlnet_num_head_channels = tuple(args.controlnet_num_head_channels)

    # Set seeds
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    global_rank = misc.get_rank()

    # TensorBoard logging
    if global_rank == 0 and args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.output_dir)
    else:
        log_writer = None

    # Load dataset
    print(f"Loading dataset from: {args.data_path}")
    print(f"Training Stage: {args.stage}")
    
    train_loader, test_loader = get_zeroshot_dataloaders(
        dataset_path=args.data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        ct_mean=args.ct_mean,
        ct_std=args.ct_std,
        mr_mean=args.mr_mean,
        mr_std=args.mr_std,
        img_size=args.img_size,
        distributed=args.distributed,
        # MIND
        mind_patch_size=args.mind_patch_size,
        mind_neigh_size=args.mind_neigh_size,
        mind_sigma=args.mind_sigma,
        mind_eps=args.mind_eps,
        mind_neigh4=args.mind_neigh4,
        # Stage
        stage=args.stage,
        # Perturbation
        enable_perturbation=(args.enable_perturbation and not args.disable_perturbation),
        invert_prob=args.invert_prob,
        gamma_prob=args.gamma_prob,
        gamma_range=tuple(args.gamma_range),
        solarize_prob=args.solarize_prob,
        solarize_threshold_range=tuple(args.solarize_threshold),
        solarize_mode_a_prob=args.solarize_mode_a_prob,
        enable_patchnce=args.enable_patchnce,
        save_augmented_dir=args.save_augmented_dir,
        save_augmented_limit=args.save_augmented_limit
    )

    print(f"Training batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")

    # Create model
    model = Denoiser_ControlNet(args)

    # Load base model weights for Stage 2 (not for end2end)
    if args.stage == 'stage2' and args.base_model_path:
        print(f"Loading Base Model weights from: {args.base_model_path}")
        model.load_base_model_weights(args.base_model_path)
    elif args.stage == 'end2end':
        print("End-to-end training: Base Model and ControlNet initialized randomly")

    model.to(device)

    # Calculate learning rate
    eff_batch_size = args.batch_size * misc.get_world_size()
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256

    print(f"Base lr: {args.lr * 256 / eff_batch_size:.2e}")
    print(f"Actual lr: {args.lr:.2e}")
    print(f"Effective batch size: {eff_batch_size}")

    # DDP wrapper
    if args.distributed:
        # Only wrap trainable parameters
        # find_unused_parameters only needed when base model frozen (stage2 without joint_training)
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu],
            find_unused_parameters=(args.stage == 'stage2' and not args.joint_training)
        )
        model_without_ddp = model.module
    else:
        model_without_ddp = model

    # Optimizer - use parameter groups for joint/end2end training
    # For end2end, default base_lr_ratio to 1.0 (same lr for both)
    if args.stage == 'end2end' and args.base_lr_ratio == 0.1:
        # User didn't explicitly set it, use 1.0 for end2end
        base_lr_ratio = 1.0
    else:
        base_lr_ratio = getattr(args, 'base_lr_ratio', 0.1)
    param_groups = model_without_ddp.get_param_groups(args.lr, base_lr_ratio)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    
    # Count trainable parameters
    trainable_params = [p for p in model_without_ddp.parameters() if p.requires_grad]
    print(f"Optimizer with {len(param_groups)} parameter group(s), {len(trainable_params)} total trainable tensors")

    # Resume or initialize EMA
    if args.resume:
        checkpoint_path = args.resume if os.path.isfile(args.resume) else os.path.join(args.resume, "checkpoint-last.pth")
    else:
        checkpoint_path = None

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        # Load model state (ignore training-only PatchNCE projectors during evaluate_only if disabled)
        model_state = checkpoint['model']
        if args.evaluate_only and not model_without_ddp.enable_patchnce:
            model_state = {k: v for k, v in model_state.items() if not k.startswith('patchnce_projectors.')}
        model_without_ddp.load_state_dict(model_state)

        # Load EMA
        if 'model_ema1' in checkpoint and 'model_ema2' in checkpoint:
            ema_state_dict1 = checkpoint['model_ema1']
            ema_state_dict2 = checkpoint['model_ema2']
            model_without_ddp.ema_params1 = [
                ema_state_dict1[name].detach().clone().to(device)
                for name, p in model_without_ddp.named_parameters()
                if p.requires_grad
            ]
            model_without_ddp.ema_params2 = [
                ema_state_dict2[name].detach().clone().to(device)
                for name, p in model_without_ddp.named_parameters()
                if p.requires_grad
            ]
        else:
            model_without_ddp.ema_params1 = copy.deepcopy(trainable_params)
            model_without_ddp.ema_params2 = copy.deepcopy(trainable_params)

        if 'optimizer' in checkpoint and not args.evaluate_only:
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"Resuming from epoch {args.start_epoch}")
        elif 'epoch' in checkpoint:
            args.start_epoch = checkpoint['epoch']

        del checkpoint
    else:
        if args.evaluate_only and args.resume:
            raise FileNotFoundError(f"Checkpoint not found for evaluation: {checkpoint_path}")
        # Initialize EMA with trainable parameters
        model_without_ddp.ema_params1 = copy.deepcopy(trainable_params)
        model_without_ddp.ema_params2 = copy.deepcopy(trainable_params)
        print("Training from scratch")

    # Evaluate only mode
    if args.evaluate_only:
        print(f"Evaluating checkpoint at epoch {args.start_epoch}")
        with torch.no_grad():
            evaluate_controlnet(model_without_ddp, test_loader, args, args.start_epoch, log_writer)
        return

    # Training loop
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_loader.sampler.set_epoch(epoch)

        train_one_epoch_controlnet(
            model, model_without_ddp, train_loader, optimizer,
            device, epoch, log_writer, args
        )

        # Save checkpoint
        if epoch % args.save_last_freq == 0 or epoch + 1 == args.epochs:
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch,
                epoch_name="last"
            )

        if epoch % 50 == 0 and epoch > 0:
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch
            )

        # Online evaluation
        if args.online_eval and (epoch % args.eval_freq == 0 or epoch + 1 == args.epochs):
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            with torch.no_grad():
                evaluate_controlnet(model_without_ddp, test_loader, args, epoch, log_writer)
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        if misc.is_main_process() and log_writer:
            log_writer.flush()

    total_time = time.time() - start_time
    print(f'Training time: {datetime.timedelta(seconds=int(total_time))}')


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)

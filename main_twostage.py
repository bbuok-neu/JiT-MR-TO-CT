"""
Main Training Script for No-MIND Two-Stage Zero-Shot MRI-to-CT Synthesis.

Stage 1 (CT-only contrastive pretraining of Decoupled Structural ControlNet Encoder):
    python main_twostage.py \
        --data_path /content/data/dataset \
        --stage stage1 \
        --epochs 100 \
        --batch_size 16 \
        --lr 1e-4 \
        --output_dir /content/drive/MyDrive/mr2ct_twostage/stage1

Stage 2 (Freeze Structural Encoder, train Flow-Matching Diffusion UNet on CT only; eval zero-shot on MRI):
    python main_twostage.py \
        --data_path /content/data/dataset \
        --stage stage2 \
        --encoder_ckpt /content/drive/MyDrive/mr2ct_twostage/stage1/checkpoint-best.pth \
        --epochs 200 \
        --batch_size 8 \
        --lr 1e-4 \
        --online_eval \
        --eval_freq 20 \
        --output_dir /content/drive/MyDrive/mr2ct_twostage/stage2
"""

import argparse
import copy
import datetime
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

from dataset_contrastive import get_twostage_dataloaders
from denoiser_twostage import Stage1ContrastiveModel, Stage2DiffusionModel
from engine_twostage import (
    evaluate_stage1,
    evaluate_stage2,
    train_one_epoch_stage1,
    train_one_epoch_stage2,
)


def get_args_parser():
    parser = argparse.ArgumentParser("No-MIND Two-Stage Zero-Shot MR-to-CT Synthesis", add_help=True)

    # Core stage & data
    parser.add_argument("--stage", required=True, choices=["stage1", "stage2"],
                        help="stage1: PatchNCE structural encoder pretraining; stage2: frozen-encoder diffusion")
    parser.add_argument("--data_path", required=True, type=str,
                        help="Dataset root containing ct/train, ct/test, mr/test")
    parser.add_argument("--encoder_ckpt", default="", type=str,
                        help="Stage 1 checkpoint path to load StructuralEncoder (Stage 2)")
    parser.add_argument("--unfreeze_encoder", action="store_true",
                        help="Ablation flag: unfreeze StructuralEncoder in Stage 2 (default: frozen)")
    parser.add_argument("--encoder_lr_ratio", default=0.05, type=float,
                        help="LR multiplier for StructuralEncoder if --unfreeze_encoder is set")

    # Image & normalization
    parser.add_argument("--img_size", default=256, type=int)
    parser.add_argument("--ct_mean", default=0.5, type=float)
    parser.add_argument("--ct_std", default=0.5, type=float)

    # Architecture (Encoder & Diffusion UNet)
    parser.add_argument("--encoder_channels", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--encoder_num_res_blocks", type=int, nargs="+", default=[2, 2, 2, 2])
    parser.add_argument("--attention_levels", type=int, nargs="+", default=[0, 0, 1, 1])
    parser.add_argument("--num_head_channels", type=int, nargs="+", default=[64, 64, 64, 64])
    parser.add_argument("--disable_instance_norm", action="store_true",
                        help="Ablation: disable InstanceNorm2d inductive bias in StructuralEncoder")
    parser.add_argument("--disable_dns", action="store_true",
                        help="Ablation: disable 2D-DNS self-similarity inductive bias in StructuralEncoder")
    parser.add_argument("--dns_groups", default=4, type=int)
    parser.add_argument("--disable_time_film", action="store_true",
                        help="Ablation: disable timestep FiLM gating in Stage 2 injection adapter")

    # Piecewise Bezier & geometric augmentation
    parser.add_argument("--bezier_min_segments", default=2, type=int)
    parser.add_argument("--bezier_max_segments", default=4, type=int)
    parser.add_argument("--bezier_min_contrast", default=0.28, type=float)
    parser.add_argument("--bias_field_prob", default=0.60, type=float)
    parser.add_argument("--noise_prob", default=0.45, type=float)
    parser.add_argument("--blur_prob", default=0.20, type=float)
    parser.add_argument("--disable_hflip", action="store_true")
    parser.add_argument("--max_rotation_deg", default=8.0, type=float)
    parser.add_argument("--scale_range", type=float, nargs=2, default=[0.95, 1.05])

    # Stage 1 PatchNCE (foreground same-slice + cross-slice)
    parser.add_argument("--patchnce_layers", nargs="+", default=["down0", "down1", "down2"])
    parser.add_argument("--patchnce_dim", default=128, type=int)
    parser.add_argument("--patchnce_projection", default="mlp", choices=["linear", "mlp", "identity"])
    parser.add_argument("--patchnce_temperature", default=0.07, type=float)
    parser.add_argument("--patchnce_num_patches", default=256, type=int)
    parser.add_argument("--patchnce_min_neg_distance", default=5, type=int,
                        help="Minimum 2D Euclidean distance on feature map for same-slice negatives")
    parser.add_argument("--patchnce_neg_radius_norm", default=0.0, type=float,
                        help="If > 0: unified plane exclusion radius in normalized image coordinates, applied to "
                             "same-slice AND cross-slice/cross-patient negatives on every PatchNCE layer "
                             "(overrides grid-unit --patchnce_min_neg_distance)")
    parser.add_argument("--slice_height_norm", action="store_true",
                        help="Use per-patient normalized axial height z_norm in [0,1] as slice id; "
                             "--min_slice_distance is then a fraction of the scan range (e.g. 0.25)")
    parser.add_argument("--unified_height_filter", action="store_true",
                        help="Apply the same |dz| >= min_slice_distance filter to same-patient AND cross-patient "
                             "cross-slice negatives (and SliceInfoNCE) instead of only same-patient")
    parser.add_argument("--min_slice_distance", default=10, type=float,
                        help="Minimum slice index gap |z - z'| for same-patient cross-slice negatives")
    parser.add_argument("--patchnce_same_negatives", default=1024, type=int,
                        help="Max number of same-slice foreground negatives sampled per slice")
    parser.add_argument("--patchnce_cross_negatives", default=512, type=int,
                        help="Number of cross-slice foreground negative features sampled per anchor batch")
    parser.add_argument("--slice_nce_weight", default=0.1, type=float,
                        help="Weight for lightweight global slice-level InfoNCE on self-attended `mid` (0 to disable)")
    parser.add_argument("--slice_nce_temperature", default=0.1, type=float,
                        help="Temperature for global slice-level InfoNCE")
    parser.add_argument("--slice_nce_dim", default=128, type=int,
                        help="Projection dimension for global slice-level InfoNCE")

    # Optimization & Flow Matching
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--warmup_epochs", default=5, type=int)
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--grad_accum_steps", default=1, type=int)
    parser.add_argument("--lr", default=1e-4, type=float,
                        help="Direct learning rate (no hidden batch_size/256 scaling)")
    parser.add_argument("--min_lr", default=1e-6, type=float)
    parser.add_argument("--lr_schedule", default="cosine", choices=["cosine", "constant"])
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--grad_clip", default=1.0, type=float)
    parser.add_argument("--amp_dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--compile", action="store_true",
                        help="Use torch.compile for faster GPU training (keeps checkpoint keys unprefixed)")

    parser.add_argument("--ema_decay1", default=0.9999, type=float)
    parser.add_argument("--ema_decay2", default=0.9996, type=float)
    parser.add_argument("--P_mean", default=-0.8, type=float)
    parser.add_argument("--P_std", default=0.8, type=float)
    parser.add_argument("--noise_scale", default=1.0, type=float)
    parser.add_argument("--t_eps", default=5e-2, type=float)

    # Sampling & Evaluation
    parser.add_argument("--sampling_method", default="heun", choices=["heun", "euler"])
    parser.add_argument("--num_sampling_steps", default=50, type=int)
    parser.add_argument("--online_eval", action="store_true")
    parser.add_argument("--eval_freq", default=20, type=int)
    parser.add_argument("--skip_epoch0_eval", action="store_true",
                        help="Skip evaluation at epoch 0 (saves ~15 min on random weights during ablations)")
    parser.add_argument("--evaluate_only", action="store_true")

    # Checkpointing & Runtime
    parser.add_argument("--output_dir", default="./output_twostage", type=str)
    parser.add_argument("--resume", default="", type=str,
                        help="Directory containing checkpoint-last.pth, or direct path to a .pth file")
    parser.add_argument("--save_last_freq", default=5, type=int)
    parser.add_argument("--save_ckpt_freq", default=50, type=int)
    parser.add_argument("--log_freq", default=50, type=int)
    parser.add_argument("--num_workers", default=2, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--device", default="cuda", type=str)

    return parser


def save_checkpoint_atomic(output_dir: str, filename: str, payload: dict):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / filename
    tmp = out_dir / (filename + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def build_checkpoint_payload(stage, model, optimizer, epoch, args, best_metric):
    payload = {
        "stage": stage,
        "model": model.state_dict(),
        "structural_encoder": model.structural_encoder.state_dict(),
        "structural_encoder_backbone": model.structural_encoder.backbone_state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
        "args": vars(args),
    }
    if stage == "stage2" and model.ema_params1 is not None:
        ema1 = copy.deepcopy(model.state_dict())
        ema2 = copy.deepcopy(model.state_dict())
        trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
        for i, name in enumerate(trainable_names):
            ema1[name] = model.ema_params1[i].detach().cpu()
            ema2[name] = model.ema_params2[i].detach().cpu()
        payload["model_ema1"] = ema1
        payload["model_ema2"] = ema2
    return payload


def main(args):
    args.use_instance_norm = not args.disable_instance_norm
    args.use_dns = not args.disable_dns
    args.use_time_film = not args.disable_time_film
    args.freeze_encoder = not args.unfreeze_encoder
    args.encoder_channels = tuple(args.encoder_channels)
    args.encoder_num_res_blocks = tuple(args.encoder_num_res_blocks)
    args.attention_levels = tuple(bool(x) for x in args.attention_levels)
    args.num_head_channels = tuple(args.num_head_channels)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"Running Stage={args.stage} on device={device} (amp={args.amp_dtype})")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    os.makedirs(args.output_dir, exist_ok=True)
    log_writer = SummaryWriter(log_dir=args.output_dir)

    train_loader, test_loader = get_twostage_dataloaders(
        dataset_path=args.data_path,
        stage=args.stage,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=args.img_size,
        ct_mean=args.ct_mean,
        ct_std=args.ct_std,
        min_slice_distance=args.min_slice_distance,
        normalize_slice_ids=args.slice_height_norm,
        num_segments_range=(args.bezier_min_segments, args.bezier_max_segments),
        min_knot_contrast=args.bezier_min_contrast,
        bias_field_prob=args.bias_field_prob,
        noise_prob=args.noise_prob,
        blur_prob=args.blur_prob,
        enable_hflip=(not args.disable_hflip),
        max_rotation_deg=args.max_rotation_deg,
        scale_range=tuple(args.scale_range),
        seed=args.seed,
    )
    print(f"Train batches/epoch: {len(train_loader)} | Test batches: {len(test_loader) if test_loader else 0}")

    # Resolve resume checkpoint first so --resume pointing to an empty directory
    # on a fresh Stage 2 run still loads --encoder_ckpt properly.
    ckpt_path = None
    if args.resume:
        ckpt_path = args.resume if os.path.isfile(args.resume) else os.path.join(args.resume, "checkpoint-last.pth")
    has_resume_ckpt = bool(ckpt_path and os.path.exists(ckpt_path))

    if args.stage == "stage1":
        model = Stage1ContrastiveModel(args).to(device)
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr, "lr_scale": 1.0}]
    else:
        model = Stage2DiffusionModel(args)
        if args.encoder_ckpt and not has_resume_ckpt:
            model.load_stage1_encoder(args.encoder_ckpt)
        elif not args.encoder_ckpt and not has_resume_ckpt:
            print("WARNING: Stage 2 started without --encoder_ckpt or existing --resume checkpoint (using random ControlNet backbone)")
        model = model.to(device)
        param_groups = model.get_param_groups(args.lr, encoder_lr_ratio=args.encoder_lr_ratio)

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.amp_dtype == "fp16"))

    start_epoch = 0
    best_metric = float("inf") if args.stage == "stage1" else -float("inf")

    if has_resume_ckpt:
        print(f"Resuming from checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if args.stage == "stage2":
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            if "model_ema1" in ckpt and "model_ema2" in ckpt:
                model.ema_params1 = [
                    ckpt["model_ema1"][name].detach().clone().to(device)
                    for name, p in model.named_parameters()
                    if p.requires_grad
                ]
                model.ema_params2 = [
                    ckpt["model_ema2"][name].detach().clone().to(device)
                    for name, p in model.named_parameters()
                    if p.requires_grad
                ]
            else:
                model.ema_params1 = copy.deepcopy(trainable_params)
                model.ema_params2 = copy.deepcopy(trainable_params)
        if "optimizer" in ckpt and not args.evaluate_only:
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
        elif "epoch" in ckpt:
            start_epoch = int(ckpt["epoch"])
        best_metric = ckpt.get("best_metric", best_metric)
        print(f"Resumed at epoch {start_epoch} (best_metric={best_metric})")
        del ckpt
    else:
        if args.evaluate_only and args.resume:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        if args.stage == "stage2":
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            model.ema_params1 = copy.deepcopy(trainable_params)
            model.ema_params2 = copy.deepcopy(trainable_params)
        print("Starting fresh training")

    if args.evaluate_only:
        if args.stage == "stage1":
            evaluate_stage1(model, test_loader, device, start_epoch, log_writer, args)
        else:
            evaluate_stage2(model, test_loader, device, args, start_epoch, log_writer, save_images=True)
        return

    stage2_forward_fn = None
    if args.compile and device.type == "cuda":
        if args.stage == "stage1":
            print("Enabling torch.compile on Stage 1 StructuralControlNet.extract_features ...")
            model._extract_fn = torch.compile(model.structural_encoder.extract_features)
        else:
            print("Enabling torch.compile on Stage 2 forward pass ...")
            stage2_forward_fn = torch.compile(model)

    print(f"Training from epoch {start_epoch} to {args.epochs}")
    t0 = time.time()

    for epoch in range(start_epoch, args.epochs):
        if args.stage == "stage1" and hasattr(train_loader, "batch_sampler") and hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        if args.stage == "stage1":
            train_stats = train_one_epoch_stage1(
                model, train_loader, optimizer, device, epoch, log_writer, args, scaler=scaler
            )
            if epoch % args.save_last_freq == 0 or epoch + 1 == args.epochs:
                save_checkpoint_atomic(
                    args.output_dir,
                    "checkpoint-last.pth",
                    build_checkpoint_payload("stage1", model, optimizer, epoch, args, best_metric),
                )
            if args.save_ckpt_freq > 0 and epoch > 0 and epoch % args.save_ckpt_freq == 0:
                save_checkpoint_atomic(
                    args.output_dir,
                    f"checkpoint-{epoch}.pth",
                    build_checkpoint_payload("stage1", model, optimizer, epoch, args, best_metric),
                )
            if (epoch % max(1, args.eval_freq) == 0 or epoch + 1 == args.epochs) and test_loader is not None:
                val_stats = evaluate_stage1(model, test_loader, device, epoch, log_writer, args)
                cur_metric = val_stats["val_loss"] if val_stats else train_stats["loss"]
                if cur_metric < best_metric:
                    best_metric = cur_metric
                    save_checkpoint_atomic(
                        args.output_dir,
                        "checkpoint-best.pth",
                        build_checkpoint_payload("stage1", model, optimizer, epoch, args, best_metric),
                    )
                    print(f"Saved new Stage 1 best checkpoint (val_loss={best_metric:.4f})")
        else:
            train_one_epoch_stage2(
                model,
                train_loader,
                optimizer,
                device,
                epoch,
                log_writer,
                args,
                scaler=scaler,
                forward_fn=stage2_forward_fn,
            )
            if epoch % args.save_last_freq == 0 or epoch + 1 == args.epochs:
                save_checkpoint_atomic(
                    args.output_dir,
                    "checkpoint-last.pth",
                    build_checkpoint_payload("stage2", model, optimizer, epoch, args, best_metric),
                )
            if args.save_ckpt_freq > 0 and epoch > 0 and epoch % args.save_ckpt_freq == 0:
                save_checkpoint_atomic(
                    args.output_dir,
                    f"checkpoint-{epoch}.pth",
                    build_checkpoint_payload("stage2", model, optimizer, epoch, args, best_metric),
                )
            do_s2_eval = args.online_eval and (
                (epoch % max(1, args.eval_freq) == 0 and not (args.skip_epoch0_eval and epoch == 0))
                or epoch + 1 == args.epochs
            )
            if do_s2_eval:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                eval_res = evaluate_stage2(model, test_loader, device, args, epoch, log_writer, save_images=True)
                if eval_res["psnr"] > best_metric:
                    best_metric = eval_res["psnr"]
                    save_checkpoint_atomic(
                        args.output_dir,
                        "checkpoint-best.pth",
                        build_checkpoint_payload("stage2", model, optimizer, epoch, args, best_metric),
                    )
                    print(f"Saved new Stage 2 best checkpoint (PSNR={best_metric:.4f} dB)")
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        log_writer.flush()

    elapsed = datetime.timedelta(seconds=int(time.time() - t0))
    print(f"Finished {args.stage} in {elapsed}")


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    main(args)

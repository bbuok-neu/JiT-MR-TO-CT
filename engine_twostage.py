"""
Training & Evaluation Engine for No-MIND Two-Stage Zero-Shot MR-to-CT Synthesis.
"""

import math
import os
import sys

import cv2
import numpy as np
import torch

import util.lr_sched as lr_sched
import util.misc as misc
from metrics import MetricTracker, evaluate_metrics


def _resolve_amp_context(device, amp_dtype_str):
    if device.type != "cuda" or amp_dtype_str == "fp32":
        return torch.amp.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if amp_dtype_str == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=True)


def train_one_epoch_stage1(
    model,
    data_loader,
    optimizer,
    device,
    epoch,
    log_writer=None,
    args=None,
    scaler=None,
):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Stage 1 Epoch: [{epoch}]"
    print_freq = 20
    grad_accum = max(1, int(getattr(args, "grad_accum_steps", 1)))
    grad_clip = float(getattr(args, "grad_clip", 1.0))

    optimizer.zero_grad(set_to_none=True)
    num_steps = len(data_loader)

    for step, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        view1, view2, fg_mask, patient_ids, slice_ids = batch
        lr_sched.adjust_learning_rate(optimizer, step / max(num_steps, 1) + epoch, args)

        view1 = view1.to(device, non_blocking=True)
        view2 = view2.to(device, non_blocking=True)
        fg_mask = fg_mask.to(device, non_blocking=True)

        with _resolve_amp_context(device, args.amp_dtype):
            stats = model(view1, view2, fg_mask, patient_ids, slice_ids)
            loss = stats["loss"]
            loss_scaled = loss / grad_accum

        loss_val = loss.item()
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Stage 1 loss became non-finite ({loss_val}) at epoch {epoch}, step {step}")

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        is_step_boundary = ((step + 1) % grad_accum == 0) or (step + 1 == num_steps)
        if is_step_boundary:
            if scaler is not None and scaler.is_enabled():
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda":
            torch.cuda.synchronize()

        metric_updates = dict(
            loss=loss_val,
            pos_sim=stats["pos_sim"].item(),
            same_neg=stats["same_neg_sim"].item(),
            cross_neg=stats["cross_neg_sim"].item(),
            lr=optimizer.param_groups[0]["lr"],
        )
        if "loss_slicence" in stats:
            metric_updates["slice_nce"] = stats["loss_slicence"].item()
            metric_updates["s_pos"] = stats["slice_pos_sim"].item()
            metric_updates["s_neg"] = stats["slice_neg_sim"].item()
        metric_logger.update(**metric_updates)

        if log_writer is not None and step % args.log_freq == 0:
            epoch_1000x = int((step / max(num_steps, 1) + epoch) * 1000)
            log_writer.add_scalar("stage1/train_loss", loss_val, epoch_1000x)
            log_writer.add_scalar("stage1/pos_sim", stats["pos_sim"].item(), epoch_1000x)
            log_writer.add_scalar("stage1/same_neg_sim", stats["same_neg_sim"].item(), epoch_1000x)
            log_writer.add_scalar("stage1/cross_neg_sim", stats["cross_neg_sim"].item(), epoch_1000x)
            if "slice_pos_sim" in stats:
                log_writer.add_scalar("stage1/slice_pos_sim", stats["slice_pos_sim"].item(), epoch_1000x)
                log_writer.add_scalar("stage1/slice_neg_sim", stats["slice_neg_sim"].item(), epoch_1000x)
            for k, v in stats.items():
                if k.startswith("loss_"):
                    log_writer.add_scalar(f"stage1/{k}", v.item(), epoch_1000x)
            log_writer.add_scalar("stage1/lr", optimizer.param_groups[0]["lr"], epoch_1000x)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_stage1(model, test_loader, device, epoch, log_writer=None, args=None):
    """Validate Stage 1 PatchNCE generalization on unseen CT patients (CT only, no MRI)."""
    if test_loader is None:
        return None
    model.eval()
    total_loss, total_pos, total_same, total_cross, count = 0.0, 0.0, 0.0, 0.0, 0
    total_slice_loss, total_s_pos, total_s_neg = 0.0, 0.0, 0.0
    has_slice = False

    for batch in test_loader:
        view1, view2, fg_mask, patient_ids, slice_ids = batch
        bsz = view1.size(0)
        view1 = view1.to(device, non_blocking=True)
        view2 = view2.to(device, non_blocking=True)
        fg_mask = fg_mask.to(device, non_blocking=True)

        with _resolve_amp_context(device, args.amp_dtype):
            stats = model(view1, view2, fg_mask, patient_ids, slice_ids)

        total_loss += stats["loss"].item() * bsz
        total_pos += stats["pos_sim"].item() * bsz
        total_same += stats["same_neg_sim"].item() * bsz
        total_cross += stats["cross_neg_sim"].item() * bsz
        if "loss_slicence" in stats:
            has_slice = True
            total_slice_loss += stats["loss_slicence"].item() * bsz
            total_s_pos += stats["slice_pos_sim"].item() * bsz
            total_s_neg += stats["slice_neg_sim"].item() * bsz
        count += bsz

    if count == 0:
        return None
    res = {
        "val_loss": total_loss / count,
        "val_pos_sim": total_pos / count,
        "val_same_neg_sim": total_same / count,
        "val_cross_neg_sim": total_cross / count,
    }
    msg = (
        f"[Stage 1 Val Epoch {epoch}] loss={res['val_loss']:.4f} | "
        f"pos_sim={res['val_pos_sim']:.4f} | same_neg={res['val_same_neg_sim']:.4f} | "
        f"cross_neg={res['val_cross_neg_sim']:.4f}"
    )
    if has_slice:
        res["val_loss_slicence"] = total_slice_loss / count
        res["val_slice_pos_sim"] = total_s_pos / count
        res["val_slice_neg_sim"] = total_s_neg / count
        msg += (
            f" | slice_nce={res['val_loss_slicence']:.4f} "
            f"(s_pos={res['val_slice_pos_sim']:.4f}, s_neg={res['val_slice_neg_sim']:.4f})"
        )
    print(msg)
    if log_writer is not None:
        for k, v in res.items():
            log_writer.add_scalar(f"stage1/{k}", v, epoch)
    return res


def train_one_epoch_stage2(
    model,
    data_loader,
    optimizer,
    device,
    epoch,
    log_writer=None,
    args=None,
    scaler=None,
    forward_fn=None,
):
    model.train(True)
    call_model = forward_fn if forward_fn is not None else model
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = f"Stage 2 Epoch: [{epoch}]"
    print_freq = 20
    grad_accum = max(1, int(getattr(args, "grad_accum_steps", 1)))
    grad_clip = float(getattr(args, "grad_clip", 1.0))

    optimizer.zero_grad(set_to_none=True)
    num_steps = len(data_loader)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    for step, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        ct_target, ct_cond, _ = batch
        lr_sched.adjust_learning_rate(optimizer, step / max(num_steps, 1) + epoch, args)

        ct_target = ct_target.to(device, non_blocking=True)
        ct_cond = ct_cond.to(device, non_blocking=True)

        with _resolve_amp_context(device, args.amp_dtype):
            loss = call_model(ct_target, ct_cond)
            loss_scaled = loss / grad_accum

        loss_val = loss.item()
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Stage 2 loss became non-finite ({loss_val}) at epoch {epoch}, step {step}")

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        is_step_boundary = ((step + 1) % grad_accum == 0) or (step + 1 == num_steps)
        if is_step_boundary:
            if scaler is not None and scaler.is_enabled():
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            model.update_ema()

        if device.type == "cuda":
            torch.cuda.synchronize()

        metric_logger.update(loss=loss_val, lr=optimizer.param_groups[0]["lr"])

        if log_writer is not None and step % args.log_freq == 0:
            epoch_1000x = int((step / max(num_steps, 1) + epoch) * 1000)
            log_writer.add_scalar("stage2/train_loss", loss_val, epoch_1000x)
            log_writer.add_scalar("stage2/lr", optimizer.param_groups[0]["lr"], epoch_1000x)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_stage2(model, test_loader, device, args, epoch, log_writer=None, save_images=True):
    """Evaluate zero-shot MRI -> CT synthesis on test set using EMA weights."""
    model.eval()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    original_params = [p.data.clone() for p in trainable_params]

    if model.ema_params1 is not None:
        for param, ema_param in zip(trainable_params, model.ema_params1):
            param.data.copy_(ema_param.data)
        print("Switched to EMA1 for Stage 2 evaluation")

    metric_tracker = MetricTracker()
    save_folder = None
    if save_images:
        save_folder = os.path.join(args.output_dir, "eval_images", f"epoch_{epoch}")
        os.makedirs(save_folder, exist_ok=True)
        print(f"Saving evaluation images to: {save_folder}")

    img_idx = 0
    for batch_idx, (ct_true, mr_cond, _mr_mask) in enumerate(test_loader):
        ct_true = ct_true.to(device, non_blocking=True)
        mr_cond = mr_cond.to(device, non_blocking=True)

        with _resolve_amp_context(device, args.amp_dtype):
            ct_pred = model.generate(mr_cond)

        ct_pred_denorm = torch.clamp(ct_pred.float() * args.ct_std + args.ct_mean, 0.0, 1.0)
        ct_true_denorm = torch.clamp(ct_true.float() * args.ct_std + args.ct_mean, 0.0, 1.0)

        metrics = evaluate_metrics(ct_pred_denorm, ct_true_denorm)
        metric_tracker.update(
            metrics["psnr"], metrics["ssim"], batch_size=ct_true.size(0), mae=metrics["mae"]
        )

        if save_images and save_folder is not None:
            for b in range(ct_true.size(0)):
                mr_np = np.clip(mr_cond[b, 0].cpu().numpy(), 0.0, 1.0)
                pred_np = np.clip(ct_pred_denorm[b, 0].cpu().numpy(), 0.0, 1.0)
                true_np = np.clip(ct_true_denorm[b, 0].cpu().numpy(), 0.0, 1.0)
                err_np = np.clip(np.abs(pred_np - true_np) * 3.0, 0.0, 1.0)

                cv2.imwrite(
                    os.path.join(save_folder, f"{img_idx:05d}_ct_true.png"),
                    (true_np * 255.0).astype(np.uint8),
                )
                cv2.imwrite(
                    os.path.join(save_folder, f"{img_idx:05d}_ct_pred.png"),
                    (pred_np * 255.0).astype(np.uint8),
                )
                # Save 4-panel visual strip: [MRI | Pred CT | True CT | 3x Abs Error]
                panel = np.concatenate([mr_np, pred_np, true_np, err_np], axis=1)
                cv2.imwrite(
                    os.path.join(save_folder, f"{img_idx:05d}_panel.png"),
                    (panel * 255.0).astype(np.uint8),
                )
                img_idx += 1

        if batch_idx % 10 == 0:
            print(
                f"Eval batch {batch_idx}/{len(test_loader)} | "
                f"PSNR: {metrics['psnr']:.2f} dB | SSIM: {metrics['ssim']:.4f} | MAE: {metrics['mae']:.4f}"
            )

    avg = metric_tracker.get_average()
    if log_writer is not None:
        log_writer.add_scalar("stage2/eval_psnr", avg["psnr"], epoch)
        log_writer.add_scalar("stage2/eval_ssim", avg["ssim"], epoch)
        log_writer.add_scalar("stage2/eval_mae", avg["mae"], epoch)

    print(
        f"Stage 2 Evaluation - Epoch {epoch}: "
        f"PSNR={avg['psnr']:.4f} dB | SSIM={avg['ssim']:.4f} | MAE={avg['mae']:.4f}"
    )

    for param, orig in zip(trainable_params, original_params):
        param.data.copy_(orig)
    print("Restored weights from EMA1")
    return avg

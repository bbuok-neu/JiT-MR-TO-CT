"""
Crash-resilient Sequential 60-Epoch Ablation Runner for No-MIND Two-Stage Zero-Shot MRI-to-CT.

Runs 6 core ablations on Google Colab L4, auto-resuming from checkpoints if interrupted,
with automatic OOM fallback (bsz=8 -> bsz=4 + grad_accum=2) and automatic 247-slice
Raw / Air-Cleaned / Body-Masked quantitative summary generation after each experiment.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch

import metrics as M
from augmentations_bezier import extract_body_mask
from dataset_contrastive import parse_patient_and_slice


FULL_MODEL_REF = {
    "Full_Model_Ep60": {
        "desc": "Full Model @ Ep60 (Stage1 100ep + Stage2 60ep)",
        "psnr_raw": 27.5531, "ssim_raw": 0.6486, "mae_raw": 0.0194,
        "psnr_clean": 27.6650, "ssim_clean": 0.8552, "mae_clean": 0.0153,
        "body_psnr": 23.8794, "body_ssim": 0.7214, "body_mae": 0.0368,
    },
    "Full_Model_Best_Ep100": {
        "desc": "Full Model Best @ Ep100 (Stage1 100ep + Stage2 100ep)",
        "psnr_raw": 27.5666, "ssim_raw": 0.6266, "mae_raw": 0.0199,
        "psnr_clean": 27.6903, "ssim_clean": 0.8477, "mae_clean": 0.0156,
        "body_psnr": 23.9486, "body_ssim": 0.7219, "body_mae": 0.0369,
    },
}


def build_ablation_specs(full_stage1_ckpt: str):
    return [
        {
            "name": "A1_no_stage1",
            "desc": "w/o Stage 1 PatchNCE (End-to-End Domain Randomization)",
            "run_stage1": False,
            "stage1_extra": [],
            "stage2_encoder_ckpt": "",
            "stage2_extra": ["--unfreeze_encoder", "--encoder_lr_ratio", "1.0"],
        },
        {
            "name": "A2_unfreeze_stage2",
            "desc": "w/o Frozen Backbone (Unfreeze Stage 1 in Stage 2, lr*0.05)",
            "run_stage1": False,
            "stage1_extra": [],
            "stage2_encoder_ckpt": full_stage1_ckpt,
            "stage2_extra": ["--unfreeze_encoder", "--encoder_lr_ratio", "0.05"],
        },
        {
            "name": "A3_no_dns",
            "desc": "w/o DNS2D Self-Similarity Bottleneck & Enhancement",
            "run_stage1": True,
            "stage1_extra": ["--disable_dns"],
            "stage2_encoder_ckpt": "FROM_STAGE1",
            "stage2_extra": ["--disable_dns"],
        },
        {
            "name": "A4_no_instancenorm",
            "desc": "w/o InstanceNorm2d (Revert to MONAI GroupNorm)",
            "run_stage1": True,
            "stage1_extra": ["--disable_instance_norm"],
            "stage2_encoder_ckpt": "FROM_STAGE1",
            "stage2_extra": ["--disable_instance_norm"],
        },
        {
            "name": "A5_no_cross_slice_slicence",
            "desc": "w/o Cross-Slice Negatives & Global SliceInfoNCE (Same-Slice Only)",
            "run_stage1": True,
            "stage1_extra": ["--patchnce_cross_negatives", "0", "--slice_nce_weight", "0.0"],
            "stage2_encoder_ckpt": "FROM_STAGE1",
            "stage2_extra": [],
        },
        {
            "name": "A5a_no_cross_neg",
            "desc": "w/o Cross-Slice PatchNCE Negatives Only (Keep Global SliceInfoNCE=0.1)",
            "run_stage1": True,
            "stage1_extra": ["--patchnce_cross_negatives", "0", "--slice_nce_weight", "0.1"],
            "stage2_encoder_ckpt": "FROM_STAGE1",
            "stage2_extra": [],
        },
        {
            "name": "A5b_no_slicence",
            "desc": "w/o Global SliceInfoNCE Only (Keep Cross-Slice Negatives=512)",
            "run_stage1": True,
            "stage1_extra": ["--patchnce_cross_negatives", "512", "--slice_nce_weight", "0.0"],
            "stage2_encoder_ckpt": "FROM_STAGE1",
            "stage2_extra": [],
        },
        {
            "name": "A5c_unified_filtered_cross_neg",
            "desc": "Unified 3D-filtered cross-slice/patient PatchNCE (norm. height >= 0.25 for all cross pairs + norm. plane radius 0.10 on same/cross negatives), no SliceInfoNCE",
            "run_stage1": True,
            "stage1_extra": [
                "--patchnce_cross_negatives", "512", "--slice_nce_weight", "0.0",
                "--patchnce_neg_radius_norm", "0.10", "--slice_height_norm",
                "--unified_height_filter", "--min_slice_distance", "0.25",
            ],
            "stage2_encoder_ckpt": "FROM_STAGE1",
            "stage2_extra": [],
        },
        {
            "name": "A5d_unified_same_only",
            "desc": "Same-slice only PatchNCE with the unified normalized plane radius 0.10 (matched baseline for A5c; no cross negatives, no SliceInfoNCE)",
            "run_stage1": True,
            "stage1_extra": [
                "--patchnce_cross_negatives", "0", "--slice_nce_weight", "0.0",
                "--patchnce_neg_radius_norm", "0.10", "--slice_height_norm",
                "--unified_height_filter", "--min_slice_distance", "0.25",
            ],
            "stage2_encoder_ckpt": "FROM_STAGE1",
            "stage2_extra": [],
        },
        {
            "name": "A6_no_time_film",
            "desc": "w/o Timestep FiLM Gating in Stage 2 Injection Bridge",
            "run_stage1": False,
            "stage1_extra": [],
            "stage2_encoder_ckpt": full_stage1_ckpt,
            "stage2_extra": ["--disable_time_film"],
        },
    ]


def run_cmd_with_log(cmd, log_path, cwd):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with open(log_path, "a") as f:
        f.write(f"\n=== Launch at {datetime.datetime.now().isoformat()} ===\n")
        f.write("CMD: " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return proc.returncode


def check_oom_in_log(log_path: str) -> bool:
    if not os.path.exists(log_path):
        return False
    tail = open(log_path, errors="replace").read()[-6000:].lower()
    return ("out of memory" in tail) or ("cuda error: out of memory" in tail)


def evaluate_saved_epoch(ep_dir: str, test_ct_dir: str):
    ct_names = sorted(f for f in os.listdir(test_ct_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    per_slice = []
    by_patient = defaultdict(list)
    w = M._create_window(11, 1)
    C1, C2 = 0.01 ** 2, 0.03 ** 2

    for idx, cname in enumerate(ct_names):
        pf = os.path.join(ep_dir, f"{idx:05d}_ct_pred.png")
        tf = os.path.join(ep_dir, f"{idx:05d}_ct_true.png")
        if not (os.path.exists(pf) and os.path.exists(tf)):
            continue
        p = cv2.imread(pf, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        t = cv2.imread(tf, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        body = extract_body_mask(t, bg_threshold=0.02)

        pt = torch.from_numpy(p)[None, None]
        tt = torch.from_numpy(t)[None, None]

        psnr_raw = M.calculate_psnr(pt, tt)
        ssim_raw = M.calculate_ssim(pt, tt)
        mae_raw = M.calculate_mae(pt, tt)

        pt_clean = pt.clone()
        pt_clean[pt_clean < 0.02] = 0.0
        psnr_clean = M.calculate_psnr(pt_clean, tt)
        ssim_clean = M.calculate_ssim(pt_clean, tt)
        mae_clean = M.calculate_mae(pt_clean, tt)

        if body.any():
            diff = p[body] - t[body]
            body_mae = float(np.abs(diff).mean())
            body_mse = float((diff ** 2).mean())
            body_psnr = float(-10.0 * np.log10(max(body_mse, 1e-12)))
            mu1 = torch.nn.functional.conv2d(pt, w, padding=5)
            mu2 = torch.nn.functional.conv2d(tt, w, padding=5)
            s1 = torch.nn.functional.conv2d(pt * pt, w, padding=5) - mu1 * mu1
            s2 = torch.nn.functional.conv2d(tt * tt, w, padding=5) - mu2 * mu2
            s12 = torch.nn.functional.conv2d(pt * tt, w, padding=5) - mu1 * mu2
            smap = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 * mu1 + mu2 * mu2 + C1) * (s1 + s2 + C2))
            body_ssim = float(smap[0, 0][torch.from_numpy(body)].mean().item())
        else:
            body_mae, body_psnr, body_ssim = mae_raw, psnr_raw, ssim_raw

        pname, _ = parse_patient_and_slice(cname, idx)
        rec = dict(
            psnr_raw=psnr_raw, ssim_raw=ssim_raw, mae_raw=mae_raw,
            psnr_clean=psnr_clean, ssim_clean=ssim_clean, mae_clean=mae_clean,
            body_psnr=body_psnr, body_ssim=body_ssim, body_mae=body_mae,
        )
        per_slice.append(rec)
        by_patient[pname].append(rec)

    if not per_slice:
        return None

    keys = ["psnr_raw", "ssim_raw", "mae_raw", "psnr_clean", "ssim_clean", "mae_clean", "body_psnr", "body_ssim", "body_mae"]
    overall = {k: float(np.mean([r[k] for r in per_slice])) for k in keys}
    overall["num_slices"] = len(per_slice)
    overall["per_patient"] = {
        pn: {k: float(np.mean([r[k] for r in recs])) for k in keys}
        for pn, recs in sorted(by_patient.items())
    }
    return overall


def write_ablation_markdown(abl_root: str, specs):
    md_lines = [
        "# 60-Epoch Ablation Study Summary (247 Unseen MRI->CT Slices, p17-p19)\n",
        f"_Updated: {datetime.datetime.now().isoformat()}_\n",
        "| Experiment | Description | Raw PSNR (dB) | Raw SSIM | Raw MAE | AirClean PSNR | AirClean SSIM | AirClean MAE | Body PSNR | Body SSIM | Body MAE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, ref in FULL_MODEL_REF.items():
        md_lines.append(
            f"| **{name}** | {ref['desc']} | {ref['psnr_raw']:.2f} | {ref['ssim_raw']:.4f} | {ref['mae_raw']:.4f} | "
            f"{ref['psnr_clean']:.2f} | {ref['ssim_clean']:.4f} | {ref['mae_clean']:.4f} | "
            f"{ref['body_psnr']:.2f} | {ref['body_ssim']:.4f} | {ref['body_mae']:.4f} |"
        )
    for spec in specs:
        sfile = os.path.join(abl_root, spec["name"], "summary.json")
        if os.path.exists(sfile):
            d = json.load(open(sfile))
            m = d.get("epoch_59") or d.get("epoch_30")
            if m:
                md_lines.append(
                    f"| `{spec['name']}` | {spec['desc']} | {m['psnr_raw']:.2f} | {m['ssim_raw']:.4f} | {m['mae_raw']:.4f} | "
                    f"{m['psnr_clean']:.2f} | {m['ssim_clean']:.4f} | {m['mae_clean']:.4f} | "
                    f"{m['body_psnr']:.2f} | {m['body_ssim']:.4f} | {m['body_mae']:.4f} |"
                )
        else:
            md_lines.append(f"| `{spec['name']}` | {spec['desc']} | _pending_ | — | — | — | — | — | — | — | — |")

    out_md = os.path.join(abl_root, "ablation_summary.md")
    with open(out_md, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[Summary] Updated {out_md}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="/content/data/dataset")
    parser.add_argument("--repo_dir", default="/content/JiT-MR-TO-CT-contrastive-patchnce")
    parser.add_argument("--full_stage1_ckpt", default="/content/drive/MyDrive/mr2ct_project/outputs_twostage/stage1_patchnce/checkpoint-best.pth")
    parser.add_argument("--abl_root", default="/content/drive/MyDrive/mr2ct_project/outputs_ablations")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of ablation names to run")
    args = parser.parse_args()

    os.makedirs(args.abl_root, exist_ok=True)
    specs = build_ablation_specs(args.full_stage1_ckpt)
    if args.only:
        smap = {s["name"]: s for s in specs}
        specs = [smap[n] for n in args.only if n in smap]

    print(f"=== Ablation Queue Started ({len(specs)} experiments, {args.epochs} epochs each) ===", flush=True)
    write_ablation_markdown(args.abl_root, specs)

    for spec in specs:
        name = spec["name"]
        exp_dir = os.path.join(args.abl_root, name)
        os.makedirs(exp_dir, exist_ok=True)
        done_flag = os.path.join(exp_dir, "DONE")

        if os.path.exists(done_flag):
            print(f"\n[SKIP] {name} already marked DONE.", flush=True)
            continue

        print(f"\n============================================================", flush=True)
        print(f"[START] {name}: {spec['desc']}", flush=True)
        print(f"============================================================", flush=True)
        t_exp = time.time()

        # --- Stage 1 (if required) ---
        s1_dir = os.path.join(exp_dir, "stage1")
        s1_done = os.path.join(s1_dir, "DONE")
        s1_ckpt = spec["stage2_encoder_ckpt"]

        if spec["run_stage1"]:
            if not os.path.exists(s1_done):
                os.makedirs(s1_dir, exist_ok=True)
                s1_log = os.path.join(exp_dir, "stage1.log")
                s1_cmd = [
                    "python", "-u", "main_twostage.py",
                    "--stage", "stage1",
                    "--data_path", args.data_path,
                    "--img_size", "256",
                    "--num_head_channels", "64", "64", "64", "64",
                    "--epochs", str(args.epochs),
                    "--warmup_epochs", "5",
                    "--batch_size", "16",
                    "--lr", "1.5e-4",
                    "--lr_schedule", "cosine",
                    "--amp_dtype", "bf16",
                    "--compile",
                    "--patchnce_layers", "down0", "down1", "down2",
                    "--patchnce_num_patches", "256",
                    "--patchnce_min_neg_distance", "5",
                    "--min_slice_distance", "10",
                    "--patchnce_same_negatives", "1024",
                    "--patchnce_cross_negatives", "512",
                    "--slice_nce_weight", "0.1",
                    "--eval_freq", "10",
                    "--save_last_freq", "10",
                    "--save_ckpt_freq", "0",
                    "--num_workers", "4",
                    "--output_dir", s1_dir,
                    "--resume", s1_dir,
                ] + spec["stage1_extra"]
                print(f"[{name}] Running Stage 1 ({args.epochs} ep) -> {s1_log}", flush=True)
                rc = run_cmd_with_log(s1_cmd, s1_log, args.repo_dir)
                if rc != 0:
                    print(f"[ERROR] {name} Stage 1 failed with exit code {rc}! Stopping queue.", flush=True)
                    sys.exit(rc)
                with open(s1_done, "w") as df:
                    df.write(datetime.datetime.now().isoformat())
            s1_ckpt = os.path.join(s1_dir, "checkpoint-best.pth")
            if not os.path.exists(s1_ckpt):
                s1_ckpt = os.path.join(s1_dir, "checkpoint-last.pth")
            assert os.path.exists(s1_ckpt), f"Missing Stage 1 checkpoint for {name}: {s1_ckpt}"

        # --- Stage 2 ---
        s2_dir = os.path.join(exp_dir, "stage2")
        s2_done = os.path.join(s2_dir, "DONE")
        if not os.path.exists(s2_done):
            os.makedirs(s2_dir, exist_ok=True)
            s2_log = os.path.join(exp_dir, "stage2.log")

            def make_s2_cmd(bsz, accum):
                c = [
                    "python", "-u", "main_twostage.py",
                    "--stage", "stage2",
                    "--data_path", args.data_path,
                    "--img_size", "256",
                    "--num_head_channels", "64", "64", "64", "64",
                    "--epochs", str(args.epochs),
                    "--warmup_epochs", "5",
                    "--batch_size", str(bsz),
                    "--grad_accum_steps", str(accum),
                    "--lr", "1e-4",
                    "--lr_schedule", "cosine",
                    "--ema_decay1", "0.999",
                    "--ema_decay2", "0.9995",
                    "--amp_dtype", "bf16",
                    "--compile",
                    "--online_eval",
                    "--eval_freq", "30",
                    "--skip_epoch0_eval",
                    "--num_sampling_steps", "50",
                    "--sampling_method", "heun",
                    "--save_last_freq", "10",
                    "--save_ckpt_freq", "0",
                    "--num_workers", "4",
                    "--output_dir", s2_dir,
                    "--resume", s2_dir,
                ]
                if s1_ckpt:
                    c.extend(["--encoder_ckpt", s1_ckpt])
                c.extend(spec["stage2_extra"])
                return c

            print(f"[{name}] Running Stage 2 ({args.epochs} ep, bsz=8) -> {s2_log}", flush=True)
            rc = run_cmd_with_log(make_s2_cmd(8, 1), s2_log, args.repo_dir)
            if rc != 0 and check_oom_in_log(s2_log):
                print(f"[{name}] Detected CUDA OOM at bsz=8; retrying with bsz=4, grad_accum=2 ...", flush=True)
                rc = run_cmd_with_log(make_s2_cmd(4, 2), s2_log, args.repo_dir)
            if rc != 0:
                print(f"[ERROR] {name} Stage 2 failed with exit code {rc}! Stopping queue.", flush=True)
                sys.exit(rc)
            with open(s2_done, "w") as df:
                df.write(datetime.datetime.now().isoformat())

        # --- Quantitative 247-slice Evaluation Summary ---
        test_ct_dir = os.path.join(args.data_path, "ct", "test")
        summary = {"name": name, "desc": spec["desc"], "elapsed_min": round((time.time() - t_exp) / 60.0, 2)}
        for ep_idx in [30, args.epochs - 1]:
            ep_dir = os.path.join(s2_dir, "eval_images", f"epoch_{ep_idx}")
            if os.path.exists(ep_dir):
                res = evaluate_saved_epoch(ep_dir, test_ct_dir)
                if res:
                    summary[f"epoch_{ep_idx}"] = res
                    print(
                        f"[{name} | Ep {ep_idx}] Raw: PSNR={res['psnr_raw']:.2f} dB, SSIM={res['ssim_raw']:.4f}, MAE={res['mae_raw']:.4f} | "
                        f"AirClean: PSNR={res['psnr_clean']:.2f} dB, SSIM={res['ssim_clean']:.4f}, MAE={res['mae_clean']:.4f} | "
                        f"Body: PSNR={res['body_psnr']:.2f} dB, SSIM={res['body_ssim']:.4f}, MAE={res['body_mae']:.4f}",
                        flush=True,
                    )

        with open(os.path.join(exp_dir, "summary.json"), "w") as sf:
            json.dump(summary, sf, indent=2)
        with open(done_flag, "w") as df:
            df.write(datetime.datetime.now().isoformat())

        write_ablation_markdown(args.abl_root, specs)
        print(f"[DONE] {name} finished in {summary['elapsed_min']:.1f} min.", flush=True)

    print("\n=== ALL ABLATIONS COMPLETED SUCCESSFULLY ===", flush=True)


if __name__ == "__main__":
    main()

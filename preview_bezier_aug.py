"""
Generate a visual comparison panel of:
  [Original CT | Body Mask | Real MRI (reference) | 6 Random Piecewise Bezier Augmented CTs]
plus the corresponding piecewise Bezier transfer curves.

Usage:
    python preview_bezier_aug.py \
        --data_path C:/self-adaptive/mr2ct-paired-dataset/dataset \
        --output_dir ./preview_aug
"""

import argparse
import os
import cv2
import numpy as np
from PIL import Image

from augmentations_bezier import (
    PiecewiseBezierAugmentation,
    normalize_foreground,
)


def _draw_curve_tile(meta, tile_size=256):
    """Render a clean 2D plot of the piecewise Bezier curve (x -> y) using OpenCV."""
    canvas = np.full((tile_size, tile_size, 3), 245, dtype=np.uint8)
    pad = 24
    plot_sz = tile_size - 2 * pad

    # Axes box
    cv2.rectangle(canvas, (pad, pad), (pad + plot_sz, pad + plot_sz), (180, 180, 180), 1)
    # Identity diagonal (dashed-ish light gray)
    cv2.line(canvas, (pad, pad + plot_sz), (pad + plot_sz, pad), (210, 210, 210), 1)

    lut_x = meta["lut_x"]
    lut_y = meta["lut_y"]
    pts = []
    for x, y in zip(lut_x[::4], lut_y[::4]):
        px = int(round(pad + x * plot_sz))
        py = int(round(pad + (1.0 - y) * plot_sz))
        pts.append([px, py])
    pts = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], isClosed=False, color=(30, 90, 210), thickness=2, lineType=cv2.LINE_AA)

    # Knots
    for kx, ky in zip(meta["knots_x"], meta["knots_y"]):
        px = int(round(pad + kx * plot_sz))
        py = int(round(pad + (1.0 - ky) * plot_sz))
        cv2.circle(canvas, (px, py), 4, (220, 40, 40), -1, lineType=cv2.LINE_AA)

    n_seg = len(meta["knots_x"]) - 1
    cv2.putText(canvas, f"K={n_seg}", (pad + 4, pad + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    return canvas


def _gray_to_bgr_tile(img01, label="", tile_size=256):
    img = cv2.resize(img01.astype(np.float32), (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
    u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    if label:
        cv2.rectangle(bgr, (0, 0), (tile_size, 24), (20, 20, 20), -1)
        cv2.putText(bgr, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    return bgr


def main():
    parser = argparse.ArgumentParser("Preview Piecewise Bezier CT Augmentations")
    parser.add_argument("--data_path", type=str, default=r"C:\self-adaptive\mr2ct-paired-dataset\dataset")
    parser.add_argument("--output_dir", type=str, default="./preview_aug")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--num_views", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ct_dir = os.path.join(args.data_path, "ct", "train")
    mr_dir = os.path.join(args.data_path, "mr", "train")
    ct_files = sorted([f for f in os.listdir(ct_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    mr_files = sorted([f for f in os.listdir(mr_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    # Pick 4 representative slices across different patients
    pick_indices = [40, len(ct_files) // 3, (2 * len(ct_files)) // 3, len(ct_files) - 25]
    pick_indices = [min(max(0, idx), len(ct_files) - 1) for idx in pick_indices]

    aug = PiecewiseBezierAugmentation(
        num_segments_range=(2, 4),
        min_seg_width=0.12,
        min_knot_contrast=0.28,
        min_dynamic_range=0.65,
        quantile_breakpoint_prob=0.65,
        bias_field_prob=0.60,
        bias_strength_range=(0.06, 0.22),
        noise_prob=0.45,
        noise_std_range=(0.005, 0.025),
        blur_prob=0.20,
    )
    rng = np.random.default_rng(args.seed)

    image_rows = []
    curve_row = None

    for row_i, idx in enumerate(pick_indices):
        ct_name = ct_files[idx]
        ct_raw = np.array(Image.open(os.path.join(ct_dir, ct_name)).convert("L"), dtype=np.float32) / 255.0
        ct_raw = cv2.resize(ct_raw, (args.img_size, args.img_size), interpolation=cv2.INTER_LINEAR)
        ct_norm, body_mask = normalize_foreground(ct_raw, low_pct=0.5, high_pct=99.8)

        mr_name = mr_files[idx]
        mr_raw = np.array(Image.open(os.path.join(mr_dir, mr_name)).convert("L"), dtype=np.float32) / 255.0
        mr_raw = cv2.resize(mr_raw, (args.img_size, args.img_size), interpolation=cv2.INTER_LINEAR)
        mr_norm, _ = normalize_foreground(mr_raw, low_pct=0.5, high_pct=99.5)

        stem = os.path.splitext(ct_name)[0]
        row_tiles = [
            _gray_to_bgr_tile(ct_norm, f"CT {stem}", args.img_size),
            _gray_to_bgr_tile(mr_norm, "Real MRI (ref)", args.img_size),
        ]
        curves_this_row = [
            _gray_to_bgr_tile(body_mask.astype(np.float32), "Body Mask", args.img_size),
            np.full((args.img_size, args.img_size, 3), 245, dtype=np.uint8),
        ]
        cv2.putText(curves_this_row[1], "Bezier Curves ->", (35, args.img_size // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)

        for v in range(args.num_views):
            ct_aug, meta = aug(ct_norm, body_mask, return_meta=True, rng=rng)
            row_tiles.append(_gray_to_bgr_tile(ct_aug, f"Aug {v + 1}", args.img_size))
            if row_i == 0:
                curves_this_row.append(_draw_curve_tile(meta, args.img_size))

        image_rows.append(np.concatenate(row_tiles, axis=1))
        if row_i == 0:
            curve_row = np.concatenate(curves_this_row, axis=1)

    grid = np.concatenate([curve_row] + image_rows, axis=0)
    out_path = os.path.join(args.output_dir, "bezier_aug_preview.png")
    cv2.imwrite(out_path, grid)
    print(f"Saved preview grid to: {os.path.abspath(out_path)} (shape={grid.shape})")


if __name__ == "__main__":
    main()

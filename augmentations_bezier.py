"""
Foreground-Aware Piecewise Random Bezier Curve Intensity Augmentation
for Zero-Shot MRI-to-CT Structural Representation Learning.

Design goals:
1. Keep outside-body background air fixed at 0.0 (CT and MRI share black air background).
2. Normalize foreground intensities consistently via percentile stretching ([p_low, p_high] -> [0, 1])
   for both training CT (before augmentation) and inference MRI.
3. Apply C0-continuous piecewise random cubic Bezier curves inside the foreground so that:
   - Non-monotonic multi-tissue remappings (e.g. CT bone bright -> dark, CT fat dark -> bright)
     and global/local contrast inversions are naturally covered.
   - Piecewise continuity avoids introducing artificial step/jump edges inside homogeneous organs.
   - Minimum knot contrast prevents collapsing adjacent tissues into flat constant gray.
4. Optionally add smooth 2D multiplicative bias field and mild noise/blur to better cover MRI artifacts.
"""

import random
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def extract_body_mask(image: np.ndarray, bg_threshold: float = 0.02, morph_close_ksize: int = 5) -> np.ndarray:
    """
    Extract the body foreground mask by removing ONLY border-connected dark background air.
    Internal dark regions (such as bowel gas or dark cortical bone rims in MRI) stay inside
    the foreground mask so their structures are preserved.

    Args:
        image: 2D float32 numpy array in [0, 1].
        bg_threshold: Pixels <= bg_threshold connected to image borders are treated as external air.
        morph_close_ksize: Kernel size for minor morphological closing of small border indentations.

    Returns:
        Boolean 2D numpy array (H, W) where True = body foreground, False = external air.
    """
    h, w = image.shape[:2]
    dark = (image <= bg_threshold).astype(np.uint8)

    # Connected components on dark pixels; components touching any image border are external air
    num_labels, labels = cv2.connectedComponents(dark, connectivity=4)
    border_labels = set()
    border_labels.update(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)  # label 0 is non-dark foreground

    if not border_labels:
        # Fallback: no border dark air found -> entire image or simple threshold
        fg = image > bg_threshold
        if fg.sum() < 16:
            return np.ones((h, w), dtype=bool)
        return fg

    external_air = np.isin(labels, list(border_labels))
    body_mask = ~external_air

    if morph_close_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close_ksize, morph_close_ksize))
        body_mask = cv2.morphologyEx(body_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)

    # Safety fallback for nearly empty slices
    if body_mask.sum() < 16:
        return np.ones((h, w), dtype=bool)
    return body_mask


def normalize_foreground(
    image: np.ndarray,
    body_mask: Optional[np.ndarray] = None,
    low_pct: float = 0.5,
    high_pct: float = 99.8,
    bg_threshold: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize foreground pixels to [0, 1] via robust percentiles while keeping external air at 0.0.
    Used identically for training CT (pre-augmentation) and test-time MRI inference.

    Args:
        image: 2D float32 array in [0, 1] (or [0, 255], automatically scaled if max > 1.0).
        body_mask: Optional precomputed boolean mask (H, W).
        low_pct: Lower percentile inside body_mask.
        high_pct: Upper percentile inside body_mask (99.8 preserves bright cortical bone in CT).
        bg_threshold: Threshold used if body_mask is None.

    Returns:
        (normalized_image, body_mask)
    """
    img = image.astype(np.float32, copy=True)
    if img.max() > 1.0:
        img = img / 255.0
    img = np.clip(img, 0.0, 1.0)

    if body_mask is None:
        body_mask = extract_body_mask(img, bg_threshold=bg_threshold)

    fg_vals = img[body_mask]
    if fg_vals.size < 16:
        return img, body_mask

    lo = float(np.percentile(fg_vals, low_pct))
    hi = float(np.percentile(fg_vals, high_pct))
    if hi - lo < 1e-5:
        out = np.zeros_like(img)
        out[body_mask] = np.clip(fg_vals, 0.0, 1.0)
        return out, body_mask

    out = np.zeros_like(img)
    out[body_mask] = np.clip((fg_vals - lo) / (hi - lo), 0.0, 1.0)
    return out, body_mask


def sample_piecewise_bezier_lut(
    num_segments_range: Tuple[int, int] = (2, 4),
    min_seg_width: float = 0.12,
    min_knot_contrast: float = 0.28,
    min_dynamic_range: float = 0.65,
    lut_size: int = 1024,
    invert_prob: float = 0.0,
    fg_values: Optional[np.ndarray] = None,
    quantile_breakpoint_prob: float = 0.65,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Sample a C0-continuous piecewise random cubic Bezier mapping y = B(x) on [0, 1] -> [0, 1].

    Each segment [x_k, x_{k+1}] uses a cubic Bezier curve from P0=(x_k, y_k) to P3=(x_{k+1}, y_{k+1})
    with interior control points P1, P2 whose x-coordinates lie monotonically inside [x_k, x_{k+1}].
    Because knot heights y_k are randomly sampled in [0, 1] with |y_{k+1} - y_k| >= min_knot_contrast,
    the curve naturally includes:
      - global contrast inversion (decreasing across [0, 1]),
      - local contrast inversion / non-monotonic peaks and valleys (e.g. bright fat + dark bone),
      - nonlinear monotonic gamma/S-curves,
    while remaining C0-continuous (no artificial step discontinuities).

    Returns:
        lut_y: 1D float32 array of shape (lut_size,) giving y for x in linspace(0, 1, lut_size).
        meta: dict with 'knots_x', 'knots_y', 'lut_x', 'lut_y' for optional visualization.
    """
    if rng is None:
        rng = np.random.default_rng()

    k_min, k_max = num_segments_range
    num_segments = int(rng.integers(k_min, k_max + 1))

    # 1. Sample sorted breakpoints 0 = x_0 < x_1 < ... < x_K = 1
    #    Using foreground quantiles places knots inside dense soft-tissue bands (fat/bladder/muscle)
    #    while still covering cortical bone at the upper tail.
    use_quantiles = (
        fg_values is not None
        and fg_values.size >= 64
        and num_segments >= 2
        and rng.random() < quantile_breakpoint_prob
    )
    knots_x = None
    if use_quantiles:
        q_slack = 1.0 - num_segments * 0.12
        q_gaps = 0.12 + q_slack * rng.dirichlet(np.ones(num_segments))
        q_interior = np.cumsum(q_gaps)[:-1] * 100.0
        interior_x = np.percentile(fg_values, q_interior).astype(np.float32)
        cand = np.concatenate([[0.0], interior_x, [1.0]])
        if np.all(np.diff(cand) >= 0.08):
            knots_x = cand

    if knots_x is None:
        max_feasible_width = 0.85 / num_segments
        eff_min_width = min(min_seg_width, max_feasible_width)
        slack = 1.0 - num_segments * eff_min_width
        raw_gaps = rng.dirichlet(np.ones(num_segments))
        widths = eff_min_width + slack * raw_gaps
        knots_x = np.concatenate([[0.0], np.cumsum(widths)])
        knots_x[-1] = 1.0

    # 2. Sample knot target values y_0, ..., y_K in [0, 1] ensuring adjacent contrast >= min_knot_contrast
    knots_y = np.zeros(num_segments + 1, dtype=np.float32)
    knots_y[0] = float(rng.uniform(0.0, 1.0))
    for i in range(1, num_segments + 1):
        prev_y = knots_y[i - 1]
        # Valid intervals away from prev_y by at least min_knot_contrast
        low_upper = max(0.0, prev_y - min_knot_contrast)
        high_lower = min(1.0, prev_y + min_knot_contrast)
        low_len = low_upper
        high_len = 1.0 - high_lower
        total_len = low_len + high_len
        if total_len < 1e-6:
            knots_y[i] = 1.0 - prev_y
        else:
            u = float(rng.uniform(0.0, total_len))
            if u <= low_len:
                knots_y[i] = u
            else:
                knots_y[i] = high_lower + (u - low_len)

    # Optional explicit flip for extra symmetry
    if invert_prob > 0.0 and rng.random() < invert_prob:
        knots_y = 1.0 - knots_y

    # Ensure sufficient overall dynamic range so augmented image is never flat gray
    y_min, y_max = float(knots_y.min()), float(knots_y.max())
    if y_max - y_min < min_dynamic_range and (y_max - y_min) > 1e-5:
        target_low = float(rng.uniform(0.0, 1.0 - min_dynamic_range))
        target_high = float(rng.uniform(target_low + min_dynamic_range, 1.0))
        knots_y = target_low + (knots_y - y_min) / (y_max - y_min) * (target_high - target_low)

    # 3. Build each cubic Bezier segment smoothly
    t = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    b0 = (1.0 - t) ** 3
    b1 = 3.0 * ((1.0 - t) ** 2) * t
    b2 = 3.0 * (1.0 - t) * (t ** 2)
    b3 = t ** 3

    curve_x_parts = []
    curve_y_parts = []
    for i in range(num_segments):
        x0, x3 = float(knots_x[i]), float(knots_x[i + 1])
        y0, y3 = float(knots_y[i]), float(knots_y[i + 1])

        # Monotonic x control points inside (x0, x3) guarantee single-valued y(x)
        u1, u2 = np.sort(rng.uniform(0.15, 0.85, size=2))
        x1 = x0 + float(u1) * (x3 - x0)
        x2 = x0 + float(u2) * (x3 - x0)

        # Control point heights: allow smooth concave/convex/S-curve shapes within [0, 1]
        seg_lo, seg_hi = min(y0, y3), max(y0, y3)
        margin = 0.15 * (seg_hi - seg_lo)
        c_lo = max(0.0, seg_lo - margin)
        c_hi = min(1.0, seg_hi + margin)
        y1 = float(rng.uniform(c_lo, c_hi))
        y2 = float(rng.uniform(c_lo, c_hi))

        seg_x = b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3
        seg_y = b0 * y0 + b1 * y1 + b2 * y2 + b3 * y3
        seg_y = np.clip(seg_y, 0.0, 1.0)

        if i > 0:
            seg_x = seg_x[1:]
            seg_y = seg_y[1:]
        curve_x_parts.append(seg_x)
        curve_y_parts.append(seg_y)

    curve_x = np.concatenate(curve_x_parts)
    curve_y = np.concatenate(curve_y_parts)

    # Ensure strict monotonicity for np.interp
    lut_x = np.linspace(0.0, 1.0, lut_size, dtype=np.float32)
    lut_y = np.interp(lut_x, curve_x, curve_y).astype(np.float32)
    lut_y = np.clip(lut_y, 0.0, 1.0)

    meta = {
        "knots_x": knots_x.astype(np.float32),
        "knots_y": knots_y.astype(np.float32),
        "lut_x": lut_x,
        "lut_y": lut_y,
    }
    return lut_y, meta


def apply_lut_foreground(image: np.ndarray, body_mask: np.ndarray, lut_y: np.ndarray) -> np.ndarray:
    """Apply 1D LUT strictly inside body_mask, keeping external air at 0.0."""
    out = np.zeros_like(image, dtype=np.float32)
    fg = image[body_mask]
    idx = np.clip(np.round(fg * (len(lut_y) - 1)).astype(np.int32), 0, len(lut_y) - 1)
    out[body_mask] = lut_y[idx]
    return out


def apply_random_bias_field(
    image: np.ndarray,
    body_mask: np.ndarray,
    strength_range: Tuple[float, float] = (0.06, 0.22),
    grid_size: int = 4,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply a smooth low-frequency multiplicative 2D bias field inside body_mask."""
    if rng is None:
        rng = np.random.default_rng()
    h, w = image.shape[:2]
    strength = float(rng.uniform(strength_range[0], strength_range[1]))
    coarse = rng.normal(0.0, strength, size=(grid_size, grid_size)).astype(np.float32)
    # Zero-mean coarse field so global brightness doesn't explode or vanish
    coarse -= coarse.mean()
    smooth = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    field = np.exp(np.clip(smooth, -0.45, 0.45))

    out = image.copy()
    out[body_mask] = np.clip(out[body_mask] * field[body_mask], 0.0, 1.0)
    return out


def apply_random_noise_and_blur(
    image: np.ndarray,
    body_mask: np.ndarray,
    noise_prob: float = 0.5,
    noise_std_range: Tuple[float, float] = (0.005, 0.03),
    blur_prob: float = 0.25,
    blur_sigma_range: Tuple[float, float] = (0.3, 1.0),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Add mild Gaussian noise and/or subtle Gaussian blur inside body_mask."""
    if rng is None:
        rng = np.random.default_rng()
    out = image.copy()

    if blur_prob > 0.0 and rng.random() < blur_prob:
        sigma = float(rng.uniform(blur_sigma_range[0], blur_sigma_range[1]))
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma)
        out[body_mask] = blurred[body_mask]

    if noise_prob > 0.0 and rng.random() < noise_prob:
        std = float(rng.uniform(noise_std_range[0], noise_std_range[1]))
        noise = rng.normal(0.0, std, size=out.shape).astype(np.float32)
        out[body_mask] = np.clip(out[body_mask] + noise[body_mask], 0.0, 1.0)

    out[~body_mask] = 0.0
    return out


class PiecewiseBezierAugmentation:
    """
    Complete foreground-aware intensity augmentation pipeline simulating diverse
    cross-modality (including MRI-like non-monotonic) contrasts from CT slices.
    """

    def __init__(
        self,
        num_segments_range: Tuple[int, int] = (2, 4),
        min_seg_width: float = 0.12,
        min_knot_contrast: float = 0.28,
        min_dynamic_range: float = 0.65,
        quantile_breakpoint_prob: float = 0.65,
        bias_field_prob: float = 0.6,
        bias_strength_range: Tuple[float, float] = (0.06, 0.22),
        noise_prob: float = 0.45,
        noise_std_range: Tuple[float, float] = (0.005, 0.025),
        blur_prob: float = 0.20,
        blur_sigma_range: Tuple[float, float] = (0.3, 0.9),
        renormalize_foreground: bool = True,
    ):
        self.num_segments_range = num_segments_range
        self.min_seg_width = min_seg_width
        self.min_knot_contrast = min_knot_contrast
        self.min_dynamic_range = min_dynamic_range
        self.quantile_breakpoint_prob = quantile_breakpoint_prob
        self.bias_field_prob = bias_field_prob
        self.bias_strength_range = bias_strength_range
        self.noise_prob = noise_prob
        self.noise_std_range = noise_std_range
        self.blur_prob = blur_prob
        self.blur_sigma_range = blur_sigma_range
        self.renormalize_foreground = renormalize_foreground

    def __call__(
        self,
        norm_image: np.ndarray,
        body_mask: np.ndarray,
        return_meta: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Args:
            norm_image: 2D float32 foreground-normalized image in [0, 1] with background = 0.
            body_mask: 2D boolean foreground mask.
            return_meta: If True, also return curve metadata dict for plotting.
            rng: Optional numpy Generator for reproducible sampling.
        """
        if rng is None:
            rng = np.random.default_rng()

        fg_vals = norm_image[body_mask]
        # Reject rare degenerate curves that saturate almost all foreground pixels to flat white/black
        best_aug = None
        best_meta = None
        best_std = -1.0
        for _ in range(5):
            lut_y, meta = sample_piecewise_bezier_lut(
                num_segments_range=self.num_segments_range,
                min_seg_width=self.min_seg_width,
                min_knot_contrast=self.min_knot_contrast,
                min_dynamic_range=self.min_dynamic_range,
                fg_values=fg_vals,
                quantile_breakpoint_prob=self.quantile_breakpoint_prob,
                rng=rng,
            )
            cand_aug = apply_lut_foreground(norm_image, body_mask, lut_y)
            fg_std = float(cand_aug[body_mask].std()) if fg_vals.size > 0 else 0.0
            if fg_std > best_std:
                best_std = fg_std
                best_aug = cand_aug
                best_meta = meta
            if fg_std >= 0.14:
                break
        aug, meta = best_aug, best_meta

        if self.bias_field_prob > 0.0 and rng.random() < self.bias_field_prob:
            aug = apply_random_bias_field(aug, body_mask, self.bias_strength_range, rng=rng)

        aug = apply_random_noise_and_blur(
            aug,
            body_mask,
            noise_prob=self.noise_prob,
            noise_std_range=self.noise_std_range,
            blur_prob=self.blur_prob,
            blur_sigma_range=self.blur_sigma_range,
            rng=rng,
        )

        # Match test-time MRI preprocessing: foreground [p0.5, p99.5] -> [0, 1], background = 0
        if self.renormalize_foreground:
            aug, _ = normalize_foreground(aug, body_mask=body_mask, low_pct=0.5, high_pct=99.5)

        if return_meta:
            return aug, meta
        return aug


def synchronized_geometric_augment(
    images: Tuple[np.ndarray, ...],
    enable_hflip: bool = True,
    max_rotation_deg: float = 0.0,
    scale_range: Tuple[float, float] = (1.0, 1.0),
    is_mask: Optional[Tuple[bool, ...]] = None,
) -> Tuple[np.ndarray, ...]:
    """
    Apply identical 2D geometric transforms to a tuple of aligned images/masks.
    """
    if is_mask is None:
        is_mask = tuple(False for _ in images)

    out = list(images)

    if enable_hflip and random.random() < 0.5:
        out = [np.ascontiguousarray(arr[:, ::-1]) for arr in out]

    do_rot = max_rotation_deg > 0.0
    do_scale = (scale_range[0] != 1.0) or (scale_range[1] != 1.0)
    if do_rot or do_scale:
        angle = random.uniform(-max_rotation_deg, max_rotation_deg) if do_rot else 0.0
        scale = random.uniform(scale_range[0], scale_range[1]) if do_scale else 1.0
        h, w = out[0].shape[:2]
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        warped = []
        for arr, mask_flag in zip(out, is_mask):
            interp = cv2.INTER_NEAREST if mask_flag else cv2.INTER_LINEAR
            src = arr.astype(np.uint8) if mask_flag else arr.astype(np.float32)
            dst = cv2.warpAffine(src, mat, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            warped.append(dst.astype(bool) if mask_flag else dst.astype(np.float32))
        out = warped

    return tuple(out)

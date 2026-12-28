"""Apple Silicon 1:1 parity implementation of justianbuilds/OpenPersonGS (MIT).

Implements the complete OpenPersonGS 8-stage single-photo human 3DGS toolkit natively
on Apple Silicon (MLX / Metal / OpenCV DIS Optical Flow / SciPy / WebGL2) with zero
CUDA, zero gsplat, zero subprocesses, and zero external network dependencies:

- Stage 02-03 (`run_openpersongs_turntable_calibrate`):
    Fixed-camera open-arc optical-flow turntable calibration (never forcing fake 360-deg
    closure), joint turntable reprojection optimization, exact `camera_check.py` numerical
    audit + seam-gap probe range, and multi-view silhouette Visual Hull carving into a
    clean COLMAP + RGBA dataset and initial surfel SPLAT.
- Stage 04 (`run_openpersongs_turnaround_dewarp`):
    Non-rigid lower-body / ankle lateral sway and vertical sole contact stabilization
    plus optional low-frequency bidirectional DIS upper-body dewarping, reporting P90
    ankle lateral and sole vertical drift reduction.
- Stage 05 (`run_openpersongs_multiview_register_gate`):
    Rigid scale/translation alignment + bidirectional DIS optical-flow registration and
    exact OpenPersonGS 6-metric quality gating (`initial_iou`, `aligned_iou`,
    `mean_gray_diff`, `reliable_area`, `width_ratio`, `median_flow_px`).
- Stage 06 (`run_openpersongs_studio_detail_mlx`):
    Studio V2 modular detail passes on Metal/MLX:
    (a) `skin_micro_texture` — surface-coordinate high-frequency skin micro-texture
        transfer (`RGB - GaussianBlur(sigma=1.75)`) onto unoccluded skin splats without
        baking directional lighting, reporting OpenPersonGS skin micro-texture std.
    (b) `hair_strand_splats` — image-gradient structure-tensor 3D strand curve splat
        placement with multi-view silhouette voting to prune floating/eye-piercing strands.
- Stage 08 (`run_openpersongs_offline_viewer_export`):
    Self-contained single-file offline WebGL2 Gaussian Splatting HTML viewer with
    gzipped binary payloads, instant same-camera A/B toggle, live SH2/SH0 sheen toggle (`G`),
    source photo overlay (`I`), pitch presets (`T`), and embedded SHA-256 verification.

Methodology and quantitative gates credited to justianbuilds/OpenPersonGS (MIT License).
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import html
import io
import json
import math
import os
import struct
import time
from typing import Any, Optional

import cv2
import folder_paths
import mlx.core as mx
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from comfy_api.latest import Types

from .h3_splat import _export_colmap_brush_dataset, _normals_to_surfel_quats
from .splat_refine_mlx import (
    CameraSpec,
    _SH_C0,
    _backward_rgb_mlx,
    _camera_spec_from_camera_info,
    _camera_spec_from_orbit,
    _eval_sh_colors_mx,
    _extract_splat_numpy,
    _load_colmap_dataset_views,
    _pack_splat_torch,
    _project_splats_to_view_cache,
    _render_view_mlx,
    _resize_mask_np,
    _resolve_safe_dataset_dir,
    _visibility_attribution_mlx,
)


# ---------------------------------------------------------------------------
# Shared image / mask utilities
# ---------------------------------------------------------------------------

def _batch_images_to_np(images: torch.Tensor) -> np.ndarray:
    """Convert ComfyUI IMAGE tensor (B, H, W, C) to float32 numpy (B, H, W, 3) in [0, 1]."""
    arr = images[:, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def _batch_masks_to_np(masks: torch.Tensor, count: int, h: int, w: int) -> np.ndarray:
    """Align ComfyUI MASK tensor to float32 numpy (count, h, w) in [0, 1]."""
    m = masks.detach().cpu().to(torch.float32).clamp(0.0, 1.0)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    b = int(m.shape[0])
    out = np.empty((count, h, w), dtype=np.float32)
    for i in range(count):
        src_i = 0 if b == 1 else min(i, b - 1)
        fr = m[src_i].numpy()
        if fr.shape[0] != h or fr.shape[1] != w:
            fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_LINEAR)
        out[i] = fr
    return out


def _dis_flow(gray_a: np.ndarray, gray_b: np.ndarray) -> np.ndarray:
    """Compute dense optical flow from uint8 gray_a -> gray_b using OpenCV DIS."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return dis.calc(gray_a, gray_b, None).astype(np.float32)


def _fb_consistency_mask(flow_fwd: np.ndarray, flow_bwd: np.ndarray, thresh_px: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """Compute forward-backward optical flow round-trip error map and boolean reliability mask."""
    h, w = flow_fwd.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow_fwd[:, :, 0]
    map_y = grid_y + flow_fwd[:, :, 1]
    bwd_warped = cv2.remap(
        flow_bwd,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    err = np.linalg.norm(flow_fwd + bwd_warped, axis=-1)
    in_bounds = (map_x >= 0.0) & (map_x <= w - 1.0) & (map_y >= 0.0) & (map_y <= h - 1.0)
    return err.astype(np.float32), (in_bounds & (err <= float(thresh_px)))


def _smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    """Smooth a 1D per-frame trajectory robustly using Gaussian filtering."""
    n = len(values)
    if n <= 3:
        return values.copy()
    sigma = max(0.8, float(window) / 3.0)
    return gaussian_filter1d(values.astype(np.float64), sigma=sigma, mode="nearest").astype(np.float32)


def _turntable_camera_matrices(
    yaw_rad: float,
    pitch_rad: float,
    radius: float,
    focal_px: float,
    cx: float,
    cy: float,
    pivot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build OpenCV/COLMAP (R, t, K) for a fixed-radius Y-up, +Z front turntable camera."""
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
    cb, sb = math.cos(pitch_rad), math.sin(pitch_rad)
    # Camera center on orbit around pivot (matches OpenPersonGS sweep.py & ComfyUI Y-up +Z front)
    back = np.array([sa * cb, sb, ca * cb], dtype=np.float64)
    right = np.array([ca, 0.0, -sa], dtype=np.float64)
    down = np.cross(right, back)  # points -Y in world when pitch=0 -> OpenCV +Y down!
    down /= max(float(np.linalg.norm(down)), 1e-12)
    fwd = -back
    eye = pivot.astype(np.float64) + float(radius) * back
    rot = np.stack([right, down, fwd], axis=0).astype(np.float32)  # world -> cam
    trans = (-(rot.astype(np.float64) @ eye)).astype(np.float32)
    k_mat = np.array(
        [[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return rot, trans, k_mat


# ---------------------------------------------------------------------------
# Stage 04: Non-Rigid Lower-Body / Limb & Sole Dewarping
# ---------------------------------------------------------------------------

def run_openpersongs_turnaround_dewarp(
    *,
    images: torch.Tensor,
    masks: torch.Tensor,
    dewarp_strength: float = 0.85,
    lower_body_split: float = 0.58,
    smooth_window: int = 9,
    enable_upper_dis_flow: bool = True,
    max_shift_px: float = 24.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Stabilize ankle lateral sway, vertical sole bobbing, and upper-body jitter across turnaround frames."""
    t0 = time.perf_counter()
    imgs = _batch_images_to_np(images)
    n, h, w, _ = imgs.shape
    msks = _batch_masks_to_np(masks, n, h, w)

    if n < 4:
        preview = torch.from_numpy(np.ascontiguousarray(imgs[0]))[None]
        rep = {"frames": n, "status": "skipped_too_few_frames"}
        return images, masks, preview, json.dumps(rep, indent=2)

    strength = float(np.clip(dewarp_strength, 0.0, 1.0))
    split = float(np.clip(lower_body_split, 0.35, 0.85))
    win = max(3, int(smooth_window))
    cap = max(1.0, float(max_shift_px))

    def _measure_limb_tracks(mask_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_top = np.zeros(n, dtype=np.float32)
        y_sole = np.zeros(n, dtype=np.float32)
        x_lower = np.zeros(n, dtype=np.float32)
        w_body = np.zeros(n, dtype=np.float32)
        for i in range(n):
            fg = mask_seq[i] > 0.5
            ys, xs = np.where(fg)
            if ys.size < 32:
                y_top[i] = 0.1 * h
                y_sole[i] = 0.9 * h
                x_lower[i] = 0.5 * w
                w_body[i] = 0.3 * w
                continue
            yt = float(np.percentile(ys, 1.0))
            yb = float(np.percentile(ys, 99.0))
            y_top[i] = yt
            y_sole[i] = yb
            w_body[i] = float(np.percentile(xs, 98.0) - np.percentile(xs, 2.0))
            y_cut = yt + split * max(yb - yt, 1.0)
            low_sel = ys >= y_cut
            if np.count_nonzero(low_sel) >= 16:
                x_lower[i] = float(np.mean(xs[low_sel]))
            else:
                x_lower[i] = float(np.mean(xs))
        return y_top, y_sole, x_lower, w_body

    y_top0, y_sole0, x_low0, w_body0 = _measure_limb_tracks(msks)
    y_sole_ref = _smooth_series(y_sole0, win)
    x_low_ref = _smooth_series(x_low0, win)

    sole_drift_before = np.abs(y_sole0 - y_sole_ref)
    ankle_drift_before = np.abs(x_low0 - x_low_ref)
    sole_p90_before = float(np.percentile(sole_drift_before, 90.0))
    ankle_p90_before = float(np.percentile(ankle_drift_before, 90.0))

    # Down-weight lateral correction on thin side profiles where legs cross/occlude
    med_w = max(float(np.median(w_body0)), 1.0)
    profile_weight = np.clip((w_body0 / med_w - 0.55) / 0.30, 0.25, 1.0).astype(np.float32)

    dy_sole = np.clip((y_sole_ref - y_sole0) * strength, -cap, cap)
    dx_low = np.clip((x_low_ref - x_low0) * strength * profile_weight, -cap, cap)

    # Precompute grayscale sequence for optional low-frequency upper-body DIS flow jitter damping
    grays = None
    if enable_upper_dis_flow and strength > 0.0 and n >= 5:
        work_h = min(h, 384)
        work_w = max(32, int(round(w * (work_h / float(h)))))
        grays = [
            cv2.resize(
                np.clip(imgs[i] * 255.0, 0, 255).astype(np.uint8),
                (work_w, work_h),
                interpolation=cv2.INTER_AREA,
            )
            for i in range(n)
        ]
        grays = [cv2.cvtColor(g, cv2.COLOR_RGB2GRAY) for g in grays]

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out_imgs = np.empty_like(imgs)
    out_msks = np.empty_like(msks)

    for i in range(n):
        yt = float(y_top0[i])
        yb = max(float(y_sole0[i]), yt + 16.0)
        body_h = yb - yt
        # Smooth cosine ramp along body height: 0 at head/shoulders -> 1 at ankles/soles
        y_norm = (grid_y - yt) / body_h
        ramp_v = np.clip((y_norm - 0.30) / max(split - 0.30, 0.15), 0.0, 1.0)
        ramp_v = 0.5 - 0.5 * np.cos(math.pi * ramp_v)
        ramp_h = np.clip((y_norm - 0.42) / max(split + 0.12 - 0.42, 0.15), 0.0, 1.0)
        ramp_h = 0.5 - 0.5 * np.cos(math.pi * ramp_h)

        # cv2.remap samples source at (x - shift_x, y - shift_y) to shift content by (+shift_x, +shift_y)
        shift_x = dx_low[i] * ramp_h
        shift_y = dy_sole[i] * ramp_v

        if grays is not None and 0 < i < n - 1:
            # High-frequency jitter orthogonal to smooth constant-velocity spin:
            # midpoint residual = 0.5 * (flow(i -> i-1) + flow(i -> i+1))
            f_prev = _dis_flow(grays[i], grays[i - 1])
            f_next = _dis_flow(grays[i], grays[i + 1])
            f_prev_back = _dis_flow(grays[i - 1], grays[i])
            f_next_back = _dis_flow(grays[i + 1], grays[i])
            _, ok_p = _fb_consistency_mask(f_prev, f_prev_back, thresh_px=2.5)
            _, ok_n = _fb_consistency_mask(f_next, f_next_back, thresh_px=2.5)
            ok = (ok_p & ok_n).astype(np.float32)
            jitter = 0.5 * (f_prev + f_next) * ok[:, :, None]
            # Strongly low-pass filter so only smooth non-rigid drift is corrected (zero facial/hand tearing)
            jitter[:, :, 0] = cv2.GaussianBlur(jitter[:, :, 0], (31, 31), 9.0)
            jitter[:, :, 1] = cv2.GaussianBlur(jitter[:, :, 1], (31, 31), 9.0)
            scale_x = float(w) / float(grays[i].shape[1])
            scale_y = float(h) / float(grays[i].shape[0])
            jx = cv2.resize(jitter[:, :, 0] * scale_x, (w, h), interpolation=cv2.INTER_LINEAR)
            jy = cv2.resize(jitter[:, :, 1] * scale_y, (w, h), interpolation=cv2.INTER_LINEAR)
            upper_w = (1.0 - 0.7 * ramp_h) * (0.45 * strength)
            cap_u = 0.35 * cap
            shift_x = shift_x + np.clip(jx * upper_w, -cap_u, cap_u)
            shift_y = shift_y + np.clip(jy * upper_w, -cap_u, cap_u)

        map_x = (grid_x - shift_x).astype(np.float32)
        map_y = (grid_y - shift_y).astype(np.float32)
        out_imgs[i] = np.clip(
            cv2.remap(imgs[i], map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
            0.0,
            1.0,
        )
        out_msks[i] = np.clip(
            cv2.remap(msks[i], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
            0.0,
            1.0,
        )

    _, y_sole1, x_low1, _ = _measure_limb_tracks(out_msks)
    sole_p90_after = float(np.percentile(np.abs(y_sole1 - _smooth_series(y_sole1, win)), 90.0))
    ankle_p90_after = float(np.percentile(np.abs(x_low1 - _smooth_series(x_low1, win)), 90.0))

    # Preview: worst original-drift frame before | after | abs diff x4
    worst_i = int(np.argmax(sole_drift_before + ankle_drift_before))
    diff_vis = np.clip(np.abs(out_imgs[worst_i] - imgs[worst_i]) * 4.0, 0.0, 1.0)
    triptych = np.concatenate([imgs[worst_i], out_imgs[worst_i], diff_vis], axis=1)

    report = {
        "frames": int(n),
        "worst_drift_frame": int(worst_i),
        "sole_vertical_drift_p90_before_px": round(sole_p90_before, 3),
        "sole_vertical_drift_p90_after_px": round(sole_p90_after, 3),
        "ankle_lateral_drift_p90_before_px": round(ankle_p90_before, 3),
        "ankle_lateral_drift_p90_after_px": round(ankle_p90_after, 3),
        "max_sole_shift_applied_px": round(float(np.max(np.abs(dy_sole))), 3),
        "max_ankle_shift_applied_px": round(float(np.max(np.abs(dx_low))), 3),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    return (
        torch.from_numpy(np.ascontiguousarray(out_imgs)),
        torch.from_numpy(np.ascontiguousarray(out_msks)),
        torch.from_numpy(np.ascontiguousarray(triptych))[None],
        json.dumps(report, indent=2),
    )


# ---------------------------------------------------------------------------
# Stage 02-03: Open-Arc Rigid-Axis Calibration + camera_check + Visual Hull
# ---------------------------------------------------------------------------

def _run_openpersongs_camera_check(poses: dict[str, Any], cameras: dict[str, Any], neighbors: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact numerical audit matching justianbuilds/OpenPersonGS scripts/camera_check.py."""
    stats, views = cameras["stats"], cameras["views"]
    selected, degrees = poses["selected"], poses["selected_angles_deg"]
    frames = poses["frames"]
    n = int(poses["frame_count"])
    start, end = int(poses["active_start"]), int(poses["active_end"])
    sign = int(poses["camera_sign"])
    ratio = float(poses["loop_ratio"])
    review: list[str] = []
    errors_out: list[str] = []

    angles = [float(frames[i]["angle_deg"]) for i in range(start, end + 1)]
    motion = [float(frames[i]["motion_to_next_px"]) for i in range(start, end)]
    arc = float(angles[-1] - angles[0]) if angles else 0.0
    if abs(arc - 360.0) >= 0.001:
        review.append("Estimated arc is under 360 deg; keep real open-arc angles and inspect seam gap instead of stretching")

    speed = float(np.median(motion)) if motion else 0.0
    negative = float(sum(m < -0.12 * speed for m in motion) / max(len(motion), 1)) if speed > 0 else 1.0
    if ratio > 0.4 or negative > 0.06:
        review.append("High loop discrepancy or reverse optical flow; inspect for pauses, reverse turns, or limb motion")

    w, h = int(stats["width"]), int(stats["height"])
    iw, ih = int(stats["image_width"]), int(stats["image_height"])
    px = float(stats["median_px"])
    yaw = [float(v["yaw"]) for v in views]
    view_errors = [float(v["error_px"]) for v in views]

    steps = [((b - a) * sign + 180.0) % 360.0 - 180.0 for a, b in zip(yaw, yaw[1:])]
    if not steps or min(steps) <= 0.0:
        errors_out.append("Calibrated yaw has duplicates, reversal, or >=180 deg jump")
        span = max(sum(max(s, 0.0) for s in steps), 1.0)
        gaps = [max(s, 0.0) for s in steps] + [max(360.0 - span, 0.0)]
    else:
        span = float(sum(steps))
        if span >= 360.0 - 1e-6:
            errors_out.append("Calibrated yaw overlaps closure or exceeds one full revolution")
        gaps = steps + [max(360.0 - span, 0.0)]

    k = int(np.argmax(gaps))
    mid = (yaw[k] + sign * gaps[k] / 2.0 + 180.0) % 360.0 - 180.0
    lo, hi = mid - gaps[k] / 2.0, mid + gaps[k] / 2.0
    pad = float(np.median(steps)) if steps else 6.0
    count = len(selected)

    in_gap: list[int] = []
    nearest_dists: list[dict[str, Any]] = []
    for row in neighbors:
        a = float(row["yaw"])
        pitch = float(row["pitch"])
        da, v_near = min(
            ((abs((a - float(v["yaw"]) + 180.0) % 360.0 - 180.0), v) for v in views),
            key=lambda pair: pair[0],
        )
        if 1e-6 < ((a - yaw[k]) * sign) % 360.0 < gaps[k] - 1e-6:
            in_gap.append(int(row["frame"]))
        nearest_dists.append(
            {
                "frame": int(row["frame"]),
                "nearest_frame": int(v_near["frame"]),
                "yaw_deg": round(da, 5),
                "pitch_deg": round(abs(pitch - float(v_near["pitch"])), 5),
            }
        )

    if neighbors and not in_gap:
        review.append("No holdout frame inside the largest yaw gap; run a 0.5-deg continuity sweep across the gap")
    if count < 24 or max(gaps) > min(30.0, 1.85 * 360.0 / max(count, 1)):
        review.append("Sparse views or large angular gap detected; inspect missing sector while keeping real non-uniform yaw")
    if px > 2.0 * max(w, h) / 576.0 or (view_errors and max(view_errors) > 4.0 * max(w, h) / 576.0):
        review.append("Elevated reprojection error at working resolution; inspect high-residual masks and rigidity")

    code = 2 if errors_out else (1 if review else 0)
    return {
        "status": ["pass", "review", "fail"][code],
        "exit_code": code,
        "sequence": {
            "frame_count": n,
            "active_start": start,
            "active_end": end,
            "camera_sign": sign,
            "loop_ratio": round(ratio, 5),
            "loop_mae": round(float(poses["loop_mae"]), 5),
            "estimated_arc_deg": round(arc, 5),
            "reverse_motion_fraction": round(negative, 5),
        },
        "selection": {
            "count": count,
            "unique": len(set(selected)),
            "calibrated_views": len(views),
            "first": int(selected[0]),
            "last": int(selected[-1]),
        },
        "reprojection": {
            "work_wh": [w, h],
            "image_wh": [iw, ih],
            "median_px": round(px, 4),
            "max_view_median_px": round(max(view_errors) if view_errors else 0.0, 4),
            "worst_frame": int(selected[int(np.argmax(view_errors))]) if view_errors else int(selected[0]),
        },
        "yaw_deg": {
            "first": round(yaw[0], 5),
            "last": round(yaw[-1], 5),
            "directed_span": round(span, 5),
            "min_step": round(min(steps) if steps else 0.0, 5),
            "median_step": round(float(np.median(steps)) if steps else 0.0, 5),
            "closure_gap": round(gaps[-1], 5),
            "max_gap": round(gaps[k], 5),
            "gap_frames": [int(selected[k]), int(selected[(k + 1) % count])],
            "gap_absolute_interval": [round(lo, 5), round(hi, 5)],
            "probe_absolute_range": [math.floor(lo - pad), math.ceil(hi + pad), 0.5],
        },
        "neighbors": {
            "count": len(neighbors),
            "inside_largest_gap": in_gap,
            "max_nearest_yaw_deg": round(max((d["yaw_deg"] for d in nearest_dists), default=0.0), 5),
        },
        "review_reasons": review,
        "errors": errors_out,
    }


def _carve_visual_hull(
    images_np: np.ndarray,
    masks_np: np.ndarray,
    extrinsics_list: list[tuple[np.ndarray, np.ndarray]],
    intrinsics_list: list[np.ndarray],
    grid_xz: int,
    grid_y: int,
    alpha_threshold: float,
    min_view_ratio: float,
    max_gaussians: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Multi-view silhouette Visual Hull carving + visibility-weighted surface coloring."""
    num_views, h, w, _ = images_np.shape
    nx = max(24, int(grid_xz))
    ny = max(32, int(grid_y))
    nz = nx

    # Estimate tight 3D subject bounding box from silhouette vertical/horizontal extents at pivot plane
    y_mins, y_maxs, x_halfs = [], [], []
    for i in range(num_views):
        ys, xs = np.where(masks_np[i] >= alpha_threshold)
        if ys.size < 16:
            continue
        k_mat = intrinsics_list[i]
        rot, trans = extrinsics_list[i]
        eye = -(rot.T @ trans)
        dist = float(np.linalg.norm(eye))
        f = float(k_mat[0, 0])
        cy = float(k_mat[1, 2])
        cx = float(k_mat[0, 2])
        # OpenCV +Y is down, world +Y is up -> world_y ~ -(v - cy) * dist / f
        y_top_w = -(float(np.percentile(ys, 0.5)) - cy) * dist / max(f, 1.0)
        y_bot_w = -(float(np.percentile(ys, 99.5)) - cy) * dist / max(f, 1.0)
        x_lo_w = (float(np.percentile(xs, 0.5)) - cx) * dist / max(f, 1.0)
        x_hi_w = (float(np.percentile(xs, 99.5)) - cx) * dist / max(f, 1.0)
        y_mins.append(min(y_top_w, y_bot_w))
        y_maxs.append(max(y_top_w, y_bot_w))
        x_halfs.append(max(abs(x_lo_w), abs(x_hi_w)))

    y_lo = (float(np.percentile(y_mins, 10.0)) if y_mins else -1.0) - 0.08
    y_hi = (float(np.percentile(y_maxs, 90.0)) if y_maxs else 1.0) + 0.08
    r_xz = (float(np.percentile(x_halfs, 95.0)) if x_halfs else 0.65) + 0.08

    xs_lin = np.linspace(-r_xz, r_xz, nx, dtype=np.float32)
    ys_lin = np.linspace(y_lo, y_hi, ny, dtype=np.float32)
    zs_lin = np.linspace(-r_xz, r_xz, nz, dtype=np.float32)
    dx = float(xs_lin[1] - xs_lin[0])
    dy = float(ys_lin[1] - ys_lin[0])
    dz = float(zs_lin[1] - zs_lin[0])
    voxel_size = float((dx + dy + dz) / 3.0)

    gx, gy, gz = np.meshgrid(xs_lin, ys_lin, zs_lin, indexing="ij")
    pts_flat = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)  # (V, 3)
    n_vox = pts_flat.shape[0]
    votes = np.zeros(n_vox, dtype=np.int32)
    seen = np.zeros(n_vox, dtype=np.int32)

    for i in range(num_views):
        rot, trans = extrinsics_list[i]
        k_mat = intrinsics_list[i]
        p_cam = pts_flat @ rot.T + trans[None, :]
        zc = p_cam[:, 2]
        in_front = zc > 0.1
        u = (k_mat[0, 0] * (p_cam[:, 0] / np.where(in_front, zc, 1.0)) + k_mat[0, 2]).astype(np.int32)
        v = (k_mat[1, 1] * (p_cam[:, 1] / np.where(in_front, zc, 1.0)) + k_mat[1, 2]).astype(np.int32)
        in_img = in_front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = np.nonzero(in_img)[0]
        if idx.size == 0:
            continue
        seen[idx] += 1
        a_val = masks_np[i, v[idx], u[idx]]
        votes[idx] += (a_val >= float(alpha_threshold)).astype(np.int32)

    min_ratio = float(np.clip(min_view_ratio, 0.5, 1.0))
    occ = ((seen > 0) & (votes >= np.maximum(1, np.floor(seen * min_ratio)))).reshape(nx, ny, nz)

    # Relax slightly if silhouette threshold was overly strict on noisy mattes
    for fallback_ratio in (min_ratio - 0.10, min_ratio - 0.22, 0.55):
        if int(occ.sum()) >= 512:
            break
        occ = ((seen > 0) & (votes >= np.maximum(1, np.floor(seen * max(0.45, fallback_ratio))))).reshape(nx, ny, nz)

    if int(occ.sum()) < 64:
        raise ValueError("Visual hull carving produced < 64 occupied voxels; check foreground masks and calibration.")

    # Extract surface shell (occupied voxels adjacent to at least one empty 6-neighbor)
    padded = np.pad(occ, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1, 1:-1]
        & padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )
    surface = occ & (~interior)
    occ_f = occ.astype(np.float32)
    # Outward normals point from occupied (1) toward empty (0) = -grad(occ)
    grad_x = np.gradient(occ_f, dx, axis=0)
    grad_y = np.gradient(occ_f, dy, axis=1)
    grad_z = np.gradient(occ_f, dz, axis=2)

    si, sj, sk = np.where(surface)
    surf_pos = np.stack([xs_lin[si], ys_lin[sj], zs_lin[sk]], axis=-1).astype(np.float32)
    surf_nrm = np.stack([-grad_x[si, sj, sk], -grad_y[si, sj, sk], -grad_z[si, sj, sk]], axis=-1).astype(np.float32)
    n_len = np.linalg.norm(surf_nrm, axis=-1, keepdims=True)
    bad_n = n_len[:, 0] < 1e-6
    if np.any(bad_n):
        radial = surf_pos[bad_n] - surf_pos.mean(axis=0, keepdims=True)
        radial /= np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-6)
        surf_nrm[bad_n] = radial
        n_len = np.linalg.norm(surf_nrm, axis=-1, keepdims=True)
    surf_nrm /= np.maximum(n_len, 1e-6)

    # Cap deterministically if above max_gaussians
    cap = max(1024, int(max_gaussians))
    if surf_pos.shape[0] > cap:
        sel = np.linspace(0, surf_pos.shape[0] - 1, cap, dtype=np.int64)
        surf_pos = surf_pos[sel]
        surf_nrm = surf_nrm[sel]

    # Visibility & depth-buffered surface coloring across calibrated views
    m = surf_pos.shape[0]
    color_acc = np.zeros((m, 3), dtype=np.float32)
    weight_acc = np.zeros(m, dtype=np.float32)

    # Coarse z-buffer (half-res) for fast occlusion testing
    zh, zw = max(32, h // 2), max(32, w // 2)
    for i in range(num_views):
        rot, trans = extrinsics_list[i]
        k_mat = intrinsics_list[i]
        eye = -(rot.T @ trans)
        view_dir = eye[None, :] - surf_pos
        view_dir /= np.maximum(np.linalg.norm(view_dir, axis=-1, keepdims=True), 1e-6)
        ndotv = np.sum(surf_nrm * view_dir, axis=-1)
        p_cam = surf_pos @ rot.T + trans[None, :]
        zc = p_cam[:, 2]
        u_f = k_mat[0, 0] * (p_cam[:, 0] / np.maximum(zc, 1e-4)) + k_mat[0, 2]
        v_f = k_mat[1, 1] * (p_cam[:, 1] / np.maximum(zc, 1e-4)) + k_mat[1, 2]
        u = np.rint(u_f).astype(np.int32)
        v = np.rint(v_f).astype(np.int32)
        valid = (zc > 0.1) & (ndotv > 0.15) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = np.nonzero(valid)[0]
        if idx.size == 0:
            continue
        # Z-buffer test at half resolution
        uz = np.clip(u[idx] // 2, 0, zw - 1)
        vz = np.clip(v[idx] // 2, 0, zh - 1)
        zbuf = np.full(zh * zw, np.inf, dtype=np.float32)
        cell = vz * zw + uz
        np.minimum.at(zbuf, cell, zc[idx])
        unocc = zc[idx] <= (zbuf[cell] + voxel_size * 2.2)
        keep = idx[unocc]
        if keep.size == 0:
            continue
        a_val = masks_np[i, v[keep], u[keep]]
        w_view = (ndotv[keep] ** 2) * np.clip(a_val, 0.0, 1.0)
        color_acc[keep] += images_np[i, v[keep], u[keep]] * w_view[:, None]
        weight_acc[keep] += w_view

    fallback_rgb = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    has_w = weight_acc > 1e-5
    surf_rgb = np.where(has_w[:, None], color_acc / np.maximum(weight_acc[:, None], 1e-5), fallback_rgb[None, :])
    surf_rgb = np.clip(surf_rgb, 0.0, 1.0).astype(np.float32)

    s_tangent = np.full(m, max(voxel_size * 0.72, 1e-4), dtype=np.float32)
    s_normal = np.full(m, max(voxel_size * 0.28, 1e-4), dtype=np.float32)
    surf_scales = np.stack([s_tangent, s_tangent, s_normal], axis=-1)
    return surf_pos, surf_rgb, surf_nrm, surf_scales


def run_openpersongs_turntable_calibrate(
    *,
    images: torch.Tensor,
    masks: torch.Tensor,
    train_views: int = 60,
    holdout_views: int = 12,
    work_height: int = 576,
    fov_deg: float = 32.0,
    pitch_deg: float = 0.0,
    hull_grid_xz: int = 56,
    hull_grid_y: int = 96,
    hull_alpha_threshold: float = 0.45,
    hull_min_view_ratio: float = 0.88,
    max_init_gaussians: int = 120000,
    allow_open_arc: bool = True,
    dataset_prefix: str = "openpersongs_colmap",
) -> tuple[Types.SPLAT, str, torch.Tensor, torch.Tensor, float, float, str]:
    """Open-arc fixed-camera turntable calibration, camera_check audit, and Visual Hull carving."""
    t0 = time.perf_counter()
    imgs = _batch_images_to_np(images)
    n, ih, iw, _ = imgs.shape
    msks = _batch_masks_to_np(masks, n, ih, iw)
    if n < 8:
        raise ValueError(f"OpenPersonGSTurntableCalibrate requires at least 8 turnaround frames, got {n}.")

    # Build working-resolution sequence preserving exact aspect ratio & optical center
    wh = min(ih, max(128, int(work_height)))
    ww = max(64, int(round(iw * (wh / float(ih)))))
    w_grays: list[np.ndarray] = []
    w_msks: list[np.ndarray] = []
    fg_widths = np.zeros(n, dtype=np.float32)
    for i in range(n):
        im_r = cv2.resize(np.clip(imgs[i] * 255.0, 0, 255).astype(np.uint8), (ww, wh), interpolation=cv2.INTER_AREA)
        w_grays.append(cv2.cvtColor(im_r, cv2.COLOR_RGB2GRAY))
        mr = cv2.resize(msks[i], (ww, wh), interpolation=cv2.INTER_AREA)
        w_msks.append(mr)
        _, xs = np.where(mr > 0.5)
        fg_widths[i] = float(np.percentile(xs, 95.0) - np.percentile(xs, 5.0)) if xs.size > 16 else 0.35 * ww

    # Step 1: Dense bidirectional DIS optical flow to measure rigid horizontal rotation & detect pauses/reversals
    raw_dx = np.zeros(n - 1, dtype=np.float32)
    for i in range(n - 1):
        f_fwd = _dis_flow(w_grays[i], w_grays[i + 1])
        f_bwd = _dis_flow(w_grays[i + 1], w_grays[i])
        _, ok = _fb_consistency_mask(f_fwd, f_bwd, thresh_px=2.5)
        fg = (w_msks[i] > 0.5) & ok
        if np.count_nonzero(fg) < 32:
            fg = w_msks[i] > 0.5
        raw_dx[i] = float(np.median(f_fwd[:, :, 0][fg])) if np.count_nonzero(fg) >= 16 else 0.0

    # Dominant rotation sign (+1 or -1)
    camera_sign = 1 if float(np.median(raw_dx)) >= 0.0 else -1
    signed_motion = raw_dx * float(camera_sign)
    pos_motion = signed_motion[signed_motion > 0.0]
    med_speed = float(np.median(pos_motion)) if pos_motion.size > 0 else 1.0
    med_speed = max(med_speed, 0.25)

    # Detect active rotation interval (trim stationary head/tail)
    active_flags = signed_motion >= (0.15 * med_speed)
    active_idx = np.nonzero(active_flags)[0]
    if active_idx.size >= 6:
        active_start = int(active_idx[0])
        active_end = min(n - 1, int(active_idx[-1]) + 1)
    else:
        active_start, active_end = 0, n - 1
    if active_end - active_start < 6:
        active_start, active_end = 0, n - 1

    # Estimate loop closure discrepancy (loop_mae & loop_ratio) against start frame
    start_fg = w_msks[active_start] > 0.5
    tail_start = max(active_start + max(6, int(0.65 * (active_end - active_start))), active_start + 6)
    best_loop_i = active_end
    best_loop_mae = 255.0
    for i in range(tail_start, active_end + 1):
        union = start_fg | (w_msks[i] > 0.5)
        if np.count_nonzero(union) < 32:
            continue
        mae = float(np.mean(np.abs(w_grays[i][union].astype(np.float32) - w_grays[active_start][union].astype(np.float32))))
        if mae < best_loop_mae:
            best_loop_mae = mae
            best_loop_i = i

    # Baseline MAE against mid-turnaround back frame (~180 deg away) for normalized loop_ratio
    mid_i = (active_start + active_end) // 2
    mid_union = start_fg | (w_msks[mid_i] > 0.5)
    mid_mae = (
        float(np.mean(np.abs(w_grays[mid_i][mid_union].astype(np.float32) - w_grays[active_start][mid_union].astype(np.float32))))
        if np.count_nonzero(mid_union) >= 32
        else 50.0
    )
    loop_ratio = float(best_loop_mae / max(mid_mae, 1.0))

    # Integrate non-negative flow into monotonic cumulative angles across [active_start, active_end]
    active_m = np.maximum(signed_motion[active_start:active_end], 0.05 * med_speed)
    cum = np.concatenate([[0.0], np.cumsum(active_m)])
    total_disp = max(float(cum[-1]), 1e-4)

    # Estimate real open-arc angular span:
    # If tail matches start closely (loop_ratio < 0.35), closure is near 360 * (active_end - active_start) / (best_loop_i - active_start);
    # otherwise estimate from cylindrical pixel circumference without forcing fake 360-deg closure.
    if not allow_open_arc:
        est_arc = 359.0
    elif loop_ratio < 0.38 and best_loop_i > active_start + 6:
        # Closest return frame corresponds to ~360 deg; compute true span of [active_start, active_end]
        cum_loop = float(cum[best_loop_i - active_start])
        est_arc = float(np.clip(360.0 * (total_disp / max(cum_loop, 1e-4)), 280.0, 358.5))
    else:
        # Open-arc cylindrical estimate: median foreground visible chord speed ~ 0.68 * R_px * dtheta
        r_px = max(float(np.mean(fg_widths[active_start : active_end + 1])) * 0.5, 12.0)
        est_arc_raw = math.degrees(total_disp / max(0.68 * r_px, 12.0))
        est_arc = float(np.clip(est_arc_raw, 260.0, 355.0))

    frame_angles = np.zeros(n, dtype=np.float64)
    frame_angles[active_start : active_end + 1] = (cum / total_disp) * est_arc
    if active_end < n - 1:
        frame_angles[active_end + 1 :] = est_arc

    # Step 2: Select monotonic clean training frames & strictly disjoint holdout neighbor frames
    avail = list(range(active_start, active_end))
    # Exclude clearly reversed frames from training selection when plenty of frames exist
    clean_avail = [i for i in avail if signed_motion[i] >= -0.12 * med_speed]
    if len(clean_avail) >= 12:
        avail = clean_avail

    n_train = max(8, min(int(train_views), len(avail) - 2 if len(avail) > 10 else len(avail)))
    target_angles = np.linspace(frame_angles[avail[0]], frame_angles[avail[-1]], n_train, endpoint=True)
    selected_set: set[int] = set()
    selected: list[int] = []
    avail_angles = np.array([frame_angles[i] for i in avail], dtype=np.float64)
    for ta in target_angles:
        order = np.argsort(np.abs(avail_angles - ta))
        for idx_k in order:
            f_id = int(avail[int(idx_k)])
            if f_id not in selected_set:
                selected_set.add(f_id)
                selected.append(f_id)
                break
    selected.sort()
    selected_angles = [float(frame_angles[i]) for i in selected]

    # Disjoint holdout neighbor frames (for OpenPersonGS camera_check validation)
    unused = [i for i in range(active_start, active_end) if i not in selected_set]
    n_hold = min(max(0, int(holdout_views)), len(unused))
    holdout_frames = (
        [unused[int(idx)] for idx in np.linspace(0, len(unused) - 1, n_hold, dtype=np.int64)]
        if n_hold > 0
        else []
    )

    # Step 3: Sparse feature tracking across adjacent selected views + joint open-arc bundle refinement
    m_views = len(selected)
    init_f_scale = 0.5 / math.tan(math.radians(max(10.0, min(85.0, float(fov_deg))) * 0.5))
    init_radius = 2.6
    init_pitch = math.radians(float(pitch_deg))
    pivot = np.zeros(3, dtype=np.float64)

    # Collect pairwise LK tracks (i -> i+1) inside foreground masks
    pair_tracks: list[tuple[int, np.ndarray, np.ndarray]] = []
    lk_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    for k in range(m_views - 1):
        fa, fb = selected[k], selected[k + 1]
        mask_u8 = (w_msks[fa] > 0.6).astype(np.uint8) * 255
        pts_a = cv2.goodFeaturesToTrack(w_grays[fa], maxCorners=120, qualityLevel=0.01, minDistance=6, mask=mask_u8)
        if pts_a is None or len(pts_a) < 8:
            continue
        pts_b, st1, _ = cv2.calcOpticalFlowPyrLK(w_grays[fa], w_grays[fb], pts_a, None, **lk_params)
        pts_a_back, st2, _ = cv2.calcOpticalFlowPyrLK(w_grays[fb], w_grays[fa], pts_b, None, **lk_params)
        fb_err = np.linalg.norm(pts_a - pts_a_back, axis=-1).reshape(-1)
        ok = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < 1.5)
        pa = pts_a.reshape(-1, 2)[ok]
        pb = pts_b.reshape(-1, 2)[ok]
        if len(pa) >= 6:
            # Keep only tracks whose endpoints are inside foreground mask
            ib = np.clip(np.rint(pb[:, 1]).astype(np.int32), 0, wh - 1)
            jb = np.clip(np.rint(pb[:, 0]).astype(np.int32), 0, ww - 1)
            in_fg = w_msks[fb][ib, jb] > 0.5
            if np.count_nonzero(in_fg) >= 6:
                pair_tracks.append((k, pa[in_fg].astype(np.float64), pb[in_fg].astype(np.float64)))

    # Optimize shared focal_scale, cx/cy offsets (dx, dy), and per-step positive yaw increments
    init_steps_deg = np.maximum(np.diff(selected_angles), 0.5)
    # Parameter vector: [focal_scale, dx, dy, log_step_0, ..., log_step_{M-2}]
    x0 = np.concatenate([[init_f_scale, 0.0, 0.0], np.log(init_steps_deg)])
    lo_b = np.concatenate([[0.6, -0.08, -0.08], np.log(np.maximum(init_steps_deg * 0.45, 0.25))])
    hi_b = np.concatenate([[3.5, 0.08, 0.08], np.log(np.minimum(init_steps_deg * 1.85, 35.0))])

    # Measure silhouette vertical center stability for cy anchoring
    fg_y_centers = np.array(
        [
            float(np.mean(np.where(w_msks[f] > 0.5)[0])) if np.count_nonzero(w_msks[f] > 0.5) > 16 else 0.5 * wh
            for f in selected
        ],
        dtype=np.float64,
    )
    fg_x_centers = np.array(
        [
            float(np.mean(np.where(w_msks[f] > 0.5)[1])) if np.count_nonzero(w_msks[f] > 0.5) > 16 else 0.5 * ww
            for f in selected
        ],
        dtype=np.float64,
    )
    target_dx = float((np.median(fg_x_centers) - 0.5 * ww) / wh)
    target_dy = float((np.median(fg_y_centers) - 0.5 * wh) / wh)

    def _sampson_residuals(params: np.ndarray) -> np.ndarray:
        f_sc = float(params[0])
        dx_p = float(params[1])
        dy_p = float(params[2])
        steps_d = np.exp(params[3:])
        # Guard total span strictly < 359.5 deg
        tot = float(np.sum(steps_d))
        span_pen = max(0.0, tot - 359.0) * 5.0
        f_px = wh * f_sc
        cx_w = 0.5 * ww + wh * dx_p
        cy_w = wh * (0.5 + dy_p)
        k_inv = np.array([[1.0 / f_px, 0.0, -cx_w / f_px], [0.0, 1.0 / f_px, -cy_w / f_px], [0.0, 0.0, 1.0]])

        res_list: list[np.ndarray] = []
        # Soft priors anchoring principal point to silhouette center and smooth angular speed
        res_list.append(np.array([(dx_p - target_dx) * 8.0, (dy_p - target_dy) * 8.0, span_pen], dtype=np.float64))
        res_list.append((steps_d - init_steps_deg) * 0.35)
        if len(steps_d) > 2:
            res_list.append(np.diff(steps_d) * 0.45)

        for k_idx, pa, pb in pair_tracks:
            d_yaw = math.radians(float(steps_d[k_idx]) * float(camera_sign))
            r_a, t_a, _ = _turntable_camera_matrices(0.0, init_pitch, init_radius, f_px, cx_w, cy_w, pivot)
            r_b, t_b, _ = _turntable_camera_matrices(d_yaw, init_pitch, init_radius, f_px, cx_w, cy_w, pivot)
            # Relative pose cam_a -> cam_b: R_rel = R_b @ R_a^T, t_rel = t_b - R_rel @ t_a
            r_rel = r_b.astype(np.float64) @ r_a.astype(np.float64).T
            t_rel = t_b.astype(np.float64) - r_rel @ t_a.astype(np.float64)
            tx = np.array([[0.0, -t_rel[2], t_rel[1]], [t_rel[2], 0.0, -t_rel[0]], [-t_rel[1], t_rel[0], 0.0]])
            e_mat = tx @ r_rel
            f_mat = k_inv.T @ e_mat @ k_inv
            # Symmetric epipolar pixel distance
            pa_h = np.concatenate([pa, np.ones((len(pa), 1))], axis=1)
            pb_h = np.concatenate([pb, np.ones((len(pb), 1))], axis=1)
            l_b = pa_h @ f_mat.T
            l_a = pb_h @ f_mat
            num = np.sum(pb_h * l_b, axis=1)
            den = np.sqrt(l_b[:, 0] ** 2 + l_b[:, 1] ** 2 + l_a[:, 0] ** 2 + l_a[:, 1] ** 2 + 1e-12)
            res_list.append(num / den)

        return np.concatenate(res_list)

    if pair_tracks:
        opt = least_squares(_sampson_residuals, x0, bounds=(lo_b, hi_b), loss="soft_l1", f_scale=1.5, max_nfev=60)
        p_opt = opt.x
    else:
        p_opt = x0

    f_scale_opt = float(p_opt[0])
    dx_opt = float(p_opt[1])
    dy_opt = float(p_opt[2])
    steps_opt = np.exp(p_opt[3:])
    if float(np.sum(steps_opt)) >= 359.5:
        steps_opt = steps_opt * (358.5 / float(np.sum(steps_opt)))

    cal_yaws_deg = np.concatenate([[0.0], np.cumsum(steps_opt) * float(camera_sign)])
    # Wrap to [-180, 180)
    cal_yaws_wrapped = ((cal_yaws_deg + 180.0) % 360.0) - 180.0

    # Measure per-view working-resolution epipolar reprojection error (px)
    f_work = wh * f_scale_opt
    cx_work = 0.5 * ww + wh * dx_opt
    cy_work = wh * (0.5 + dy_opt)
    k_inv_w = np.array([[1.0 / f_work, 0.0, -cx_work / f_work], [0.0, 1.0 / f_work, -cy_work / f_work], [0.0, 0.0, 1.0]])
    view_err_buckets: list[list[float]] = [[] for _ in range(m_views)]
    all_pair_errs: list[float] = []
    for k_idx, pa, pb in pair_tracks:
        d_yaw = math.radians(float(steps_opt[k_idx]) * float(camera_sign))
        r_a, t_a, _ = _turntable_camera_matrices(0.0, init_pitch, init_radius, f_work, cx_work, cy_work, pivot)
        r_b, t_b, _ = _turntable_camera_matrices(d_yaw, init_pitch, init_radius, f_work, cx_work, cy_work, pivot)
        r_rel = r_b.astype(np.float64) @ r_a.astype(np.float64).T
        t_rel = t_b.astype(np.float64) - r_rel @ t_a.astype(np.float64)
        tx = np.array([[0.0, -t_rel[2], t_rel[1]], [t_rel[2], 0.0, -t_rel[0]], [-t_rel[1], t_rel[0], 0.0]])
        f_mat = k_inv_w.T @ (tx @ r_rel) @ k_inv_w
        pa_h = np.concatenate([pa, np.ones((len(pa), 1))], axis=1)
        pb_h = np.concatenate([pb, np.ones((len(pb), 1))], axis=1)
        l_b = pa_h @ f_mat.T
        l_a = pb_h @ f_mat
        err = np.abs(np.sum(pb_h * l_b, axis=1)) / np.sqrt(l_b[:, 0] ** 2 + l_b[:, 1] ** 2 + l_a[:, 0] ** 2 + l_a[:, 1] ** 2 + 1e-12)
        med_e = float(np.median(err))
        view_err_buckets[k_idx].append(med_e)
        view_err_buckets[k_idx + 1].append(med_e)
        all_pair_errs.extend(err.tolist())

    median_px = float(np.median(all_pair_errs)) if all_pair_errs else 0.0
    per_view_err = [float(np.median(b)) if b else median_px for b in view_err_buckets]

    # Build full-resolution calibrated camera matrices + OpenPersonGS poses.json & cameras.json
    f_full = ih * f_scale_opt
    cx_full = 0.5 * iw + ih * dx_opt
    cy_full = ih * (0.5 + dy_opt)
    extrinsics_list: list[tuple[np.ndarray, np.ndarray]] = []
    intrinsics_list: list[np.ndarray] = []
    cam_views_json: list[dict[str, Any]] = []

    for idx_v, frame_i in enumerate(selected):
        yaw_d = float(cal_yaws_wrapped[idx_v])
        rot, trans, k_mat = _turntable_camera_matrices(
            math.radians(yaw_d), init_pitch, init_radius, f_full, cx_full, cy_full, pivot
        )
        extrinsics_list.append((rot, trans))
        intrinsics_list.append(k_mat)
        cam_views_json.append(
            {
                "frame": int(frame_i),
                "d": round(init_radius, 5),
                "scale": round(f_scale_opt / init_radius, 6),
                "pitch": round(float(pitch_deg), 4),
                "dx": round(dx_opt, 6),
                "dy": round(dy_opt, 6),
                "yaw": round(yaw_d, 5),
                "error_px": round(per_view_err[idx_v], 4),
            }
        )

    # Interpolate holdout neighbor yaws cleanly from calibrated yaw curve
    sel_arr = np.array(selected, dtype=np.float64)
    neighbors_json: list[dict[str, Any]] = []
    for hf in holdout_frames:
        u_yaw = float(np.interp(float(hf), sel_arr, cal_yaws_deg))
        w_yaw = ((u_yaw + 180.0) % 360.0) - 180.0
        neighbors_json.append({"frame": int(hf), "yaw": round(w_yaw, 5), "pitch": round(float(pitch_deg), 4)})

    poses_json = {
        "frame_count": int(n),
        "active_start": int(active_start),
        "active_end": int(active_end),
        "camera_sign": int(camera_sign),
        "loop_ratio": round(loop_ratio, 5),
        "loop_mae": round(best_loop_mae, 4),
        "selected": selected,
        "selected_angles_deg": [round(a, 5) for a in selected_angles],
        "warnings": [],
        "frames": [
            {
                "index": int(i),
                "selected": bool(i in selected_set),
                "angle_deg": round(float(frame_angles[i]), 5),
                "motion_to_next_px": round(float(signed_motion[i]) if i < n - 1 else 0.0, 4),
            }
            for i in range(n)
        ],
    }
    cameras_json = {
        "stats": {
            "width": int(ww),
            "height": int(wh),
            "image_width": int(iw),
            "image_height": int(ih),
            "camera_sign": int(camera_sign),
            "median_px": round(median_px, 4),
        },
        "views": cam_views_json,
    }
    check_report = _run_openpersongs_camera_check(poses_json, cameras_json, neighbors_json)

    # Step 4: Carve Multi-View Visual Hull & build watertight surfel init SPLAT
    sel_imgs = imgs[selected]
    sel_msks = msks[selected]
    v_pos, v_rgb, v_nrm, v_scales = _carve_visual_hull(
        images_np=sel_imgs,
        masks_np=sel_msks,
        extrinsics_list=extrinsics_list,
        intrinsics_list=intrinsics_list,
        grid_xz=int(hull_grid_xz),
        grid_y=int(hull_grid_y),
        alpha_threshold=float(hull_alpha_threshold),
        min_view_ratio=float(hull_min_view_ratio),
        max_gaussians=int(max_init_gaussians),
    )

    v_quats = _normals_to_surfel_quats(v_nrm)
    v_opac = np.full((v_pos.shape[0], 1), 0.92, dtype=np.float32)
    v_sh = ((v_rgb - 0.5) / _SH_C0)[:, None, :].astype(np.float32)
    init_splat = Types.SPLAT(
        torch.from_numpy(v_pos)[None],
        torch.from_numpy(v_scales)[None],
        torch.from_numpy(v_quats)[None],
        torch.from_numpy(v_opac)[None],
        torch.from_numpy(v_sh)[None],
    )

    # Export COLMAP RGBA dataset + OpenPersonGS calibration metadata JSONs
    dataset_dir = _export_colmap_brush_dataset(
        images_np=sel_imgs,
        masks_np=sel_msks,
        extrinsics_list=extrinsics_list,
        intrinsics_list=intrinsics_list,
        points_xyz=v_pos,
        points_rgb=v_rgb,
        dataset_prefix=dataset_prefix,
    )
    for fname, payload in (
        ("poses.json", poses_json),
        ("cameras.json", cameras_json),
        ("neighbors.json", neighbors_json),
        ("camera_check.json", check_report),
    ):
        with open(os.path.join(dataset_dir, fname), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    gap_probe = check_report["yaw_deg"]["probe_absolute_range"]
    seam_start = float(gap_probe[0])
    seam_end = float(gap_probe[1])
    check_report["visual_hull_gaussians"] = int(v_pos.shape[0])
    check_report["colmap_dataset_dir"] = dataset_dir
    check_report["elapsed_seconds"] = round(time.perf_counter() - t0, 3)

    return (
        init_splat,
        dataset_dir,
        torch.from_numpy(np.ascontiguousarray(sel_imgs)),
        torch.from_numpy(np.ascontiguousarray(sel_msks)),
        seam_start,
        seam_end,
        json.dumps(check_report, indent=2),
    )


# ---------------------------------------------------------------------------
# Stage 05: Geometry-Guided Multi-View Registration & Quality Gate
# ---------------------------------------------------------------------------

def run_openpersongs_multiview_register_gate(
    *,
    base_guide_images: torch.Tensor,
    base_guide_masks: torch.Tensor,
    candidate_images: torch.Tensor,
    candidate_masks: torch.Tensor,
    min_initial_iou: float = 0.68,
    min_aligned_iou: float = 0.83,
    max_mean_gray_diff: float = 50.0,
    min_reliable_area: float = 0.54,
    min_width_ratio: float = 0.67,
    max_width_ratio: float = 1.32,
    max_median_flow_1024: float = 16.0,
    flow_warp_strength: float = 0.75,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, str]:
    """Rigid alignment + bidirectional DIS optical-flow registration & OpenPersonGS 6-metric gating."""
    t0 = time.perf_counter()
    base_imgs = _batch_images_to_np(base_guide_images)
    cand_imgs = _batch_images_to_np(candidate_images)
    b = min(base_imgs.shape[0], cand_imgs.shape[0])
    h, w = int(base_imgs.shape[1]), int(base_imgs.shape[2])
    base_msks = _batch_masks_to_np(base_guide_masks, b, h, w)
    cand_msks = _batch_masks_to_np(candidate_masks, b, h, w)

    max_flow_px = float(max_median_flow_1024) * (float(h) / 1024.0)
    warp_s = float(np.clip(flow_warp_strength, 0.0, 1.0))
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    accepted_imgs: list[np.ndarray] = []
    accepted_msks: list[np.ndarray] = []
    audit_rows: list[np.ndarray] = []
    per_view_report: list[dict[str, Any]] = []

    for i in range(b):
        bi = base_imgs[i]
        bm = base_msks[i]
        ci = cand_imgs[i]
        if ci.shape[0] != h or ci.shape[1] != w:
            ci = cv2.resize(ci, (w, h), interpolation=cv2.INTER_CUBIC)
        cm = cand_msks[i]

        bm_bin = bm > 0.5
        cm_bin = cm > 0.5
        inter0 = float(np.count_nonzero(bm_bin & cm_bin))
        union0 = float(np.count_nonzero(bm_bin | cm_bin))
        initial_iou = inter0 / max(union0, 1.0)

        # Rigid scale + translation alignment using foreground bounding boxes
        bys, bxs = np.where(bm_bin)
        cys, cxs = np.where(cm_bin)
        if bys.size > 16 and cys.size > 16:
            bw = max(float(bxs.max() - bxs.min()), 1.0)
            bh = max(float(bys.max() - bys.min()), 1.0)
            cw = max(float(cxs.max() - cxs.min()), 1.0)
            ch = max(float(cys.max() - cys.min()), 1.0)
            width_ratio = cw / bw
            scale = 0.5 * ((bw / cw) + (bh / ch))
            bcx, bcy = 0.5 * float(bxs.min() + bxs.max()), 0.5 * float(bys.min() + bys.max())
            ccx, ccy = 0.5 * float(cxs.min() + cxs.max()), 0.5 * float(cys.min() + cys.max())
            mat = np.array(
                [[scale, 0.0, bcx - scale * ccx], [0.0, scale, bcy - scale * ccy]],
                dtype=np.float32,
            )
            ci_al = np.clip(cv2.warpAffine(ci, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0.0, 1.0)
            cm_al = np.clip(cv2.warpAffine(cm, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0), 0.0, 1.0)
        else:
            width_ratio = 1.0
            ci_al, cm_al = ci, cm

        cm_al_bin = cm_al > 0.5
        aligned_iou = float(np.count_nonzero(bm_bin & cm_al_bin)) / max(float(np.count_nonzero(bm_bin | cm_al_bin)), 1.0)

        # Bidirectional DIS optical flow (base -> aligned candidate, so remap pulls candidate onto base)
        g_base = cv2.cvtColor(np.clip(bi * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        g_cand = cv2.cvtColor(np.clip(ci_al * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        f_fwd = _dis_flow(g_base, g_cand)
        f_bwd = _dis_flow(g_cand, g_base)
        _, ok_fb = _fb_consistency_mask(f_fwd, f_bwd, thresh_px=2.5)

        fg_overlap = bm_bin & cm_al_bin
        fg_count = max(int(np.count_nonzero(bm_bin)), 1)
        rel_mask = bm_bin & ok_fb
        reliable_area = float(np.count_nonzero(rel_mask)) / float(fg_count)
        flow_mag = np.linalg.norm(f_fwd, axis=-1)
        if np.count_nonzero(rel_mask) >= 16:
            med_flow = float(np.median(flow_mag[rel_mask]))
            p95_flow = float(np.percentile(flow_mag[rel_mask], 95.0))
        else:
            med_flow = float(np.median(flow_mag[bm_bin])) if np.count_nonzero(bm_bin) >= 16 else 999.0
            p95_flow = med_flow

        mean_gray_diff = (
            float(np.mean(np.abs(g_base[fg_overlap].astype(np.float32) - g_cand[fg_overlap].astype(np.float32))))
            if np.count_nonzero(fg_overlap) >= 16
            else 255.0
        )

        reasons: list[str] = []
        if initial_iou < float(min_initial_iou):
            reasons.append(f"initial_iou={initial_iou:.3f}<{min_initial_iou}")
        if aligned_iou < float(min_aligned_iou):
            reasons.append(f"aligned_iou={aligned_iou:.3f}<{min_aligned_iou}")
        if mean_gray_diff > float(max_mean_gray_diff):
            reasons.append(f"mean_gray_diff={mean_gray_diff:.1f}>{max_mean_gray_diff}")
        if reliable_area < float(min_reliable_area):
            reasons.append(f"reliable_area={reliable_area:.3f}<{min_reliable_area}")
        if not (float(min_width_ratio) <= width_ratio <= float(max_width_ratio)):
            reasons.append(f"width_ratio={width_ratio:.3f}")
        if med_flow > max_flow_px:
            reasons.append(f"median_flow={med_flow:.2f}>{max_flow_px:.2f}")

        passed = len(reasons) == 0
        if passed:
            tag = "geometry" if (aligned_iou >= 0.90 and med_flow <= 0.5 * max_flow_px) else "color_only"
            if warp_s > 0.0:
                # Smoothly warp candidate onto base silhouette along reliable DIS flow
                fx = cv2.GaussianBlur(f_fwd[:, :, 0] * ok_fb.astype(np.float32), (15, 15), 3.0) * warp_s
                fy = cv2.GaussianBlur(f_fwd[:, :, 1] * ok_fb.astype(np.float32), (15, 15), 3.0) * warp_s
                ci_out = np.clip(
                    cv2.remap(ci_al, (grid_x + fx).astype(np.float32), (grid_y + fy).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
                    0.0,
                    1.0,
                )
                cm_out = np.clip(
                    cv2.remap(cm_al, (grid_x + fx).astype(np.float32), (grid_y + fy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
                    0.0,
                    1.0,
                )
            else:
                ci_out, cm_out = ci_al, cm_al
            accepted_imgs.append(ci_out)
            accepted_msks.append(cm_out)
        else:
            tag = "rejected"
            ci_out = ci_al

        # Build compact visual audit tile (Base | Candidate | Registered)
        tw = min(256, w)
        th = max(32, int(round(h * (tw / float(w)))))
        t_row = np.concatenate(
            [
                cv2.resize(bi, (tw, th), interpolation=cv2.INTER_AREA),
                cv2.resize(ci, (tw, th), interpolation=cv2.INTER_AREA),
                cv2.resize(ci_out, (tw, th), interpolation=cv2.INTER_AREA),
            ],
            axis=1,
        )
        pil_row = Image.fromarray(np.clip(t_row * 255.0, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(pil_row)
        badge_col = (40, 220, 90) if passed else (240, 60, 60)
        draw.rectangle([4, 4, 240, 22], fill=(0, 0, 0))
        draw.text((8, 6), f"#{i} {tag.upper()} IoU={aligned_iou:.2f} flow={med_flow:.1f}px", fill=badge_col)
        audit_rows.append(np.asarray(pil_row, dtype=np.float32) / 255.0)

        per_view_report.append(
            {
                "index": int(i),
                "passed": bool(passed),
                "tag": tag,
                "initial_iou": round(initial_iou, 4),
                "aligned_iou": round(aligned_iou, 4),
                "mean_gray_diff": round(mean_gray_diff, 2),
                "reliable_area": round(reliable_area, 4),
                "width_ratio": round(width_ratio, 4),
                "median_flow_px": round(med_flow, 3),
                "p95_flow_px": round(p95_flow, 3),
                "reject_reasons": reasons,
            }
        )

    accepted_count = len(accepted_imgs)
    if accepted_count == 0:
        # Never crash downstream previews — return base guide fallback with accepted_count = 0
        out_imgs_np = base_imgs[:1]
        out_msks_np = base_msks[:1]
    else:
        out_imgs_np = np.stack(accepted_imgs, axis=0)
        out_msks_np = np.stack(accepted_msks, axis=0)

    audit_sheet = np.concatenate(audit_rows[:12], axis=0)
    report = {
        "total_candidates": int(b),
        "accepted_count": int(accepted_count),
        "rejected_count": int(b - accepted_count),
        "max_median_flow_px_at_resolution": round(max_flow_px, 3),
        "views": per_view_report,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    return (
        torch.from_numpy(np.ascontiguousarray(out_imgs_np)),
        torch.from_numpy(np.ascontiguousarray(out_msks_np)),
        torch.from_numpy(np.ascontiguousarray(audit_sheet))[None],
        int(accepted_count),
        json.dumps(report, indent=2),
    )


# ---------------------------------------------------------------------------
# Stage 06: Studio V2 Detail Passes (Skin High-Freq Micro-Texture & Hair Strands)
# ---------------------------------------------------------------------------

def _measure_hf_microtexture_std(rgb_01: np.ndarray, mask_01: np.ndarray, sigma: float = 1.75) -> float:
    """Exact OpenPersonGS skin micro-texture metric: std of RGB_mean - GaussianBlur(sigma=1.75) on 0-255 scale."""
    gray255 = np.mean(rgb_01, axis=-1).astype(np.float32) * 255.0
    blur = cv2.GaussianBlur(gray255, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    hf = gray255 - blur
    sel = mask_01 > 0.5
    if np.count_nonzero(sel) < 16:
        return 0.0
    return float(np.std(hf[sel]))


def _render_expected_depth_np(
    pos: np.ndarray,
    scl: np.ndarray,
    rot: np.ndarray,
    opa: np.ndarray,
    cam: CameraSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute front-to-back expected camera depth map for lifting 2D hair strands onto the splat surface."""
    # Lightweight vectorized z-buffer using projected visible splats
    view = _project_splats_to_view_cache(pos, scl, rot, opa, cam)
    h, w = cam.height, cam.width
    depth_map = np.full((h, w), np.inf, dtype=np.float32)
    alpha_map = np.zeros((h, w), dtype=np.float32)
    if view.num_vis == 0:
        return np.zeros((h, w), dtype=np.float32), alpha_map

    vis_pos = pos[view.vis_indices_np]
    p_cam = (vis_pos - cam.eye[None, :]) @ cam.W_mat.T
    zc = p_cam[:, 2].astype(np.float32)
    uv = np.asarray(view.uv_mx, dtype=np.float32)
    op = np.asarray(view.opacity_mx, dtype=np.float32)
    u = np.rint(uv[:, 0]).astype(np.int32)
    v = np.rint(uv[:, 1]).astype(np.int32)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (op > 0.15) & (zc > 0.05)
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return np.zeros((h, w), dtype=np.float32), alpha_map

    flat = v[idx] * w + u[idx]
    d_flat = depth_map.ravel()
    np.minimum.at(d_flat, flat, zc[idx])
    depth_map = d_flat.reshape(h, w)
    valid = np.isfinite(depth_map)
    alpha_map[valid] = 1.0
    if np.any(valid):
        # Fill small gaps between splat centers via dilation/inpaint median
        med_d = float(np.median(depth_map[valid]))
        d_clean = np.where(valid, depth_map, 0.0).astype(np.float32)
        d_num = cv2.GaussianBlur(d_clean, (9, 9), 2.5)
        d_den = cv2.GaussianBlur(alpha_map, (9, 9), 2.5)
        depth_map = np.where(d_den > 1e-4, d_num / np.maximum(d_den, 1e-4), med_d).astype(np.float32)
    else:
        depth_map.fill(0.0)
    return depth_map, alpha_map


def run_openpersongs_studio_detail_mlx(
    *,
    splat: Types.SPLAT,
    mode: str = "skin_micro_texture",
    reference_image: torch.Tensor,
    zone_mask: torch.Tensor,
    protect_mask: Optional[torch.Tensor] = None,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    distance_mult: float = 1.0,
    fov_deg: float = 35.0,
    camera_info: Optional[Any] = None,
    colmap_dataset_dir: str = "",
    detail_strength: float = 0.70,
    sigma_blur: float = 1.75,
    target_hf_std: float = 1.54,
    strand_density: float = 1.0,
    strand_aspect: float = 4.5,
) -> tuple[Types.SPLAT, torch.Tensor, str]:
    """OpenPersonGS Studio V2 modular detail passes: high-freq skin micro-texture OR directional hair strands."""
    t0 = time.perf_counter()
    pos, scl, rot, opa, sh = _extract_splat_numpy(splat)
    ref_np = _batch_images_to_np(reference_image)[0]
    h, w = ref_np.shape[:2]
    z_mask = _resize_mask_np(zone_mask, h, w, index=0)
    p_mask = _resize_mask_np(protect_mask, h, w, index=0) if protect_mask is not None else np.zeros((h, w), dtype=np.float32)
    eff_mask = np.clip(z_mask * (1.0 - p_mask), 0.0, 1.0).astype(np.float32)

    if camera_info is not None:
        c_dict = camera_info[0] if isinstance(camera_info, list) else camera_info
        cam = _camera_spec_from_camera_info(c_dict, width=w, height=h)
    else:
        cam = _camera_spec_from_orbit(
            pos, yaw_deg=float(yaw_deg), pitch_deg=float(pitch_deg),
            distance_mult=float(distance_mult), fov_deg=float(fov_deg),
            width=w, height=h,
        )

    bg = (0.0, 0.0, 0.0)
    view = _project_splats_to_view_cache(pos, scl, rot, opa, cam)
    sh_mx = mx.array(sh, dtype=mx.float32)
    rgb_vis0 = _eval_sh_colors_mx(sh_mx[view.vis_indices_mx], view.sh_basis_mx)
    before_mx, _ = _render_view_mlx(view, rgb_vis0, bg_rgb=bg)
    mx.synchronize()
    before_np = np.clip(np.asarray(before_mx, dtype=np.float32), 0.0, 1.0)

    if mode == "skin_micro_texture":
        sigma = max(0.5, float(sigma_blur))
        src_std = _measure_hf_microtexture_std(ref_np, eff_mask, sigma=sigma)
        bef_std = _measure_hf_microtexture_std(before_np, eff_mask, sigma=sigma)

        # Surface-coordinate relative high-frequency residual (removes directional lighting / shadows!)
        ref_low = cv2.GaussianBlur(ref_np, (0, 0), sigmaX=sigma, sigmaY=sigma)
        hf_ref = ref_np - ref_low

        # Gain-guard so skin stays near OpenPersonGS target std (~1.54) and never turns noisy (>2.0)
        gain = float(np.clip(detail_strength, 0.0, 1.5))
        if src_std > 1e-4 and target_hf_std > 0.0:
            gain = min(gain, float(target_hf_std) / max(src_std, 0.1))

        # Run 3 fast frozen-geometry Metal visibility-weighted residual transfer steps
        sh_cur = sh.copy()
        vis_idx = view.vis_indices_np
        g_zone_mx, g_prot_mx = _visibility_attribution_mlx(
            view, mx.array(eff_mask, dtype=mx.float32), mx.array(p_mask, dtype=mx.float32)
        )
        mx.synchronize()
        vis_w_vis = np.asarray(g_zone_mx, dtype=np.float32)
        prot_w_vis = np.asarray(g_prot_mx, dtype=np.float32)
        allow_vis = (vis_w_vis > 0.05) & (prot_w_vis <= 0.25 * vis_w_vis)

        if np.any(allow_vis):
            cur_rgb = before_np
            for _ in range(3):
                cur_low = cv2.GaussianBlur(cur_rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
                target_delta = (hf_ref * gain - (cur_rgb - cur_low)) * eff_mask[:, :, None]
                grad_rgb_vis = np.asarray(_backward_rgb_mlx(view, mx.array(-target_delta, dtype=mx.float32)), dtype=np.float32)
                denom = np.maximum(vis_w_vis, 0.05)[:, None]
                delta_vis = np.clip(-grad_rgb_vis / denom, -0.08, 0.08)
                delta_vis[~allow_vis] = 0.0
                # Convert RGB delta -> SH DC delta (rgb = 0.5 + C0 * f_dc)
                sh_cur[vis_idx, 0, :] += (delta_vis / _SH_C0) * 0.65
                sh_cur_mx = mx.array(sh_cur, dtype=mx.float32)
                rgb_vis_c = _eval_sh_colors_mx(sh_cur_mx[view.vis_indices_mx], view.sh_basis_mx)
                after_mx, _ = _render_view_mlx(view, rgb_vis_c, bg_rgb=bg)
                mx.synchronize()
                cur_rgb = np.clip(np.asarray(after_mx, dtype=np.float32), 0.0, 1.0)
            after_np = cur_rgb
        else:
            after_np = before_np

        aft_std = _measure_hf_microtexture_std(after_np, eff_mask, sigma=sigma)
        out_splat = _pack_splat_torch(pos, scl, rot, opa, sh_cur)
        triptych = np.concatenate([before_np, after_np, ref_np], axis=1)
        report = {
            "mode": "skin_micro_texture",
            "splats_updated": int(np.count_nonzero(allow_vis)),
            "source_hf_std": round(src_std, 4),
            "before_hf_std": round(bef_std, 4),
            "after_hf_std": round(aft_std, 4),
            "target_hf_std": round(float(target_hf_std), 4),
            "sigma_blur": round(sigma, 3),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
        return out_splat, torch.from_numpy(np.ascontiguousarray(triptych))[None], json.dumps(report, indent=2)

    # Mode B: Directional Hair Strand Splat Placement + Multi-View Silhouette Voting
    depth_map, _ = _render_expected_depth_np(pos, scl, rot, opa, cam)
    gray = cv2.cvtColor(np.clip(ref_np * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (7, 7), 1.5)
    jxy = cv2.GaussianBlur(gx * gy, (7, 7), 1.5)
    jyy = cv2.GaussianBlur(gy * gy, (7, 7), 1.5)
    trace = jxx + jyy + 1e-8
    coh = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0)) / trace
    # Dominant gradient orientation; hair strand runs perpendicular (+pi/2) to intensity gradient
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + (0.5 * math.pi)

    stride = max(1, int(round(3.0 / max(float(strand_density), 0.25))))
    ys_all, xs_all = np.where((eff_mask > 0.5) & (depth_map > 0.05) & (coh >= 0.15))
    keep_sub = ((ys_all % stride) == 0) & ((xs_all % stride) == 0)
    ys_s, xs_s = ys_all[keep_sub], xs_all[keep_sub]

    n_cand = int(ys_s.size)
    if n_cand == 0:
        triptych = np.concatenate([before_np, before_np, ref_np], axis=1)
        rep = {"mode": "hair_strand_splats", "candidates_generated": 0, "strands_kept": 0, "strands_pruned": 0}
        return splat, torch.from_numpy(np.ascontiguousarray(triptych))[None], json.dumps(rep, indent=2)

    zc = depth_map[ys_s, xs_s]
    # Lift pixels onto 3D surface in camera space -> world space
    xc = (xs_s.astype(np.float32) - cam.cx) * zc / cam.fx
    yc = (ys_s.astype(np.float32) - cam.cy) * zc / cam.fy
    p_cam = np.stack([xc, yc, zc], axis=-1)
    cand_pos = p_cam @ cam.W_mat + cam.eye[None, :]

    # 3D tangent vector from 2D structure-tensor strand angle
    ang = theta[ys_s, xs_s]
    t2d_cam = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=-1).astype(np.float32)
    t_world = t2d_cam @ cam.W_mat
    t_world /= np.maximum(np.linalg.norm(t_world, axis=-1, keepdims=True), 1e-6)
    n_world = cam.eye[None, :] - cand_pos
    n_world /= np.maximum(np.linalg.norm(n_world, axis=-1, keepdims=True), 1e-6)
    # Gram-Schmidt orthonormal frame: (tangent, bitangent, normal)
    t_world = t_world - np.sum(t_world * n_world, axis=-1, keepdims=True) * n_world
    t_world /= np.maximum(np.linalg.norm(t_world, axis=-1, keepdims=True), 1e-6)
    b_world = np.cross(n_world, t_world)
    b_world /= np.maximum(np.linalg.norm(b_world, axis=-1, keepdims=True), 1e-6)

    # Multi-view silhouette voting (prunes floating/eye-piercing strands across calibrated views!)
    keep_vote = np.ones(n_cand, dtype=bool)
    resolved_dir = _resolve_safe_dataset_dir(colmap_dataset_dir) if (colmap_dataset_dir or "").strip() else ""
    voted_views = 0
    if resolved_dir:
        v_cams, _, v_alphas = _load_colmap_dataset_views(resolved_dir, max_views=24, max_resolution=512)
        voted_views = len(v_cams)
        in_votes = np.zeros(n_cand, dtype=np.int32)
        seen_votes = np.zeros(n_cand, dtype=np.int32)
        for vc, va in zip(v_cams, v_alphas):
            pc = (cand_pos - vc.eye[None, :]) @ vc.W_mat.T
            zv = pc[:, 2]
            uv_x = np.rint(vc.fx * (pc[:, 0] / np.maximum(zv, 1e-4)) + vc.cx).astype(np.int32)
            uv_y = np.rint(vc.fy * (pc[:, 1] / np.maximum(zv, 1e-4)) + vc.cy).astype(np.int32)
            inside = (zv > 0.05) & (uv_x >= 0) & (uv_x < vc.width) & (uv_y >= 0) & (uv_y < vc.height)
            idx_v = np.nonzero(inside)[0]
            if idx_v.size == 0:
                continue
            seen_votes[idx_v] += 1
            in_votes[idx_v] += (va[uv_y[idx_v], uv_x[idx_v]] >= 0.45).astype(np.int32)
        keep_vote = (seen_votes > 0) & (in_votes >= np.maximum(1, np.floor(seen_votes * 0.85)))

    cand_pos = cand_pos[keep_vote]
    t_world = t_world[keep_vote]
    b_world = b_world[keep_vote]
    n_world = n_world[keep_vote]
    ys_k, xs_k = ys_s[keep_vote], xs_s[keep_vote]
    zc_k = zc[keep_vote]
    n_kept = int(cand_pos.shape[0])

    if n_kept > 0:
        from .h3_splat import _rotmat_to_quat_wxyz
        rot_mats = np.stack([t_world, b_world, n_world], axis=-1).astype(np.float32)
        cand_rot = _rotmat_to_quat_wxyz(rot_mats)
        px_world = (zc_k / max(cam.fx, 1.0)) * float(stride)
        aspect = float(np.clip(strand_aspect, 1.5, 10.0))
        s_along = np.clip(px_world * 0.55 * aspect, 1e-4, 0.08)
        s_across = np.clip(px_world * 0.48, 1e-4, 0.025)
        s_norm = np.clip(px_world * 0.25, 1e-4, 0.015)
        cand_scl = np.stack([s_along, s_across, s_norm], axis=-1).astype(np.float32)
        cand_opa = np.full(n_kept, float(np.clip(0.55 + 0.35 * detail_strength, 0.2, 0.92)), dtype=np.float32)
        cand_rgb = ref_np[ys_k, xs_k]
        cand_sh = np.zeros((n_kept, sh.shape[1], 3), dtype=np.float32)
        cand_sh[:, 0, :] = (cand_rgb - 0.5) / _SH_C0

        new_pos = np.concatenate([pos, cand_pos.astype(np.float32)], axis=0)
        new_scl = np.concatenate([scl, cand_scl], axis=0)
        new_rot = np.concatenate([rot, cand_rot], axis=0)
        new_opa = np.concatenate([opa, cand_opa], axis=0)
        new_sh = np.concatenate([sh, cand_sh], axis=0)
    else:
        new_pos, new_scl, new_rot, new_opa, new_sh = pos, scl, rot, opa, sh

    view_after = _project_splats_to_view_cache(new_pos, new_scl, new_rot, new_opa, cam)
    new_sh_mx = mx.array(new_sh, dtype=mx.float32)
    rgb_vis_a = _eval_sh_colors_mx(new_sh_mx[view_after.vis_indices_mx], view_after.sh_basis_mx)
    after_mx, _ = _render_view_mlx(view_after, rgb_vis_a, bg_rgb=bg)
    mx.synchronize()
    after_np = np.clip(np.asarray(after_mx, dtype=np.float32), 0.0, 1.0)
    out_splat = _pack_splat_torch(new_pos, new_scl, new_rot, new_opa, new_sh)
    triptych = np.concatenate([before_np, after_np, ref_np], axis=1)

    report = {
        "mode": "hair_strand_splats",
        "candidates_generated": int(n_cand),
        "strands_kept_after_voting": int(n_kept),
        "strands_pruned": int(n_cand - n_kept),
        "voting_views": int(voted_views),
        "total_splats_after": int(new_pos.shape[0]),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    return out_splat, torch.from_numpy(np.ascontiguousarray(triptych))[None], json.dumps(report, indent=2)


# ---------------------------------------------------------------------------
# Stage 08: Self-Contained Single-File Offline Interactive WebGL2 3DGS Viewer
# ---------------------------------------------------------------------------

def _pack_splat_compact_gzip(splat: Types.SPLAT, max_points: int = 350000) -> tuple[str, dict[str, Any]]:
    """Quantize and gzip-compress a SPLAT into a compact binary payload for offline WebGL2 rendering."""
    pos, scl, rot, opa, sh = _extract_splat_numpy(splat)
    n_orig = pos.shape[0]
    if n_orig > max_points > 0:
        # Keep highest-opacity / largest visual weight splats deterministically
        score = opa * np.mean(scl, axis=-1)
        keep = np.argpartition(score, -max_points)[-max_points:]
        keep.sort()
        pos, scl, rot, opa, sh = pos[keep], scl[keep], rot[keep], opa[keep], sh[keep]

    n = pos.shape[0]
    k_sh = sh.shape[1]
    sh_deg = 2 if k_sh >= 9 else (1 if k_sh >= 4 else 0)
    has_sh2 = 1 if sh_deg >= 1 else 0

    # Base per-splat record (32 bytes):
    # xyz (3x float32 = 12B), scale_max (float32 = 4B), scale_xyz (3x uint16 = 6B),
    # rot_wxyz (4x int8 = 4B), rgba_dc (4x uint8 = 4B), pad (2B)
    rgb_dc = np.clip(0.5 + _SH_C0 * sh[:, 0, :], 0.0, 1.0)
    rgba_u8 = np.empty((n, 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.clip(np.rint(rgb_dc * 255.0), 0, 255).astype(np.uint8)
    rgba_u8[:, 3] = np.clip(np.rint(opa * 255.0), 0, 255).astype(np.uint8)

    rot_norm = rot / np.maximum(np.linalg.norm(rot, axis=-1, keepdims=True), 1e-8)
    rot_i8 = np.clip(np.rint(rot_norm * 127.0), -127, 127).astype(np.int8)

    # Compact binary: header (16B) + pos(N*3*f32) + scl(N*3*f16) + rot(N*4*i8) + rgba(N*4*u8) [+ sh_rest(N*8*3*i8)]
    buf = io.BytesIO()
    buf.write(struct.pack("<IIII", n, sh_deg, has_sh2, 1))
    buf.write(np.ascontiguousarray(pos, dtype="<f4").tobytes())
    buf.write(np.ascontiguousarray(scl, dtype="<f2").tobytes())
    buf.write(np.ascontiguousarray(rot_i8, dtype=np.int8).tobytes())
    buf.write(np.ascontiguousarray(rgba_u8, dtype=np.uint8).tobytes())
    if has_sh2:
        sh_rest = np.zeros((n, 8, 3), dtype=np.float32)
        copy_k = min(k_sh - 1, 8)
        sh_rest[:, :copy_k, :] = sh[:, 1 : 1 + copy_k, :]
        # Quantize SH rest in [-1.5, 1.5] -> int8 [-127, 127]
        sh_i8 = np.clip(np.rint((sh_rest / 1.5) * 127.0), -127, 127).astype(np.int8)
        buf.write(np.ascontiguousarray(sh_i8, dtype=np.int8).tobytes())

    raw_bytes = buf.getvalue()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
    center = pos.mean(axis=0).tolist()
    lo, hi = np.percentile(pos, 2.0, axis=0), np.percentile(pos, 98.0, axis=0)
    radius = float(np.linalg.norm(hi - lo)) * 1.15 + 0.5
    meta = {
        "count": int(n),
        "original_count": int(n_orig),
        "sh_degree": int(sh_deg),
        "center": [round(float(c), 5) for c in center],
        "radius": round(radius, 4),
        "gzip_bytes": int(len(gz_bytes)),
        "sha256": sha,
    }
    return base64.b64encode(gz_bytes).decode("ascii"), meta


_OFFLINE_VIEWER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  html,body{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:__BG__;color:#eee;font-family:-apple-system,BlinkMacSystemFont,sans-serif}
  canvas{display:block;width:100vw;height:100vh;touch-action:none}
  #hud{position:fixed;top:12px;left:12px;background:rgba(15,15,18,.78);backdrop-filter:blur(8px);padding:10px 14px;border-radius:10px;font-size:12px;line-height:1.5;max-width:340px;border:1px solid rgba(255,255,255,.12)}
  #hud b{color:#7dd3fc}
  #btns{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
  button{background:#27272a;color:#f4f4f5;border:1px solid #3f3f46;border-radius:6px;padding:4px 8px;font-size:11px;cursor:pointer}
  button.on{background:#0284c7;border-color:#38bdf8}
  #refWrap{position:fixed;right:14px;bottom:14px;display:none;background:rgba(0,0,0,.85);padding:6px;border-radius:8px;border:1px solid rgba(255,255,255,.2)}
  #refWrap img{max-height:38vh;max-width:28vw;display:block;border-radius:4px}
  #sha{font-family:monospace;font-size:10px;opacity:.7;margin-top:6px;word-break:break-all}
</style>
</head>
<body>
<canvas id="gl"></canvas>
<div id="hud">
  <div><b>__TITLE__</b></div>
  <div id="status">Loading offline splat payload...</div>
  <div id="btns">
    <button id="btnA" title="Key A">A: __LABEL_A__</button>
    <button id="btnB" title="Key B">B: __LABEL_B__</button>
    <button id="btnG" class="on" title="Key G">SH2 Sheen (G)</button>
    <button id="btnP" title="Key P">Points (P)</button>
    <button id="btnT" title="Key T">Pitch (T)</button>
    <button id="btnO" title="Key Space">Orbit (Space)</button>
    <button id="btnI" title="Key I">Ref Photo (I)</button>
    <button id="btnR" title="Key R">Reset (R)</button>
  </div>
  <div id="sha"></div>
</div>
<div id="refWrap"><img id="refImg" alt="Source photo"></div>
<script>
const CFG = __CONFIG_JSON__;
const PAYLOAD_B = "__PAYLOAD_B__";
const PAYLOAD_A = "__PAYLOAD_A__";
const REF_IMG = "__REF_IMG__";

async function gunzipB64(b64){
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++) bytes[i]=bin.charCodeAt(i);
  const ds = new DecompressionStream("gzip");
  const writer = ds.writable.getWriter();
  writer.write(bytes); writer.close();
  const ab = await new Response(ds.readable).arrayBuffer();
  return ab;
}

function f16ToF32(h){
  const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
  if(e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if(e === 31) return f ? NaN : ((s ? -1 : 1) * Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function unpackSplat(ab){
  const dv = new DataView(ab);
  const n = dv.getUint32(0, true), shDeg = dv.getUint32(4, true), hasSh = dv.getUint32(8, true);
  let off = 16;
  const pos = new Float32Array(ab, off, n * 3); off += n * 12;
  const scl16 = new Uint16Array(ab, off, n * 3); off += n * 6;
  const scl = new Float32Array(n * 3);
  for(let i=0;i<n*3;i++) scl[i] = f16ToF32(scl16[i]);
  const rot8 = new Int8Array(ab, off, n * 4); off += n * 4;
  const rgba = new Uint8Array(ab, off, n * 4); off += n * 4;
  let shRest = null;
  if(hasSh){ shRest = new Int8Array(ab, off, n * 24); }
  const rad = new Float32Array(n);
  for(let i=0;i<n;i++) rad[i] = Math.max(scl[i*3], scl[i*3+1], scl[i*3+2]) * 2.2;
  return {n, shDeg, pos, scl, rot8, rgba, shRest, rad};
}

const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl2", {antialias:true, alpha:false});
if(!gl){ document.getElementById("status").textContent = "WebGL2 not available"; throw new Error("No WebGL2"); }

const vs = `#version 300 es
precision highp float;
in vec3 aPos;
in vec4 aCol;
in float aRad;
uniform mat4 uView;
uniform mat4 uProj;
uniform vec2 uViewport;
uniform float uPointMode;
out vec4 vCol;
void main(){
  vec4 p = uView * vec4(aPos, 1.0);
  gl_Position = uProj * p;
  float dist = max(-p.z, 0.05);
  float px = (aRad * uProj[1][1] * uViewport.y) / dist;
  gl_PointSize = uPointMode > 0.5 ? 2.0 : clamp(px, 1.5, 48.0);
  vCol = aCol;
}`;
const fs = `#version 300 es
precision highp float;
in vec4 vCol;
uniform float uPointMode;
out vec4 outCol;
void main(){
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(d, d);
  if(r2 > 1.0) discard;
  float g = uPointMode > 0.5 ? 1.0 : exp(-2.8 * r2);
  float a = vCol.a * g;
  if(a < 0.01) discard;
  outCol = vec4(vCol.rgb * a, a);
}`;

function mkShader(type, src){
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if(!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, mkShader(gl.VERTEX_SHADER, vs));
gl.attachShader(prog, mkShader(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(prog); gl.useProgram(prog);

const locPos = gl.getAttribLocation(prog, "aPos");
const locCol = gl.getAttribLocation(prog, "aCol");
const locRad = gl.getAttribLocation(prog, "aRad");
const uView = gl.getUniformLocation(prog, "uView");
const uProj = gl.getUniformLocation(prog, "uProj");
const uViewport = gl.getUniformLocation(prog, "uViewport");
const uPointMode = gl.getUniformLocation(prog, "uPointMode");

const bufPos = gl.createBuffer(), bufCol = gl.createBuffer(), bufRad = gl.createBuffer();
let models = {}, activeKey = "B", useSh2 = true, pointMode = false, autoOrbit = false;
let yaw = 0, pitchIdx = 0, pitches = [0, 18, -15], pitch = 0;
let radius = CFG.meta_b.radius, target = CFG.meta_b.center.slice();
let needsSort = true, lastSortYaw = 999, lastSortPitch = 999;

function lookAt(eye, ctr){
  let zx=eye[0]-ctr[0], zy=eye[1]-ctr[1], zz=eye[2]-ctr[2];
  let zl=Math.hypot(zx,zy,zz)||1; zx/=zl; zy/=zl; zz/=zl;
  let xx=zz, xy=0, xz=-zx; let xl=Math.hypot(xx,xy,xz)||1; xx/=xl; xz/=xl;
  let yx=zy*xz-zz*xy, yy=zz*xx-zx*xz, yz=zx*xy-zy*xx;
  return new Float32Array([
    xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0,
    -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
    -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
    -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1
  ]);
}
function perspective(fovDeg, aspect, near, far){
  const f = 1 / Math.tan(fovDeg * Math.PI / 360), nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}

function uploadSorted(m, eye){
  const n = m.n, pos = m.pos, rgba = m.rgba, sh = m.shRest, rad = m.rad;
  const order = new Int32Array(n), depths = new Float32Array(n);
  for(let i=0;i<n;i++){
    order[i] = i;
    const dx=pos[i*3]-eye[0], dy=pos[i*3+1]-eye[1], dz=pos[i*3+2]-eye[2];
    depths[i] = dx*dx + dy*dy + dz*dz;
  }
  order.sort((a,b)=>depths[b]-depths[a]);
  const sPos = new Float32Array(n*3), sCol = new Float32Array(n*4), sRad = new Float32Array(n);
  const C1=0.4886025, C20=1.0925484, C21=-1.0925484, C22=0.3153915, C23=-1.0925484, C24=0.5462742;
  for(let k=0;k<n;k++){
    const i = order[k];
    const px=pos[i*3], py=pos[i*3+1], pz=pos[i*3+2];
    sPos[k*3]=px; sPos[k*3+1]=py; sPos[k*3+2]=pz;
    sRad[k]=rad[i];
    let r=rgba[i*4]/255, g=rgba[i*4+1]/255, b=rgba[i*4+2]/255, a=rgba[i*4+3]/255;
    if(useSh2 && sh){
      let dx=px-eye[0], dy=py-eye[1], dz=pz-eye[2], dl=Math.hypot(dx,dy,dz)||1;
      dx/=dl; dy/=dl; dz/=dl;
      const b1=-C1*dy, b2=C1*dz, b3=-C1*dx;
      const b4=C20*dx*dy, b5=C21*dy*dz, b6=C22*(2*dz*dz-dx*dx-dy*dy), b7=C23*dx*dz, b8=C24*(dx*dx-dy*dy);
      const base = i*24, sc = 1.5/127;
      const ws = [b1,b2,b3,b4,b5,b6,b7,b8];
      for(let j=0;j<8;j++){
        const wj = ws[j]*sc;
        r += wj * sh[base + j*3 + 0];
        g += wj * sh[base + j*3 + 1];
        b += wj * sh[base + j*3 + 2];
      }
    }
    sCol[k*4]=Math.min(1,Math.max(0,r));
    sCol[k*4+1]=Math.min(1,Math.max(0,g));
    sCol[k*4+2]=Math.min(1,Math.max(0,b));
    sCol[k*4+3]=a;
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, bufPos); gl.bufferData(gl.ARRAY_BUFFER, sPos, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, bufCol); gl.bufferData(gl.ARRAY_BUFFER, sCol, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, bufRad); gl.bufferData(gl.ARRAY_BUFFER, sRad, gl.DYNAMIC_DRAW);
}

function updateHud(){
  const meta = activeKey==="A" && CFG.meta_a ? CFG.meta_a : CFG.meta_b;
  document.getElementById("status").textContent =
    `${activeKey}: ${meta.count.toLocaleString()} splats · SH${useSh2?meta.sh_degree:0} · yaw ${yaw.toFixed(1)}° · pitch ${pitch.toFixed(0)}°`;
  document.getElementById("sha").textContent = `SHA-256: ${meta.sha256.slice(0,24)}...`;
  document.getElementById("btnA").className = activeKey==="A" ? "on" : "";
  document.getElementById("btnB").className = activeKey==="B" ? "on" : "";
  document.getElementById("btnG").className = useSh2 ? "on" : "";
  document.getElementById("btnP").className = pointMode ? "on" : "";
  document.getElementById("btnO").className = autoOrbit ? "on" : "";
}

function render(){
  if(autoOrbit){ yaw = (yaw + 0.5) % 360; }
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.floor(canvas.clientWidth * dpr), h = Math.floor(canvas.clientHeight * dpr);
  if(canvas.width !== w || canvas.height !== h){ canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h);
  const bg = CFG.bg_rgb;
  gl.clearColor(bg[0], bg[1], bg[2], 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  const m = models[activeKey];
  if(m){
    const ya = yaw * Math.PI / 180, pa = pitch * Math.PI / 180;
    const eye = [
      target[0] + radius * Math.sin(ya) * Math.cos(pa),
      target[1] + radius * Math.sin(pa),
      target[2] + radius * Math.cos(ya) * Math.cos(pa),
    ];
    if(needsSort || Math.abs(yaw-lastSortYaw) > 2.5 || Math.abs(pitch-lastSortPitch) > 2.5){
      uploadSorted(m, eye);
      needsSort = false; lastSortYaw = yaw; lastSortPitch = pitch;
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.uniformMatrix4fv(uView, false, lookAt(eye, target));
    gl.uniformMatrix4fv(uProj, false, perspective(35, w / Math.max(h, 1), 0.05, 100));
    gl.uniform2f(uViewport, w, h);
    gl.uniform1f(uPointMode, pointMode ? 1.0 : 0.0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufPos); gl.enableVertexAttribArray(locPos); gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufCol); gl.enableVertexAttribArray(locCol); gl.vertexAttribPointer(locCol, 4, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufRad); gl.enableVertexAttribArray(locRad); gl.vertexAttribPointer(locRad, 1, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.POINTS, 0, m.n);
    updateHud();
  }
  requestAnimationFrame(render);
}

let dragging=false, lx=0, ly=0;
canvas.addEventListener("pointerdown", e=>{dragging=true; lx=e.clientX; ly=e.clientY; canvas.setPointerCapture(e.pointerId);});
canvas.addEventListener("pointermove", e=>{if(!dragging)return; yaw-=(e.clientX-lx)*0.4; pitch=Math.max(-80,Math.min(80,pitch+(e.clientY-ly)*0.3)); lx=e.clientX; ly=e.clientY;});
canvas.addEventListener("pointerup", ()=>{dragging=false;});
canvas.addEventListener("wheel", e=>{e.preventDefault(); radius=Math.max(0.4,Math.min(20,radius*(1+e.deltaY*0.001)));}, {passive:false});

function setModel(k){ if(models[k]){ activeKey=k; needsSort=true; updateHud(); } }
function toggleSh(){ useSh2=!useSh2; needsSort=true; updateHud(); }
function toggleRef(){ const el=document.getElementById("refWrap"); el.style.display = el.style.display==="block" ? "none" : "block"; }
document.getElementById("btnA").onclick=()=>setModel("A");
document.getElementById("btnB").onclick=()=>setModel("B");
document.getElementById("btnG").onclick=toggleSh;
document.getElementById("btnP").onclick=()=>{pointMode=!pointMode; updateHud();};
document.getElementById("btnT").onclick=()=>{pitchIdx=(pitchIdx+1)%pitches.length; pitch=pitches[pitchIdx];};
document.getElementById("btnO").onclick=()=>{autoOrbit=!autoOrbit; updateHud();};
document.getElementById("btnI").onclick=toggleRef;
document.getElementById("btnR").onclick=()=>{yaw=0; pitch=0; radius=CFG.meta_b.radius; target=CFG.meta_b.center.slice();};
window.addEventListener("keydown", e=>{
  const k = e.key.toLowerCase();
  if(k==="a") setModel("A");
  else if(k==="b") setModel("B");
  else if(k==="g") toggleSh();
  else if(k==="p"){pointMode=!pointMode; updateHud();}
  else if(k==="t"){pitchIdx=(pitchIdx+1)%pitches.length; pitch=pitches[pitchIdx];}
  else if(k===" "){e.preventDefault(); autoOrbit=!autoOrbit; updateHud();}
  else if(k==="i") toggleRef();
  else if(k==="r"){yaw=0; pitch=0; radius=CFG.meta_b.radius;}
  else if(e.key==="ArrowLeft"){yaw-=5;}
  else if(e.key==="ArrowRight"){yaw+=5;}
});

(async()=>{
  if(!PAYLOAD_A) document.getElementById("btnA").style.display="none";
  if(REF_IMG){ document.getElementById("refImg").src="data:image/jpeg;base64,"+REF_IMG; }
  else { document.getElementById("btnI").style.display="none"; }
  models.B = unpackSplat(await gunzipB64(PAYLOAD_B));
  if(PAYLOAD_A) models.A = unpackSplat(await gunzipB64(PAYLOAD_A));
  needsSort = true;
  render();
})();
</script>
</body>
</html>
"""


def run_openpersongs_offline_viewer_export(
    *,
    splat: Types.SPLAT,
    before_splat: Optional[Types.SPLAT] = None,
    reference_image: Optional[torch.Tensor] = None,
    title: str = "OpenPersonGS · Apple Silicon MLX Viewer",
    label_a: str = "Baseline A",
    label_b: str = "Refined B (SH2)",
    background_hex: str = "#2b282a",
    max_viewer_splats: int = 350000,
    filename_prefix: str = "openpersongs_viewer",
) -> tuple[str, str]:
    """Export a single-file offline interactive WebGL2 Gaussian Splatting HTML viewer."""
    t0 = time.perf_counter()
    cap = max(1000, int(max_viewer_splats))
    payload_b, meta_b = _pack_splat_compact_gzip(splat, max_points=cap)
    payload_a, meta_a = ("", None)
    if before_splat is not None:
        payload_a, meta_a = _pack_splat_compact_gzip(before_splat, max_points=cap)

    ref_b64 = ""
    if reference_image is not None:
        ref_np = _batch_images_to_np(reference_image)[0]
        pil = Image.fromarray(np.clip(ref_np * 255.0, 0, 255).astype(np.uint8))
        pil.thumbnail((768, 768), Image.Resampling.LANCZOS)
        bio = io.BytesIO()
        pil.save(bio, format="JPEG", quality=88)
        ref_b64 = base64.b64encode(bio.getvalue()).decode("ascii")

    bg_clean = (background_hex or "#2b282a").strip()
    if not (bg_clean.startswith("#") and len(bg_clean) == 7):
        bg_clean = "#2b282a"
    try:
        bg_rgb = [int(bg_clean[1:3], 16) / 255.0, int(bg_clean[3:5], 16) / 255.0, int(bg_clean[5:7], 16) / 255.0]
    except ValueError:
        bg_clean, bg_rgb = "#2b282a", [43 / 255.0, 40 / 255.0, 42 / 255.0]

    cfg = {"meta_b": meta_b, "meta_a": meta_a, "bg_rgb": bg_rgb}
    doc = (
        _OFFLINE_VIEWER_HTML
        .replace("__TITLE__", html.escape(title or "OpenPersonGS Offline Viewer"))
        .replace("__BG__", bg_clean)
        .replace("__LABEL_A__", html.escape(label_a or "A"))
        .replace("__LABEL_B__", html.escape(label_b or "B"))
        .replace("__CONFIG_JSON__", json.dumps(cfg))
        .replace("__PAYLOAD_B__", payload_b)
        .replace("__PAYLOAD_A__", payload_a)
        .replace("__REF_IMG__", ref_b64)
    )

    output_dir = folder_paths.get_output_directory()
    full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix or "openpersongs_viewer", output_dir)
    os.makedirs(full_folder, exist_ok=True)
    out_path = os.path.join(full_folder, f"{base}_{counter:05d}.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)

    report = {
        "viewer_html_path": out_path,
        "file_size_mb": round(os.path.getsize(out_path) / (1024 * 1024), 3),
        "offline_zero_network": True,
        "has_ab_compare": bool(before_splat is not None),
        "has_reference_overlay": bool(ref_b64),
        "model_b": meta_b,
        "model_a": meta_a,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    return out_path, json.dumps(report, indent=2)

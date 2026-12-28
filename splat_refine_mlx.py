"""Apple Silicon MLX + Metal Stage 06 Gaussian Splat surgery, frozen-geometry SH2 refinement, and QA sweep.

Clean-room Apple Silicon MLX / Metal compute implementation inspired by the Stage 06
defect-surgery, frozen-geometry SH2 directional sheen refinement, and multi-elevation
QA render sweep methodology of justianbuilds/OpenPersonGS (MIT).

Zero CUDA / gsplat / torch3d dependencies:
- Uses MLX custom Metal compute kernels (`mx.fast.metal_kernel`) with 16x16 tiled EWA
  splatting and hardware `atomic_float` scatter for exact per-splat visibility attribution
  and exact analytical SH2 gradients on Apple Silicon (M1-M5).
- Fully compatible with ComfyUI's native `Types.SPLAT` and `RenderSplat` / COLMAP camera conventions.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import folder_paths
import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from comfy_api.latest import Types
from comfy_extras.nodes_gaussian_splat import _camera_basis, _orbit_camera_info, _real_len

# Standard real spherical harmonics constants (3DGS / gsplat / Inria convention)
_SH_C0 = 0.28209479177387814
_SH_C1 = 0.4886025119029199
_SH_C2_0 = 1.0925484305920792
_SH_C2_1 = -1.0925484305920792
_SH_C2_2 = 0.31539156525252005
_SH_C2_3 = -1.0925484305920792
_SH_C2_4 = 0.5462742152960396

_TILE_SIZE = 16
_MAX_SPLAT_RADIUS_PX = 96

# ---------------------------------------------------------------------------
# Compiled Metal compute kernels (cached lazily per process)
# ---------------------------------------------------------------------------

_METAL_HEADER = """
#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;
"""

_KERNEL_CACHE: dict[str, Any] = {}


def _get_ewa_forward_kernel():
    k = _KERNEL_CACHE.get("ewa_forward")
    if k is not None:
        return k
    source = """
    uint px = thread_position_in_grid.x;
    uint py = thread_position_in_grid.y;
    uint W = dims[0];
    uint H = dims[1];
    uint tiles_x = dims[2];
    if (px >= W || py >= H) return;

    uint tile_id = (py >> 4) * tiles_x + (px >> 4);
    uint start = tile_offsets[tile_id];
    uint end = tile_offsets[tile_id + 1];

    float fx = (float)px + 0.5f;
    float fy = (float)py + 0.5f;
    float T = 1.0f;
    float acc_r = 0.0f;
    float acc_g = 0.0f;
    float acc_b = 0.0f;

    for (uint idx = start; idx < end; ++idx) {
        uint s = tile_splat_ids[idx];
        float dx = fx - uv[s * 2 + 0];
        float dy = fy - uv[s * 2 + 1];
        float cx = conic[s * 3 + 0];
        float cy = conic[s * 3 + 1];
        float cz = conic[s * 3 + 2];
        float power = -0.5f * (cx * dx * dx + 2.0f * cy * dx * dy + cz * dy * dy);
        if (power > 0.0f) continue;
        float alpha = min(0.99f, opacity[s] * exp(power));
        if (alpha < 0.0039215686f) continue;
        float w = T * alpha;
        acc_r += w * rgb[s * 3 + 0];
        acc_g += w * rgb[s * 3 + 1];
        acc_b += w * rgb[s * 3 + 2];
        T *= (1.0f - alpha);
        if (T < 1e-4f) break;
    }

    uint pix = py * W + px;
    out_rgb[pix * 3 + 0] = acc_r + T * bg_rgb[0];
    out_rgb[pix * 3 + 1] = acc_g + T * bg_rgb[1];
    out_rgb[pix * 3 + 2] = acc_b + T * bg_rgb[2];
    out_alpha[pix] = 1.0f - T;
    """
    k = mx.fast.metal_kernel(
        name="atlantis_ewa_forward",
        input_names=["uv", "conic", "opacity", "rgb", "tile_offsets", "tile_splat_ids", "bg_rgb", "dims"],
        output_names=["out_rgb", "out_alpha"],
        header=_METAL_HEADER,
        source=source,
    )
    _KERNEL_CACHE["ewa_forward"] = k
    return k


def _get_ewa_visibility_attr_kernel():
    k = _KERNEL_CACHE.get("ewa_vis_attr")
    if k is not None:
        return k
    source = """
    uint px = thread_position_in_grid.x;
    uint py = thread_position_in_grid.y;
    uint W = dims[0];
    uint H = dims[1];
    uint tiles_x = dims[2];
    if (px >= W || py >= H) return;

    uint pix = py * W + px;
    float m_bad = bad_mask[pix];
    float m_keep = keep_mask[pix];
    if (m_bad <= 1e-6f && m_keep <= 1e-6f) return;

    uint tile_id = (py >> 4) * tiles_x + (px >> 4);
    uint start = tile_offsets[tile_id];
    uint end = tile_offsets[tile_id + 1];

    float fx = (float)px + 0.5f;
    float fy = (float)py + 0.5f;
    float T = 1.0f;

    for (uint idx = start; idx < end; ++idx) {
        uint s = tile_splat_ids[idx];
        float dx = fx - uv[s * 2 + 0];
        float dy = fy - uv[s * 2 + 1];
        float cx = conic[s * 3 + 0];
        float cy = conic[s * 3 + 1];
        float cz = conic[s * 3 + 2];
        float power = -0.5f * (cx * dx * dx + 2.0f * cy * dx * dy + cz * dy * dy);
        if (power > 0.0f) continue;
        float alpha = min(0.99f, opacity[s] * exp(power));
        if (alpha < 0.0039215686f) continue;
        float w = T * alpha;
        if (m_bad > 1e-6f) {
            atomic_fetch_add_explicit(&g_bad[s], w * m_bad, memory_order_relaxed);
        }
        if (m_keep > 1e-6f) {
            atomic_fetch_add_explicit(&g_keep[s], w * m_keep, memory_order_relaxed);
        }
        T *= (1.0f - alpha);
        if (T < 1e-4f) break;
    }
    """
    k = mx.fast.metal_kernel(
        name="atlantis_ewa_visibility_attr",
        input_names=["uv", "conic", "opacity", "tile_offsets", "tile_splat_ids", "bad_mask", "keep_mask", "dims"],
        output_names=["g_bad", "g_keep"],
        header=_METAL_HEADER,
        source=source,
        atomic_outputs=True,
    )
    _KERNEL_CACHE["ewa_vis_attr"] = k
    return k


def _get_ewa_rgb_backward_kernel():
    k = _KERNEL_CACHE.get("ewa_rgb_bwd")
    if k is not None:
        return k
    source = """
    uint px = thread_position_in_grid.x;
    uint py = thread_position_in_grid.y;
    uint W = dims[0];
    uint H = dims[1];
    uint tiles_x = dims[2];
    if (px >= W || py >= H) return;

    uint pix = py * W + px;
    float gr = dL_dimg[pix * 3 + 0];
    float gg = dL_dimg[pix * 3 + 1];
    float gb = dL_dimg[pix * 3 + 2];
    if (fabs(gr) + fabs(gg) + fabs(gb) <= 1e-12f) return;

    uint tile_id = (py >> 4) * tiles_x + (px >> 4);
    uint start = tile_offsets[tile_id];
    uint end = tile_offsets[tile_id + 1];

    float fx = (float)px + 0.5f;
    float fy = (float)py + 0.5f;
    float T = 1.0f;

    for (uint idx = start; idx < end; ++idx) {
        uint s = tile_splat_ids[idx];
        float dx = fx - uv[s * 2 + 0];
        float dy = fy - uv[s * 2 + 1];
        float cx = conic[s * 3 + 0];
        float cy = conic[s * 3 + 1];
        float cz = conic[s * 3 + 2];
        float power = -0.5f * (cx * dx * dx + 2.0f * cy * dx * dy + cz * dy * dy);
        if (power > 0.0f) continue;
        float alpha = min(0.99f, opacity[s] * exp(power));
        if (alpha < 0.0039215686f) continue;
        float w = T * alpha;
        atomic_fetch_add_explicit(&grad_rgb[s * 3 + 0], w * gr, memory_order_relaxed);
        atomic_fetch_add_explicit(&grad_rgb[s * 3 + 1], w * gg, memory_order_relaxed);
        atomic_fetch_add_explicit(&grad_rgb[s * 3 + 2], w * gb, memory_order_relaxed);
        T *= (1.0f - alpha);
        if (T < 1e-4f) break;
    }
    """
    k = mx.fast.metal_kernel(
        name="atlantis_ewa_rgb_backward",
        input_names=["uv", "conic", "opacity", "tile_offsets", "tile_splat_ids", "dL_dimg", "dims"],
        output_names=["grad_rgb"],
        header=_METAL_HEADER,
        source=source,
        atomic_outputs=True,
    )
    _KERNEL_CACHE["ewa_rgb_bwd"] = k
    return k


# ---------------------------------------------------------------------------
# Camera, Splat, SH2, and EWA Projection Helpers
# ---------------------------------------------------------------------------

@dataclass
class CameraSpec:
    """Explicit pinhole camera in ComfyUI/COLMAP splat frame (+X right, +Y down, +Z forward)."""

    eye: np.ndarray       # (3,) float32
    W_mat: np.ndarray     # (3, 3) float32 rows = (right, down, forward)
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass
class ProjectedViewCache:
    """Frozen-geometry per-view tile cache for fast MLX Metal forward / backward / attribution."""

    width: int
    height: int
    tiles_x: int
    tiles_y: int
    num_vis: int
    vis_indices_np: np.ndarray    # (M,) int32 original splat indices sorted front-to-back
    vis_indices_mx: mx.array      # (M,) uint32
    uv_mx: mx.array               # (M, 2) float32
    conic_mx: mx.array            # (M, 3) float32
    opacity_mx: mx.array          # (M,) float32
    tile_offsets_mx: mx.array     # (num_tiles + 1,) uint32
    tile_splat_ids_mx: mx.array   # (P,) uint32
    sh_basis_mx: mx.array         # (M, 9) float32 SH2 basis for this camera
    dims_mx: mx.array             # (3,) uint32 [W, H, tiles_x]


def _extract_splat_numpy(splat: Types.SPLAT) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    end = _real_len(splat, 0)
    pos = splat.positions[0, :end].detach().cpu().to(torch.float32).numpy().copy()
    scl = splat.scales[0, :end].detach().cpu().to(torch.float32).numpy().copy()
    rot = splat.rotations[0, :end].detach().cpu().to(torch.float32).numpy().copy()
    opa = splat.opacities[0, :end].detach().cpu().to(torch.float32).reshape(-1).numpy().copy()
    sh = splat.sh[0, :end].detach().cpu().to(torch.float32).numpy().copy()  # (N, K, 3)
    return pos, scl, rot, opa, sh


def _pack_splat_torch(
    pos: np.ndarray,
    scl: np.ndarray,
    rot: np.ndarray,
    opa: np.ndarray,
    sh: np.ndarray,
) -> Types.SPLAT:
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    return Types.SPLAT(
        t(pos)[None],
        t(scl)[None],
        t(rot)[None],
        t(opa).reshape(1, -1, 1),
        t(sh)[None],
    )


def _quat_wxyz_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    qn = q / np.maximum(norm, 1e-8)
    w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    r = np.empty((q.shape[0], 3, 3), dtype=np.float32)
    r[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    r[:, 0, 1] = 2.0 * (x * y - w * z)
    r[:, 0, 2] = 2.0 * (x * z + w * y)
    r[:, 1, 0] = 2.0 * (x * y + w * z)
    r[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    r[:, 1, 2] = 2.0 * (y * z - w * x)
    r[:, 2, 0] = 2.0 * (x * z - w * y)
    r[:, 2, 1] = 2.0 * (y * z + w * x)
    r[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return r


def _compute_sh2_basis_np(dirs: np.ndarray) -> np.ndarray:
    """Evaluate real SH degree 0..2 basis (M, 9) for unit view directions (M, 3)."""
    x = dirs[:, 0]
    y = dirs[:, 1]
    z = dirs[:, 2]
    m = dirs.shape[0]
    basis = np.empty((m, 9), dtype=np.float32)
    basis[:, 0] = _SH_C0
    basis[:, 1] = -_SH_C1 * y
    basis[:, 2] = _SH_C1 * z
    basis[:, 3] = -_SH_C1 * x
    basis[:, 4] = _SH_C2_0 * x * y
    basis[:, 5] = _SH_C2_1 * y * z
    basis[:, 6] = _SH_C2_2 * (2.0 * z * z - x * x - y * y)
    basis[:, 7] = _SH_C2_3 * x * z
    basis[:, 8] = _SH_C2_4 * (x * x - y * y)
    return basis


def _eval_sh_colors_mx(sh_vis: mx.array, sh_basis: mx.array) -> mx.array:
    """Evaluate clamped RGB (M, 3) from SH coefficients (M, K, 3) and SH2 basis (M, 9)."""
    k_use = min(int(sh_vis.shape[1]), int(sh_basis.shape[1]))
    raw = mx.sum(sh_vis[:, :k_use, :] * sh_basis[:, :k_use, None], axis=1) + 0.5
    return mx.clip(raw, 0.0, 1.0)


def _auto_splat_frame(pos: np.ndarray, fov_deg: float = 35.0) -> tuple[np.ndarray, float]:
    """Compute robust splat center and auto-framing camera distance matching RenderSplat."""
    if pos.shape[0] == 0:
        return np.zeros(3, dtype=np.float32), 2.5
    center = pos.mean(axis=0).astype(np.float32)
    dists = np.linalg.norm(pos - center[None, :], axis=-1)
    extent = max(float(np.quantile(dists, 0.99)), 1e-4)
    dist = float(extent / (math.tan(math.radians(fov_deg) * 0.5) * 0.88))
    return center, dist


def _camera_spec_from_camera_info(camera_info: dict, width: int, height: int) -> CameraSpec:
    cpu = torch.device("cpu")
    eye_t, _tgt_t, right_t, up_t, fwd_t = _camera_basis(camera_info, cpu)
    W_mat = torch.stack([right_t, up_t, fwd_t], dim=0).numpy().astype(np.float32)
    fov = float(camera_info.get("fov", 0) or 0) or 35.0
    zoom = float(camera_info.get("zoom", 1.0) or 1.0)
    f = (min(width, height) * 0.5) / math.tan(math.radians(fov) * 0.5) * zoom
    return CameraSpec(
        eye=eye_t.numpy().astype(np.float32),
        W_mat=W_mat,
        fx=float(f),
        fy=float(f),
        cx=float(width) * 0.5,
        cy=float(height) * 0.5,
        width=int(width),
        height=int(height),
    )


def _camera_spec_from_orbit(
    pos: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    distance_mult: float,
    fov_deg: float,
    width: int,
    height: int,
) -> CameraSpec:
    center, base_dist = _auto_splat_frame(pos, fov_deg=fov_deg)
    dist = max(base_dist * float(distance_mult), 1e-3)
    cam_info = _orbit_camera_info(
        float(yaw_deg),
        float(pitch_deg),
        dist,
        float(fov_deg),
        torch.from_numpy(center),
        torch.device("cpu"),
    )
    return _camera_spec_from_camera_info(cam_info, width=width, height=height)


def _project_splats_to_view_cache(
    pos: np.ndarray,
    scl: np.ndarray,
    rot: np.ndarray,
    opa: np.ndarray,
    cam: CameraSpec,
    *,
    splat_scale: float = 1.0,
    max_radius_px: int = _MAX_SPLAT_RADIUS_PX,
) -> ProjectedViewCache:
    """Project all 3D Gaussians into 2D EWA conics and build depth-sorted 16x16 tile lists."""
    w_img, h_img = cam.width, cam.height
    tiles_x = (w_img + _TILE_SIZE - 1) // _TILE_SIZE
    tiles_y = (h_img + _TILE_SIZE - 1) // _TILE_SIZE
    num_tiles = tiles_x * tiles_y

    cam_pts = (pos - cam.eye[None, :]) @ cam.W_mat.T  # (N, 3)
    xc, yc, zc = cam_pts[:, 0], cam_pts[:, 1], cam_pts[:, 2]

    in_front = (zc > 0.05) & (opa >= (1.0 / 255.0))
    if not np.any(in_front):
        empty_u32 = mx.zeros((0,), dtype=mx.uint32)
        return ProjectedViewCache(
            width=w_img,
            height=h_img,
            tiles_x=tiles_x,
            tiles_y=tiles_y,
            num_vis=0,
            vis_indices_np=np.zeros((0,), dtype=np.int32),
            vis_indices_mx=empty_u32,
            uv_mx=mx.zeros((0, 2), dtype=mx.float32),
            conic_mx=mx.zeros((0, 3), dtype=mx.float32),
            opacity_mx=mx.zeros((0,), dtype=mx.float32),
            tile_offsets_mx=mx.zeros((num_tiles + 1,), dtype=mx.uint32),
            tile_splat_ids_mx=empty_u32,
            sh_basis_mx=mx.zeros((0, 9), dtype=mx.float32),
            dims_mx=mx.array([w_img, h_img, tiles_x], dtype=mx.uint32),
        )

    front_idx = np.nonzero(in_front)[0].astype(np.int32)
    xc_f = xc[front_idx]
    yc_f = yc[front_idx]
    zc_f = zc[front_idx]
    invz = 1.0 / zc_f
    u_f = cam.cx + cam.fx * xc_f * invz
    v_f = cam.cy + cam.fy * yc_f * invz

    # Camera-space 3D covariance Sigma_cam = (W R) diag(s^2) (W R)^T
    s_f = np.maximum(scl[front_idx] * float(splat_scale), 1e-6)
    r_mat = _quat_wxyz_to_rotmat_np(rot[front_idx])  # (F, 3, 3)
    mw = np.einsum("ij,njk->nik", cam.W_mat, r_mat)  # (F, 3, 3)
    ms = mw * s_f[:, None, :]
    cov3 = np.einsum("nik,njk->nij", ms, ms)  # (F, 3, 3)

    # EWA perspective Jacobian J (2x3)
    # Clamp x/z and y/z slightly outside frustum to prevent extreme edge blowups (standard 3DGS)
    lim_x = 1.3 * (w_img * 0.5 / max(cam.fx, 1.0))
    lim_y = 1.3 * (h_img * 0.5 / max(cam.fy, 1.0))
    tx = np.clip(xc_f * invz, -lim_x, lim_x) * zc_f
    ty = np.clip(yc_f * invz, -lim_y, lim_y) * zc_f

    j00 = cam.fx * invz
    j02 = -cam.fx * tx * invz * invz
    j11 = cam.fy * invz
    j12 = -cam.fy * ty * invz * invz

    # cov2 = J @ cov3 @ J^T + 0.3 * I (antialiasing low-pass matching Zwicker / gsplat)
    t00 = j00 * cov3[:, 0, 0] + j02 * cov3[:, 2, 0]
    t01 = j00 * cov3[:, 0, 1] + j02 * cov3[:, 2, 1]
    t02 = j00 * cov3[:, 0, 2] + j02 * cov3[:, 2, 2]
    t10 = j11 * cov3[:, 1, 0] + j12 * cov3[:, 2, 0]
    t11 = j11 * cov3[:, 1, 1] + j12 * cov3[:, 2, 1]
    t12 = j11 * cov3[:, 1, 2] + j12 * cov3[:, 2, 2]

    a = t00 * j00 + t02 * j02 + 0.3
    b = t01 * j11 + t02 * j12
    c = t11 * j11 + t12 * j12 + 0.3

    det = a * c - b * b
    valid_cov = det > 1e-6
    mid = 0.5 * (a + c)
    disc = np.sqrt(np.maximum(0.25 * (a - c) * (a - c) + b * b, 0.0))
    lam_max = np.maximum(mid + disc, 1e-6)
    rad = np.minimum(np.ceil(3.0 * np.sqrt(lam_max)).astype(np.int32), int(max_radius_px))

    tx0 = np.clip((np.floor(u_f - rad).astype(np.int32)) // _TILE_SIZE, 0, tiles_x)
    tx1 = np.clip((np.floor(u_f + rad).astype(np.int32)) // _TILE_SIZE, -1, tiles_x - 1)
    ty0 = np.clip((np.floor(v_f - rad).astype(np.int32)) // _TILE_SIZE, 0, tiles_y)
    ty1 = np.clip((np.floor(v_f + rad).astype(np.int32)) // _TILE_SIZE, -1, tiles_y - 1)

    on_screen = valid_cov & (tx1 >= tx0) & (ty1 >= ty0)
    if not np.any(on_screen):
        empty_u32 = mx.zeros((0,), dtype=mx.uint32)
        return ProjectedViewCache(
            width=w_img,
            height=h_img,
            tiles_x=tiles_x,
            tiles_y=tiles_y,
            num_vis=0,
            vis_indices_np=np.zeros((0,), dtype=np.int32),
            vis_indices_mx=empty_u32,
            uv_mx=mx.zeros((0, 2), dtype=mx.float32),
            conic_mx=mx.zeros((0, 3), dtype=mx.float32),
            opacity_mx=mx.zeros((0,), dtype=mx.float32),
            tile_offsets_mx=mx.zeros((num_tiles + 1,), dtype=mx.uint32),
            tile_splat_ids_mx=empty_u32,
            sh_basis_mx=mx.zeros((0, 9), dtype=mx.float32),
            dims_mx=mx.array([w_img, h_img, tiles_x], dtype=mx.uint32),
        )

    keep_local = np.nonzero(on_screen)[0]
    # Sort front-to-back by camera depth zc
    depth_order = keep_local[np.argsort(zc_f[keep_local], kind="mergesort")]
    vis_orig = front_idx[depth_order]
    m = vis_orig.shape[0]

    uv = np.stack([u_f[depth_order], v_f[depth_order]], axis=-1).astype(np.float32)
    inv_det = 1.0 / np.maximum(det[depth_order], 1e-6)
    conic = np.stack(
        [c[depth_order] * inv_det, -b[depth_order] * inv_det, a[depth_order] * inv_det],
        axis=-1,
    ).astype(np.float32)
    opa_vis = opa[vis_orig].astype(np.float32)

    # Vectorized 2D tile-box expansion preserving exact front-to-back order inside each tile
    x0 = tx0[depth_order]
    x1 = tx1[depth_order]
    y0 = ty0[depth_order]
    y1 = ty1[depth_order]
    nx = (x1 - x0 + 1).astype(np.int64)
    ny = (y1 - y0 + 1).astype(np.int64)
    counts = nx * ny
    total_pairs = int(counts.sum())

    if total_pairs > 0:
        splat_rep = np.repeat(np.arange(m, dtype=np.uint32), counts)
        # Local index within each splat's (ny, nx) box
        offsets = np.cumsum(counts) - counts
        local_idx = np.arange(total_pairs, dtype=np.int64) - np.repeat(offsets, counts)
        nx_rep = np.repeat(nx, counts)
        lx = local_idx % nx_rep
        ly = local_idx // nx_rep
        tile_x = np.repeat(x0, counts) + lx
        tile_y = np.repeat(y0, counts) + ly
        tile_ids = (tile_y * tiles_x + tile_x).astype(np.int32)

        # Stable sort by tile_id preserves front-to-back depth order within each tile!
        sort_p = np.argsort(tile_ids, kind="stable")
        tile_ids_sorted = tile_ids[sort_p]
        tile_splat_ids = splat_rep[sort_p]

        tile_counts = np.bincount(tile_ids_sorted, minlength=num_tiles)
        tile_offsets = np.empty((num_tiles + 1,), dtype=np.uint32)
        tile_offsets[0] = 0
        np.cumsum(tile_counts, out=tile_offsets[1:])
    else:
        tile_offsets = np.zeros((num_tiles + 1,), dtype=np.uint32)
        tile_splat_ids = np.zeros((0,), dtype=np.uint32)

    # Precompute view-direction SH2 basis for visible splats
    view_dirs = pos[vis_orig] - cam.eye[None, :]
    view_dirs = view_dirs / np.maximum(np.linalg.norm(view_dirs, axis=-1, keepdims=True), 1e-8)
    sh_basis = _compute_sh2_basis_np(view_dirs)

    return ProjectedViewCache(
        width=w_img,
        height=h_img,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        num_vis=m,
        vis_indices_np=vis_orig,
        vis_indices_mx=mx.array(vis_orig.astype(np.uint32)),
        uv_mx=mx.array(uv),
        conic_mx=mx.array(conic),
        opacity_mx=mx.array(opa_vis),
        tile_offsets_mx=mx.array(tile_offsets),
        tile_splat_ids_mx=mx.array(tile_splat_ids),
        sh_basis_mx=mx.array(sh_basis),
        dims_mx=mx.array([w_img, h_img, tiles_x], dtype=mx.uint32),
    )


def _render_view_mlx(
    cache: ProjectedViewCache,
    rgb_vis_mx: mx.array,
    bg_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[mx.array, mx.array]:
    """Forward tiled EWA render in MLX Metal -> (img (H, W, 3), alpha (H, W))."""
    w_img, h_img = cache.width, cache.height
    bg_mx = mx.array(bg_rgb, dtype=mx.float32)
    if cache.num_vis == 0:
        img = mx.broadcast_to(bg_mx[None, None, :], (h_img, w_img, 3))
        alpha = mx.zeros((h_img, w_img), dtype=mx.float32)
        return img, alpha

    kernel = _get_ewa_forward_kernel()
    out_rgb, out_alpha = kernel(
        inputs=[
            cache.uv_mx.reshape(-1),
            cache.conic_mx.reshape(-1),
            cache.opacity_mx.reshape(-1),
            rgb_vis_mx.reshape(-1),
            cache.tile_offsets_mx,
            cache.tile_splat_ids_mx,
            bg_mx,
            cache.dims_mx,
        ],
        output_shapes=[(h_img, w_img, 3), (h_img, w_img)],
        output_dtypes=[mx.float32, mx.float32],
        grid=(w_img, h_img, 1),
        threadgroup=(min(_TILE_SIZE, w_img), min(_TILE_SIZE, h_img), 1),
    )
    return out_rgb, out_alpha


def _visibility_attribution_mlx(
    cache: ProjectedViewCache,
    bad_mask_mx: mx.array,
    keep_mask_mx: mx.array,
) -> tuple[mx.array, mx.array]:
    """Exact per-splat visibility attribution g_bad, g_keep (M,) in a single Metal forward pass."""
    m = cache.num_vis
    if m == 0:
        z = mx.zeros((0,), dtype=mx.float32)
        return z, z
    kernel = _get_ewa_visibility_attr_kernel()
    g_bad, g_keep = kernel(
        inputs=[
            cache.uv_mx.reshape(-1),
            cache.conic_mx.reshape(-1),
            cache.opacity_mx.reshape(-1),
            cache.tile_offsets_mx,
            cache.tile_splat_ids_mx,
            bad_mask_mx.reshape(-1),
            keep_mask_mx.reshape(-1),
            cache.dims_mx,
        ],
        output_shapes=[(m,), (m,)],
        output_dtypes=[mx.float32, mx.float32],
        grid=(cache.width, cache.height, 1),
        threadgroup=(min(_TILE_SIZE, cache.width), min(_TILE_SIZE, cache.height), 1),
        init_value=0.0,
    )
    return g_bad, g_keep


def _backward_rgb_mlx(
    cache: ProjectedViewCache,
    dL_dimg_mx: mx.array,
) -> mx.array:
    """Exact analytical backward pass dL/d(rgb_vis) (M, 3) for frozen-geometry EWA splatting."""
    m = cache.num_vis
    if m == 0:
        return mx.zeros((0, 3), dtype=mx.float32)
    kernel = _get_ewa_rgb_backward_kernel()
    grad_rgb = kernel(
        inputs=[
            cache.uv_mx.reshape(-1),
            cache.conic_mx.reshape(-1),
            cache.opacity_mx.reshape(-1),
            cache.tile_offsets_mx,
            cache.tile_splat_ids_mx,
            dL_dimg_mx.reshape(-1),
            cache.dims_mx,
        ],
        output_shapes=[(m, 3)],
        output_dtypes=[mx.float32],
        grid=(cache.width, cache.height, 1),
        threadgroup=(min(_TILE_SIZE, cache.width), min(_TILE_SIZE, cache.height), 1),
        init_value=0.0,
    )[0]
    return grad_rgb


def _hex_to_rgb_tuple(hex_color: str) -> tuple[float, float, float]:
    h = (hex_color or "#000000").strip().lstrip("#")
    if len(h) != 6:
        return (0.0, 0.0, 0.0)
    try:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
    except ValueError:
        return (0.0, 0.0, 0.0)


def _resize_mask_np(mask_t: torch.Tensor, height: int, width: int, index: int = 0) -> np.ndarray:
    m = mask_t.detach().cpu().to(torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    m_i = m[min(index, m.shape[0] - 1)]
    if int(m_i.shape[0]) != height or int(m_i.shape[1]) != width:
        m_i = F.interpolate(
            m_i[None, None], size=(height, width), mode="bilinear", align_corners=False
        )[0, 0]
    return np.ascontiguousarray(m_i.clamp(0.0, 1.0).numpy(), dtype=np.float32)


def _resolve_safe_dataset_dir(raw_path: str) -> str:
    """Resolve a COLMAP dataset directory inside ComfyUI output/input roots."""
    val = (raw_path or "").strip()
    if not val:
        return ""
    allowed_roots = [
        os.path.realpath(folder_paths.get_output_directory()),
        os.path.realpath(folder_paths.get_input_directory()),
    ]
    candidates = [val] if os.path.isabs(val) else [os.path.join(r, val) for r in allowed_roots]
    for cand in candidates:
        real = os.path.realpath(cand)
        if any(os.path.commonpath([root, real]) == root for root in allowed_roots):
            if os.path.isdir(real):
                return real
    raise ValueError(
        f"colmap_dataset_dir {raw_path!r} must be an existing folder inside ComfyUI's output or input directory."
    )


def _load_colmap_dataset_views(
    dataset_dir: str,
    max_views: int,
    max_resolution: int,
) -> tuple[list[CameraSpec], list[np.ndarray], list[np.ndarray]]:
    """Load pinhole cameras, RGB targets, and alpha masks from a COLMAP sparse/0 + images/ folder."""
    sparse_dir = os.path.join(dataset_dir, "sparse", "0")
    cam_path = os.path.join(sparse_dir, "cameras.txt")
    img_txt_path = os.path.join(sparse_dir, "images.txt")
    img_root = os.path.join(dataset_dir, "images")
    if not (os.path.isfile(cam_path) and os.path.isfile(img_txt_path) and os.path.isdir(img_root)):
        raise FileNotFoundError(
            f"COLMAP dataset at {dataset_dir} must contain images/, sparse/0/cameras.txt, and sparse/0/images.txt."
        )

    cameras_raw: dict[int, tuple[int, int, float, float, float, float]] = {}
    with open(cam_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            cam_id = int(parts[0])
            model = parts[1].upper()
            w, h = int(parts[2]), int(parts[3])
            params = [float(x) for x in parts[4:]]
            if model == "PINHOLE":
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            else:
                fx, fy, cx, cy = params[0], params[1] if len(params) > 1 else params[0], w * 0.5, h * 0.5
            cameras_raw[cam_id] = (w, h, fx, fy, cx, cy)

    entries: list[tuple[np.ndarray, np.ndarray, int, str]] = []
    with open(img_txt_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if not ln.lstrip().startswith("#")]
    # Standard COLMAP images.txt has strict 2-line records: pose line + POINTS2D line (which may be blank)
    idx = 0
    while idx < len(lines):
        if not lines[idx]:
            idx += 1
            continue
        parts = lines[idx].split()
        if len(parts) < 10:
            idx += 1
            continue
        qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
        cam_id = int(parts[8])
        img_name = " ".join(parts[9:])
        q = np.array([[qw, qx, qy, qz]], dtype=np.float32)
        rot = _quat_wxyz_to_rotmat_np(q)[0]
        trans = np.array([tx, ty, tz], dtype=np.float32)
        entries.append((rot, trans, cam_id, img_name))
        idx += 2

    if not entries:
        raise ValueError(f"No image poses found in {img_txt_path}")

    if max_views > 0 and len(entries) > max_views:
        pick = np.linspace(0, len(entries) - 1, max_views, dtype=np.int64)
        entries = [entries[int(i)] for i in pick]

    cams: list[CameraSpec] = []
    rgbs: list[np.ndarray] = []
    alphas: list[np.ndarray] = []
    img_root_real = os.path.realpath(img_root)

    for rot, trans, cam_id, img_name in entries:
        full_img = os.path.realpath(os.path.join(img_root_real, os.path.basename(img_name)))
        if os.path.commonpath([img_root_real, full_img]) != img_root_real or not os.path.isfile(full_img):
            continue
        w0, h0, fx, fy, cx, cy = cameras_raw[cam_id]
        pil = Image.open(full_img)
        if pil.mode == "RGBA":
            arr = np.asarray(pil, dtype=np.float32) / 255.0
            rgb = arr[:, :, :3]
            alpha = arr[:, :, 3]
        else:
            rgb = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
            alpha = np.ones((rgb.shape[0], rgb.shape[1]), dtype=np.float32)

        ih, iw = rgb.shape[:2]
        scale_x = iw / max(float(w0), 1.0)
        scale_y = ih / max(float(h0), 1.0)
        fx_s, fy_s, cx_s, cy_s = fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y

        long_side = max(iw, ih)
        if max_resolution > 0 and long_side > max_resolution:
            ds = float(max_resolution) / float(long_side)
            nw = max(32, int(round(iw * ds)))
            nh = max(32, int(round(ih * ds)))
            rgb = np.asarray(
                Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            alpha = np.asarray(
                Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            fx_s *= nw / float(iw)
            fy_s *= nh / float(ih)
            cx_s *= nw / float(iw)
            cy_s *= nh / float(ih)
            iw, ih = nw, nh

        eye = -(rot.T @ trans)
        cams.append(
            CameraSpec(
                eye=eye.astype(np.float32),
                W_mat=rot.astype(np.float32),
                fx=float(fx_s),
                fy=float(fy_s),
                cx=float(cx_s),
                cy=float(cy_s),
                width=int(iw),
                height=int(ih),
            )
        )
        rgbs.append(np.ascontiguousarray(rgb, dtype=np.float32))
        alphas.append(np.ascontiguousarray(alpha, dtype=np.float32))

    if not cams:
        raise ValueError(f"Failed to load any valid training views from {dataset_dir}")
    return cams, rgbs, alphas


# ---------------------------------------------------------------------------
# Stage 06 Part A: Exact Visibility-Attribution Splat Defect Surgery
# ---------------------------------------------------------------------------

SURGERY_ACTIONS = [
    "prune",
    "shrink_long_axis",
    "pull_inward",
    "attenuate_opacity",
    "highlight_preview",
]


def run_splat_defect_surgery_mlx(
    splat: Types.SPLAT,
    defect_mask: torch.Tensor,
    *,
    protect_mask: Optional[torch.Tensor] = None,
    camera_info: Optional[dict] = None,
    width: int = 512,
    height: int = 512,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    distance_mult: float = 1.0,
    fov_deg: float = 35.0,
    action: str = "prune",
    bad_threshold: float = 0.25,
    keep_ratio_max: float = 0.35,
    action_strength: float = 0.5,
    background: str = "#000000",
) -> tuple[Types.SPLAT, torch.Tensor, int, str]:
    """Exact Stage 06A visibility attribution g_i = sum_{p in M} T_i(p) alpha_i(p) + surgical edit."""
    t0 = time.perf_counter()
    pos, scl, rot, opa, sh = _extract_splat_numpy(splat)
    n_orig = pos.shape[0]
    w_img = max(64, int(width))
    h_img = max(64, int(height))
    bg_rgb = _hex_to_rgb_tuple(background)

    if camera_info is not None:
        cam = _camera_spec_from_camera_info(camera_info, width=w_img, height=h_img)
    else:
        cam = _camera_spec_from_orbit(
            pos,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            distance_mult=distance_mult,
            fov_deg=fov_deg,
            width=w_img,
            height=h_img,
        )

    cache = _project_splats_to_view_cache(pos, scl, rot, opa, cam)
    bad_np = _resize_mask_np(defect_mask, h_img, w_img, index=0)
    if protect_mask is not None:
        keep_np = _resize_mask_np(protect_mask, h_img, w_img, index=0)
    else:
        keep_np = np.clip(1.0 - bad_np, 0.0, 1.0)

    g_bad_vis, g_keep_vis = _visibility_attribution_mlx(
        cache,
        mx.array(bad_np),
        mx.array(keep_np),
    )
    mx.synchronize()
    g_bad_vis_np = np.asarray(g_bad_vis, dtype=np.float32)
    g_keep_vis_np = np.asarray(g_keep_vis, dtype=np.float32)

    g_bad_full = np.zeros((n_orig,), dtype=np.float32)
    g_keep_full = np.zeros((n_orig,), dtype=np.float32)
    if cache.num_vis > 0:
        g_bad_full[cache.vis_indices_np] = g_bad_vis_np
        g_keep_full[cache.vis_indices_np] = g_keep_vis_np

    keep_ratio = g_keep_full / (g_bad_full + 1e-6)
    selected = (g_bad_full >= float(bad_threshold)) & (keep_ratio <= float(keep_ratio_max))
    affected_count = int(selected.sum())

    pos_out, scl_out, rot_out, opa_out, sh_out = pos.copy(), scl.copy(), rot.copy(), opa.copy(), sh.copy()
    strength = float(np.clip(action_strength, 0.05, 0.99))

    if affected_count > 0:
        if action == "prune":
            keep_splats = ~selected
            if np.any(keep_splats):
                pos_out = pos_out[keep_splats]
                scl_out = scl_out[keep_splats]
                rot_out = rot_out[keep_splats]
                opa_out = opa_out[keep_splats]
                sh_out = sh_out[keep_splats]
        elif action == "shrink_long_axis":
            sel_idx = np.nonzero(selected)[0]
            longest = np.argmax(scl_out[sel_idx], axis=-1)
            scl_out[sel_idx, longest] *= (1.0 - strength)
            scl_out[sel_idx] = np.maximum(scl_out[sel_idx], 1e-5)
        elif action == "pull_inward":
            anchor_mask = (g_keep_full > 0.1) & (~selected)
            if np.any(anchor_mask):
                anchor_center = pos_out[anchor_mask].mean(axis=0)
            else:
                anchor_center = pos_out.mean(axis=0)
            direction = anchor_center[None, :] - pos_out[selected]
            dir_norm = np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-6)
            step = float(np.median(scl_out)) * 4.0 * strength
            pos_out[selected] += (direction / dir_norm) * np.minimum(dir_norm, step)
        elif action == "attenuate_opacity":
            opa_out[selected] = np.clip(opa_out[selected] * (1.0 - strength), 0.0, 1.0)

    # Render diagnostic preview (magenta highlight if highlight_preview, else after-surgery render)
    if action == "highlight_preview":
        sh_vis_mx = mx.array(sh[cache.vis_indices_np])
        rgb_vis = _eval_sh_colors_mx(sh_vis_mx, cache.sh_basis_mx)
        sel_vis = mx.array(selected[cache.vis_indices_np][:, None])
        magenta = mx.array([[1.0, 0.0, 1.0]], dtype=mx.float32)
        rgb_prev = mx.where(sel_vis, magenta, rgb_vis)
        prev_img_mx, _ = _render_view_mlx(cache, rgb_prev, bg_rgb=bg_rgb)
    else:
        cache_after = _project_splats_to_view_cache(pos_out, scl_out, rot_out, opa_out, cam)
        sh_after_mx = mx.array(sh_out[cache_after.vis_indices_np])
        rgb_after = _eval_sh_colors_mx(sh_after_mx, cache_after.sh_basis_mx)
        prev_img_mx, _ = _render_view_mlx(cache_after, rgb_after, bg_rgb=bg_rgb)

    mx.synchronize()
    prev_np = np.clip(np.asarray(prev_img_mx, dtype=np.float32), 0.0, 1.0)
    prev_t = torch.from_numpy(np.ascontiguousarray(prev_np))[None]

    report = {
        "action": action,
        "original_splats": int(n_orig),
        "output_splats": int(pos_out.shape[0]),
        "affected_splats": affected_count,
        "bad_threshold": float(bad_threshold),
        "keep_ratio_max": float(keep_ratio_max),
        "max_g_bad": float(g_bad_full.max()) if n_orig > 0 else 0.0,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    return _pack_splat_torch(pos_out, scl_out, rot_out, opa_out, sh_out), prev_t, affected_count, json.dumps(report, indent=2)


# ---------------------------------------------------------------------------
# Stage 06 Part B: Frozen-Geometry MLX Differentiable SH2 Refinement
# ---------------------------------------------------------------------------

def _gaussian_blur_11x11_mx(x: mx.array, sigma: float = 1.5) -> mx.array:
    """Exact separable 11x11 Gaussian blur (sigma=1.5) on (H, W, 3) float32 MLX image for standard 3DGS SSIM."""
    offs = np.arange(-5, 6, dtype=np.float32)
    w_np = np.exp(-0.5 * (offs / float(sigma)) ** 2)
    w_np /= float(w_np.sum())

    # Vertical pass (replicate pad 5)
    top = mx.repeat(x[:1, :, :], 5, axis=0)
    bot = mx.repeat(x[-1:, :, :], 5, axis=0)
    xh = mx.concatenate([top, x, bot], axis=0)
    h = int(x.shape[0])
    vh = xh[0:h] * float(w_np[0])
    for k in range(1, 11):
        vh = vh + xh[k : k + h] * float(w_np[k])

    # Horizontal pass (replicate pad 5)
    left = mx.repeat(vh[:, :1, :], 5, axis=1)
    right = mx.repeat(vh[:, -1:, :], 5, axis=1)
    xw = mx.concatenate([left, vh, right], axis=1)
    w = int(x.shape[1])
    out = xw[:, 0:w] * float(w_np[0])
    for k in range(1, 11):
        out = out + xw[:, k : k + w] * float(w_np[k])
    return out


def _pixel_loss_and_grad_mx(
    pred: mx.array,
    target: mx.array,
    weight_mask: mx.array,
    ssim_weight: float,
) -> tuple[mx.array, mx.array]:
    """Compute scalar (1 - w)*L1 + w*DSSIM (11x11 Gaussian) loss and exact pixel gradient via mx.value_and_grad."""
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    w_sum = mx.maximum(mx.sum(weight_mask), mx.array(1e-6, dtype=mx.float32))
    w3 = weight_mask[:, :, None]

    def loss_fn(img: mx.array) -> mx.array:
        l1 = mx.sum(mx.abs(img - target) * w3) / (w_sum * 3.0)
        if ssim_weight <= 0.0:
            return l1
        mu_x = _gaussian_blur_11x11_mx(img)
        mu_y = _gaussian_blur_11x11_mx(target)
        sig_x = mx.maximum(_gaussian_blur_11x11_mx(img * img) - mu_x * mu_x, 0.0)
        sig_y = mx.maximum(_gaussian_blur_11x11_mx(target * target) - mu_y * mu_y, 0.0)
        sig_xy = _gaussian_blur_11x11_mx(img * target) - mu_x * mu_y
        ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / (
            (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
        )
        dssim = mx.sum(mx.clip(0.5 * (1.0 - ssim_map), 0.0, 1.0) * w3) / (w_sum * 3.0)
        return (1.0 - ssim_weight) * l1 + ssim_weight * dssim

    val, grad = mx.value_and_grad(loss_fn)(pred)
    return val, grad


def _compute_psnr_np(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    w = mask[:, :, None]
    denom = float(w.sum() * 3.0)
    if denom < 1e-6:
        return 0.0
    mse = float((((pred - target) ** 2) * w).sum() / denom)
    if mse <= 1e-12:
        return 60.0
    return float(-10.0 * math.log10(mse))


def run_splat_sh2_refine_mlx(
    splat: Types.SPLAT,
    *,
    colmap_dataset_dir: str = "",
    target_images: Optional[torch.Tensor] = None,
    refine_masks: Optional[torch.Tensor] = None,
    protect_masks: Optional[torch.Tensor] = None,
    camera_info: Optional[Any] = None,
    steps: int = 600,
    learning_rate: float = 0.015,
    sh_rest_lr_ratio: float = 0.35,
    ssim_weight: float = 0.2,
    sh_reg_weight: float = 0.002,
    freeze_dc: bool = False,
    protect_threshold: float = 0.15,
    max_views: int = 16,
    max_resolution: int = 512,
    orbit_pitch_deg: float = 0.0,
    orbit_distance_mult: float = 1.0,
    orbit_fov_deg: float = 35.0,
    background: str = "#000000",
) -> tuple[Types.SPLAT, torch.Tensor, float, float, str]:
    """Frozen-geometry MLX differentiable SH2 directional sheen refinement via Metal kernels + Adam."""
    t0 = time.perf_counter()
    pos, scl, rot, opa, sh_in = _extract_splat_numpy(splat)
    n_splats = pos.shape[0]
    if n_splats == 0:
        raise ValueError("AtlantisSplatSH2RefineMLX: input splat is empty.")

    bg_rgb = _hex_to_rgb_tuple(background)

    # 1. Load target views & cameras (COLMAP dataset OR image batch + camera_info/orbit)
    cams: list[CameraSpec] = []
    targets_np: list[np.ndarray] = []
    alphas_np: list[np.ndarray] = []

    resolved_dir = _resolve_safe_dataset_dir(colmap_dataset_dir) if (colmap_dataset_dir or "").strip() else ""
    if resolved_dir:
        cams, targets_np, alphas_np = _load_colmap_dataset_views(
            resolved_dir, max_views=int(max_views), max_resolution=int(max_resolution)
        )
    elif target_images is not None:
        imgs_cpu = target_images[:, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0)
        b = int(imgs_cpu.shape[0])
        indices = np.linspace(0, b - 1, min(b, max(1, int(max_views))), dtype=np.int64)
        cam_items: Optional[list[dict]] = None
        if camera_info is not None:
            cam_items = camera_info if isinstance(camera_info, list) else [camera_info]
        for slot_i, b_idx in enumerate(indices):
            fr = imgs_cpu[int(b_idx)].numpy()
            ih, iw = fr.shape[:2]
            long_side = max(iw, ih)
            if max_resolution > 0 and long_side > max_resolution:
                ds = float(max_resolution) / float(long_side)
                nw = max(32, int(round(iw * ds)))
                nh = max(32, int(round(ih * ds)))
                fr = np.asarray(
                    Image.fromarray(np.clip(fr * 255.0, 0, 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                iw, ih = nw, nh
            if cam_items is not None:
                c_dict = cam_items[min(slot_i, len(cam_items) - 1)]
                cams.append(_camera_spec_from_camera_info(c_dict, width=iw, height=ih))
            else:
                yaw = 360.0 * float(slot_i) / max(len(indices), 1)
                cams.append(
                    _camera_spec_from_orbit(
                        pos,
                        yaw_deg=yaw,
                        pitch_deg=orbit_pitch_deg,
                        distance_mult=orbit_distance_mult,
                        fov_deg=orbit_fov_deg,
                        width=iw,
                        height=ih,
                    )
                )
            targets_np.append(np.ascontiguousarray(fr, dtype=np.float32))
            alphas_np.append(np.ones((ih, iw), dtype=np.float32))
    else:
        raise ValueError(
            "AtlantisSplatSH2RefineMLX requires either `colmap_dataset_dir` (from AtlantisMultiViewDA3ToSplat) "
            "or `target_images`."
        )

    num_views = len(cams)

    # 2. Precompute frozen-geometry tile caches & per-view loss masks ONCE before optimization
    view_caches: list[ProjectedViewCache] = []
    target_mx_list: list[mx.array] = []
    loss_mask_mx_list: list[mx.array] = []
    loss_mask_np_list: list[np.ndarray] = []
    g_keep_accum = np.zeros((n_splats,), dtype=np.float32)

    for v_idx in range(num_views):
        cam = cams[v_idx]
        vc = _project_splats_to_view_cache(pos, scl, rot, opa, cam)
        view_caches.append(vc)

        tgt = targets_np[v_idx]
        w_mask = alphas_np[v_idx].copy()
        if refine_masks is not None:
            w_mask = w_mask * _resize_mask_np(refine_masks, cam.height, cam.width, index=v_idx)
        if protect_masks is not None:
            p_mask = _resize_mask_np(protect_masks, cam.height, cam.width, index=v_idx)
            w_mask = w_mask * np.clip(1.0 - p_mask, 0.0, 1.0)
            if vc.num_vis > 0:
                _, gk = _visibility_attribution_mlx(vc, mx.zeros((cam.height, cam.width), dtype=mx.float32), mx.array(p_mask))
                mx.synchronize()
                g_keep_accum[vc.vis_indices_np] += np.asarray(gk, dtype=np.float32)

        # Composite target onto background where alpha < 1 so boundary pixels match renderer
        bg_arr = np.array(bg_rgb, dtype=np.float32)[None, None, :]
        a_exp = alphas_np[v_idx][:, :, None]
        tgt_comp = tgt * a_exp + bg_arr * (1.0 - a_exp)

        target_mx_list.append(mx.array(np.ascontiguousarray(tgt_comp, dtype=np.float32)))
        loss_mask_np_list.append(np.ascontiguousarray(w_mask, dtype=np.float32))
        loss_mask_mx_list.append(mx.array(np.ascontiguousarray(w_mask, dtype=np.float32)))

    # 3. Promote SH tensor to at least degree 2 (K >= 9) while keeping higher bands (if K=16) untouched
    k_in = int(sh_in.shape[1])
    k_out = max(k_in, 9)
    sh_full = np.zeros((n_splats, k_out, 3), dtype=np.float32)
    sh_full[:, :k_in, :] = sh_in

    sh2_mx = mx.array(sh_full[:, :9, :].copy())  # (N, 9, 3) trainable
    g_keep_mean = g_keep_accum / float(max(num_views, 1))
    trainable_splats = (g_keep_mean <= float(protect_threshold)).astype(np.float32)
    frozen_splat_count = int((trainable_splats == 0.0).sum())
    splat_mask_mx = mx.array(trainable_splats[:, None, None])  # (N, 1, 1)

    band_lr_scale = np.ones((1, 9, 1), dtype=np.float32)
    band_lr_scale[:, 0, :] = 0.0 if freeze_dc else 1.0
    band_lr_scale[:, 1:, :] = float(sh_rest_lr_ratio)
    band_lr_mx = mx.array(band_lr_scale)

    reg_mask = np.ones((1, 9, 1), dtype=np.float32)
    reg_mask[:, 0, :] = 0.0  # regularize only directional bands 1..8
    reg_mask_mx = mx.array(reg_mask)

    # Measure initial PSNR & render "before" image on view 0
    before_rgb_vis = _eval_sh_colors_mx(sh2_mx[view_caches[0].vis_indices_mx], view_caches[0].sh_basis_mx)
    before_img_mx, _ = _render_view_mlx(view_caches[0], before_rgb_vis, bg_rgb=bg_rgb)
    mx.synchronize()
    before_np = np.clip(np.asarray(before_img_mx, dtype=np.float32), 0.0, 1.0)
    init_psnrs: list[float] = []
    for vi in range(min(num_views, 6)):
        vc = view_caches[vi]
        rv = _eval_sh_colors_mx(sh2_mx[vc.vis_indices_mx], vc.sh_basis_mx)
        im, _ = _render_view_mlx(vc, rv, bg_rgb=bg_rgb)
        mx.synchronize()
        init_psnrs.append(_compute_psnr_np(np.asarray(im, dtype=np.float32), np.asarray(target_mx_list[vi], dtype=np.float32), loss_mask_np_list[vi]))
    initial_psnr = float(np.mean(init_psnrs)) if init_psnrs else 0.0

    # 4. Vectorized MLX Adam optimization loop over frozen-geometry tile caches
    m_adam = mx.zeros_like(sh2_mx)
    v_adam = mx.zeros_like(sh2_mx)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    total_steps = max(1, int(steps))
    base_lr = float(learning_rate)
    sh_reg = float(max(sh_reg_weight, 0.0))
    ssim_w = float(np.clip(ssim_weight, 0.0, 0.8))

    t_opt = time.perf_counter()
    for step in range(total_steps):
        vi = step % num_views
        vc = view_caches[vi]
        if vc.num_vis == 0:
            continue

        sh_vis = sh2_mx[vc.vis_indices_mx]  # (M, 9, 3)
        raw_rgb = mx.sum(sh_vis * vc.sh_basis_mx[:, :, None], axis=1) + 0.5
        rgb_vis = mx.clip(raw_rgb, 0.0, 1.0)
        pred_img, _ = _render_view_mlx(vc, rgb_vis, bg_rgb=bg_rgb)

        _, dL_dimg = _pixel_loss_and_grad_mx(
            pred_img,
            target_mx_list[vi],
            loss_mask_mx_list[vi],
            ssim_w,
        )
        grad_rgb_vis = _backward_rgb_mlx(vc, dL_dimg)  # (M, 3)

        # Pass gradient inside (0, 1) OR whenever descent pulls clamped raw_rgb back into [0, 1]
        pass_grad = (
            ((raw_rgb > 0.0) & (raw_rgb < 1.0))
            | ((raw_rgb >= 1.0) & (grad_rgb_vis > 0.0))
            | ((raw_rgb <= 0.0) & (grad_rgb_vis < 0.0))
        ).astype(mx.float32)
        grad_raw = grad_rgb_vis * pass_grad
        grad_sh_vis = grad_raw[:, None, :] * vc.sh_basis_mx[:, :, None]  # (M, 9, 3)

        # Scatter visible-splat gradients into full (N, 9, 3) buffer
        grad_full = mx.zeros_like(sh2_mx)
        grad_full = grad_full.at[vc.vis_indices_mx].add(grad_sh_vis)
        grad_full = grad_full * splat_mask_mx

        # Cosine LR decay + AdamW step (decoupled directional SH weight decay is scale-invariant)
        frac = float(step) / max(float(total_steps - 1), 1.0)
        lr_t = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        t_idx = step + 1
        m_adam = beta1 * m_adam + (1.0 - beta1) * grad_full
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad_full * grad_full)
        m_hat = m_adam / (1.0 - beta1 ** t_idx)
        v_hat = v_adam / (1.0 - beta2 ** t_idx)
        update = m_hat / (mx.sqrt(v_hat) + eps)
        if sh_reg > 0.0:
            update = update + (sh_reg * sh2_mx * reg_mask_mx) * splat_mask_mx
        sh2_mx = sh2_mx - (lr_t * band_lr_mx) * update

        # Keep lazy MLX graph bounded every 16 steps
        if (step + 1) % 16 == 0 or (step + 1) == total_steps:
            mx.synchronize()

    opt_seconds = time.perf_counter() - t_opt

    # Measure final PSNR & render side-by-side Before | After | Target preview on view 0
    after_rgb_vis = _eval_sh_colors_mx(sh2_mx[view_caches[0].vis_indices_mx], view_caches[0].sh_basis_mx)
    after_img_mx, _ = _render_view_mlx(view_caches[0], after_rgb_vis, bg_rgb=bg_rgb)
    mx.synchronize()
    after_np = np.clip(np.asarray(after_img_mx, dtype=np.float32), 0.0, 1.0)
    tgt0_np = np.clip(np.asarray(target_mx_list[0], dtype=np.float32), 0.0, 1.0)

    final_psnrs: list[float] = []
    for vi in range(min(num_views, 6)):
        vc = view_caches[vi]
        rv = _eval_sh_colors_mx(sh2_mx[vc.vis_indices_mx], vc.sh_basis_mx)
        im, _ = _render_view_mlx(vc, rv, bg_rgb=bg_rgb)
        mx.synchronize()
        final_psnrs.append(_compute_psnr_np(np.asarray(im, dtype=np.float32), np.asarray(target_mx_list[vi], dtype=np.float32), loss_mask_np_list[vi]))
    final_psnr = float(np.mean(final_psnrs)) if final_psnrs else 0.0

    triptych = np.concatenate([before_np, after_np, tgt0_np], axis=1)
    preview_t = torch.from_numpy(np.ascontiguousarray(triptych))[None]

    sh_full[:, :9, :] = np.asarray(sh2_mx, dtype=np.float32)
    refined = _pack_splat_torch(pos, scl, rot, opa, sh_full)

    report = {
        "splat_count": int(n_splats),
        "frozen_protected_splats": frozen_splat_count,
        "views_used": int(num_views),
        "steps": int(total_steps),
        "initial_psnr_db": round(initial_psnr, 2),
        "final_psnr_db": round(final_psnr, 2),
        "psnr_gain_db": round(final_psnr - initial_psnr, 2),
        "opt_seconds": round(opt_seconds, 2),
        "steps_per_sec": round(total_steps / max(opt_seconds, 1e-4), 1),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "sh_degree_out": int(round(math.sqrt(k_out)) - 1),
        "freeze_dc": bool(freeze_dc),
    }
    return refined, preview_t, initial_psnr, final_psnr, json.dumps(report, indent=2)


# ---------------------------------------------------------------------------
# Stage 06 Part C: Multi-Elevation SH2 QA Render Sweep & Validation Report
# ---------------------------------------------------------------------------

def _inspect_silhouette_frame_np(alpha_01: np.ndarray, alpha_cutoff_byte: int = 117) -> dict[str, Any]:
    """Exact OpenPersonGS scripts/sweep.py per-frame silhouette, border, and isolated-floater detector."""
    mask = (np.clip(alpha_01 * 255.0, 0.0, 255.0) > float(alpha_cutoff_byte)).astype(np.uint8)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_cc <= 1:
        return {"empty": True, "area": 0, "isolated_px": 0, "border_px": 0, "margin": [0, 0, 0, 0]}
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = [int(v) for v in stats[main]]
    envelope = cv2.dilate((lab == main).astype(np.uint8), np.ones((7, 7), np.uint8))
    isolated = int(np.count_nonzero(mask > envelope))
    border = int(mask[0].sum() + mask[-1].sum() + mask[1:-1, 0].sum() + mask[1:-1, -1].sum())
    return {
        "empty": False,
        "margin": [x, y, int(mask.shape[1]) - x - bw, int(mask.shape[0]) - y - bh],
        "area": area,
        "isolated_px": isolated,
        "border_px": border,
    }


def run_splat_qa_sweep_mlx(
    splat: Types.SPLAT,
    *,
    width: int = 512,
    height: int = 512,
    yaw_steps: int = 8,
    elevations_csv: str = "0, 18, -15",
    distance_mult: float = 1.0,
    fov_deg: float = 35.0,
    splat_scale: float = 1.0,
    background: str = "#808080",
    sweep_mode: str = "quick",
    before_splat: Optional[Types.SPLAT] = None,
    seam_gap_start_deg: float = 0.0,
    seam_gap_end_deg: float = 0.0,
    alpha_cutoff_byte: int = 117,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Render full view-dependent SH2 multi-elevation QA sweep (24-view quick or 1,080-view OpenPersonGS certified full),
    per-frame silhouette/floater/border inspection, 0.5-deg seam-gap continuity probe, optional A/B comparison, and PLY diagnostics."""
    t0 = time.perf_counter()
    pos, scl, rot, opa, sh = _extract_splat_numpy(splat)
    n_splats = pos.shape[0]
    w_img = max(64, int(width))
    h_img = max(64, int(height))
    is_full = (sweep_mode or "quick").strip().lower() in ("full", "full_1080")
    n_yaws = 360 if is_full else max(1, min(36, int(yaw_steps)))
    bg_rgb = _hex_to_rgb_tuple(background)
    cutoff = max(1, min(254, int(alpha_cutoff_byte)))

    elevs: list[float] = []
    for tok in (elevations_csv or "0, 18, -15").split(","):
        s = tok.strip()
        if s:
            try:
                elevs.append(float(s))
            except ValueError:
                pass
    if not elevs:
        elevs = [0.0, 18.0, -15.0]

    # Geometry & PLY health diagnostics (exact OpenPersonGS gaussian_ply.py checks)
    finite_pos = bool(np.all(np.isfinite(pos)))
    finite_sh = bool(np.all(np.isfinite(sh)))
    quat_err_max = float(np.max(np.abs(np.linalg.norm(rot.astype(np.float64), axis=1) - 1.0))) if n_splats > 0 else 0.0
    bbox_min = pos.min(axis=0).tolist() if n_splats > 0 else [0.0, 0.0, 0.0]
    bbox_max = pos.max(axis=0).tolist() if n_splats > 0 else [0.0, 0.0, 0.0]
    extents = [round(bbox_max[i] - bbox_min[i], 4) for i in range(3)]
    k_sh = int(sh.shape[1]) if n_splats > 0 else 1
    sh_degree = int(round(math.sqrt(max(k_sh, 1))) - 1)
    sh_rest_rms = float(np.sqrt(np.mean(sh[:, 1:, :] ** 2))) if (n_splats > 0 and k_sh > 1) else 0.0

    b_data = None
    if before_splat is not None:
        b_pos, b_scl, b_rot, b_opa, b_sh = _extract_splat_numpy(before_splat)
        b_data = (b_pos, b_scl, b_rot, b_opa, mx.array(b_sh))

    sh_mx = mx.array(sh)
    sweep_frames: list[np.ndarray] = []
    grid_rows: list[list[tuple[np.ndarray, str]]] = []
    coverage_by_elev: dict[str, float] = {}

    total_views = 0
    empty_views = 0
    border_clip_views = 0
    floater_views = 0
    max_isolated_px = 0
    risky_views: list[list[float]] = []
    min_margins: Optional[list[int]] = None
    ab_alerts_before = 0
    ab_rgb_diffs: list[float] = []

    sheet_stride = 45 if is_full else 1
    for elev in elevs:
        row_items: list[tuple[np.ndarray, str]] = []
        covs: list[float] = []
        for yi in range(n_yaws):
            yaw = float(yi) if is_full else (360.0 * float(yi) / float(n_yaws))
            cam = _camera_spec_from_orbit(
                pos,
                yaw_deg=yaw,
                pitch_deg=elev,
                distance_mult=distance_mult,
                fov_deg=fov_deg,
                width=w_img,
                height=h_img,
            )
            vc = _project_splats_to_view_cache(pos, scl, rot, opa, cam, splat_scale=splat_scale)
            rgb_vis = _eval_sh_colors_mx(sh_mx[vc.vis_indices_mx], vc.sh_basis_mx)
            img_mx, alpha_mx = _render_view_mlx(vc, rgb_vis, bg_rgb=bg_rgb)
            mx.synchronize()
            img_np = np.clip(np.asarray(img_mx, dtype=np.float32), 0.0, 1.0)
            alpha_np = np.clip(np.asarray(alpha_mx, dtype=np.float32), 0.0, 1.0)

            stat = _inspect_silhouette_frame_np(alpha_np, alpha_cutoff_byte=cutoff)
            total_views += 1
            if stat["empty"]:
                empty_views += 1
            if stat["border_px"] > 0:
                border_clip_views += 1
            if stat["isolated_px"] > 0:
                floater_views += 1
                max_isolated_px = max(max_isolated_px, int(stat["isolated_px"]))
            if stat["empty"] or stat["isolated_px"] > 0 or stat["border_px"] > 0:
                risky_views.append([round(yaw, 1), round(elev, 1)])
            if not stat["empty"]:
                mg = stat["margin"]
                min_margins = mg[:] if min_margins is None else [min(min_margins[k], mg[k]) for k in range(4)]

            covs.append(float(np.mean(alpha_np > 0.5)))
            keep_for_output = (not is_full) or (yi % sheet_stride == 0)
            if keep_for_output:
                if b_data is not None:
                    b_pos, b_scl, b_rot, b_opa, b_sh_mx = b_data
                    vcb = _project_splats_to_view_cache(b_pos, b_scl, b_rot, b_opa, cam, splat_scale=splat_scale)
                    rgb_b = _eval_sh_colors_mx(b_sh_mx[vcb.vis_indices_mx], vcb.sh_basis_mx)
                    img_b_mx, alpha_b_mx = _render_view_mlx(vcb, rgb_b, bg_rgb=bg_rgb)
                    mx.synchronize()
                    img_b = np.clip(np.asarray(img_b_mx, dtype=np.float32), 0.0, 1.0)
                    stat_b = _inspect_silhouette_frame_np(np.clip(np.asarray(alpha_b_mx, dtype=np.float32), 0.0, 1.0), cutoff)
                    if stat_b["empty"] or stat_b["isolated_px"] > 0 or stat_b["border_px"] > 0:
                        ab_alerts_before += 1
                    ab_rgb_diffs.append(float(np.mean(np.abs(img_np - img_b)) * 255.0))
                    pair = np.concatenate([img_b, img_np], axis=1)
                    sweep_frames.append(pair)
                    row_items.append((pair, f"A|B el={elev:+.0f} y={yaw:.0f}"))
                else:
                    sweep_frames.append(img_np)
                    flag = "!" if (stat["empty"] or stat["isolated_px"] or stat["border_px"]) else ""
                    row_items.append((img_np, f"el={elev:+.0f} y={yaw:.0f}{flag}"))
        grid_rows.append(row_items)
        coverage_by_elev[f"{elev:+.0f}deg"] = round(float(np.mean(covs)), 4)

    # Optional OpenPersonGS 0.5-deg seam-gap continuity motion probe
    seam_probe_report: Optional[dict[str, Any]] = None
    if float(seam_gap_end_deg) > float(seam_gap_start_deg) + 0.25:
        gap_span = min(float(seam_gap_end_deg) - float(seam_gap_start_deg), 60.0)
        n_probe = max(2, int(round(gap_span / 0.5)) + 1)
        probe_yaws = [float(seam_gap_start_deg) + 0.5 * j for j in range(n_probe)]
        motion_by_pitch: list[dict[str, Any]] = []
        for elev in elevs:
            last_rgb: Optional[np.ndarray] = None
            diffs: list[float] = []
            for pyaw in probe_yaws:
                cam = _camera_spec_from_orbit(
                    pos, yaw_deg=pyaw, pitch_deg=elev,
                    distance_mult=distance_mult, fov_deg=fov_deg,
                    width=min(w_img, 384), height=min(h_img, 512),
                )
                vc = _project_splats_to_view_cache(pos, scl, rot, opa, cam, splat_scale=splat_scale)
                rgb_vis = _eval_sh_colors_mx(sh_mx[vc.vis_indices_mx], vc.sh_basis_mx)
                img_mx, _ = _render_view_mlx(vc, rgb_vis, bg_rgb=bg_rgb)
                mx.synchronize()
                cur = np.clip(np.asarray(img_mx, dtype=np.float32), 0.0, 1.0) * 255.0
                if last_rgb is not None:
                    diffs.append(float(np.mean(np.abs(cur - last_rgb))))
                last_rgb = cur
            if diffs:
                k_max = int(np.argmax(diffs))
                motion_by_pitch.append(
                    {
                        "pitch": round(elev, 1),
                        "worst_pair_yaw": [round(probe_yaws[k_max], 2), round(probe_yaws[k_max + 1], 2)],
                        "mean_rgb_diff": round(float(np.mean(diffs)), 4),
                        "p95_rgb_diff": round(float(np.percentile(diffs, 95.0)), 4),
                        "max_rgb_diff": round(float(max(diffs)), 4),
                    }
                )
        seam_probe_report = {
            "range_deg": [round(float(seam_gap_start_deg), 2), round(float(seam_gap_start_deg) + gap_span, 2), 0.5],
            "views_per_pitch": n_probe,
            "by_pitch": motion_by_pitch,
        }

    # Assemble labeled contact sheet (downscaled per tile so contact sheet stays crisp & manageable)
    n_cols = max(len(r) for r in grid_rows)
    tile_w = min(w_img * (2 if b_data is not None else 1), 384 if b_data is not None else 256)
    tile_h = max(64, int(round((tile_w / (2.0 if b_data is not None else 1.0)) * (h_img / max(float(w_img), 1.0)))))
    sheet = Image.new("RGB", (tile_w * n_cols, tile_h * len(elevs)), color=(24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for r_idx, row_items in enumerate(grid_rows):
        for c_idx, (img_np, label) in enumerate(row_items):
            pil = Image.fromarray(np.round(img_np * 255.0).astype(np.uint8)).resize((tile_w, tile_h), Image.BILINEAR)
            ox, oy = c_idx * tile_w, r_idx * tile_h
            sheet.paste(pil, (ox, oy))
            draw.rectangle([ox + 4, oy + 4, ox + 132, oy + 20], fill=(0, 0, 0))
            draw.text((ox + 8, oy + 6), label, fill=(255, 110, 110) if label.endswith("!") else (255, 255, 255))

    sheet_np = np.asarray(sheet, dtype=np.float32) / 255.0
    sweep_t = torch.from_numpy(np.ascontiguousarray(np.stack(sweep_frames, axis=0)))
    sheet_t = torch.from_numpy(np.ascontiguousarray(sheet_np))[None]

    report: dict[str, Any] = {
        "sweep_mode": "full_1080" if is_full else "quick",
        "total_views_audited": int(total_views),
        "zero_alerts": bool(len(risky_views) == 0),
        "alert_count": int(len(risky_views)),
        "empty_views": int(empty_views),
        "border_clip_views": int(border_clip_views),
        "floater_views": int(floater_views),
        "max_isolated_floater_px": int(max_isolated_px),
        "min_margin_ltrb_px": min_margins if min_margins is not None else [0, 0, 0, 0],
        "risky_views_sample": risky_views[:24],
        "splat_count": int(n_splats),
        "sh_degree": sh_degree,
        "sh_rest_rms": round(sh_rest_rms, 5),
        "all_finite": bool(finite_pos and finite_sh),
        "quaternion_error_max": round(quat_err_max, 6),
        "opacity_p50_p95": (
            [round(float(np.quantile(opa, 0.5)), 4), round(float(np.quantile(opa, 0.95)), 4)]
            if n_splats > 0
            else [0.0, 0.0]
        ),
        "scale_p50_p95": (
            [round(float(np.quantile(scl, 0.5)), 5), round(float(np.quantile(scl, 0.95)), 5)]
            if n_splats > 0
            else [0.0, 0.0]
        ),
        "bbox_extents_xyz": extents,
        "elevations_deg": elevs,
        "yaw_steps": n_yaws,
        "mean_coverage_by_elevation": coverage_by_elev,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    if seam_probe_report is not None:
        report["seam_gap_motion_probe"] = seam_probe_report
    if b_data is not None:
        report["ab_compare"] = {
            "before_alerts_on_sampled_views": int(ab_alerts_before),
            "mean_abs_rgb_diff_0_255": round(float(np.mean(ab_rgb_diffs)) if ab_rgb_diffs else 0.0, 4),
        }
    return sweep_t, sheet_t, json.dumps(report, indent=2)


# ---------------------------------------------------------------------------
# Stage 05: Full Unfrozen 3DGS / 2DGS / MCMC Training via amirhossein-razlighi/mlx3D (MIT)
# ---------------------------------------------------------------------------

MLX3D_TRAIN_METHODS = ["vanilla", "2dgs", "mcmc"]

MLX3D_QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "custom": {},
    "fast_preview": {
        "steps": 1500, "sh_degree": 2, "max_gaussians": 150000,
        "max_views": 24, "max_resolution": 512, "densify_from": 200, "densify_until": 1200,
    },
    "openpersongs_base_raw": {
        "steps": 8500, "sh_degree": 0, "max_gaussians": 180000,
        "max_views": 60, "max_resolution": 576, "densify_from": 500, "densify_until": 6000,
    },
    "openpersongs_base_corrected": {
        "steps": 6400, "sh_degree": 0, "max_gaussians": 150000,
        "max_views": 60, "max_resolution": 576, "densify_from": 400, "densify_until": 4800,
    },
    "openpersongs_v1_refine": {
        "steps": 8500, "sh_degree": 0, "max_gaussians": 850000,
        "max_views": 60, "max_resolution": 768, "densify_from": 500, "densify_until": 6500,
    },
    "openpersongs_v2_studio": {
        "steps": 10000, "sh_degree": 2, "max_gaussians": 1650000,
        "max_views": 60, "max_resolution": 1024, "densify_from": 500, "densify_until": 7500,
    },
}


def _load_colmap_points3d_txt(dataset_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Read initial 3D points + RGB from COLMAP sparse/0/points3D.txt."""
    pt_path = os.path.join(dataset_dir, "sparse", "0", "points3D.txt")
    if not os.path.isfile(pt_path):
        raise FileNotFoundError(f"COLMAP points3D.txt not found at {pt_path}")
    xyzs: list[tuple[float, float, float]] = []
    rgbs: list[tuple[float, float, float]] = []
    with open(pt_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 7:
                continue
            xyzs.append((float(parts[1]), float(parts[2]), float(parts[3])))
            rgbs.append((float(parts[4]) / 255.0, float(parts[5]) / 255.0, float(parts[6]) / 255.0))
    if not xyzs:
        raise ValueError(f"No 3D points found in {pt_path}")
    return np.asarray(xyzs, dtype=np.float32), np.asarray(rgbs, dtype=np.float32)


def run_mlx3d_splat_train(
    *,
    colmap_dataset_dir: str = "",
    init_splat: Optional[Types.SPLAT] = None,
    target_images: Optional[torch.Tensor] = None,
    target_masks: Optional[torch.Tensor] = None,
    camera_info: Optional[Any] = None,
    method: str = "vanilla",
    quality_preset: str = "custom",
    steps: int = 1500,
    sh_degree: int = 3,
    max_gaussians: int = 150000,
    lambda_dssim: float = 0.2,
    alpha_mode: str = "transparent",
    lambda_alpha: float = 1.0,
    random_background: bool = True,
    appearance_compensation: bool = True,
    antialias: bool = True,
    densify_from: int = 200,
    densify_until: int = 1200,
    densify_every: int = 100,
    max_views: int = 20,
    max_resolution: int = 512,
    orbit_pitch_deg: float = 0.0,
    orbit_distance_mult: float = 1.0,
    orbit_fov_deg: float = 35.0,
    low_memory: bool = False,
) -> tuple[Types.SPLAT, torch.Tensor, float, float, str]:
    """Full unfrozen 3DGS / 2DGS / MCMC training on Apple Silicon Metal via amirhossein-razlighi/mlx3D (MIT)."""
    preset_cfg = MLX3D_QUALITY_PRESETS.get((quality_preset or "custom").strip(), {})
    if preset_cfg:
        steps = int(preset_cfg["steps"])
        sh_degree = int(preset_cfg["sh_degree"])
        max_gaussians = int(preset_cfg["max_gaussians"])
        max_views = int(preset_cfg["max_views"])
        max_resolution = int(preset_cfg["max_resolution"])
        densify_from = int(preset_cfg["densify_from"])
        densify_until = int(preset_cfg["densify_until"])
    try:
        from mlx3d.cameras import Camera as MLX3DCamera
        from mlx3d.splatting import GaussianModel, GaussianTrainer, TrainerConfig
        from mlx3d.splatting.sh import num_sh_bases
    except ImportError as exc:
        raise ImportError(
            "MLX3DSplatTrainer requires `mlx3d` (MIT, amirhossein-razlighi/mlx3D). "
            "Install with: pip install mlx3d"
        ) from exc

    t0 = time.perf_counter()
    resolved_dir = _resolve_safe_dataset_dir(colmap_dataset_dir) if (colmap_dataset_dir or "").strip() else ""

    cams: list[CameraSpec] = []
    targets_np: list[np.ndarray] = []
    alphas_np: list[np.ndarray] = []

    if resolved_dir:
        cams, targets_np, alphas_np = _load_colmap_dataset_views(
            resolved_dir, max_views=int(max_views), max_resolution=int(max_resolution)
        )
    elif target_images is not None:
        if init_splat is None:
            raise ValueError("MLX3DSplatTrainer requires `init_splat` when training from `target_images` without `colmap_dataset_dir`.")
        pos_ref, _, _, _, _ = _extract_splat_numpy(init_splat)
        imgs_cpu = target_images[:, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0)
        b = int(imgs_cpu.shape[0])
        indices = np.linspace(0, b - 1, min(b, max(1, int(max_views))), dtype=np.int64)
        cam_items = (camera_info if isinstance(camera_info, list) else [camera_info]) if camera_info is not None else None
        for slot_i, b_idx in enumerate(indices):
            fr = imgs_cpu[int(b_idx)].numpy()
            ih, iw = fr.shape[:2]
            long_side = max(iw, ih)
            if max_resolution > 0 and long_side > max_resolution:
                ds = float(max_resolution) / float(long_side)
                nw, nh = max(32, int(round(iw * ds))), max(32, int(round(ih * ds)))
                fr = np.asarray(
                    Image.fromarray(np.clip(fr * 255.0, 0, 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                iw, ih = nw, nh
            if cam_items is not None:
                c_dict = cam_items[min(slot_i, len(cam_items) - 1)]
                cams.append(_camera_spec_from_camera_info(c_dict, width=iw, height=ih))
            else:
                yaw = 360.0 * float(slot_i) / max(len(indices), 1)
                cams.append(
                    _camera_spec_from_orbit(
                        pos_ref, yaw_deg=yaw, pitch_deg=orbit_pitch_deg,
                        distance_mult=orbit_distance_mult, fov_deg=orbit_fov_deg,
                        width=iw, height=ih,
                    )
                )
            targets_np.append(np.ascontiguousarray(fr, dtype=np.float32))
            if target_masks is not None:
                alphas_np.append(_resize_mask_np(target_masks, ih, iw, index=int(b_idx)))
            else:
                alphas_np.append(np.ones((ih, iw), dtype=np.float32))
    else:
        raise ValueError(
            "MLX3DSplatTrainer requires either `colmap_dataset_dir` (from AtlantisMultiViewDA3ToSplat) "
            "or `init_splat` + `target_images`."
        )

    num_views = len(cams)
    target_sh_deg = max(0, min(3, int(sh_degree)))
    k_target = num_sh_bases(target_sh_deg)

    # Build initial GaussianModel from init_splat OR COLMAP points3D.txt
    if init_splat is not None:
        pos0, scl0, rot0, opa0, sh0 = _extract_splat_numpy(init_splat)
        n0 = pos0.shape[0]
        opa_clip = np.clip(opa0, 1e-5, 1.0 - 1e-5)
        opa_logit = np.log(opa_clip / (1.0 - opa_clip)).astype(np.float32)
        log_scl = np.log(np.maximum(scl0, 1e-6)).astype(np.float32)
        sh_dc = sh0[:, :1, :].astype(np.float32)
        sh_rest = np.zeros((n0, k_target - 1, 3), dtype=np.float32)
        k_copy = min(sh0.shape[1] - 1, k_target - 1)
        if k_copy > 0:
            sh_rest[:, :k_copy, :] = sh0[:, 1 : 1 + k_copy, :]
        model = GaussianModel(
            {
                "means": mx.array(pos0),
                "scales": mx.array(log_scl),
                "quats": mx.array(rot0),
                "opacities": mx.array(opa_logit),
                "sh_dc": mx.array(sh_dc),
                "sh_rest": mx.array(sh_rest),
            },
            sh_degree=target_sh_deg,
        )
        model.active_sh_degree = min(target_sh_deg, max(0, int(round(math.sqrt(sh0.shape[1])) - 1)))
    else:
        pts_xyz, pts_rgb = _load_colmap_points3d_txt(resolved_dir)
        model = GaussianModel.from_points(
            mx.array(pts_xyz),
            colors=mx.array(pts_rgb),
            sh_degree=target_sh_deg,
            initial_opacity=0.2,
        )

    # Compute scene extent from camera positions for proper positional LR scaling
    cam_centers = np.stack([c.eye for c in cams], axis=0)
    cam_dists = np.linalg.norm(cam_centers - cam_centers.mean(axis=0, keepdims=True), axis=-1)
    scene_extent = max(float(np.max(cam_dists)) * 1.1, 1.0) if num_views > 1 else 2.0

    # Convert CameraSpec -> mlx3d.cameras.Camera (both use exact OpenCV/COLMAP convention!)
    mlx_cams: list[Any] = []
    mlx_targets: list[mx.array] = []
    mlx_masks: list[Optional[mx.array]] = []
    has_non_trivial_alpha = False
    for vi in range(num_views):
        c = cams[vi]
        t_vec = -(c.W_mat @ c.eye)
        mlx_cams.append(
            MLX3DCamera(
                R=mx.array(c.W_mat),
                t=mx.array(t_vec.astype(np.float32)),
                fx=c.fx,
                fy=c.fy,
                cx=c.cx,
                cy=c.cy,
                width=c.width,
                height=c.height,
            )
        )
        mlx_targets.append(mx.array(targets_np[vi]))
        a = alphas_np[vi]
        if float(a.min()) < 0.99:
            has_non_trivial_alpha = True
            mlx_masks.append(mx.array(a))
        else:
            mlx_masks.append(None)

    total_steps = max(20, int(steps))
    sh_inc = max(100, total_steps // max(target_sh_deg + 1, 1))
    cfg = TrainerConfig(
        method=method if method in MLX3D_TRAIN_METHODS else "vanilla",
        lr_means_max_steps=max(total_steps, 1000),
        lambda_dssim=float(np.clip(lambda_dssim, 0.0, 0.8)),
        antialias=bool(antialias),
        alpha_mode=alpha_mode if alpha_mode in ("masked", "transparent") else "transparent",
        lambda_alpha=float(lambda_alpha),
        random_background=bool(random_background and has_non_trivial_alpha),
        appearance=bool(appearance_compensation and num_views > 1),
        densify_from=max(50, min(int(densify_from), total_steps)),
        densify_until=max(0, min(int(densify_until), total_steps)),
        densify_every=max(25, int(densify_every)),
        opacity_reset_every=max(500, total_steps // 2),
        sh_increase_every=sh_inc,
        max_gaussians=int(max_gaussians) if max_gaussians > 0 else None,
        low_memory=bool(low_memory),
    )
    trainer = GaussianTrainer(model, config=cfg, scene_extent=scene_extent, num_views=num_views)

    # Measure initial view-0 render & PSNR
    bg_zero = mx.zeros((3,), dtype=mx.float32)
    r0 = model.render(mlx_cams[0], background=bg_zero, antialias=bool(antialias))
    mx.synchronize()
    before_np = np.clip(np.asarray(r0["image"], dtype=np.float32), 0.0, 1.0)
    mask0_np = alphas_np[0]
    tgt0_comp = targets_np[0] * mask0_np[:, :, None]
    initial_psnr = _compute_psnr_np(before_np, tgt0_comp, np.ones_like(mask0_np))

    # Full unfrozen MLX Metal training loop (moves means, scales, quats, opacities, SH + densifies!)
    t_train = time.perf_counter()
    rng = np.random.default_rng(42)
    order = np.arange(num_views)
    for step in range(total_steps):
        if step % num_views == 0:
            rng.shuffle(order)
        vi = int(order[step % num_views])
        trainer.step(
            mlx_cams[vi],
            mlx_targets[vi],
            mask=mlx_masks[vi],
            view_index=vi if cfg.appearance else None,
        )
    mx.synchronize()
    train_seconds = time.perf_counter() - t_train

    # Measure final view-0 render & PSNR
    r1 = model.render(mlx_cams[0], background=bg_zero, antialias=bool(antialias))
    mx.synchronize()
    after_np = np.clip(np.asarray(r1["image"], dtype=np.float32), 0.0, 1.0)
    final_psnr = _compute_psnr_np(after_np, tgt0_comp, np.ones_like(mask0_np))

    triptych = np.concatenate([before_np, after_np, np.clip(tgt0_comp, 0.0, 1.0)], axis=1)
    preview_t = torch.from_numpy(np.ascontiguousarray(triptych))[None]

    # Convert trained mlx3d.GaussianModel back to ComfyUI Types.SPLAT
    means_np = np.asarray(model.params["means"], dtype=np.float32)
    scales_np = np.asarray(model.scales_act, dtype=np.float32)
    quats_raw = np.asarray(model.params["quats"], dtype=np.float32)
    quats_np = quats_raw / np.maximum(np.linalg.norm(quats_raw, axis=-1, keepdims=True), 1e-8)
    opas_np = np.asarray(model.opacities_act, dtype=np.float32)
    sh_np = np.asarray(model.sh, dtype=np.float32)

    out_splat = _pack_splat_torch(means_np, scales_np, quats_np, opas_np, sh_np)
    report = {
        "backend": "mlx3d (amirhossein-razlighi/mlx3D, MIT)",
        "method": cfg.method,
        "views_used": int(num_views),
        "steps": int(total_steps),
        "final_gaussians": int(means_np.shape[0]),
        "sh_degree": int(model.active_sh_degree),
        "initial_psnr_db": round(initial_psnr, 2),
        "final_psnr_db": round(final_psnr, 2),
        "psnr_gain_db": round(final_psnr - initial_psnr, 2),
        "train_seconds": round(train_seconds, 2),
        "steps_per_sec": round(total_steps / max(train_seconds, 1e-4), 1),
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    return out_splat, preview_t, initial_psnr, final_psnr, json.dumps(report, indent=2)

"""Apple Silicon–native MiniMax H3 360-degree orbit -> 3D Gaussian Splat -> Mesh utilities.

Implements:
- AtlantisOrbitSubjectPrep: centers a BiRefNet-masked subject on a shadowless neutral mid-grey void
  sized to multiples of 32 for MiniMax H3 first+last-frame (FL2V) 360-degree orbital generation.
- AtlantisMultiViewDA3ToSplat: fuses multi-view Depth Anything 3 camera poses, depth, confidence, and
  optional per-frame BiRefNet foreground masks into an oriented voxel-merged ComfyUI SPLAT (.ply)
  ready for SplatToMesh -> SaveGLB, plus optional COLMAP+RGBA dataset export for Metal 3DGS refinement
  in ArthurBrussee/brush.
"""

from __future__ import annotations

import math
import os
from io import BytesIO
from typing import Optional

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from comfy_api.latest import Types
from comfy_extras.nodes_gaussian_splat import SplatToFile3D

_SH_C0 = 0.28209479177387814


def _rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a batch of (N, 3, 3) proper rotation matrices to unit quaternions (N, 4) in wxyz order."""
    r00, r01, r02 = rot[:, 0, 0], rot[:, 0, 1], rot[:, 0, 2]
    r10, r11, r12 = rot[:, 1, 0], rot[:, 1, 1], rot[:, 1, 2]
    r20, r21, r22 = rot[:, 2, 0], rot[:, 2, 1], rot[:, 2, 2]

    trace = r00 + r11 + r22
    q = np.empty((rot.shape[0], 4), dtype=np.float32)

    m0 = trace > 0.0
    if np.any(m0):
        s = np.sqrt(np.maximum(trace[m0] + 1.0, 1e-12)) * 2.0
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (r21[m0] - r12[m0]) / s
        q[m0, 2] = (r02[m0] - r20[m0]) / s
        q[m0, 3] = (r10[m0] - r01[m0]) / s

    m1 = (~m0) & (r00 >= r11) & (r00 >= r22)
    if np.any(m1):
        s = np.sqrt(np.maximum(1.0 + r00[m1] - r11[m1] - r22[m1], 1e-12)) * 2.0
        q[m1, 0] = (r21[m1] - r12[m1]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (r01[m1] + r10[m1]) / s
        q[m1, 3] = (r02[m1] + r20[m1]) / s

    m2 = (~m0) & (~m1) & (r11 >= r22)
    if np.any(m2):
        s = np.sqrt(np.maximum(1.0 + r11[m2] - r00[m2] - r22[m2], 1e-12)) * 2.0
        q[m2, 0] = (r02[m2] - r20[m2]) / s
        q[m2, 1] = (r01[m2] + r10[m2]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (r12[m2] + r21[m2]) / s

    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m3):
        s = np.sqrt(np.maximum(1.0 + r22[m3] - r00[m3] - r11[m3], 1e-12)) * 2.0
        q[m3, 0] = (r10[m3] - r01[m3]) / s
        q[m3, 1] = (r02[m3] + r20[m3]) / s
        q[m3, 2] = (r12[m3] + r21[m3]) / s
        q[m3, 3] = 0.25 * s

    norm = np.linalg.norm(q, axis=1, keepdims=True)
    return q / np.maximum(norm, 1e-8)


def _normals_to_surfel_quats(normals: np.ndarray) -> np.ndarray:
    """Build unit wxyz quaternions whose local +Z axis aligns with each outward unit normal (N, 3)."""
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    # Pick a stable reference axis not parallel to n
    ref = np.zeros_like(n)
    use_x = np.abs(n[:, 0]) < 0.9
    ref[use_x, 0] = 1.0
    ref[~use_x, 1] = 1.0

    t1 = np.cross(ref, n)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-8)
    t2 = np.cross(n, t1)
    t2 /= np.maximum(np.linalg.norm(t2, axis=1, keepdims=True), 1e-8)

    rot = np.stack([t1, t2, n], axis=-1).astype(np.float32)  # columns are (t1, t2, n), det = +1
    return _rotmat_to_quat_wxyz(rot)


def _erode_mask_2d(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Morphologically erode a (B, H, W) float mask in [0, 1] by `radius` pixels."""
    r = int(radius)
    if r <= 0:
        return mask
    k = 2 * r + 1
    inv = 1.0 - mask.unsqueeze(1)
    dilated = F.max_pool2d(inv, kernel_size=k, stride=1, padding=r)
    return (1.0 - dilated).squeeze(1)


def _feather_mask_2d(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Softly box-blur a (B, H, W) mask edge by `radius` pixels."""
    r = int(radius)
    if r <= 0:
        return mask
    k = 2 * r + 1
    return F.avg_pool2d(mask.unsqueeze(1), kernel_size=k, stride=1, padding=r).squeeze(1)


def prep_orbit_subject_on_void(
    image: torch.Tensor,
    foreground_mask: Optional[torch.Tensor],
    target_width: int,
    target_height: int,
    subject_fill_ratio: float,
    bg_gray_level: float,
    mask_feather_px: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Center a masked subject on a shadowless neutral grey void for clean 360-degree H3 orbits."""
    w_out = max(64, (int(target_width) // 32) * 32)
    h_out = max(64, (int(target_height) // 32) * 32)
    fill = float(np.clip(subject_fill_ratio, 0.25, 0.98))
    bg = float(np.clip(bg_gray_level, 0.0, 1.0))

    img_cpu = image[:, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0)
    b_size, h_in, w_in, _ = img_cpu.shape

    if foreground_mask is not None:
        m = foreground_mask.detach().cpu().to(torch.float32).clamp(0.0, 1.0)
        if m.ndim == 2:
            m = m.unsqueeze(0)
        if m.shape[0] == 1 and b_size > 1:
            m = m.expand(b_size, -1, -1)
        if m.shape[-2] != h_in or m.shape[-1] != w_in:
            m = F.interpolate(m.unsqueeze(1), size=(h_in, w_in), mode="bilinear", align_corners=False).squeeze(1)
        if mask_feather_px > 0:
            m = _feather_mask_2d(m, mask_feather_px)
    else:
        m = torch.ones((b_size, h_in, w_in), dtype=torch.float32)

    out_imgs: list[torch.Tensor] = []
    out_masks: list[torch.Tensor] = []

    for idx in range(b_size):
        frame = img_cpu[idx]  # (H, W, 3)
        alpha = m[idx]        # (H, W)

        ys, xs = torch.where(alpha > 0.1)
        if ys.numel() > 16:
            y0 = max(0, int(ys.min().item()) - 2)
            y1 = min(h_in, int(ys.max().item()) + 3)
            x0 = max(0, int(xs.min().item()) - 2)
            x1 = min(w_in, int(xs.max().item()) + 3)
        else:
            y0, y1, x0, x1 = 0, h_in, 0, w_in

        crop_img = frame[y0:y1, x0:x1]  # (ch, cw, 3)
        crop_a = alpha[y0:y1, x0:x1]    # (ch, cw)
        ch, cw = int(crop_img.shape[0]), int(crop_img.shape[1])

        scale = min((w_out * fill) / max(cw, 1), (h_out * fill) / max(ch, 1))
        nw = max(1, min(w_out, int(round(cw * scale))))
        nh = max(1, min(h_out, int(round(ch * scale))))

        res_img = F.interpolate(
            crop_img.permute(2, 0, 1).unsqueeze(0),
            size=(nh, nw),
            mode="bicubic",
            align_corners=False,
        ).clamp(0.0, 1.0)[0].permute(1, 2, 0)
        res_a = F.interpolate(
            crop_a.unsqueeze(0).unsqueeze(0),
            size=(nh, nw),
            mode="bilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)[0, 0]

        canvas_img = torch.full((h_out, w_out, 3), bg, dtype=torch.float32)
        canvas_a = torch.zeros((h_out, w_out), dtype=torch.float32)

        py = (h_out - nh) // 2
        px = (w_out - nw) // 2
        a3 = res_a.unsqueeze(-1)
        canvas_img[py:py + nh, px:px + nw] = res_img * a3 + bg * (1.0 - a3)
        canvas_a[py:py + nh, px:px + nw] = res_a

        out_imgs.append(canvas_img)
        out_masks.append(canvas_a)

    return torch.stack(out_imgs, dim=0), torch.stack(out_masks, dim=0), w_out, h_out


def _export_colmap_brush_dataset(
    images_np: np.ndarray,
    masks_np: Optional[np.ndarray],
    extrinsics_list: list[tuple[np.ndarray, np.ndarray]],
    intrinsics_list: list[np.ndarray],
    points_xyz: np.ndarray,
    points_rgb: np.ndarray,
    dataset_prefix: str,
) -> str:
    """Export RGBA frames + COLMAP sparse/0 (cameras.txt, images.txt, points3D.txt) for ArthurBrussee/brush."""
    output_dir = folder_paths.get_output_directory()
    full_folder, base, counter, _, _ = folder_paths.get_save_image_path(dataset_prefix, output_dir)
    dataset_dir = os.path.join(full_folder, f"{base}_{counter:05d}")
    img_dir = os.path.join(dataset_dir, "images")
    sparse_dir = os.path.join(dataset_dir, "sparse", "0")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(sparse_dir, exist_ok=True)

    num_views, h, w, _ = images_np.shape
    cam_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: {num_views}",
    ]
    img_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {num_views}",
    ]

    for i in range(num_views):
        fname = f"frame_{i:04d}.png"
        rgb_u8 = np.clip(np.round(images_np[i] * 255.0), 0, 255).astype(np.uint8)
        if masks_np is not None:
            a_u8 = np.clip(np.round(masks_np[i] * 255.0), 0, 255).astype(np.uint8)
            rgba = np.concatenate([rgb_u8, a_u8[:, :, None]], axis=-1)
            Image.fromarray(rgba, mode="RGBA").save(os.path.join(img_dir, fname))
        else:
            Image.fromarray(rgb_u8, mode="RGB").save(os.path.join(img_dir, fname))

        k = intrinsics_list[i]
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        cam_id = i + 1
        cam_lines.append(f"{cam_id} PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}")

        rot, trans = extrinsics_list[i]
        quat = _rotmat_to_quat_wxyz(rot[None])[0]
        img_lines.append(
            f"{cam_id} {quat[0]:.8f} {quat[1]:.8f} {quat[2]:.8f} {quat[3]:.8f} "
            f"{trans[0]:.8f} {trans[1]:.8f} {trans[2]:.8f} {cam_id} {fname}"
        )
        img_lines.append("")

    with open(os.path.join(sparse_dir, "cameras.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(cam_lines) + "\n")
    with open(os.path.join(sparse_dir, "images.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(img_lines) + "\n")

    # Write up to 50,000 initial 3D points so Brush converges fast from clean surface geometry
    n_pts = int(points_xyz.shape[0])
    max_init = 50000
    if n_pts > max_init:
        step = max(1, n_pts // max_init)
        sel = np.arange(0, n_pts, step, dtype=np.int64)[:max_init]
        pts_sub = points_xyz[sel]
        rgb_sub = points_rgb[sel]
    else:
        pts_sub = points_xyz
        rgb_sub = points_rgb

    rgb_u8 = np.clip(np.round(rgb_sub * 255.0), 0, 255).astype(np.uint8)
    pt_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
        f"# Number of points: {pts_sub.shape[0]}",
    ]
    for idx in range(pts_sub.shape[0]):
        x, y, z = pts_sub[idx]
        r, g, b = rgb_u8[idx]
        pt_lines.append(f"{idx + 1} {x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)} 0.0")

    with open(os.path.join(sparse_dir, "points3D.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(pt_lines) + "\n")

    return dataset_dir


def da3_multiview_to_splat(
    da3_geometry: dict,
    foreground_masks: Optional[torch.Tensor],
    mask_threshold: float,
    mask_erode_px: int,
    confidence_threshold: float,
    edge_gradient_threshold: float,
    voxel_resolution: int,
    point_scale_mult: float,
    max_gaussians: int,
    export_brush_dataset: bool,
    dataset_prefix: str,
) -> tuple[Types.SPLAT, Types.File3D, str]:
    """Fuse multi-view DA3 depth/poses + BiRefNet masks into a ComfyUI SPLAT (.ply) and optional Brush dataset."""
    depth_t = da3_geometry["depth"].detach().cpu().to(torch.float32)    # (S, H, W)
    image_t = da3_geometry["image"].detach().cpu().to(torch.float32)    # (S, H, W, 3)
    conf_t = da3_geometry.get("confidence")
    if conf_t is not None:
        conf_t = conf_t.detach().cpu().to(torch.float32)
    sky_t = da3_geometry.get("sky")
    if sky_t is not None:
        sky_t = sky_t.detach().cpu().to(torch.float32)

    extrinsics_t = da3_geometry.get("extrinsics")  # (1, S, 3, 4)
    intrinsics_t = da3_geometry.get("intrinsics")  # (1, S, 3, 3)

    num_views, h, w = int(depth_t.shape[0]), int(depth_t.shape[1]), int(depth_t.shape[2])

    # Align optional foreground masks to (S, H, W)
    masks_aligned: Optional[torch.Tensor] = None
    masks_eroded: Optional[torch.Tensor] = None
    if foreground_masks is not None:
        m = foreground_masks.detach().cpu().to(torch.float32).clamp(0.0, 1.0)
        if m.ndim == 2:
            m = m.unsqueeze(0)
        if m.shape[0] != num_views:
            if m.shape[0] == 1:
                m = m.expand(num_views, -1, -1)
            else:
                idx = torch.linspace(0, m.shape[0] - 1, num_views).round().long()
                m = m[idx]
        if m.shape[-2] != h or m.shape[-1] != w:
            m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
        masks_aligned = m
        masks_eroded = _erode_mask_2d(m, mask_erode_px) if mask_erode_px > 0 else m

    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32), indexing="xy")
    pix_hom = np.stack([u_grid, v_grid, np.ones_like(u_grid)], axis=-1)  # (H, W, 3)

    all_pos: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    all_scl: list[np.ndarray] = []
    all_wgt: list[np.ndarray] = []

    raw_extrinsics: list[tuple[np.ndarray, np.ndarray]] = []
    raw_intrinsics: list[np.ndarray] = []

    for b in range(num_views):
        d = depth_t[b].numpy()
        rgb = image_t[b].numpy()

        if intrinsics_t is not None:
            k_mat = intrinsics_t[0, b].detach().cpu().to(torch.float32).numpy()
        else:
            f_est = float(w) * 0.7
            k_mat = np.array([[f_est, 0.0, (w - 1) * 0.5], [0.0, f_est, (h - 1) * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)

        if extrinsics_t is not None:
            e_mat = extrinsics_t[0, b].detach().cpu().to(torch.float32).numpy()
            if not np.isfinite(e_mat).all():
                rot = np.eye(3, dtype=np.float32)
                trans = np.zeros(3, dtype=np.float32)
            else:
                rot = e_mat[:3, :3].astype(np.float32)
                trans = e_mat[:3, 3].astype(np.float32)
        else:
            rot = np.eye(3, dtype=np.float32)
            trans = np.zeros(3, dtype=np.float32)

        raw_extrinsics.append((rot, trans))
        raw_intrinsics.append(k_mat)

        # Unproject pixel depth into camera space, then OpenCV world space
        k_inv = np.linalg.inv(k_mat).astype(np.float32)
        rays = np.einsum("ij,hwj->hwi", k_inv, pix_hom)
        pts_cam = rays * d[:, :, None]  # (H, W, 3)
        # World point: p_world = R^T (p_cam - t)
        pts_world = np.einsum("hwj,ji->hwi", pts_cam - trans[None, None, :], rot)
        cam_center = -(rot.T @ trans)

        # Estimate local surface normals from central finite differences
        du = np.zeros_like(pts_world)
        dv = np.zeros_like(pts_world)
        du[:, 1:-1] = pts_world[:, 2:] - pts_world[:, :-2]
        dv[1:-1, :] = pts_world[2:, :] - pts_world[:-2, :]
        du[:, 0] = pts_world[:, 1] - pts_world[:, 0]
        du[:, -1] = pts_world[:, -1] - pts_world[:, -2]
        dv[0, :] = pts_world[1, :] - pts_world[0, :]
        dv[-1, :] = pts_world[-1, :] - pts_world[-2, :]

        nrm = np.cross(dv, du)
        nrm_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = nrm / np.maximum(nrm_len, 1e-8)

        # Orient every surfel normal toward the observing camera
        view_dir = cam_center[None, None, :] - pts_world
        flip = np.sum(nrm * view_dir, axis=-1, keepdims=True) < 0.0
        nrm = np.where(flip, -nrm, nrm)

        valid = np.isfinite(d) & (d > 1e-4) & np.all(np.isfinite(pts_world), axis=-1) & (nrm_len[:, :, 0] > 1e-10)

        # Reject depth-discontinuity flying pixels
        if edge_gradient_threshold > 0.0:
            gx = np.abs(np.gradient(d, axis=1)) / np.maximum(d, 1e-4)
            gy = np.abs(np.gradient(d, axis=0)) / np.maximum(d, 1e-4)
            valid &= (gx <= edge_gradient_threshold) & (gy <= edge_gradient_threshold)

        # Confidence filter
        weight = np.ones((h, w), dtype=np.float32)
        if conf_t is not None:
            c = conf_t[b].numpy()
            c_min, c_max = float(np.nanmin(c)), float(np.nanmax(c))
            c_norm = (c - c_min) / (c_max - c_min) if c_max > c_min else np.ones_like(c)
            valid &= c_norm >= float(confidence_threshold)
            weight = np.clip(c_norm, 0.05, 1.0).astype(np.float32)

        if sky_t is not None:
            valid &= sky_t[b].numpy() < 0.5

        if masks_eroded is not None:
            valid &= masks_eroded[b].numpy() >= float(mask_threshold)

        if not np.any(valid):
            continue

        focal = 0.5 * (float(k_mat[0, 0]) + float(k_mat[1, 1]))
        px_scale = (d[valid] / max(focal, 1.0)) * float(point_scale_mult)

        all_pos.append(pts_world[valid].astype(np.float32))
        all_rgb.append(rgb[valid].astype(np.float32))
        all_nrm.append(nrm[valid].astype(np.float32))
        all_scl.append(px_scale.astype(np.float32))
        all_wgt.append(weight[valid].astype(np.float32))

    if not all_pos:
        raise ValueError(
            "AtlantisMultiViewDA3ToSplat: no valid 3D points survived filtering. "
            "Try lowering confidence_threshold or mask_threshold, or setting mask_erode_px=0."
        )

    pos = np.concatenate(all_pos, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)
    nrm = np.concatenate(all_nrm, axis=0)
    scl = np.concatenate(all_scl, axis=0)
    wgt = np.concatenate(all_wgt, axis=0)

    # Center and normalize world coordinates into ~[-0.85, +0.85] (standard ComfyUI SPLAT scale)
    lo = np.percentile(pos, 1.0, axis=0)
    hi = np.percentile(pos, 99.0, axis=0)
    center = (0.5 * (lo + hi)).astype(np.float32)
    extent = float(np.max(hi - lo))
    norm_scale = float(1.7 / max(extent, 1e-4))

    pos_norm = (pos - center[None, :]) * norm_scale
    scl_norm = scl * norm_scale

    # Trim extreme far outliers (> 2.5x normalized half-extent)
    in_bounds = np.all(np.abs(pos_norm) <= 2.2, axis=1)
    if np.count_nonzero(in_bounds) >= 64:
        pos_norm = pos_norm[in_bounds]
        rgb = rgb[in_bounds]
        nrm = nrm[in_bounds]
        scl_norm = scl_norm[in_bounds]
        wgt = wgt[in_bounds]

    # Voxel-grid merging across all views to eliminate duplicates and smooth multi-view noise
    vres = max(32, int(voxel_resolution))
    p_min = pos_norm.min(axis=0)
    p_max = pos_norm.max(axis=0)
    voxel_size = float(np.max(p_max - p_min)) / float(vres)
    voxel_size = max(voxel_size, 1e-5)

    ijk = np.floor((pos_norm - p_min[None, :]) / voxel_size).astype(np.int64)
    stride_y = int(ijk[:, 2].max()) + 2
    stride_x = (int(ijk[:, 1].max()) + 2) * stride_y
    keys = ijk[:, 0] * stride_x + ijk[:, 1] * stride_y + ijk[:, 2]

    order = np.argsort(keys, kind="mergesort")
    keys_sorted = keys[order]
    _, first_idx, counts = np.unique(keys_sorted, return_index=True, return_counts=True)

    # Drop isolated 1-pixel floaters when multiple views are present
    if num_views >= 4 and len(first_idx) > 2000:
        keep_vox = counts >= 2
        if np.count_nonzero(keep_vox) >= 512:
            first_idx_kept = first_idx[keep_vox]
            counts_kept = counts[keep_vox]
        else:
            first_idx_kept = first_idx
            counts_kept = counts
    else:
        first_idx_kept = first_idx
        counts_kept = counts

    # Weighted reduction per occupied voxel via reduceat
    pos_s = pos_norm[order]
    rgb_s = rgb[order]
    nrm_s = nrm[order]
    scl_s = scl_norm[order]
    wgt_s = wgt[order]

    w_sum = np.add.reduceat(wgt_s, first_idx)
    p_sum = np.add.reduceat(pos_s * wgt_s[:, None], first_idx, axis=0)
    c_sum = np.add.reduceat(rgb_s * wgt_s[:, None], first_idx, axis=0)
    n_sum = np.add.reduceat(nrm_s * wgt_s[:, None], first_idx, axis=0)
    s_sum = np.add.reduceat(scl_s * wgt_s, first_idx)

    if len(first_idx_kept) != len(first_idx):
        mask_vox = counts >= 2
        w_sum = w_sum[mask_vox]
        p_sum = p_sum[mask_vox]
        c_sum = c_sum[mask_vox]
        n_sum = n_sum[mask_vox]
        s_sum = s_sum[mask_vox]

    inv_w = 1.0 / np.maximum(w_sum, 1e-8)
    v_pos = (p_sum * inv_w[:, None]).astype(np.float32)
    v_rgb = np.clip(c_sum * inv_w[:, None], 0.0, 1.0).astype(np.float32)
    v_nrm = (n_sum * inv_w[:, None]).astype(np.float32)
    v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-8)
    v_rad = np.maximum(s_sum * inv_w, voxel_size * 0.65).astype(np.float32)

    # Cap total Gaussians deterministically if above max_gaussians
    cap = max(1024, int(max_gaussians))
    if v_pos.shape[0] > cap:
        sel = np.linspace(0, v_pos.shape[0] - 1, cap, dtype=np.int64)
        v_pos, v_rgb, v_nrm, v_rad = v_pos[sel], v_rgb[sel], v_nrm[sel], v_rad[sel]

    # Build oriented surfel scales (flat disk tangent to surface, thin along normal Z)
    s_tangent = np.clip(v_rad, 1e-4, 0.15)
    s_normal = np.clip(s_tangent * 0.25, 1e-4, 0.05)
    v_scales = np.stack([s_tangent, s_tangent, s_normal], axis=-1).astype(np.float32)
    v_quats = _normals_to_surfel_quats(v_nrm)
    v_opac = np.full((v_pos.shape[0], 1), 0.95, dtype=np.float32)
    v_sh = ((v_rgb - 0.5) / _SH_C0)[:, None, :].astype(np.float32)  # (N, 1, 3)

    splat = Types.SPLAT(
        torch.from_numpy(v_pos)[None],
        torch.from_numpy(v_scales)[None],
        torch.from_numpy(v_quats)[None],
        torch.from_numpy(v_opac)[None],
        torch.from_numpy(v_sh)[None],
    )
    ply_file = SplatToFile3D.execute(splat=splat, format="ply").args[0]

    dataset_dir = ""
    if export_brush_dataset:
        norm_extrinsics = [
            (rot, (trans + rot @ center) * norm_scale)
            for rot, trans in raw_extrinsics
        ]
        masks_export = masks_aligned.numpy() if masks_aligned is not None else None
        dataset_dir = _export_colmap_brush_dataset(
            images_np=image_t.numpy(),
            masks_np=masks_export,
            extrinsics_list=norm_extrinsics,
            intrinsics_list=raw_intrinsics,
            points_xyz=v_pos,
            points_rgb=v_rgb,
            dataset_prefix=dataset_prefix,
        )

    return splat, ply_file, dataset_dir

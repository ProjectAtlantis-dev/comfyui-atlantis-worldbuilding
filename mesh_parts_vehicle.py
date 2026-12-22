"""100% MIT/Apache-2.0 local 3D mesh part segmentation & rigid vehicle auto-rigging for Apple Silicon:

- AtlantisMeshPartSegmenter: splits any monolithic 3D mesh into separate selectable parts via:
    * Geometric mode (connected shells + sharp dihedral creases + spectral clustering)
    * SAM 2.1 Multi-View Semantic mode (transformers Sam2Model on Apple Silicon MPS + 3D graph-cut lifting)
    * Hybrid mode (combines SAM 2.1 semantic boundaries with geometric creases)
  with optional local Qwen3-VL (mlx-vlm) auto-naming, exporting ONE assembled multi-node glTF 2.0 .glb
  where every part has its own centered local pivot and exact preserved world translation (Blender-style Outliner).

- AtlantisVehicleAutoRig: automatically separates vehicle wheels (2/4/6-wheel) from chassis, centers each
  wheel's local pivot on its exact axle, builds a rigid glTF 2.0 hierarchy (Chassis -> Steer_FL/FR -> Wheel_*),
  and optionally bakes a looping rolling-wheels + front-steering test animation right into the .glb.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
from io import BytesIO
from typing import Any, Optional

import cv2
import folder_paths
import numpy as np
import pygltflib
import scipy.sparse as sp
import torch
from comfy_api.latest import Types
from comfy_extras.nodes_save_3d import get_mesh_batch_item
from PIL import Image
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.cluster import AgglomerativeClustering, KMeans

_SAM2_MODEL_ID = "facebook/sam2.1-hiera-small"

# High-contrast color palette for visual part inspection
_PART_PALETTE = np.array(
    [
        [0.90, 0.28, 0.25],
        [0.22, 0.65, 0.90],
        [0.24, 0.78, 0.42],
        [0.95, 0.72, 0.18],
        [0.68, 0.36, 0.88],
        [0.16, 0.78, 0.76],
        [0.95, 0.48, 0.22],
        [0.92, 0.38, 0.68],
        [0.56, 0.78, 0.22],
        [0.42, 0.48, 0.92],
        [0.82, 0.56, 0.34],
        [0.34, 0.84, 0.62],
        [0.86, 0.24, 0.52],
        [0.46, 0.72, 0.86],
        [0.84, 0.82, 0.26],
        [0.60, 0.42, 0.74],
    ],
    dtype=np.float32,
)


def _pad4(b: bytes) -> bytes:
    rem = len(b) & 3
    return b + (b"\x00" * (4 - rem) if rem else b"")


def _extract_mesh_arrays(mesh: Types.MESH) -> dict[str, Any]:
    """Extract clean NumPy arrays + optional PBR textures from item 0 of a ComfyUI Types.MESH."""
    v_t, f_t, c_t, uv_t, n_t = get_mesh_batch_item(mesh, 0)
    verts = v_t.detach().cpu().to(torch.float32).numpy().astype(np.float32)
    faces = f_t.detach().cpu().to(torch.int64).numpy().astype(np.int64)

    normals = n_t.detach().cpu().to(torch.float32).numpy().astype(np.float32) if n_t is not None else None
    if normals is None or normals.shape != verts.shape:
        normals = _compute_vertex_normals(verts, faces)

    uvs = uv_t.detach().cpu().to(torch.float32).numpy().astype(np.float32) if uv_t is not None else None

    colors = None
    if c_t is not None:
        c = c_t.detach().cpu().to(torch.float32).numpy().astype(np.float32)
        if c.shape[0] == verts.shape[0]:
            colors = c[:, :3] if c.shape[1] >= 3 else None

    def _tex_to_png(t: Optional[torch.Tensor]) -> Optional[bytes]:
        if t is None:
            return None
        arr = t[0].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy()
        arr_u8 = np.round(arr * 255.0).astype(np.uint8)
        mode = "RGBA" if arr_u8.ndim == 3 and arr_u8.shape[-1] == 4 else "RGB"
        if arr_u8.ndim == 3 and arr_u8.shape[-1] == 1:
            arr_u8 = np.repeat(arr_u8, 3, axis=-1)
            mode = "RGB"
        buf = BytesIO()
        Image.fromarray(arr_u8, mode=mode).save(buf, format="PNG")
        return buf.getvalue()

    return {
        "verts": verts,
        "faces": faces,
        "normals": normals,
        "uvs": uvs,
        "colors": colors,
        "base_tex_png": _tex_to_png(getattr(mesh, "texture", None)),
        "mr_tex_png": _tex_to_png(getattr(mesh, "metallic_roughness", None)),
        "nrm_tex_png": _tex_to_png(getattr(mesh, "normal_map", None)),
        "unlit": bool(getattr(mesh, "unlit", False)),
    }


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(ln, 1e-8)).astype(np.float32)


def _compute_face_normals_and_centroids(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
    centroids = (v0 + v1 + v2) / 3.0
    return fn.astype(np.float32), centroids.astype(np.float32)


def _build_face_adjacency(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return pairs of adjacent face indices (f_a, f_b) sharing an undirected mesh edge."""
    nf = int(faces.shape[0])
    e0 = np.sort(faces[:, [0, 1]], axis=1)
    e1 = np.sort(faces[:, [1, 2]], axis=1)
    e2 = np.sort(faces[:, [2, 0]], axis=1)
    edges = np.concatenate([e0, e1, e2], axis=0)  # (3F, 2)
    f_ids = np.tile(np.arange(nf, dtype=np.int64), 3)

    # Encode undirected edge as 64-bit key
    v_stride = int(faces.max()) + 2
    keys = edges[:, 0].astype(np.int64) * v_stride + edges[:, 1].astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = f_ids[order]

    same = ks[1:] == ks[:-1]
    fa = fs[:-1][same]
    fb = fs[1:][same]
    valid = fa != fb
    return fa[valid], fb[valid]


def _smooth_and_cleanup_labels(
    labels: np.ndarray,
    fa: np.ndarray,
    fb: np.ndarray,
    min_part_faces: int,
    smooth_iters: int = 2,
) -> np.ndarray:
    """Majority-vote boundary smoothing + merge tiny stray face islands into their strongest neighbor."""
    nf = int(labels.shape[0])
    lab = labels.astype(np.int64).copy()

    if len(fa) == 0:
        return lab

    # Build neighbor lists once via CSR
    rows = np.concatenate([fa, fb])
    cols = np.concatenate([fb, fa])
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(nf, nf))

    # Iterative boundary majority vote (cleans jagged sawtooth edges)
    for _ in range(max(0, int(smooth_iters))):
        diff_mask = lab[fa] != lab[fb]
        if not np.any(diff_mask):
            break
        boundary = np.unique(np.concatenate([fa[diff_mask], fb[diff_mask]]))
        new_lab = lab.copy()
        for f in boundary:
            nbrs = adj.indices[adj.indptr[f] : adj.indptr[f + 1]]
            if len(nbrs) == 0:
                continue
            vals, cnts = np.unique(lab[nbrs], return_counts=True)
            best = vals[int(np.argmax(cnts))]
            if cnts.max() >= (len(nbrs) + 1) // 2:
                new_lab[f] = best
        lab = new_lab

    # Re-label connected sub-components within each class, then absorb islands < min_part_faces
    same_lab = lab[fa] == lab[fb]
    sub_adj = sp.coo_matrix(
        (np.ones(int(np.count_nonzero(same_lab)), dtype=np.int8), (fa[same_lab], fb[same_lab])),
        shape=(nf, nf),
    )
    n_comp, comp_id = connected_components(sub_adj, directed=False)
    comp_sizes = np.bincount(comp_id, minlength=n_comp)

    small_comps = np.where(comp_sizes < max(1, int(min_part_faces)))[0]
    if len(small_comps) > 0 and len(small_comps) < n_comp:
        for cid in small_comps[np.argsort(comp_sizes[small_comps])]:
            f_idx = np.where(comp_id == cid)[0]
            # Find neighboring faces outside this component
            nbr_all = adj[f_idx].indices
            ext = nbr_all[comp_id[nbr_all] != cid]
            if len(ext) > 0:
                vals, cnts = np.unique(lab[ext], return_counts=True)
                lab[f_idx] = vals[int(np.argmax(cnts))]

    # Compact label IDs to 0..K-1 sorted by descending face count
    uniq, cnts = np.unique(lab, return_counts=True)
    order = uniq[np.argsort(-cnts)]
    remap = {int(old): new for new, old in enumerate(order)}
    return np.array([remap[int(x)] for x in lab], dtype=np.int64)


# ---------------------------------------------------------------------------
# Fast Headless Orthographic Software Renderer (Zero OpenGL / EGL / CUDA)
# ---------------------------------------------------------------------------


def _render_mesh_view(
    verts: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    face_colors: Optional[np.ndarray],
    yaw_deg: float,
    pitch_deg: float,
    img_size: int = 384,
) -> tuple[np.ndarray, np.ndarray]:
    """Render an orthographic shaded RGB image (H,W,3 uint8) + exact face-ID buffer (H,W int32, -1=bg)."""
    rot = Rotation.from_euler("YX", [yaw_deg, pitch_deg], degrees=True).as_matrix().astype(np.float32)
    v_rot = verts @ rot.T
    n_rot = face_normals @ rot.T

    # Camera looks along -Z toward origin (glTF +Y up, +Z toward viewer)
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    radius = float(0.5 * np.linalg.norm(hi - lo))
    scale = (img_size * 0.44) / max(radius, 1e-5)
    half = img_size * 0.5

    px = v_rot[:, 0] * scale + half
    py = -v_rot[:, 1] * scale + half
    pz = v_rot[:, 2]

    # Backface cull (only keep front-facing triangles toward +Z camera)
    front_idx = np.where(n_rot[:, 2] > -0.08)[0]
    if len(front_idx) == 0:
        front_idx = np.arange(len(faces), dtype=np.int64)

    f_sub = faces[front_idx]
    z_mean = pz[f_sub].mean(axis=1)
    # Painter's sort: farthest (-Z) to nearest (+Z)
    order = np.argsort(z_mean)
    f_sorted = f_sub[order]
    id_sorted = front_idx[order]
    n_sorted = n_rot[id_sorted]

    # Studio 2-point shading mixed with face colors / normal cues for crisp SAM2 boundaries
    light_key = np.array([0.35, 0.55, 0.76], dtype=np.float32)
    light_key /= np.linalg.norm(light_key)
    diff = np.clip(n_sorted @ light_key, 0.0, 1.0)
    shade = 0.35 + 0.65 * diff

    if face_colors is not None:
        base_col = face_colors[id_sorted]
    else:
        # Subtle normal-tinted clay helps SAM2 see geometric part seams cleanly
        base_col = 0.65 + 0.25 * (n_sorted * 0.5 + 0.5)
    rgb_f = np.clip(base_col * shade[:, None], 0.0, 1.0)
    rgb_u8 = np.round(rgb_f * 255.0).astype(np.uint8)

    img = np.full((img_size, img_size, 3), 240, dtype=np.uint8)
    # Encode (face_id + 1) as 24-bit RGB so OpenCV fillConvexPoly writes exact face IDs at C++ speed
    id_img = np.zeros((img_size, img_size, 3), dtype=np.uint8)

    pts_2d = np.stack([px, py], axis=-1)
    tri_pts = np.round(pts_2d[f_sorted]).astype(np.int32)  # (M, 3, 2)

    for k in range(len(id_sorted)):
        pts = tri_pts[k]
        # Skip degenerate zero-area triangles
        if (pts[1, 0] - pts[0, 0]) * (pts[2, 1] - pts[0, 1]) == (pts[2, 0] - pts[0, 0]) * (pts[1, 1] - pts[0, 1]):
            continue
        c = rgb_u8[k]
        cv2.fillConvexPoly(img, pts, (int(c[0]), int(c[1]), int(c[2])), lineType=cv2.LINE_4)
        enc = int(id_sorted[k]) + 1
        cv2.fillConvexPoly(id_img, pts, (enc & 255, (enc >> 8) & 255, (enc >> 16) & 255), lineType=cv2.LINE_4)

    face_id_map = (
        id_img[:, :, 0].astype(np.int32)
        | (id_img[:, :, 1].astype(np.int32) << 8)
        | (id_img[:, :, 2].astype(np.int32) << 16)
    ) - 1
    return img, face_id_map


# ---------------------------------------------------------------------------
# SAM 2.1 Automatic Mask Generator via transformers (MPS, Apache-2.0)
# ---------------------------------------------------------------------------


def _run_sam2_auto_masks(
    img_rgb: np.ndarray,
    fg_mask: np.ndarray,
    model: Any,
    processor: Any,
    device: torch.device,
    grid_n: int = 8,
) -> list[np.ndarray]:
    """Generate clean non-overlapping 2D part masks on an object render using transformers Sam2Model."""
    h, w = img_rgb.shape[:2]
    ys, xs = np.where(fg_mask)
    if len(ys) < 32:
        return []

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    gy = np.linspace(y0 + 4, max(y0 + 5, y1 - 4), grid_n)
    gx = np.linspace(x0 + 4, max(x0 + 5, x1 - 4), grid_n)

    points: list[list[float]] = []
    for py in gy:
        for px in gx:
            iy, ix = int(round(py)), int(round(px))
            if 0 <= iy < h and 0 <= ix < w and fg_mask[iy, ix]:
                points.append([float(px), float(py)])

    if not points:
        return []

    pil_img = Image.fromarray(img_rgb, mode="RGB")
    raw_masks: list[tuple[float, np.ndarray]] = []

    # Query in small batches of independent single-point prompts
    batch_sz = 16
    for st in range(0, len(points), batch_sz):
        pts_chunk = points[st : st + batch_sz]
        # Each point is its own object prompt: shape (1, num_objs, 1, 2)
        input_points = [[[p] for p in pts_chunk]]
        input_labels = [[[1] for _ in pts_chunk]]
        inputs = processor(
            images=pil_img,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt",
        )
        inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
        outputs = model(**inputs, multimask_output=True)
        masks_post = processor.post_process_masks(
            outputs.pred_masks.detach().cpu(),
            inputs["original_sizes"].detach().cpu(),
        )[0]  # (num_objs, 3, H, W)
        iou_scores = outputs.iou_scores.detach().cpu().numpy()[0]  # (num_objs, 3)

        for oi in range(masks_post.shape[0]):
            # Prefer mid-granularity part masks (index 1 or best IoU excluding whole-object mask)
            best_m = None
            best_score = -1.0
            for mi in range(masks_post.shape[1]):
                sc = float(iou_scores[oi, mi])
                if sc < 0.62:
                    continue
                m_bin = (masks_post[oi, mi].numpy() > 0.0) & fg_mask
                area_ratio = float(m_bin.sum()) / max(float(fg_mask.sum()), 1.0)
                if area_ratio < 0.008 or area_ratio > 0.78:
                    continue
                # Slight bonus for mid-sized semantic part masks
                score = sc + (0.05 if 0.03 <= area_ratio <= 0.45 else 0.0)
                if score > best_score:
                    best_score = score
                    best_m = m_bin
            if best_m is not None:
                raw_masks.append((best_score, best_m))

    # Deduplicate near-identical masks by IoU (> 0.78)
    raw_masks.sort(key=lambda x: -x[0])
    kept: list[np.ndarray] = []
    for _, m in raw_masks:
        dup = False
        for k in kept:
            inter = float(np.count_nonzero(m & k))
            union = float(np.count_nonzero(m | k))
            if union > 0 and (inter / union) > 0.78:
                dup = True
                break
        if not dup:
            kept.append(m)
            if len(kept) >= 24:
                break
    return kept


def _segment_faces_geometric(
    verts: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    face_centroids: np.ndarray,
    fa: np.ndarray,
    fb: np.ndarray,
    target_parts: int,
    crease_angle_deg: float,
    min_part_faces: int,
) -> np.ndarray:
    """Fast geometric segmentation: connected shells + sharp-crease splitting + contiguous agglomerative clustering."""
    nf = int(faces.shape[0])
    if nf <= 4:
        return np.zeros(nf, dtype=np.int64)

    # First check natural topological shells
    if len(fa) > 0:
        adj_topo = sp.coo_matrix((np.ones(len(fa), dtype=np.int8), (fa, fb)), shape=(nf, nf))
        n_shells, shell_ids = connected_components(adj_topo, directed=False)
        shell_sizes = np.bincount(shell_ids, minlength=n_shells)
        sig_shells = int(np.count_nonzero(shell_sizes >= min_part_faces))
        if sig_shells >= target_parts and sig_shells <= max(target_parts * 2, 24):
            return _smooth_and_cleanup_labels(shell_ids, fa, fb, min_part_faces=min_part_faces, smooth_iters=1)

    # Otherwise build crease-weighted connectivity & run spatially contiguous Ward clustering
    cos_thresh = math.cos(math.radians(float(crease_angle_deg)))
    if len(fa) > 0:
        dots = np.sum(face_normals[fa] * face_normals[fb], axis=1)
        smooth_edges = dots >= cos_thresh
        adj_smooth = sp.coo_matrix(
            (np.ones(int(np.count_nonzero(smooth_edges)), dtype=np.int8), (fa[smooth_edges], fb[smooth_edges])),
            shape=(nf, nf),
        )
        n_patches, patch_ids = connected_components(adj_smooth, directed=False)
    else:
        n_patches = 1
        patch_ids = np.zeros(nf, dtype=np.int64)

    # Normalize features: 3D position + outward normal
    c_min, c_max = face_centroids.min(axis=0), face_centroids.max(axis=0)
    scale = max(float(np.max(c_max - c_min)), 1e-5)
    pos_norm = (face_centroids - 0.5 * (c_min + c_max)) / scale

    # Downsample to ~1,500 super-patches for O(1) agglomerative clustering if mesh is dense
    if n_patches > 1500 or n_patches < target_parts:
        n_super = min(max(target_parts * 16, 400), min(nf, 1800))
        feats_raw = np.concatenate([pos_norm * 2.0, face_normals * 0.65], axis=1)
        km = KMeans(n_clusters=n_super, n_init=4, random_state=42)
        patch_ids = km.fit_predict(feats_raw).astype(np.int64)
        n_patches = n_super

    # Compute per-patch centroids, normals, and inter-patch connectivity
    p_pos = np.zeros((n_patches, 3), dtype=np.float32)
    p_nrm = np.zeros((n_patches, 3), dtype=np.float32)
    p_cnt = np.bincount(patch_ids, minlength=n_patches).astype(np.float32)
    np.add.at(p_pos, patch_ids, pos_norm)
    np.add.at(p_nrm, patch_ids, face_normals)
    p_pos /= np.maximum(p_cnt[:, None], 1.0)
    p_nrm /= np.maximum(np.linalg.norm(p_nrm, axis=1, keepdims=True), 1e-8)

    p_feats = np.concatenate([p_pos * 1.6, p_nrm * 0.8], axis=1)
    k_cl = max(2, min(int(target_parts), n_patches))

    # Build patch adjacency matrix
    if len(fa) > 0:
        pa, pb = patch_ids[fa], patch_ids[fb]
        diff = pa != pb
        if np.any(diff):
            p_conn = sp.coo_matrix(
                (np.ones(int(np.count_nonzero(diff)), dtype=np.float32), (pa[diff], pb[diff])),
                shape=(n_patches, n_patches),
            ).tocsr()
            p_conn = p_conn + p_conn.T
        else:
            p_conn = None
    else:
        p_conn = None

    agg = AgglomerativeClustering(n_clusters=k_cl, connectivity=p_conn, linkage="ward")
    p_labels = agg.fit_predict(p_feats)
    face_labels = p_labels[patch_ids]
    return _smooth_and_cleanup_labels(face_labels, fa, fb, min_part_faces=min_part_faces, smooth_iters=2)


def _segment_faces_sam2_multiview(
    verts: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    face_centroids: np.ndarray,
    face_colors: Optional[np.ndarray],
    fa: np.ndarray,
    fb: np.ndarray,
    target_parts: int,
    num_views: int,
    crease_angle_deg: float,
    min_part_faces: int,
    hybrid_crease: bool,
    cache: dict[str, Any],
    unload_after: bool,
) -> np.ndarray:
    """SAMesh-inspired multi-view SAM 2.1 semantic 3D segmentation on Apple Silicon MPS."""
    from transformers import Sam2Model, Sam2Processor

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache_key = "atlantis_sam2_small"

    if cache_key not in cache:
        processor = Sam2Processor.from_pretrained(_SAM2_MODEL_ID)
        model = Sam2Model.from_pretrained(_SAM2_MODEL_ID)
        model.train(False)
        model.to(device)
        cache[cache_key] = (model, processor, device)

    model, processor, device = cache[cache_key]
    nf = int(faces.shape[0])

    # Build super-patches (<= 1,200) so multi-view SAM2 mask votes aggregate cleanly with zero noise
    c_min, c_max = face_centroids.min(axis=0), face_centroids.max(axis=0)
    scale = max(float(np.max(c_max - c_min)), 1e-5)
    pos_norm = (face_centroids - 0.5 * (c_min + c_max)) / scale

    n_super = min(max(target_parts * 24, 320), min(nf, 1000))
    km = KMeans(n_clusters=n_super, n_init=4, random_state=42)
    super_ids = km.fit_predict(np.concatenate([pos_norm * 2.2, face_normals * 0.55], axis=1)).astype(np.int64)

    # Render N views around the object (equatorial ring + top/bottom 3/4 views)
    n_v = max(4, min(12, int(num_views)))
    cam_angles: list[tuple[float, float]] = []
    eq_n = max(4, n_v - 2)
    for i in range(eq_n):
        cam_angles.append((360.0 * i / eq_n, 15.0))
    if n_v >= 6:
        cam_angles.append((45.0, 55.0))
        cam_angles.append((225.0, -35.0))

    # Build per-superpatch binary mask membership matrix across all discovered SAM2 masks
    mask_cols: list[np.ndarray] = []
    try:
        for yaw, pitch in cam_angles:
            img_rgb, fid_map = _render_mesh_view(verts, faces, face_normals, face_colors, yaw, pitch, img_size=384)
            fg = fid_map >= 0
            sam_masks = _run_sam2_auto_masks(img_rgb, fg, model, processor, device, grid_n=7)
            if not sam_masks:
                continue

            vis_fids = fid_map[fg]
            vis_sids = super_ids[vis_fids]
            vis_counts = np.bincount(vis_sids, minlength=n_super).astype(np.float32)

            for m in sam_masks:
                in_m = m & fg
                m_fids = fid_map[in_m]
                if len(m_fids) < 12:
                    continue
                m_sids = super_ids[m_fids]
                m_counts = np.bincount(m_sids, minlength=n_super).astype(np.float32)
                frac = m_counts / np.maximum(vis_counts, 1.0)
                # Keep soft membership only where the superpatch was actually visible in this view
                col = np.where(vis_counts >= 4, frac, 0.0).astype(np.float32)
                if float(col.max()) > 0.4:
                    mask_cols.append(col)
    finally:
        if unload_after:
            cache.pop(cache_key, None)
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    if not mask_cols:
        # Fallback cleanly to geometric mode if renders produced no masks
        return _segment_faces_geometric(
            verts, faces, face_normals, face_centroids, fa, fb, target_parts, crease_angle_deg, min_part_faces
        )

    # Combine SAM2 semantic multi-view mask signatures with 3D spatial/normal continuity
    sam_feat = np.stack(mask_cols, axis=1)  # (n_super, M_masks)
    sam_norm = np.linalg.norm(sam_feat, axis=1, keepdims=True)
    sam_feat = sam_feat / np.maximum(sam_norm, 1e-4)

    p_pos = np.zeros((n_super, 3), dtype=np.float32)
    p_nrm = np.zeros((n_super, 3), dtype=np.float32)
    p_cnt = np.bincount(super_ids, minlength=n_super).astype(np.float32)
    np.add.at(p_pos, super_ids, pos_norm)
    np.add.at(p_nrm, super_ids, face_normals)
    p_pos /= np.maximum(p_cnt[:, None], 1.0)
    p_nrm /= np.maximum(np.linalg.norm(p_nrm, axis=1, keepdims=True), 1e-8)

    geo_weight = 0.75 if hybrid_crease else 0.45
    combined = np.concatenate([sam_feat * 1.8, p_pos * geo_weight, p_nrm * (geo_weight * 0.5)], axis=1)

    # Connectivity-constrained Ward clustering on the superpatch graph
    p_conn = None
    if len(fa) > 0:
        pa, pb = super_ids[fa], super_ids[fb]
        diff = pa != pb
        if hybrid_crease:
            cos_thresh = math.cos(math.radians(float(crease_angle_deg)))
            dots = np.sum(face_normals[fa] * face_normals[fb], axis=1)
            diff = diff & (dots >= cos_thresh * 0.85)
        if np.any(diff):
            p_conn = sp.coo_matrix(
                (np.ones(int(np.count_nonzero(diff)), dtype=np.float32), (pa[diff], pb[diff])),
                shape=(n_super, n_super),
            ).tocsr()
            p_conn = p_conn + p_conn.T

    k_cl = max(2, min(int(target_parts), n_super))
    agg = AgglomerativeClustering(n_clusters=k_cl, connectivity=p_conn, linkage="ward")
    p_labels = agg.fit_predict(combined)
    face_labels = p_labels[super_ids]
    return _smooth_and_cleanup_labels(face_labels, fa, fb, min_part_faces=min_part_faces, smooth_iters=3)


def _auto_name_parts_qwen_vl(
    verts: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    face_labels: np.ndarray,
    num_parts: int,
    unload_after: bool,
) -> list[str]:
    """Use local cached Qwen3-VL (mlx-vlm) to assign semantic part names from a color-coded 2x2 render."""
    default_names = [f"Part_{i:02d}" for i in range(num_parts)]
    try:
        import mlx.core as mx
        from mlx_vlm import generate as vlm_generate
        from mlx_vlm import load as vlm_load
        from mlx_vlm.prompt_utils import apply_chat_template
    except Exception:
        return default_names

    # Build a 2x2 labeled sheet showing the object colored by part ID with crisp numeric callouts
    face_cols = _PART_PALETTE[face_labels % len(_PART_PALETTE)]
    views = []
    for yaw, pitch in [(25.0, 18.0), (145.0, 18.0), (265.0, 18.0), (45.0, 52.0)]:
        img, fid = _render_mesh_view(verts, faces, face_normals, face_cols, yaw, pitch, img_size=320)
        # Overlay part index number at each visible part's 2D centroid
        for pid in range(num_parts):
            ys, xs = np.where((fid >= 0) & (face_labels[np.maximum(fid, 0)] == pid))
            if len(ys) < 60:
                continue
            cx, cy = int(np.median(xs)), int(np.median(ys))
            cv2.circle(img, (cx, cy), 11, (20, 20, 20), -1)
            cv2.putText(img, str(pid), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        views.append(img)

    grid = np.concatenate(
        [np.concatenate([views[0], views[1]], axis=1), np.concatenate([views[2], views[3]], axis=1)],
        axis=0,
    )
    pil_grid = Image.fromarray(grid, mode="RGB")

    model_id = "mlx-community/Qwen3-VL-8B-Instruct-4bit"
    try:
        model, processor = vlm_load(model_id)
        prompt_text = (
            f"This 2x2 multi-view render shows a 3D asset segmented into {num_parts} numbered parts (0 to {num_parts - 1}). "
            f"Return ONLY a JSON array of {num_parts} short PascalCase 3D asset part names in order from 0 to {num_parts - 1} "
            f"(e.g. [\"Chassis\", \"Wheel_FL\", \"Roof\", \"Bumper\"]). No markdown, no explanation."
        )
        formatted = apply_chat_template(processor, model.config, prompt_text, num_images=1)
        out = vlm_generate(model, processor, formatted, [pil_grid], max_tokens=200, temperature=0.1, verbose=False)
        raw_txt = out.text if hasattr(out, "text") else str(out)
        m = re.search(r"\[[\s\S]*\]", raw_txt)
        if m:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, list) and len(parsed) >= 1:
                used: dict[str, int] = {}
                names: list[str] = []
                for i in range(num_parts):
                    raw_n = str(parsed[i]) if i < len(parsed) else f"Part_{i:02d}"
                    clean = re.sub(r"[^A-Za-z0-9_]+", "_", raw_n).strip("_") or f"Part_{i:02d}"
                    if clean in used:
                        used[clean] += 1
                        clean = f"{clean}_{used[clean]}"
                    else:
                        used[clean] = 0
                    names.append(clean)
                return names
    except Exception:
        return default_names
    finally:
        if unload_after:
            gc.collect()
            clear_cache = getattr(mx, "clear_cache", None)
            if clear_cache is not None:
                clear_cache()

    return default_names


# ---------------------------------------------------------------------------
# Multi-Node Assembled glTF 2.0 (.glb) Exporter (Blender Outliner Hierarchy!)
# ---------------------------------------------------------------------------


def _pack_multipart_glb(
    mesh_data: dict[str, Any],
    parts: list[dict[str, Any]],
    root_name: str = "AssetRoot",
    animations: Optional[list[dict[str, Any]]] = None,
) -> bytes:
    """Export a single glTF 2.0 .glb with a true multi-node hierarchy, centered local pivots, preserved world positions,
    preserved original UVs/textures/vertex-colors, and optional rigid-node animations."""
    verts_all = mesh_data["verts"]
    faces_all = mesh_data["faces"]
    nrms_all = mesh_data["normals"]
    uvs_all = mesh_data["uvs"]
    cols_all = mesh_data["colors"]

    blob = bytearray()
    buffer_views: list[pygltflib.BufferView] = []
    accessors: list[pygltflib.Accessor] = []
    images_gltf: list[pygltflib.Image] = []
    textures_gltf: list[pygltflib.Texture] = []
    samplers_gltf: list[pygltflib.Sampler] = []

    def add_bv(raw: bytes, target: Optional[int] = None) -> int:
        offset = len(blob)
        blob.extend(_pad4(raw))
        idx = len(buffer_views)
        buffer_views.append(pygltflib.BufferView(buffer=0, byteOffset=offset, byteLength=len(raw), target=target))
        return idx

    def add_acc(arr: np.ndarray, comp_type: int, acc_type: str, target: Optional[int] = None, bounds: bool = False) -> int:
        arr_c = np.ascontiguousarray(arr)
        bv = add_bv(arr_c.tobytes(), target=target)
        idx = len(accessors)
        kwargs: dict[str, Any] = dict(
            bufferView=bv,
            componentType=comp_type,
            count=int(arr_c.shape[0]),
            type=acc_type,
        )
        if bounds:
            kwargs["min"] = [float(x) for x in arr_c.min(axis=0)] if arr_c.ndim > 1 else [float(arr_c.min())]
            kwargs["max"] = [float(x) for x in arr_c.max(axis=0)] if arr_c.ndim > 1 else [float(arr_c.max())]
        accessors.append(pygltflib.Accessor(**kwargs))
        return idx

    def add_png_texture(png_bytes: Optional[bytes]) -> Optional[int]:
        if not png_bytes:
            return None
        if not samplers_gltf:
            samplers_gltf.append(pygltflib.Sampler(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497))
        bv = add_bv(png_bytes)
        img_idx = len(images_gltf)
        images_gltf.append(pygltflib.Image(bufferView=bv, mimeType="image/png"))
        tex_idx = len(textures_gltf)
        textures_gltf.append(pygltflib.Texture(sampler=0, source=img_idx))
        return tex_idx

    base_tex_idx = add_png_texture(mesh_data.get("base_tex_png"))
    mr_tex_idx = add_png_texture(mesh_data.get("mr_tex_png"))
    nrm_tex_idx = add_png_texture(mesh_data.get("nrm_tex_png"))

    pbr = pygltflib.PbrMetallicRoughness(
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        metallicFactor=1.0 if mr_tex_idx is not None else 0.0,
        roughnessFactor=1.0 if mr_tex_idx is not None else 0.75,
        baseColorTexture=pygltflib.TextureInfo(index=base_tex_idx) if base_tex_idx is not None else None,
        metallicRoughnessTexture=pygltflib.TextureInfo(index=mr_tex_idx) if mr_tex_idx is not None else None,
    )
    mat_kwargs: dict[str, Any] = dict(name="AssetMaterial", pbrMetallicRoughness=pbr, doubleSided=True)
    if nrm_tex_idx is not None:
        mat_kwargs["normalTexture"] = pygltflib.NormalTextureInfo(index=nrm_tex_idx)
    materials = [pygltflib.Material(**mat_kwargs)]

    # Node 0 = Root container
    nodes: list[pygltflib.Node] = [pygltflib.Node(name=root_name, children=[])]
    meshes_gltf: list[pygltflib.Mesh] = []
    name_to_node_idx: dict[str, int] = {root_name: 0}

    # Build hierarchy in topological order so parent nodes (e.g., Chassis -> Steer_FL -> Wheel_FL) resolve cleanly
    for part in parts:
        parent_idx = name_to_node_idx.get(part.get("parent", root_name), 0)
        if part.get("is_empty_pivot"):
            n_idx = len(nodes)
            t = [float(x) for x in part["translation"]]
            nodes.append(pygltflib.Node(name=part["name"], translation=t, children=[]))
            nodes[parent_idx].children.append(n_idx)
            name_to_node_idx[part["name"]] = n_idx
            continue

        f_idx = part["face_indices"]
        if len(f_idx) == 0:
            continue
        sub_faces = faces_all[f_idx]
        used_verts, inv = np.unique(sub_faces, return_inverse=True)
        local_faces = inv.reshape(-1, 3).astype(np.uint32)

        pivot = np.asarray(part["world_pivot"], dtype=np.float32)
        v_local = (verts_all[used_verts] - pivot[None, :]).astype(np.float32)
        n_local = nrms_all[used_verts].astype(np.float32)

        attrs = pygltflib.Attributes(
            POSITION=add_acc(v_local, pygltflib.FLOAT, "VEC3", target=pygltflib.ARRAY_BUFFER, bounds=True),
            NORMAL=add_acc(n_local, pygltflib.FLOAT, "VEC3", target=pygltflib.ARRAY_BUFFER),
        )
        if uvs_all is not None and uvs_all.shape[0] == verts_all.shape[0]:
            attrs.TEXCOORD_0 = add_acc(uvs_all[used_verts].astype(np.float32), pygltflib.FLOAT, "VEC2", target=pygltflib.ARRAY_BUFFER)
        if cols_all is not None and cols_all.shape[0] == verts_all.shape[0]:
            attrs.COLOR_0 = add_acc(cols_all[used_verts].astype(np.float32), pygltflib.FLOAT, "VEC3", target=pygltflib.ARRAY_BUFFER)

        idx_acc = add_acc(local_faces.reshape(-1), pygltflib.UNSIGNED_INT, "SCALAR", target=pygltflib.ELEMENT_ARRAY_BUFFER)
        m_idx = len(meshes_gltf)
        meshes_gltf.append(
            pygltflib.Mesh(
                name=part["name"],
                primitives=[pygltflib.Primitive(attributes=attrs, indices=idx_acc, material=0)],
            )
        )

        rel_trans = [float(x) for x in part["local_translation"]]
        n_idx = len(nodes)
        nodes.append(pygltflib.Node(name=part["name"], mesh=m_idx, translation=rel_trans, children=[]))
        nodes[parent_idx].children.append(n_idx)
        name_to_node_idx[part["name"]] = n_idx

    # Clean empty children lists (glTF spec forbids empty children array)
    for nd in nodes:
        if nd.children is not None and len(nd.children) == 0:
            nd.children = None

    gltf_animations: list[pygltflib.Animation] = []
    if animations:
        channels: list[pygltflib.AnimationChannel] = []
        anim_samplers: list[pygltflib.AnimationSampler] = []
        for track in animations:
            target_node = name_to_node_idx.get(track["node_name"])
            if target_node is None:
                continue
            times = np.asarray(track["times"], dtype=np.float32)
            vals = np.asarray(track["values"], dtype=np.float32)
            t_acc = add_acc(times, pygltflib.FLOAT, "SCALAR", bounds=True)
            v_type = "VEC4" if track["path"] == "rotation" else "VEC3"
            v_acc = add_acc(vals, pygltflib.FLOAT, v_type)
            s_idx = len(anim_samplers)
            anim_samplers.append(pygltflib.AnimationSampler(input=t_acc, output=v_acc, interpolation="LINEAR"))
            channels.append(
                pygltflib.AnimationChannel(
                    sampler=s_idx,
                    target=pygltflib.AnimationChannelTarget(node=target_node, path=track["path"]),
                )
            )
        if channels:
            gltf_animations.append(pygltflib.Animation(name="VehicleTestDrive", channels=channels, samplers=anim_samplers))

    gltf = pygltflib.GLTF2(
        asset=pygltflib.Asset(version="2.0", generator="ComfyUI-Atlantis-Worldbuilding"),
        scenes=[pygltflib.Scene(nodes=[0])],
        scene=0,
        nodes=nodes,
        meshes=meshes_gltf,
        materials=materials,
        textures=textures_gltf or None,
        images=images_gltf or None,
        samplers=samplers_gltf or None,
        accessors=accessors,
        bufferViews=buffer_views,
        buffers=[pygltflib.Buffer(byteLength=len(blob))],
        animations=gltf_animations or None,
    )
    gltf.set_binary_blob(bytes(blob))
    return b"".join(gltf.save_to_bytes())


# ---------------------------------------------------------------------------
# Public Entry Point 1: AtlantisMeshPartSegmenter
# ---------------------------------------------------------------------------


def segment_mesh_into_multipart_glb(
    mesh: Types.MESH,
    mode: str,
    target_parts: int,
    num_views: int,
    crease_angle_deg: float,
    min_part_faces: int,
    pivot_mode: str,
    auto_name_with_qwen_vl: bool,
    save_glb: bool,
    filename_prefix: str,
    cache: dict[str, Any],
    unload_after: bool,
) -> tuple[Types.File3D, Types.MESH, str, str]:
    """Segment any monolithic mesh into separate Blender-ready parts in one assembled glTF 2.0 .glb."""
    mesh_data = _extract_mesh_arrays(mesh)
    verts = mesh_data["verts"]
    faces = mesh_data["faces"]
    face_normals, face_centroids = _compute_face_normals_and_centroids(verts, faces)
    fa, fb = _build_face_adjacency(faces)

    face_colors = None
    if mesh_data["colors"] is not None:
        face_colors = mesh_data["colors"][faces].mean(axis=1)

    if "SAM2" in mode:
        hybrid = "Hybrid" in mode
        face_labels = _segment_faces_sam2_multiview(
            verts=verts,
            faces=faces,
            face_normals=face_normals,
            face_centroids=face_centroids,
            face_colors=face_colors,
            fa=fa,
            fb=fb,
            target_parts=target_parts,
            num_views=num_views,
            crease_angle_deg=crease_angle_deg,
            min_part_faces=min_part_faces,
            hybrid_crease=hybrid,
            cache=cache,
            unload_after=unload_after,
        )
    else:
        face_labels = _segment_faces_geometric(
            verts=verts,
            faces=faces,
            face_normals=face_normals,
            face_centroids=face_centroids,
            fa=fa,
            fb=fb,
            target_parts=target_parts,
            crease_angle_deg=crease_angle_deg,
            min_part_faces=min_part_faces,
        )

    num_parts = int(face_labels.max()) + 1
    if auto_name_with_qwen_vl:
        part_names = _auto_name_parts_qwen_vl(verts, faces, face_normals, face_labels, num_parts, unload_after=unload_after)
    else:
        part_names = [f"Part_{i:02d}" for i in range(num_parts)]

    parts_spec: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    for pid in range(num_parts):
        f_idx = np.where(face_labels == pid)[0]
        if len(f_idx) == 0:
            continue
        p_verts = verts[np.unique(faces[f_idx])]
        lo, hi = p_verts.min(axis=0), p_verts.max(axis=0)
        if "Bottom" in pivot_mode:
            pivot = np.array([0.5 * (lo[0] + hi[0]), float(lo[1]), 0.5 * (lo[2] + hi[2])], dtype=np.float32)
        elif "World Origin" in pivot_mode:
            pivot = np.zeros(3, dtype=np.float32)
        else:
            pivot = (0.5 * (lo + hi)).astype(np.float32)

        parts_spec.append(
            {
                "name": part_names[pid],
                "parent": "AssetRoot",
                "face_indices": f_idx,
                "world_pivot": pivot,
                "local_translation": pivot,
            }
        )
        manifest.append(
            {
                "id": pid,
                "name": part_names[pid],
                "faces": int(len(f_idx)),
                "pivot_xyz": [round(float(x), 4) for x in pivot],
                "size_xyz": [round(float(x), 4) for x in (hi - lo)],
            }
        )

    glb_bytes = _pack_multipart_glb(mesh_data, parts_spec, root_name="AssetRoot")

    saved_path = ""
    if save_glb:
        out_dir = folder_paths.get_output_directory()
        full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
        os.makedirs(full_folder, exist_ok=True)
        saved_path = os.path.join(full_folder, f"{base}_{counter:05d}.glb")
        with open(saved_path, "wb") as f:
            f.write(glb_bytes)

    # Build a flat vertex-colored preview mesh so user can inspect part colors directly in ComfyUI
    # Duplicate vertices per face for crisp color boundaries between adjacent parts
    v_prev = verts[faces.reshape(-1)].astype(np.float32)
    n_prev = mesh_data["normals"][faces.reshape(-1)].astype(np.float32)
    f_prev = np.arange(len(v_prev), dtype=np.int64).reshape(-1, 3)
    c_face = _PART_PALETTE[face_labels % len(_PART_PALETTE)]
    c_prev = np.repeat(c_face, 3, axis=0).astype(np.float32)
    preview_mesh = Types.MESH(
        torch.from_numpy(v_prev)[None],
        torch.from_numpy(f_prev)[None],
        normals=torch.from_numpy(n_prev)[None],
        vertex_colors=torch.from_numpy(c_prev)[None],
    )

    return Types.File3D(BytesIO(glb_bytes), file_format="glb"), preview_mesh, saved_path, json.dumps(manifest, indent=2)


# ---------------------------------------------------------------------------
# Public Entry Point 2: AtlantisVehicleAutoRig
# ---------------------------------------------------------------------------


def autorig_vehicle_to_glb(
    mesh: Types.MESH,
    vehicle_layout: str,
    forward_axis: str,
    wheel_height_ratio: float,
    wheel_lateral_ratio: float,
    engine_convention: str,
    bake_drive_animation: bool,
    save_glb: bool,
    filename_prefix: str,
) -> tuple[Types.File3D, Types.MESH, str, str]:
    """Auto-detect wheels & chassis, center each wheel pivot at its exact axle, and export a rigid hierarchical vehicle .glb."""
    mesh_data = _extract_mesh_arrays(mesh)
    verts = mesh_data["verts"].copy()
    faces = mesh_data["faces"]

    # Ground vehicle so lowest point rests on Y = 0 and center horizontally on X/Z = 0
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    center_xz = np.array([0.5 * (lo[0] + hi[0]), float(lo[1]), 0.5 * (lo[2] + hi[2])], dtype=np.float32)
    verts -= center_xz[None, :]
    mesh_data["verts"] = verts

    span = hi - lo
    # Detect forward axis (vehicles are longer front-to-back than side-to-side)
    if forward_axis == "auto":
        fwd_idx = 2 if span[2] >= span[0] else 0
        fwd_sign = 1.0
    elif forward_axis == "+Z":
        fwd_idx, fwd_sign = 2, 1.0
    elif forward_axis == "-Z":
        fwd_idx, fwd_sign = 2, -1.0
    elif forward_axis == "+X":
        fwd_idx, fwd_sign = 0, 1.0
    else:
        fwd_idx, fwd_sign = 0, -1.0
    lat_idx = 0 if fwd_idx == 2 else 2

    height = max(float(span[1]), 1e-4)
    length = max(float(span[fwd_idx]), 1e-4)
    width = max(float(span[lat_idx]), 1e-4)

    face_normals, fc = _compute_face_normals_and_centroids(verts, faces)
    fa, fb = _build_face_adjacency(faces)
    nf = int(faces.shape[0])

    # Identify candidate wheel faces in lower wheel-well region
    y_norm = fc[:, 1] / height
    lat_abs = np.abs(fc[:, lat_idx]) / (0.5 * width)
    fwd_coord = (fc[:, fwd_idx] * fwd_sign) / (0.5 * length)  # -1 (rear) .. +1 (front)
    left_sign = (1.0 if fwd_idx == 2 else -1.0) * fwd_sign

    # Dispatch non-wheeled vehicle classes (Tracked/Tank, Helicopter, Prop Aircraft/Jet, Quadcopter/VTOL)
    if any(k in vehicle_layout for k in ("Tracked", "Tank", "Helicopter", "Aircraft", "Jet", "Quadcopter", "VTOL")):
        return _rig_specialized_vehicle(
            mesh_data=mesh_data,
            verts=verts,
            faces=faces,
            fc=fc,
            y_norm=y_norm,
            lat_abs=lat_abs,
            fwd_coord=fwd_coord,
            fwd_idx=fwd_idx,
            fwd_sign=fwd_sign,
            lat_idx=lat_idx,
            left_sign=left_sign,
            height=height,
            length=length,
            width=width,
            vehicle_layout=vehicle_layout,
            wheel_height_ratio=wheel_height_ratio,
            wheel_lateral_ratio=wheel_lateral_ratio,
            engine_convention=engine_convention,
            bake_drive_animation=bake_drive_animation,
            save_glb=save_glb,
            filename_prefix=filename_prefix,
        )

    is_2wheel = "2-Wheel" in vehicle_layout
    is_6wheel = "6-Wheel" in vehicle_layout

    if is_2wheel:
        cand_mask = (y_norm <= float(wheel_height_ratio)) & (np.abs(fwd_coord) >= 0.25)
    else:
        cand_mask = (y_norm <= float(wheel_height_ratio)) & (lat_abs >= (1.0 - float(wheel_lateral_ratio)))

    # First check if topological shells cleanly isolate the wheels!
    wheel_groups: list[tuple[str, np.ndarray, bool]] = []  # (name, face_indices, is_front_steerable)
    assigned = np.zeros(nf, dtype=bool)

    if len(fa) > 0:
        adj_topo = sp.coo_matrix((np.ones(len(fa), dtype=np.int8), (fa, fb)), shape=(nf, nf))
        n_shells, shell_ids = connected_components(adj_topo, directed=False)
    else:
        n_shells, shell_ids = 1, np.zeros(nf, dtype=np.int64)

    # Check if distinct shells exist inside the wheel candidate zone
    shell_wheels: list[tuple[np.ndarray, np.ndarray]] = []
    if n_shells >= (3 if is_2wheel else 5):
        for sid in range(n_shells):
            s_idx = np.where(shell_ids == sid)[0]
            if len(s_idx) < 20:
                continue
            s_pts = fc[s_idx]
            s_y_max = float(s_pts[:, 1].max()) / height
            s_y_min = float(s_pts[:, 1].min()) / height
            s_lat = float(np.mean(np.abs(s_pts[:, lat_idx]))) / (0.5 * width)
            if s_y_min <= 0.12 and s_y_max <= (float(wheel_height_ratio) + 0.14):
                if is_2wheel or s_lat >= (1.0 - float(wheel_lateral_ratio) - 0.10):
                    shell_wheels.append((s_idx, s_pts.mean(axis=0)))

    expected_wheels = 2 if is_2wheel else (6 if is_6wheel else 4)
    if len(shell_wheels) == expected_wheels:
        raw_clusters = shell_wheels
    else:
        # Monolithic AI mesh (e.g. TRELLIS.2 / SplatToMesh): cluster candidate wheel faces into exact axle slots!
        cand_idx = np.where(cand_mask)[0]
        if len(cand_idx) < expected_wheels * 12:
            # Relax bounds slightly if vehicle has narrow stance / tall tires
            cand_mask = (y_norm <= min(0.60, float(wheel_height_ratio) + 0.15)) & (
                np.ones(nf, dtype=bool) if is_2wheel else (lat_abs >= 0.45)
            )
            cand_idx = np.where(cand_mask)[0]

        raw_clusters = []
        if len(cand_idx) >= expected_wheels * 4:
            if is_2wheel:
                front_c = cand_idx[fwd_coord[cand_idx] >= 0.0]
                rear_c = cand_idx[fwd_coord[cand_idx] < 0.0]
                for c_idx in [front_c, rear_c]:
                    if len(c_idx) > 0:
                        raw_clusters.append((c_idx, fc[c_idx].mean(axis=0)))
            else:
                # Split left vs right side, then cluster along forward axis into 2 (or 3) axles
                for side_mask in [fc[cand_idx, lat_idx] >= 0.0, fc[cand_idx, lat_idx] < 0.0]:
                    s_idx = cand_idx[side_mask]
                    n_axles = 3 if is_6wheel else 2
                    if len(s_idx) < n_axles * 4:
                        continue
                    km = KMeans(n_clusters=n_axles, n_init=8, random_state=42)
                    ax_lab = km.fit_predict(fc[s_idx, fwd_idx : fwd_idx + 1])
                    for a_id in range(n_axles):
                        w_idx = s_idx[ax_lab == a_id]
                        if len(w_idx) >= 8:
                            # Refine wheel boundary to tight cylindrical radius around its axle centroid
                            w_v = verts[np.unique(faces[w_idx])]
                            w_lo, w_hi = w_v.min(axis=0), w_v.max(axis=0)
                            w_center = 0.5 * (w_lo + w_hi)
                            rad_y = max(0.5 * (w_hi[1] - w_lo[1]), 0.08 * height)
                            rad_f = max(0.5 * (w_hi[fwd_idx] - w_lo[fwd_idx]), 0.08 * length)
                            rad = min(max(rad_y, rad_f), 0.28 * length)
                            # Keep faces within cylindrical tire envelope
                            df = fc[w_idx, fwd_idx] - w_center[fwd_idx]
                            dy = fc[w_idx, 1] - w_center[1]
                            keep = (df * df + dy * dy) <= (rad * 1.15) ** 2
                            w_clean = w_idx[keep] if np.count_nonzero(keep) >= 8 else w_idx
                            raw_clusters.append((w_clean, fc[w_clean].mean(axis=0)))

    # Assign semantic wheel names (FL, FR, ML, MR, RL, RR)
    if is_2wheel:
        raw_clusters.sort(key=lambda item: -(item[1][fwd_idx] * fwd_sign))
        for i, (w_idx, _) in enumerate(raw_clusters[:2]):
            name = "Wheel_F" if i == 0 else "Wheel_R"
            wheel_groups.append((name, w_idx, i == 0))
            assigned[w_idx] = True
    else:
        # Left = +X when forward is +Z (glTF right-handed: +Y up, +Z forward -> +X is vehicle's left)
        left_list = [c for c in raw_clusters if c[1][lat_idx] * (1.0 if fwd_idx == 2 else -1.0) * fwd_sign >= 0.0]
        right_list = [c for c in raw_clusters if c[1][lat_idx] * (1.0 if fwd_idx == 2 else -1.0) * fwd_sign < 0.0]
        left_list.sort(key=lambda item: -(item[1][fwd_idx] * fwd_sign))
        right_list.sort(key=lambda item: -(item[1][fwd_idx] * fwd_sign))
        axle_tags = ["F", "M", "R"] if is_6wheel else ["F", "R"]
        for side_tag, side_list in [("L", left_list), ("R", right_list)]:
            for ai, (w_idx, _) in enumerate(side_list[: len(axle_tags)]):
                name = f"Wheel_{axle_tags[ai]}{side_tag}"
                wheel_groups.append((name, w_idx, ai == 0))
                assigned[w_idx] = True

    chassis_idx = np.where(~assigned)[0]
    if len(chassis_idx) == 0:
        raise ValueError("AtlantisVehicleAutoRig: all faces were classified as wheels. Lower wheel_height_ratio or wheel_lateral_ratio.")

    # Naming convention
    if "Unity" in engine_convention:
        root_name, chassis_name = "VehicleRoot", "Body"
    elif "Godot" in engine_convention:
        root_name, chassis_name = "VehicleBody", "Chassis"
    elif "Unreal" in engine_convention:
        root_name, chassis_name = "Root", "Chassis"
    else:
        root_name, chassis_name = "Vehicle", "Chassis"

    # Compute chassis pivot at bottom-center (exact glTF origin [0, 0, 0]) so vehicle sits on ground Y = 0
    chassis_pivot = np.zeros(3, dtype=np.float32)
    parts_spec: list[dict[str, Any]] = [
        {
            "name": chassis_name,
            "parent": root_name,
            "face_indices": chassis_idx,
            "world_pivot": chassis_pivot,
            "local_translation": chassis_pivot,
        }
    ]

    manifest_parts: list[dict[str, Any]] = [
        {"name": chassis_name, "role": "chassis", "faces": int(len(chassis_idx)), "pivot_xyz": [0.0, 0.0, 0.0]}
    ]
    anim_tracks: list[dict[str, Any]] = []

    # Local axle rotation vector: spin around lateral axis
    spin_axis = np.zeros(3, dtype=np.float32)
    spin_axis[lat_idx] = 1.0 if (fwd_idx == 2 and fwd_sign > 0) or (fwd_idx == 0 and fwd_sign < 0) else -1.0

    # Keyframe timestamps for 4-second looping drive test (48 frames @ 12 Hz -> smooth linear SLERP)
    n_kf = 49
    times = np.linspace(0.0, 4.0, n_kf, dtype=np.float32)

    for w_name, w_idx, is_front in wheel_groups:
        w_verts = verts[np.unique(faces[w_idx])]
        w_lo, w_hi = w_verts.min(axis=0), w_verts.max(axis=0)
        axle_pivot = (0.5 * (w_lo + w_hi)).astype(np.float32)
        wheel_rad = float(0.5 * (w_hi[1] - w_lo[1]))

        if is_front:
            steer_name = w_name.replace("Wheel_", "Steer_")
            parts_spec.append(
                {
                    "name": steer_name,
                    "parent": chassis_name,
                    "is_empty_pivot": True,
                    "translation": axle_pivot,
                }
            )
            parts_spec.append(
                {
                    "name": w_name,
                    "parent": steer_name,
                    "face_indices": w_idx,
                    "world_pivot": axle_pivot,
                    "local_translation": np.zeros(3, dtype=np.float32),
                }
            )
            if bake_drive_animation:
                # Smooth steering sweep: 0 -> +22 deg -> 0 -> -22 deg -> 0
                steer_angles = np.sin(2.0 * np.pi * (times / 4.0)) * math.radians(22.0)
                steer_quats = np.stack(
                    [Rotation.from_rotvec(np.array([0.0, float(a), 0.0], dtype=np.float32)).as_quat() for a in steer_angles],
                    axis=0,
                ).astype(np.float32)
                anim_tracks.append({"node_name": steer_name, "path": "rotation", "times": times, "values": steer_quats})
        else:
            parts_spec.append(
                {
                    "name": w_name,
                    "parent": chassis_name,
                    "face_indices": w_idx,
                    "world_pivot": axle_pivot,
                    "local_translation": axle_pivot,
                }
            )

        if bake_drive_animation:
            # 3 full forward wheel rotations over 4 seconds
            spin_angles = (times / 4.0) * (6.0 * math.pi)
            spin_quats = np.stack(
                [Rotation.from_rotvec(spin_axis * float(a)).as_quat() for a in spin_angles],
                axis=0,
            ).astype(np.float32)
            anim_tracks.append({"node_name": w_name, "path": "rotation", "times": times, "values": spin_quats})

        manifest_parts.append(
            {
                "name": w_name,
                "role": "wheel_steerable" if is_front else "wheel_drive",
                "faces": int(len(w_idx)),
                "axle_pivot_xyz": [round(float(x), 4) for x in axle_pivot],
                "wheel_radius": round(wheel_rad, 4),
            }
        )

    if bake_drive_animation:
        # Subtle chassis suspension oscillation
        bob_y = np.sin(4.0 * np.pi * (times / 4.0)) * (0.008 * height)
        chassis_t = np.zeros((n_kf, 3), dtype=np.float32)
        chassis_t[:, 1] = bob_y
        anim_tracks.append({"node_name": chassis_name, "path": "translation", "times": times, "values": chassis_t})

    glb_bytes = _pack_multipart_glb(
        mesh_data,
        parts_spec,
        root_name=root_name,
        animations=anim_tracks if bake_drive_animation else None,
    )

    saved_path = ""
    if save_glb:
        out_dir = folder_paths.get_output_directory()
        full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
        os.makedirs(full_folder, exist_ok=True)
        saved_path = os.path.join(full_folder, f"{base}_{counter:05d}.glb")
        with open(saved_path, "wb") as f:
            f.write(glb_bytes)

    # Color-coded preview mesh (grey chassis, blue steerable front wheels, green rear wheels)
    face_cols = np.full((nf, 3), [0.68, 0.70, 0.74], dtype=np.float32)
    for w_name, w_idx, is_front in wheel_groups:
        face_cols[w_idx] = [0.20, 0.62, 0.96] if is_front else [0.22, 0.80, 0.42]

    v_prev = verts[faces.reshape(-1)].astype(np.float32)
    n_prev = mesh_data["normals"][faces.reshape(-1)].astype(np.float32)
    f_prev = np.arange(len(v_prev), dtype=np.int64).reshape(-1, 3)
    c_prev = np.repeat(face_cols, 3, axis=0).astype(np.float32)
    preview_mesh = Types.MESH(
        torch.from_numpy(v_prev)[None],
        torch.from_numpy(f_prev)[None],
        normals=torch.from_numpy(n_prev)[None],
        vertex_colors=torch.from_numpy(c_prev)[None],
    )

    rig_info = {
        "root": root_name,
        "forward_axis": ("+" if fwd_sign > 0 else "-") + ("Z" if fwd_idx == 2 else "X"),
        "wheels_detected": len(wheel_groups),
        "drive_animation_baked": bool(bake_drive_animation),
        "parts": manifest_parts,
    }
    return Types.File3D(BytesIO(glb_bytes), file_format="glb"), preview_mesh, saved_path, json.dumps(rig_info, indent=2)


def _rig_specialized_vehicle(
    *,
    mesh_data: dict[str, Any],
    verts: np.ndarray,
    faces: np.ndarray,
    fc: np.ndarray,
    y_norm: np.ndarray,
    lat_abs: np.ndarray,
    fwd_coord: np.ndarray,
    fwd_idx: int,
    fwd_sign: float,
    lat_idx: int,
    left_sign: float,
    height: float,
    length: float,
    width: float,
    vehicle_layout: str,
    wheel_height_ratio: float,
    wheel_lateral_ratio: float,
    engine_convention: str,
    bake_drive_animation: bool,
    save_glb: bool,
    filename_prefix: str,
) -> tuple[Types.File3D, Types.MESH, str, str]:
    """Rigid hierarchical auto-rigger for Tracked/Tank, Helicopter, Prop Aircraft/Jet, and Quadcopter/VTOL vehicles."""
    nf = int(faces.shape[0])
    assigned = np.zeros(nf, dtype=bool)
    n_kf = 49
    times = np.linspace(0.0, 4.0, n_kf, dtype=np.float32)

    fwd_axis = np.zeros(3, dtype=np.float32)
    fwd_axis[fwd_idx] = fwd_sign
    lat_axis = np.zeros(3, dtype=np.float32)
    lat_axis[lat_idx] = 1.0 if (fwd_idx == 2 and fwd_sign > 0) or (fwd_idx == 0 and fwd_sign < 0) else -1.0
    up_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    if "Unity" in engine_convention:
        root_name = "VehicleRoot"
    elif "Godot" in engine_convention:
        root_name = "VehicleBody"
    elif "Unreal" in engine_convention:
        root_name = "Root"
    else:
        root_name = "Vehicle"

    parts_spec: list[dict[str, Any]] = []
    manifest_parts: list[dict[str, Any]] = []
    anim_tracks: list[dict[str, Any]] = []
    face_cols = np.full((nf, 3), [0.68, 0.70, 0.74], dtype=np.float32)

    def _bbox(f_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pv = verts[np.unique(faces[f_idx])]
        return pv.min(axis=0).astype(np.float32), pv.max(axis=0).astype(np.float32)

    if "Tracked" in vehicle_layout or "Tank" in vehicle_layout:
        body_name = "Hull"
        # 1. Left & Right tracks (lower lateral bands)
        track_zone = (y_norm <= max(0.45, float(wheel_height_ratio))) & (lat_abs >= (1.0 - max(0.35, float(wheel_lateral_ratio))))
        track_l = np.where(track_zone & (fc[:, lat_idx] * left_sign >= 0.0))[0]
        track_r = np.where(track_zone & (fc[:, lat_idx] * left_sign < 0.0))[0]
        assigned[track_l] = True
        assigned[track_r] = True

        # 2. Upper Turret + forward-protruding GunBarrel
        turret_all = np.where((~assigned) & (y_norm >= 0.56))[0]
        barrel_idx = np.zeros(0, dtype=np.int64)
        turret_idx = turret_all
        if len(turret_all) > 20:
            # Gun barrel protrudes forward along +fwd with narrow lateral profile
            turret_fwd_med = float(np.median(fwd_coord[turret_all]))
            barrel_mask = (fwd_coord[turret_all] > max(turret_fwd_med + 0.28, 0.30)) & (lat_abs[turret_all] < 0.26)
            if np.count_nonzero(barrel_mask) >= 12:
                barrel_idx = turret_all[barrel_mask]
                turret_idx = turret_all[~barrel_mask]
        assigned[turret_idx] = True
        assigned[barrel_idx] = True

        hull_idx = np.where(~assigned)[0]
        if len(hull_idx) == 0:
            hull_idx = np.arange(nf, dtype=np.int64)

        parts_spec.append(
            {"name": body_name, "parent": root_name, "face_indices": hull_idx, "world_pivot": np.zeros(3, np.float32), "local_translation": np.zeros(3, np.float32)}
        )
        manifest_parts.append({"name": body_name, "role": "hull", "faces": int(len(hull_idx)), "pivot_xyz": [0.0, 0.0, 0.0]})

        for t_name, t_idx, col in [("Track_L", track_l, [0.22, 0.80, 0.42]), ("Track_R", track_r, [0.22, 0.80, 0.42])]:
            if len(t_idx) > 0:
                lo, hi = _bbox(t_idx)
                piv = 0.5 * (lo + hi)
                parts_spec.append({"name": t_name, "parent": body_name, "face_indices": t_idx, "world_pivot": piv, "local_translation": piv})
                manifest_parts.append({"name": t_name, "role": "track", "faces": int(len(t_idx)), "pivot_xyz": [round(float(x), 4) for x in piv]})
                face_cols[t_idx] = col

        turret_pivot = np.zeros(3, dtype=np.float32)
        if len(turret_idx) > 0:
            t_lo, t_hi = _bbox(turret_idx)
            turret_pivot = np.array([0.5 * (t_lo[0] + t_hi[0]), float(t_lo[1]), 0.5 * (t_lo[2] + t_hi[2])], dtype=np.float32)
            parts_spec.append({"name": "Turret", "parent": body_name, "face_indices": turret_idx, "world_pivot": turret_pivot, "local_translation": turret_pivot})
            manifest_parts.append({"name": "Turret", "role": "turret_yaw", "faces": int(len(turret_idx)), "pivot_xyz": [round(float(x), 4) for x in turret_pivot]})
            face_cols[turret_idx] = [0.20, 0.62, 0.96]
            if bake_drive_animation:
                yaw_angles = np.sin(2.0 * np.pi * (times / 4.0)) * math.radians(35.0)
                yaw_q = np.stack([Rotation.from_rotvec(up_axis * float(a)).as_quat() for a in yaw_angles], axis=0).astype(np.float32)
                anim_tracks.append({"node_name": "Turret", "path": "rotation", "times": times, "values": yaw_q})

        if len(barrel_idx) > 0:
            b_lo, b_hi = _bbox(barrel_idx)
            # Pivot at mantlet base (rear-most end of barrel along forward axis)
            b_piv = 0.5 * (b_lo + b_hi)
            b_piv[fwd_idx] = float(b_lo[fwd_idx]) if fwd_sign > 0 else float(b_hi[fwd_idx])
            parent_b = "Turret" if len(turret_idx) > 0 else body_name
            rel_b = b_piv - (turret_pivot if parent_b == "Turret" else np.zeros(3, np.float32))
            parts_spec.append({"name": "GunBarrel", "parent": parent_b, "face_indices": barrel_idx, "world_pivot": b_piv, "local_translation": rel_b})
            manifest_parts.append({"name": "GunBarrel", "role": "barrel_pitch", "faces": int(len(barrel_idx)), "pivot_xyz": [round(float(x), 4) for x in b_piv]})
            face_cols[barrel_idx] = [0.95, 0.55, 0.18]
            if bake_drive_animation:
                pitch_angles = (-np.sin(2.0 * np.pi * (times / 4.0)) * 0.5 - 0.2) * math.radians(16.0)
                pitch_q = np.stack([Rotation.from_rotvec(lat_axis * float(a)).as_quat() for a in pitch_angles], axis=0).astype(np.float32)
                anim_tracks.append({"node_name": "GunBarrel", "path": "rotation", "times": times, "values": pitch_q})

    elif "Helicopter" in vehicle_layout:
        body_name = "Fuselage"
        main_rotor = np.where(y_norm >= 0.78)[0]
        assigned[main_rotor] = True
        tail_rotor = np.where((~assigned) & (fwd_coord <= -0.72) & (y_norm >= 0.30))[0]
        assigned[tail_rotor] = True
        fuselage = np.where(~assigned)[0]
        if len(fuselage) == 0:
            fuselage = np.arange(nf, dtype=np.int64)

        parts_spec.append({"name": body_name, "parent": root_name, "face_indices": fuselage, "world_pivot": np.zeros(3, np.float32), "local_translation": np.zeros(3, np.float32)})
        manifest_parts.append({"name": body_name, "role": "fuselage", "faces": int(len(fuselage)), "pivot_xyz": [0.0, 0.0, 0.0]})

        if len(main_rotor) > 0:
            lo, hi = _bbox(main_rotor)
            piv = np.array([0.5 * (lo[0] + hi[0]), float(lo[1]), 0.5 * (lo[2] + hi[2])], dtype=np.float32)
            parts_spec.append({"name": "MainRotor", "parent": body_name, "face_indices": main_rotor, "world_pivot": piv, "local_translation": piv})
            manifest_parts.append({"name": "MainRotor", "role": "main_rotor_spin", "faces": int(len(main_rotor)), "pivot_xyz": [round(float(x), 4) for x in piv]})
            face_cols[main_rotor] = [0.20, 0.62, 0.96]
            if bake_drive_animation:
                ang = (times / 4.0) * (12.0 * math.pi)
                q = np.stack([Rotation.from_rotvec(up_axis * float(a)).as_quat() for a in ang], axis=0).astype(np.float32)
                anim_tracks.append({"node_name": "MainRotor", "path": "rotation", "times": times, "values": q})

        if len(tail_rotor) > 0:
            lo, hi = _bbox(tail_rotor)
            piv = 0.5 * (lo + hi)
            parts_spec.append({"name": "TailRotor", "parent": body_name, "face_indices": tail_rotor, "world_pivot": piv, "local_translation": piv})
            manifest_parts.append({"name": "TailRotor", "role": "tail_rotor_spin", "faces": int(len(tail_rotor)), "pivot_xyz": [round(float(x), 4) for x in piv]})
            face_cols[tail_rotor] = [0.95, 0.55, 0.18]
            if bake_drive_animation:
                ang = (times / 4.0) * (20.0 * math.pi)
                q = np.stack([Rotation.from_rotvec(lat_axis * float(a)).as_quat() for a in ang], axis=0).astype(np.float32)
                anim_tracks.append({"node_name": "TailRotor", "path": "rotation", "times": times, "values": q})

        if bake_drive_animation:
            bob = np.sin(2.0 * np.pi * (times / 4.0)) * (0.03 * height)
            tr = np.zeros((n_kf, 3), dtype=np.float32)
            tr[:, 1] = bob
            anim_tracks.append({"node_name": body_name, "path": "translation", "times": times, "values": tr})

    elif "Aircraft" in vehicle_layout or "Jet" in vehicle_layout:
        body_name = "Fuselage"
        prop_idx = np.where((fwd_coord >= 0.84) & (lat_abs <= 0.35))[0]
        assigned[prop_idx] = True
        tail_idx = np.where((~assigned) & (fwd_coord <= -0.68))[0]
        assigned[tail_idx] = True
        wing_zone = (~assigned) & (lat_abs >= 0.24)
        wing_l = np.where(wing_zone & (fc[:, lat_idx] * left_sign >= 0.0))[0]
        wing_r = np.where(wing_zone & (fc[:, lat_idx] * left_sign < 0.0))[0]
        assigned[wing_l] = True
        assigned[wing_r] = True
        fuselage = np.where(~assigned)[0]
        if len(fuselage) == 0:
            fuselage = np.arange(nf, dtype=np.int64)

        parts_spec.append({"name": body_name, "parent": root_name, "face_indices": fuselage, "world_pivot": np.zeros(3, np.float32), "local_translation": np.zeros(3, np.float32)})
        manifest_parts.append({"name": body_name, "role": "fuselage", "faces": int(len(fuselage)), "pivot_xyz": [0.0, 0.0, 0.0]})

        if len(prop_idx) > 0:
            lo, hi = _bbox(prop_idx)
            piv = 0.5 * (lo + hi)
            parts_spec.append({"name": "Propeller", "parent": body_name, "face_indices": prop_idx, "world_pivot": piv, "local_translation": piv})
            manifest_parts.append({"name": "Propeller", "role": "propeller_spin", "faces": int(len(prop_idx)), "pivot_xyz": [round(float(x), 4) for x in piv]})
            face_cols[prop_idx] = [0.95, 0.55, 0.18]
            if bake_drive_animation:
                ang = (times / 4.0) * (16.0 * math.pi)
                q = np.stack([Rotation.from_rotvec(fwd_axis * float(a)).as_quat() for a in ang], axis=0).astype(np.float32)
                anim_tracks.append({"node_name": "Propeller", "path": "rotation", "times": times, "values": q})

        for p_name, p_idx, role, col in [
            ("Wing_L", wing_l, "wing_left", [0.20, 0.62, 0.96]),
            ("Wing_R", wing_r, "wing_right", [0.20, 0.62, 0.96]),
            ("Tail", tail_idx, "tail", [0.22, 0.80, 0.42]),
        ]:
            if len(p_idx) > 0:
                lo, hi = _bbox(p_idx)
                piv = 0.5 * (lo + hi)
                parts_spec.append({"name": p_name, "parent": body_name, "face_indices": p_idx, "world_pivot": piv, "local_translation": piv})
                manifest_parts.append({"name": p_name, "role": role, "faces": int(len(p_idx)), "pivot_xyz": [round(float(x), 4) for x in piv]})
                face_cols[p_idx] = col

        if bake_drive_animation:
            roll = np.sin(2.0 * np.pi * (times / 4.0)) * math.radians(12.0)
            q_roll = np.stack([Rotation.from_rotvec(fwd_axis * float(a)).as_quat() for a in roll], axis=0).astype(np.float32)
            anim_tracks.append({"node_name": body_name, "path": "rotation", "times": times, "values": q_roll})

    else:
        # Quadcopter / VTOL Drone: Frame -> Rotor_FL, Rotor_FR, Rotor_RL, Rotor_RR (counter-rotating CW/CCW)
        body_name = "Frame"
        rotor_zone = (y_norm >= 0.52) & ((lat_abs >= 0.35) | (np.abs(fwd_coord) >= 0.35))
        quads = [
            ("Rotor_FL", (fc[:, lat_idx] * left_sign >= 0.0) & (fwd_coord >= 0.0), 1.0),
            ("Rotor_FR", (fc[:, lat_idx] * left_sign < 0.0) & (fwd_coord >= 0.0), -1.0),
            ("Rotor_RL", (fc[:, lat_idx] * left_sign >= 0.0) & (fwd_coord < 0.0), -1.0),
            ("Rotor_RR", (fc[:, lat_idx] * left_sign < 0.0) & (fwd_coord < 0.0), 1.0),
        ]
        rotor_groups: list[tuple[str, np.ndarray, float]] = []
        for r_name, q_mask, cw in quads:
            r_idx = np.where(rotor_zone & q_mask)[0]
            if len(r_idx) >= 8:
                rotor_groups.append((r_name, r_idx, cw))
                assigned[r_idx] = True

        frame_idx = np.where(~assigned)[0]
        if len(frame_idx) == 0:
            frame_idx = np.arange(nf, dtype=np.int64)

        parts_spec.append({"name": body_name, "parent": root_name, "face_indices": frame_idx, "world_pivot": np.zeros(3, np.float32), "local_translation": np.zeros(3, np.float32)})
        manifest_parts.append({"name": body_name, "role": "frame", "faces": int(len(frame_idx)), "pivot_xyz": [0.0, 0.0, 0.0]})

        for r_name, r_idx, cw in rotor_groups:
            lo, hi = _bbox(r_idx)
            piv = 0.5 * (lo + hi)
            parts_spec.append({"name": r_name, "parent": body_name, "face_indices": r_idx, "world_pivot": piv, "local_translation": piv})
            manifest_parts.append({"name": r_name, "role": "rotor_cw" if cw > 0 else "rotor_ccw", "faces": int(len(r_idx)), "pivot_xyz": [round(float(x), 4) for x in piv]})
            face_cols[r_idx] = [0.20, 0.62, 0.96] if cw > 0 else [0.22, 0.80, 0.42]
            if bake_drive_animation:
                ang = (times / 4.0) * (16.0 * math.pi * cw)
                q = np.stack([Rotation.from_rotvec(up_axis * float(a)).as_quat() for a in ang], axis=0).astype(np.float32)
                anim_tracks.append({"node_name": r_name, "path": "rotation", "times": times, "values": q})

        if bake_drive_animation:
            bob = np.sin(2.0 * np.pi * (times / 4.0)) * (0.04 * height)
            tr = np.zeros((n_kf, 3), dtype=np.float32)
            tr[:, 1] = bob
            anim_tracks.append({"node_name": body_name, "path": "translation", "times": times, "values": tr})

    glb_bytes = _pack_multipart_glb(mesh_data, parts_spec, root_name=root_name, animations=anim_tracks if bake_drive_animation else None)

    saved_path = ""
    if save_glb:
        out_dir = folder_paths.get_output_directory()
        full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
        os.makedirs(full_folder, exist_ok=True)
        saved_path = os.path.join(full_folder, f"{base}_{counter:05d}.glb")
        with open(saved_path, "wb") as f:
            f.write(glb_bytes)

    v_prev = verts[faces.reshape(-1)].astype(np.float32)
    n_prev = mesh_data["normals"][faces.reshape(-1)].astype(np.float32)
    f_prev = np.arange(len(v_prev), dtype=np.int64).reshape(-1, 3)
    c_prev = np.repeat(face_cols, 3, axis=0).astype(np.float32)
    preview_mesh = Types.MESH(
        torch.from_numpy(v_prev)[None],
        torch.from_numpy(f_prev)[None],
        normals=torch.from_numpy(n_prev)[None],
        vertex_colors=torch.from_numpy(c_prev)[None],
    )

    rig_info = {
        "root": root_name,
        "layout": vehicle_layout,
        "forward_axis": ("+" if fwd_sign > 0 else "-") + ("Z" if fwd_idx == 2 else "X"),
        "parts_rigged": len(manifest_parts),
        "animation_baked": bool(bake_drive_animation),
        "parts": manifest_parts,
    }
    return Types.File3D(BytesIO(glb_bytes), file_format="glb"), preview_mesh, saved_path, json.dumps(rig_info, indent=2)

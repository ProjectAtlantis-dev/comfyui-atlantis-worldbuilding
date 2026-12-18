"""Scene composition (terrain prop scattering), layered 3D scene splitting, LOD/collision export, and multi-view video keyframe sampling."""

from __future__ import annotations

import math
import os

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import Types
from comfy_extras.nodes_save_3d import MeshToFile3D, get_mesh_batch_item
from scipy.spatial import ConvexHull


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=-1, keepdims=True)
    vn = np.where(norms > 1e-8, vn / np.maximum(norms, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return vn.astype(np.float32)


def _extract_mesh_with_colors(mesh: Types.MESH) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (verts, faces, normals, vertex_colors_rgb) as float32/int64 numpy arrays."""
    v_t, f_t, c_t, uv_t, n_t = get_mesh_batch_item(mesh, 0)
    verts = v_t.detach().cpu().numpy().astype(np.float32)
    faces = f_t.detach().cpu().numpy().astype(np.int64)
    normals = n_t.detach().cpu().numpy().astype(np.float32) if n_t is not None else _compute_vertex_normals(verts, faces)

    if c_t is not None:
        colors = c_t.detach().cpu().numpy().astype(np.float32)[:, :3]
    elif mesh.texture is not None and uv_t is not None:
        tex = mesh.texture[0, :, :, :3].detach().cpu().numpy().astype(np.float32)
        th, tw, _ = tex.shape
        uv = uv_t.detach().cpu().numpy().astype(np.float32)
        u = np.mod(uv[:, 0], 1.0) * (tw - 1)
        v = np.mod(uv[:, 1], 1.0) * (th - 1)
        ui = np.clip(np.round(u).astype(np.int64), 0, tw - 1)
        vi = np.clip(np.round(v).astype(np.int64), 0, th - 1)
        colors = tex[vi, ui]
    else:
        colors = np.full((verts.shape[0], 3), 0.72, dtype=np.float32)

    return verts, faces, normals, np.clip(colors, 0.0, 1.0)


def _rotation_from_up_to_normal(target_n: np.ndarray, blend: float) -> np.ndarray:
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    n = up * (1.0 - blend) + target_n * blend
    n = n / (np.linalg.norm(n) + 1e-8)
    axis = np.cross(up, n)
    sin_a = float(np.linalg.norm(axis))
    cos_a = float(np.clip(np.dot(up, n), -1.0, 1.0))
    if sin_a < 1e-6:
        return np.eye(3, dtype=np.float32)
    axis = axis / sin_a
    kx, ky, kz = axis
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + sin_a * K + (1.0 - cos_a) * (K @ K)).astype(np.float32)


def scatter_props_on_terrain(
    terrain_mesh: Types.MESH,
    height_img: torch.Tensor,
    prop_meshes: list[Types.MESH],
    density_mask: torch.Tensor | None,
    world_size: float,
    height_scale: float,
    instance_count: int,
    min_scale: float,
    max_scale: float,
    max_slope_deg: float,
    min_spacing: float,
    align_to_normal: float,
    random_yaw: bool,
    sink_offset: float,
    seed: int,
) -> tuple[Types.MESH, Types.MESH, int]:
    """Scatter 1..N prop meshes onto exact terrain surface height/normals and compose one unified MESH."""
    h_np = height_img[0, :, :, :3].detach().cpu().to(torch.float32).mean(dim=-1).numpy()
    hh, hw = h_np.shape
    half = float(world_size) * 0.5
    step_x = float(world_size) / max(1, hw - 1)
    step_z = float(world_size) / max(1, hh - 1)
    gy_dz, gy_dx = np.gradient((h_np - 0.5) * float(height_scale), step_z, step_x)

    if density_mask is not None:
        dm = density_mask[0].detach().cpu().to(torch.float32)
        if dm.ndim == 3:
            dm = dm.mean(dim=-1)
        if dm.shape[0] != hh or dm.shape[1] != hw:
            dm = F.interpolate(dm[None, None], size=(hh, hw), mode="bilinear", align_corners=False)[0, 0]
        d_np = np.clip(dm.numpy(), 0.0, 1.0)
    else:
        d_np = np.ones((hh, hw), dtype=np.float32)

    # Normalize each prop so its base sits at y=0 and XZ center sits at (0, 0), scaled to unit height
    prepared_props: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for pm in prop_meshes:
        pv, pf, pn, pc = _extract_mesh_with_colors(pm)
        pmin = pv.min(axis=0)
        pmax = pv.max(axis=0)
        extent = max(1e-5, float(np.max(pmax - pmin)))
        pv_norm = pv.copy()
        pv_norm[:, 0] -= 0.5 * (pmin[0] + pmax[0])
        pv_norm[:, 2] -= 0.5 * (pmin[2] + pmax[2])
        pv_norm[:, 1] -= pmin[1]
        pv_norm /= extent
        prepared_props.append((pv_norm, pf, pn, pc))

    rng = np.random.default_rng(int(seed))
    placed_xz: list[tuple[float, float]] = []
    min_sp_sq = float(min_spacing) ** 2
    max_slope_rad = math.radians(float(max_slope_deg))

    prop_v_list: list[np.ndarray] = []
    prop_f_list: list[np.ndarray] = []
    prop_n_list: list[np.ndarray] = []
    prop_c_list: list[np.ndarray] = []
    prop_v_offset = 0

    max_attempts = max(200, int(instance_count) * 25)
    for _ in range(max_attempts):
        if len(placed_xz) >= int(instance_count):
            break
        u = float(rng.uniform(0.03, 0.97))
        v = float(rng.uniform(0.03, 0.97))
        ix = min(hw - 1, int(round(u * (hw - 1))))
        iz = min(hh - 1, int(round(v * (hh - 1))))

        if float(rng.uniform(0.0, 1.0)) > float(d_np[iz, ix]):
            continue

        # Slope check
        dx = float(gy_dx[iz, ix])
        dz = float(gy_dz[iz, ix])
        surf_n = np.array([-dx, 1.0, -dz], dtype=np.float32)
        surf_n /= np.linalg.norm(surf_n) + 1e-8
        slope_angle = math.acos(float(np.clip(surf_n[1], -1.0, 1.0)))
        if slope_angle > max_slope_rad:
            continue

        wx = (u - 0.5) * float(world_size)
        wz = (v - 0.5) * float(world_size)
        if min_sp_sq > 0.0 and any((wx - px) ** 2 + (wz - pz) ** 2 < min_sp_sq for px, pz in placed_xz):
            continue

        # Bilinear elevation sample
        fx = u * (hw - 1)
        fz = v * (hh - 1)
        x0, z0 = int(math.floor(fx)), int(math.floor(fz))
        x1, z1 = min(hw - 1, x0 + 1), min(hh - 1, z0 + 1)
        tx, tz = fx - x0, fz - z0
        h_val = (
            h_np[z0, x0] * (1 - tx) * (1 - tz)
            + h_np[z0, x1] * tx * (1 - tz)
            + h_np[z1, x0] * (1 - tx) * tz
            + h_np[z1, x1] * tx * tz
        )
        wy = (float(h_val) - 0.5) * float(height_scale) + float(sink_offset)

        p_idx = int(rng.integers(0, len(prepared_props)))
        pv, pf, pn, pc = prepared_props[p_idx]
        sc = float(rng.uniform(min(min_scale, max_scale), max(min_scale, max_scale))) * float(world_size)
        yaw = float(rng.uniform(0.0, 2.0 * math.pi)) if random_yaw else 0.0
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        rot_align = _rotation_from_up_to_normal(surf_n, float(align_to_normal))
        rot = rot_align @ rot_y

        inst_v = (pv * sc) @ rot.T + np.array([wx, wy, wz], dtype=np.float32)
        inst_n = pn @ rot.T
        prop_v_list.append(inst_v)
        prop_f_list.append(pf + prop_v_offset)
        prop_n_list.append(inst_n)
        prop_c_list.append(pc)
        prop_v_offset += inst_v.shape[0]
        placed_xz.append((wx, wz))

    tv, tf, tn, tc = _extract_mesh_with_colors(terrain_mesh)

    if prop_v_list:
        props_v = np.concatenate(prop_v_list, axis=0)
        props_f = np.concatenate(prop_f_list, axis=0)
        props_n = np.concatenate(prop_n_list, axis=0)
        props_c = np.concatenate(prop_c_list, axis=0)
        props_only = Types.MESH(
            torch.from_numpy(props_v).unsqueeze(0),
            torch.from_numpy(props_f).unsqueeze(0),
            normals=torch.from_numpy(props_n).unsqueeze(0),
            vertex_colors=torch.from_numpy(props_c).unsqueeze(0),
        )
        comb_v = np.concatenate([tv, props_v], axis=0)
        comb_f = np.concatenate([tf, props_f + tv.shape[0]], axis=0)
        comb_n = np.concatenate([tn, props_n], axis=0)
        comb_c = np.concatenate([tc, props_c], axis=0)
    else:
        props_only = terrain_mesh
        comb_v, comb_f, comb_n, comb_c = tv, tf, tn, tc

    combined = Types.MESH(
        torch.from_numpy(comb_v).unsqueeze(0),
        torch.from_numpy(comb_f).unsqueeze(0),
        normals=torch.from_numpy(comb_n).unsqueeze(0),
        vertex_colors=torch.from_numpy(comb_c).unsqueeze(0),
    )
    return combined, props_only, len(placed_xz)


def split_layered_scene(
    image: torch.Tensor,
    depth: torch.Tensor,
    fg_cutoff: float,
    bg_cutoff: float,
    invert_depth: bool,
    mask_dilate_px: int,
    feather_px: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a scene + depth map into foreground, midground, sky, and dilated background-inpaint masks."""
    img = image[:, :, :, :3].to(torch.float32)
    b, h, w, _ = img.shape
    d = depth[:, :, :, :3].to(torch.float32).mean(dim=-1, keepdim=True)
    if int(d.shape[1]) != h or int(d.shape[2]) != w:
        d = F.interpolate(d.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)

    lo = d.amin(dim=(1, 2, 3), keepdim=True)
    hi = d.amax(dim=(1, 2, 3), keepdim=True)
    dn = (d - lo) / (hi - lo).clamp(min=1e-6)
    if invert_depth:
        dn = 1.0 - dn  # near = 0, far = 1

    fg = (dn <= float(fg_cutoff)).to(torch.float32)
    sky = (dn >= float(bg_cutoff)).to(torch.float32)
    mid = ((dn > float(fg_cutoff)) & (dn < float(bg_cutoff))).to(torch.float32)

    # Dilate foreground mask to cover disocclusion edges cleanly when inpainting background
    inpaint = fg.permute(0, 3, 1, 2)
    if int(mask_dilate_px) > 0:
        k = int(mask_dilate_px) * 2 + 1
        inpaint = F.max_pool2d(F.pad(inpaint, (mask_dilate_px, mask_dilate_px, mask_dilate_px, mask_dilate_px), mode="replicate"), kernel_size=k, stride=1)
    if int(feather_px) > 0:
        kf = int(feather_px) * 2 + 1
        inpaint = F.avg_pool2d(F.pad(inpaint, (feather_px, feather_px, feather_px, feather_px), mode="replicate"), kernel_size=kf, stride=1)
    inpaint_mask = inpaint.squeeze(1).clamp(0.0, 1.0)

    fg_mask = fg.squeeze(-1)
    mid_mask = mid.squeeze(-1)
    sky_mask = sky.squeeze(-1)
    fg_cutout = (img * fg_mask.unsqueeze(-1)).clamp(0.0, 1.0)
    return fg_cutout, fg_mask, mid_mask, sky_mask, inpaint_mask


def _vertex_cluster_decimate(mesh: Types.MESH, ratio: float) -> Types.MESH:
    """Fast spatial vertex-clustering LOD decimator (preserves vertex colors/UVs, works on any mesh)."""
    v_t, f_t, c_t, uv_t, n_t = get_mesh_batch_item(mesh, 0)
    verts = v_t.detach().cpu().numpy().astype(np.float32)
    faces = f_t.detach().cpu().numpy().astype(np.int64)
    ratio = float(np.clip(ratio, 0.03, 0.99))
    target_v = max(12, int(verts.shape[0] * ratio))
    if verts.shape[0] <= target_v:
        return mesh

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    # Estimate grid resolution matching target vertex count on a 2D surface embedded in 3D
    grid_res = max(6, int(round(math.sqrt(target_v * 1.45))))
    quant = np.floor(((verts - vmin) / span) * grid_res).astype(np.int64)
    _, inv, counts = np.unique(quant, axis=0, return_inverse=True, return_counts=True)
    n_new = counts.shape[0]

    new_v = np.zeros((n_new, 3), dtype=np.float32)
    np.add.at(new_v, inv, verts)
    new_v /= counts[:, None].astype(np.float32)

    new_f = inv[faces]
    valid = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 0] != new_f[:, 2])
    new_f = new_f[valid]
    if new_f.shape[0] == 0:
        return mesh

    new_n = _compute_vertex_normals(new_v, new_f)
    new_c = None
    if c_t is not None:
        c_np = c_t.detach().cpu().numpy().astype(np.float32)
        new_c = np.zeros((n_new, c_np.shape[1]), dtype=np.float32)
        np.add.at(new_c, inv, c_np)
        new_c /= counts[:, None].astype(np.float32)
        new_c = torch.from_numpy(new_c).unsqueeze(0)

    new_uv = None
    if uv_t is not None:
        uv_np = uv_t.detach().cpu().numpy().astype(np.float32)
        new_uv = np.zeros((n_new, uv_np.shape[1]), dtype=np.float32)
        np.add.at(new_uv, inv, uv_np)
        new_uv /= counts[:, None].astype(np.float32)
        new_uv = torch.from_numpy(new_uv).unsqueeze(0)

    return Types.MESH(
        torch.from_numpy(new_v).unsqueeze(0),
        torch.from_numpy(new_f).unsqueeze(0),
        uvs=new_uv,
        normals=torch.from_numpy(new_n).unsqueeze(0),
        vertex_colors=new_c,
        texture=mesh.texture,
        normal_map=mesh.normal_map,
        metallic_roughness=mesh.metallic_roughness,
        occlusion_in_mr=mesh.occlusion_in_mr,
    )


def build_convex_collision_mesh(mesh: Types.MESH) -> Types.MESH:
    """Build a watertight outward-facing convex hull collision mesh via scipy.spatial.ConvexHull."""
    v_t, _, _, _, _ = get_mesh_batch_item(mesh, 0)
    verts = v_t.detach().cpu().numpy().astype(np.float64)
    if verts.shape[0] > 4096:
        idx = np.linspace(0, verts.shape[0] - 1, 4096, dtype=np.int64)
        sample_v = verts[idx]
    else:
        sample_v = verts

    hull = ConvexHull(sample_v)
    hull_verts_idx = hull.vertices
    remap = np.full(sample_v.shape[0], -1, dtype=np.int64)
    remap[hull_verts_idx] = np.arange(hull_verts_idx.shape[0], dtype=np.int64)

    hv = sample_v[hull_verts_idx].astype(np.float32)
    hf = remap[hull.simplices].astype(np.int64)

    # Ensure every hull triangle faces outward from centroid
    centroid = hv.mean(axis=0)
    v0, v1, v2 = hv[hf[:, 0]], hv[hf[:, 1]], hv[hf[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fc = (v0 + v1 + v2) / 3.0 - centroid
    flip = np.sum(fn * fc, axis=-1) < 0.0
    hf[flip] = hf[flip][:, [0, 2, 1]]

    hn = _compute_vertex_normals(hv, hf)
    return Types.MESH(
        torch.from_numpy(hv).unsqueeze(0),
        torch.from_numpy(hf).unsqueeze(0),
        normals=torch.from_numpy(hn).unsqueeze(0),
    )


def export_engine_lod_pack(
    lod0: Types.MESH,
    lod1: Types.MESH,
    lod2: Types.MESH,
    collision: Types.MESH,
    engine_convention: str,
    filename_prefix: str,
) -> str:
    """Write engine-named LOD0/LOD1/LOD2 + collision GLBs under ComfyUI/output."""
    output_dir = folder_paths.get_output_directory()
    full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, output_dir)
    os.makedirs(full_folder, exist_ok=True)
    stem = f"{base}_{counter:05d}"

    if "Unreal" in engine_convention:
        files = [
            (f"{stem}_LOD0.glb", lod0),
            (f"{stem}_LOD1.glb", lod1),
            (f"{stem}_LOD2.glb", lod2),
            (f"UCX_{stem}_01.glb", collision),
        ]
    elif "Godot" in engine_convention:
        files = [
            (f"{stem}_lod0.glb", lod0),
            (f"{stem}_lod1.glb", lod1),
            (f"{stem}_lod2.glb", lod2),
            (f"{stem}-convcolonly.glb", collision),
        ]
    else:
        files = [
            (f"{stem}_LOD0.glb", lod0),
            (f"{stem}_LOD1.glb", lod1),
            (f"{stem}_LOD2.glb", lod2),
            (f"{stem}_collision.glb", collision),
        ]

    saved: list[str] = []
    for fname, m in files:
        f3d = MeshToFile3D.execute(mesh=m).args[0]
        path = os.path.join(full_folder, fname)
        f3d.save_to(path)
        saved.append(path)
    return " | ".join(saved)


def sample_sharp_keyframes(images: torch.Tensor, target_frames: int) -> torch.Tensor:
    """Pick the sharpest frame (highest Laplacian variance) inside each uniform stride bin."""
    n = int(images.shape[0])
    k = max(1, min(n, int(target_frames)))
    if n <= k:
        return images

    gray = images[:, :, :, :3].to(torch.float32).mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
    # Downscale slightly for fast blur scoring
    if gray.shape[-1] > 320 or gray.shape[-2] > 320:
        gray = F.interpolate(gray, scale_factor=320.0 / max(gray.shape[-1], gray.shape[-2]), mode="bilinear", align_corners=False)
    lap_kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=gray.device).view(1, 1, 3, 3)
    lap = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), lap_kernel)
    scores = lap.var(dim=(1, 2, 3)).detach().cpu().numpy()

    edges = np.linspace(0, n, k + 1, dtype=np.int64)
    picked: list[int] = []
    for i in range(k):
        a, b = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
        best = a + int(np.argmax(scores[a:b]))
        picked.append(best)
    return images[picked]


def merge_da3_multiview_to_mesh(
    da3_geometry: dict,
    decimation: int,
    discontinuity_threshold: float,
    confidence_threshold: float,
    use_sky_mask: bool,
) -> Types.MESH:
    """Convert and merge all world-aligned frames of a multi-view DA3_GEOMETRY packet into one 3D MESH."""
    from comfy_extras.nodes_depth_anything_3 import DA3GeometryToMesh

    total = int(da3_geometry["depth"].shape[0])
    v_parts: list[np.ndarray] = []
    f_parts: list[np.ndarray] = []
    n_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []
    offset = 0

    for idx in range(total):
        try:
            view_mesh = DA3GeometryToMesh.execute(
                da3_geometry=da3_geometry,
                batch_index=idx,
                decimation=decimation,
                discontinuity_threshold=discontinuity_threshold,
                confidence_threshold=confidence_threshold,
                use_sky_mask=use_sky_mask,
                texture=True,
            ).args[0]
        except ValueError:
            continue
        v, f, n, c = _extract_mesh_with_colors(view_mesh)
        v_parts.append(v)
        f_parts.append(f + offset)
        n_parts.append(n)
        c_parts.append(c)
        offset += v.shape[0]

    if not v_parts:
        raise ValueError("AtlantisMultiViewDA3Merge: no valid views produced geometry. Try lowering confidence_threshold.")

    return Types.MESH(
        torch.from_numpy(np.concatenate(v_parts, axis=0)).unsqueeze(0),
        torch.from_numpy(np.concatenate(f_parts, axis=0)).unsqueeze(0),
        normals=torch.from_numpy(np.concatenate(n_parts, axis=0)).unsqueeze(0),
        vertex_colors=torch.from_numpy(np.concatenate(c_parts, axis=0)).unsqueeze(0),
    )

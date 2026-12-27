"""ComfyUI Apple Silicon MLX nodes wrapping appautomaton/mlx-spatial (MIT).

Provides native ComfyUI V3 integration for:
- SAM 3D Objects (MLX): single image + object mask -> 3D Gaussian Splat (.ply) + textured game-ready .glb
- HY-WorldMirror 2.0 (MLX): single or multi-view scene frames -> depth maps, normal maps, and 3D point cloud .ply

Upstream library: https://github.com/appautomaton/mlx-spatial (MIT License).
Model weights retain their respective upstream licenses (SAM License / Tencent Hunyuan Community License).
"""

from __future__ import annotations

import gc
import json
import os
import tempfile
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import folder_paths
import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from comfy_api.latest import Types
from comfy_extras.nodes_gaussian_splat import File3DToSplat, SplatToMesh


def _resolve_worldbuilding_weights_dir(subpath: str) -> Path:
    models_root = Path(folder_paths.models_dir).resolve()
    wb_root = (models_root / "worldbuilding").resolve()
    candidate = Path(subpath)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if os.path.commonpath([str(models_root), str(resolved)]) != str(models_root):
            raise ValueError(f"Weight path must remain inside ComfyUI models/: {subpath!r}")
        return resolved
    resolved = (wb_root / candidate).resolve()
    if os.path.commonpath([str(wb_root), str(resolved)]) != str(wb_root):
        raise ValueError(f"Relative weight path escapes models/worldbuilding/: {subpath!r}")
    return resolved


def _load_glb_as_comfy_mesh(glb_path: str) -> Types.MESH:
    """Load a .glb file into a ComfyUI Types.MESH tensor container."""
    loaded = trimesh.load(glb_path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not geoms:
            raise ValueError(f"No triangle geometry found in {glb_path}")
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = loaded
    verts = torch.from_numpy(np.ascontiguousarray(mesh.vertices, dtype=np.float32))[None]
    faces = torch.from_numpy(np.ascontiguousarray(mesh.faces, dtype=np.int64))[None]
    return Types.MESH(verts, faces)


def run_mlx_spatial_sam3d_objects(
    image: torch.Tensor,
    mask: Optional[torch.Tensor],
    *,
    weights_subdir: str = "sam-3d-objects-mlx",
    seed: int = 42,
    stage1_steps: int = 25,
    stage2_steps: int = 25,
    memory_profile: str = "balanced",
    export_glb: bool = True,
    glb_target_faces: int = 100000,
    glb_texture_size: int = 1024,
    save_glb: bool = True,
    filename_prefix: str = "worldbuilding/sam3d_mlx",
    unload_after: bool = True,
) -> tuple[Types.SPLAT, Types.File3D, Types.MESH, Types.File3D, str, str]:
    """Run appautomaton/mlx-spatial SAM 3D Objects on Apple Silicon MLX -> SPLAT + game-ready GLB."""
    try:
        from mlx_spatial.sam3d_inference import Sam3dInferencePipeline, clear_mlx_cache
    except ImportError as exc:
        raise ImportError(
            "MLXSpatialSAM3DObjects requires `mlx-spatial` (MIT, appautomaton/mlx-spatial). "
            "Install with: pip install --ignore-requires-python mlx-spatial"
        ) from exc

    t0 = time.perf_counter()
    weights_dir = _resolve_worldbuilding_weights_dir(weights_subdir)
    if not weights_dir.is_dir():
        raise FileNotFoundError(
            f"SAM 3D Objects MLX weights not found at {weights_dir}. "
            "Download `appautomaton/sam-3d-objects-mlx` into models/worldbuilding/sam-3d-objects-mlx/."
        )
    moge_dir = weights_dir / "moge"

    img_np = image[0, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy()
    h, w = img_np.shape[:2]
    if mask is not None:
        m = mask.detach().cpu().to(torch.float32)
        if m.ndim == 3:
            m = m[0]
        if int(m.shape[0]) != h or int(m.shape[1]) != w:
            m = F.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        mask_np = m.clamp(0.0, 1.0).numpy()
    else:
        mask_np = np.ones((h, w), dtype=np.float32)

    output_dir = folder_paths.get_output_directory()
    full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, output_dir)
    os.makedirs(full_folder, exist_ok=True)
    saved_glb_path = os.path.join(full_folder, f"{base}_{counter:05d}.glb")

    scratch_root = Path("outputs").resolve() / "_comfy_mlx_spatial_tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sam3d_", dir=str(scratch_root)) as tmp:
        img_path = os.path.join(tmp, "input.png")
        mask_path = os.path.join(tmp, "mask.png")
        ply_path = os.path.join(tmp, "gaussians.ply")
        glb_tmp = os.path.join(tmp, "model.glb") if export_glb else None

        Image.fromarray(np.round(img_np * 255.0).astype(np.uint8), mode="RGB").save(img_path)
        Image.fromarray(np.round(mask_np * 255.0).astype(np.uint8), mode="L").save(mask_path)

        pipe = Sam3dInferencePipeline(root=weights_dir)
        result = pipe.generate_gaussians_ply(
            img_path,
            mask_path=mask_path,
            output_path=ply_path,
            glb_output_path=glb_tmp,
            moge_root=moge_dir,
            seed=int(seed),
            stage1_steps=int(stage1_steps),
            stage2_steps=int(stage2_steps),
            memory_profile=str(memory_profile),
            glb_target_faces=int(glb_target_faces),
            glb_texture_size=int(glb_texture_size),
        )

        ply_bytes = Path(ply_path).read_bytes()
        ply_f3d = Types.File3D(BytesIO(ply_bytes), file_format="ply")
        splat = File3DToSplat.execute(ply_f3d).args[0]

        mesh_source = "sam3d_flexicubes_xatlas"
        blocker_info = None
        if getattr(result, "trace", None) is not None and getattr(result.trace, "blocker", None) is not None:
            blk = result.trace.blocker
            blocker_info = {"stage": getattr(blk, "stage", ""), "reason": getattr(blk, "reason", "")}

        if glb_tmp is not None and os.path.isfile(glb_tmp):
            glb_bytes = Path(glb_tmp).read_bytes()
            if save_glb:
                Path(saved_glb_path).write_bytes(glb_bytes)
                out_glb_path = saved_glb_path
            else:
                out_glb_path = ""
            glb_f3d = Types.File3D(BytesIO(glb_bytes), file_format="glb")
            mesh = _load_glb_as_comfy_mesh(glb_tmp)
        elif export_glb:
            # Native FlexiCubes exceeded memory guard or blocked; extract clean surfel mesh from the MLX SPLAT
            mesh_source = "comfy_splat_to_mesh_fallback"
            mesh = SplatToMesh.execute(
                splat,
                resolution=256,
                kernel=5,
                smooth=3,
                level=0.45,
                min_component=500,
                min_opacity=0.02,
                color_sharpen=2.0,
                solid=True,
                fill=20.0,
            ).args[0]
            v_np = mesh.vertices[0].detach().cpu().numpy().astype(np.float32)
            f_np = mesh.faces[0].detach().cpu().numpy().astype(np.int64)
            tm = trimesh.Trimesh(vertices=v_np, faces=f_np, process=False)
            if getattr(mesh, "vertex_colors", None) is not None:
                vc = mesh.vertex_colors[0].detach().cpu().numpy().astype(np.float32)
                vc_u8 = np.clip(np.round(vc * 255.0), 0, 255).astype(np.uint8)
                if vc_u8.shape[-1] == 3:
                    vc_u8 = np.concatenate([vc_u8, np.full((vc_u8.shape[0], 1), 255, dtype=np.uint8)], axis=-1)
                tm.visual.vertex_colors = vc_u8
            glb_bytes = tm.export(file_type="glb")
            if save_glb:
                Path(saved_glb_path).write_bytes(glb_bytes)
                out_glb_path = saved_glb_path
            else:
                out_glb_path = ""
            glb_f3d = Types.File3D(BytesIO(glb_bytes), file_format="glb")
        else:
            mesh_source = "disabled"
            box = trimesh.creation.box(extents=(0.01, 0.01, 0.01))
            glb_bytes = box.export(file_type="glb")
            glb_f3d = Types.File3D(BytesIO(glb_bytes), file_format="glb")
            mesh = Types.MESH(
                torch.from_numpy(np.ascontiguousarray(box.vertices, dtype=np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(box.faces, dtype=np.int64))[None],
            )
            out_glb_path = ""

    if unload_after:
        del pipe
        gc.collect()
        mx.synchronize()
        clear_mlx_cache()

    trace_info = {
        "backend": "mlx-spatial SAM 3D Objects (appautomaton/mlx-spatial, MIT)",
        "splat_count": int(splat.positions.shape[1]),
        "mesh_faces": int(mesh.faces.shape[1]),
        "mesh_source": mesh_source,
        "sam3d_blocker": blocker_info,
        "saved_glb_path": out_glb_path,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "stage1_steps": int(stage1_steps),
        "stage2_steps": int(stage2_steps),
    }
    return splat, ply_f3d, mesh, glb_f3d, out_glb_path, json.dumps(trace_info, indent=2)


def run_mlx_spatial_hyworld2(
    images: torch.Tensor,
    *,
    weights_subdir: str = "hy-world-2",
    memory_profile: str = "large",
    save_ply: bool = True,
    filename_prefix: str = "worldbuilding/hyworld2_mlx",
    unload_after: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Types.File3D, str, str]:
    """Run appautomaton/mlx-spatial HY-WorldMirror 2.0 on Apple Silicon MLX -> Depth, Normals, Points PLY."""
    try:
        from mlx_spatial.hyworld2_inference import HyWorld2InferencePipeline, clear_mlx_cache
    except ImportError as exc:
        raise ImportError(
            "MLXSpatialHYWorldMirror2 requires `mlx-spatial` (MIT, appautomaton/mlx-spatial). "
            "Install with: pip install --ignore-requires-python mlx-spatial"
        ) from exc

    t0 = time.perf_counter()
    weights_dir = _resolve_worldbuilding_weights_dir(weights_subdir)
    if not weights_dir.is_dir():
        raise FileNotFoundError(
            f"HY-WorldMirror 2.0 weights not found at {weights_dir}. "
            "Download `tencent/HY-World-2.0` (`HY-WorldMirror-2.0/*`) into models/worldbuilding/hy-world-2/."
        )

    imgs_cpu = images[:, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy()
    b_size = imgs_cpu.shape[0]

    output_dir = folder_paths.get_output_directory()
    full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, output_dir)
    os.makedirs(full_folder, exist_ok=True)
    saved_ply_path = os.path.join(full_folder, f"{base}_{counter:05d}.ply")

    scratch_root = Path("outputs").resolve() / "_comfy_mlx_spatial_tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hyworld2_", dir=str(scratch_root)) as tmp:
        in_dir = os.path.join(tmp, "inputs")
        out_dir = os.path.join(tmp, "outputs")
        os.makedirs(in_dir, exist_ok=True)
        for i in range(b_size):
            Image.fromarray(np.round(imgs_cpu[i] * 255.0).astype(np.uint8), mode="RGB").save(
                os.path.join(in_dir, f"frame_{i:04d}.png")
            )
        in_target = os.path.join(in_dir, "frame_0000.png") if b_size == 1 else in_dir

        pipe = HyWorld2InferencePipeline(root=weights_dir)
        pipe.reconstruct(
            in_target,
            output_path=out_dir,
            heads=("depth", "normal", "points"),
            memory_profile=str(memory_profile),
        )

        # Collect rendered depth & normal PNGs
        depth_dir = Path(out_dir) / "depth"
        normal_dir = Path(out_dir) / "normal"
        points_ply = Path(out_dir) / "points" / "points.ply"

        def _load_png_batch(folder: Path, fallback_shape: tuple[int, int]) -> torch.Tensor:
            pngs = sorted(folder.glob("*.png")) if folder.is_dir() else []
            if not pngs:
                return torch.zeros((1, fallback_shape[0], fallback_shape[1], 3), dtype=torch.float32)
            arrs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in pngs]
            return torch.from_numpy(np.ascontiguousarray(np.stack(arrs, axis=0)))

        h0, w0 = imgs_cpu.shape[1], imgs_cpu.shape[2]
        depth_t = _load_png_batch(depth_dir, (h0, w0))
        normal_t = _load_png_batch(normal_dir, (h0, w0))

        if points_ply.is_file():
            ply_bytes = points_ply.read_bytes()
            if save_ply:
                Path(saved_ply_path).write_bytes(ply_bytes)
                out_ply_path = saved_ply_path
            else:
                out_ply_path = ""
        else:
            raise FileNotFoundError(f"HY-WorldMirror 2.0 did not produce {points_ply}")

        ply_f3d = Types.File3D(BytesIO(ply_bytes), file_format="ply")

    if unload_after:
        del pipe
        gc.collect()
        mx.synchronize()
        clear_mlx_cache()

    trace_info = {
        "backend": "mlx-spatial HY-WorldMirror 2.0 (appautomaton/mlx-spatial, MIT)",
        "input_frames": int(b_size),
        "depth_shape": list(depth_t.shape),
        "normal_shape": list(normal_t.shape),
        "saved_ply_path": out_ply_path,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    return depth_t, normal_t, ply_f3d, out_ply_path, json.dumps(trace_info, indent=2)

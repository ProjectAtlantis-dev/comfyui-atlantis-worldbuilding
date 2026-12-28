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


def run_mlx_spatial_trellis2(
    image: torch.Tensor,
    mask: Optional[torch.Tensor],
    *,
    weights_subdir: str = "trellis2",
    dino_subdir: str = "hairdeck/dinov3_vitl16",
    pipeline_type: str = "512",
    slat_steps: int = 0,
    seed: int = 42,
    texture_size: int = 1024,
    glb_target_faces: int = 100000,
    save_glb: bool = True,
    filename_prefix: str = "worldbuilding/trellis2_mlx",
    unload_after: bool = True,
) -> tuple[Types.MESH, Types.File3D, str, str]:
    """Run appautomaton/mlx-spatial TRELLIS.2 (MIT) on Apple Silicon MLX -> textured PBR .glb."""
    try:
        from mlx_spatial.trellis2_inference import Trellis2InferencePipeline
    except ImportError as exc:
        raise ImportError(
            "MLXSpatialTRELLIS2 requires `mlx-spatial` (MIT, appautomaton/mlx-spatial)."
        ) from exc

    t0 = time.perf_counter()
    weights_dir = _resolve_worldbuilding_weights_dir(weights_subdir)
    dino_dir = _resolve_worldbuilding_weights_dir(dino_subdir)
    if not weights_dir.is_dir():
        raise FileNotFoundError(
            f"TRELLIS.2 weights not found at {weights_dir}. "
            "Download `microsoft/TRELLIS.2-4B` into models/worldbuilding/trellis2/."
        )
    if not dino_dir.is_dir():
        raise FileNotFoundError(
            f"DINOv3 weights not found at {dino_dir}. "
            "Expected config.json + model.safetensors (facebook/dinov3-vitl16-pretrain-lvd1689m)."
        )

    # Ensure TRELLIS.2's shared sparse-structure decoder (microsoft/TRELLIS-image-large) is present
    ss_dec_dir = weights_dir / "microsoft" / "TRELLIS-image-large" / "ckpts"
    ss_dec_w = ss_dec_dir / "ss_dec_conv3d_16l8_fp16.safetensors"
    ss_dec_cfg = ss_dec_dir / "ss_dec_conv3d_16l8_fp16.json"
    if not (ss_dec_w.is_file() and ss_dec_cfg.is_file()):
        wb_root = Path(folder_paths.models_dir).resolve() / "worldbuilding"
        alt_w = wb_root / "ss_dec_conv3d_16l8_fp16.safetensors"
        alt_cfg = wb_root / "ss_dec_conv3d_16l8_fp16.json"
        if alt_w.is_file() and alt_cfg.is_file():
            ss_dec_dir.mkdir(parents=True, exist_ok=True)
            if not ss_dec_w.exists():
                ss_dec_w.symlink_to(alt_w)
            if not ss_dec_cfg.exists():
                ss_dec_cfg.symlink_to(alt_cfg)
        else:
            raise FileNotFoundError(
                f"Missing TRELLIS.2 sparse-structure decoder at {ss_dec_dir}. "
                "Download ckpts/ss_dec_conv3d_16l8_fp16.json and ckpts/ss_dec_conv3d_16l8_fp16.safetensors "
                "from microsoft/TRELLIS-image-large into models/worldbuilding/trellis2/microsoft/TRELLIS-image-large/."
            )

    img_np = image[0, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy()
    h, w = img_np.shape[:2]
    if mask is not None:
        m = mask.detach().cpu().to(torch.float32)
        if m.ndim == 3:
            m = m[0]
        if int(m.shape[0]) != h or int(m.shape[1]) != w:
            m = F.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        alpha_u8 = np.round(m.clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
        rgba = np.concatenate([np.round(img_np * 255.0).astype(np.uint8), alpha_u8[:, :, None]], axis=-1)
        pil_in = Image.fromarray(rgba, mode="RGBA")
    else:
        alpha_u8 = np.full((h, w, 1), 255, dtype=np.uint8)
        rgba = np.concatenate([np.round(img_np * 255.0).astype(np.uint8), alpha_u8], axis=-1)
        pil_in = Image.fromarray(rgba, mode="RGBA")

    output_dir = folder_paths.get_output_directory()
    full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, output_dir)
    os.makedirs(full_folder, exist_ok=True)
    saved_glb_path = os.path.join(full_folder, f"{base}_{counter:05d}.glb")

    scratch_root = Path("outputs").resolve() / "_comfy_mlx_spatial_tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trellis2_", dir=str(scratch_root)) as tmp:
        img_path = os.path.join(tmp, "input.png")
        glb_tmp = os.path.join(tmp, "model.glb")
        pil_in.save(img_path)

        pipe = Trellis2InferencePipeline(root=weights_dir)
        result = pipe.generate_textured_glb(
            img_path,
            output_path=glb_tmp,
            dino_root=dino_dir,
            slat_steps=int(slat_steps) if int(slat_steps) > 0 else None,
            pipeline_type=str(pipeline_type) if pipeline_type else None,
            seed=int(seed),
            texture_size=int(texture_size),
            glb_target_faces=int(glb_target_faces),
            retain_trace_payloads=False,
        )
        blocker = getattr(getattr(result, "trace", None), "blocker", None)
        if not os.path.isfile(glb_tmp):
            reason = getattr(blocker, "reason", "TRELLIS.2 MLX did not write model.glb")
            raise RuntimeError(f"MLXSpatialTRELLIS2 failed: {reason}")

        glb_bytes = Path(glb_tmp).read_bytes()
        if save_glb:
            Path(saved_glb_path).write_bytes(glb_bytes)
            out_glb_path = saved_glb_path
        else:
            out_glb_path = ""
        glb_f3d = Types.File3D(BytesIO(glb_bytes), file_format="glb")
        mesh = _load_glb_as_comfy_mesh(glb_tmp)

    if unload_after:
        del pipe
        gc.collect()
        mx.synchronize()
        clear_cache = getattr(mx, "clear_cache", None)
        if clear_cache is not None:
            clear_cache()

    trace_info = {
        "backend": "mlx-spatial TRELLIS.2 (appautomaton/mlx-spatial, MIT; microsoft/TRELLIS.2-4B, MIT)",
        "pipeline_type": str(pipeline_type),
        "mesh_faces": int(mesh.faces.shape[1]),
        "texture_size": int(texture_size),
        "saved_glb_path": out_glb_path,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    return mesh, glb_f3d, out_glb_path, json.dumps(trace_info, indent=2)


def _write_colored_points_ply_bytes(xyz: np.ndarray, rgb_u8: np.ndarray) -> bytes:
    """Serialize (N, 3) float32 xyz and (N, 3) uint8 rgb into binary little-endian .ply bytes."""
    n = int(xyz.shape[0])
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec = np.empty(n, dtype=dt)
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
    return header + rec.tobytes()


def run_mlx_spatial_mapanything(
    images: torch.Tensor,
    *,
    weights_subdir: str = "map-anything",
    size: int = 518,
    confidence_percentile: float = 20.0,
    max_points: int = 300000,
    save_ply: bool = True,
    filename_prefix: str = "worldbuilding/mapanything_mlx",
    unload_after: bool = True,
) -> tuple[torch.Tensor, Types.File3D, str, str]:
    """Run appautomaton/mlx-spatial MapAnything (CC-BY-NC-4.0 weights) -> depth maps + 3D point cloud .ply."""
    try:
        from mlx_spatial.mapanything_scene import MapAnythingScenePipeline
    except ImportError as exc:
        raise ImportError(
            "MLXSpatialMapAnything requires `mlx-spatial` (MIT, appautomaton/mlx-spatial)."
        ) from exc

    t0 = time.perf_counter()
    weights_dir = _resolve_worldbuilding_weights_dir(weights_subdir)
    if not weights_dir.is_dir():
        raise FileNotFoundError(
            f"MapAnything weights not found at {weights_dir}. "
            "Download `facebook/map-anything` into models/worldbuilding/map-anything/."
        )

    imgs_cpu = images[:, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy()
    b_size = imgs_cpu.shape[0]

    output_dir = folder_paths.get_output_directory()
    full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, output_dir)
    os.makedirs(full_folder, exist_ok=True)
    saved_ply_path = os.path.join(full_folder, f"{base}_{counter:05d}.ply")

    scratch_root = Path("outputs").resolve() / "_comfy_mlx_spatial_tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mapanything_", dir=str(scratch_root)) as tmp:
        in_dir = os.path.join(tmp, "inputs")
        os.makedirs(in_dir, exist_ok=True)
        for i in range(b_size):
            Image.fromarray(np.round(imgs_cpu[i] * 255.0).astype(np.uint8), mode="RGB").save(
                os.path.join(in_dir, f"frame_{i:04d}.png")
            )
        in_target = os.path.join(in_dir, "frame_0000.png") if b_size == 1 else in_dir

        pipe = MapAnythingScenePipeline(root=weights_dir)
        result = pipe.generate(in_target, size=int(size))
        if not result.ready or result.predictions is None:
            blk = getattr(result.trace, "blocker", None)
            raise RuntimeError(f"MLXSpatialMapAnything failed: {getattr(blk, 'reason', 'unknown blocker')}")

        pred = result.predictions
        depth_arr = np.asarray(pred.depth, dtype=np.float32)  # (V, H, W)
        # Normalize depth maps per batch into [0, 1] RGB for ComfyUI preview
        depth_vis = []
        for vi in range(depth_arr.shape[0]):
            d = depth_arr[vi]
            fin = np.isfinite(d) & (d > 0)
            if np.any(fin):
                lo, hi = np.quantile(d[fin], 0.02), np.quantile(d[fin], 0.98)
                dn = np.clip((hi - d) / max(float(hi - lo), 1e-6), 0.0, 1.0)
                dn = np.where(fin, dn, 0.0)
            else:
                dn = np.zeros_like(d)
            depth_vis.append(np.repeat(dn[:, :, None], 3, axis=-1))
        depth_t = torch.from_numpy(np.ascontiguousarray(np.stack(depth_vis, axis=0), dtype=np.float32))

        pts = np.asarray(pred.world_points, dtype=np.float32).reshape(-1, 3)
        cols = np.asarray(pred.images, dtype=np.float32).reshape(-1, 3)
        if cols.max() > 1.5:
            cols = cols / 255.0
        conf = np.asarray(pred.confidence, dtype=np.float32).reshape(-1)
        valid = np.all(np.isfinite(pts), axis=-1) & np.isfinite(conf)
        if getattr(pred, "masks", None) is not None:
            valid = valid & (np.asarray(pred.masks).reshape(-1) > 0.5)
        if np.any(valid) and confidence_percentile > 0:
            thresh = float(np.quantile(conf[valid], float(confidence_percentile) / 100.0))
            valid = valid & (conf >= thresh)
        pts_v = pts[valid]
        cols_v = np.clip(np.round(cols[valid] * 255.0), 0, 255).astype(np.uint8)
        if pts_v.shape[0] > int(max_points):
            step = max(1, pts_v.shape[0] // int(max_points))
            pts_v = pts_v[::step][: int(max_points)]
            cols_v = cols_v[::step][: int(max_points)]
        ply_bytes = _write_colored_points_ply_bytes(pts_v, cols_v)
        if save_ply:
            Path(saved_ply_path).write_bytes(ply_bytes)
            out_ply_path = saved_ply_path
        else:
            out_ply_path = ""
        ply_f3d = Types.File3D(BytesIO(ply_bytes), file_format="ply")

    if unload_after:
        del pipe
        gc.collect()
        mx.synchronize()
        clear_cache = getattr(mx, "clear_cache", None)
        if clear_cache is not None:
            clear_cache()

    trace_info = {
        "backend": "mlx-spatial MapAnything (appautomaton/mlx-spatial, MIT; facebook/map-anything, CC-BY-NC-4.0)",
        "input_frames": int(b_size),
        "depth_shape": list(depth_t.shape),
        "exported_points": int(pts_v.shape[0]),
        "saved_ply_path": out_ply_path,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    return depth_t, ply_f3d, out_ply_path, json.dumps(trace_info, indent=2)


def run_mlx_spatial_vggt_omega(
    images: torch.Tensor,
    *,
    weights_subdir: str = "vggt-omega",
    precision: str = "int8",
    image_resolution: int = 512,
    mode: str = "balanced",
    export_colmap: bool = True,
    conf_percentile: float = 20.0,
    max_points: int = 500000,
    save_outputs: bool = True,
    filename_prefix: str = "worldbuilding/vggt_omega_mlx",
    unload_after: bool = True,
) -> tuple[Types.File3D, Types.File3D, str, str]:
    """Run appautomaton/mlx-spatial VGGT-Omega (MIT) -> scene .glb, points .ply, and optional COLMAP dir."""
    try:
        from mlx_spatial.vggt_omega_inference import VggtOmegaInferencePipeline
    except ImportError as exc:
        raise ImportError(
            "MLXSpatialVGGTOmega requires `mlx-spatial` main (appautomaton/mlx-spatial, MIT)."
        ) from exc

    t0 = time.perf_counter()
    weights_dir = _resolve_worldbuilding_weights_dir(weights_subdir)
    if not weights_dir.exists():
        raise FileNotFoundError(
            f"VGGT-Omega weights not found at {weights_dir}. "
            "Download `facebook/VGGT-Omega` (requires HF approval) into models/worldbuilding/vggt-omega/."
        )

    imgs_cpu = images[:, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy()
    b_size = imgs_cpu.shape[0]

    output_dir = folder_paths.get_output_directory()
    full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, output_dir)
    run_out_dir = os.path.join(full_folder, f"{base}_{counter:05d}")
    os.makedirs(run_out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="comfy_vggt_in_") as in_tmp:
        frame_paths: list[str] = []
        for i in range(b_size):
            fp = os.path.join(in_tmp, f"frame_{i:04d}.png")
            Image.fromarray(np.round(imgs_cpu[i] * 255.0).astype(np.uint8), mode="RGB").save(fp)
            frame_paths.append(fp)

        pipe = VggtOmegaInferencePipeline(source=weights_dir, precision=str(precision))
        pipe.reconstruct(
            frame_paths,
            image_resolution=int(image_resolution),
            mode=str(mode),
            output_dir=run_out_dir,
            export_ply=True,
            export_glb=True,
            export_colmap=bool(export_colmap),
            conf_percentile=float(conf_percentile),
            max_points=int(max_points),
        )
        if unload_after:
            pipe.unload()
            del pipe
            gc.collect()
            mx.synchronize()

    glb_path = Path(run_out_dir) / "scene.glb"
    ply_path = Path(run_out_dir) / "points.ply"
    if not glb_path.is_file() or not ply_path.is_file():
        raise FileNotFoundError(f"VGGT-Omega did not produce expected scene.glb / points.ply in {run_out_dir}")

    glb_f3d = Types.File3D(BytesIO(glb_path.read_bytes()), file_format="glb")
    ply_f3d = Types.File3D(BytesIO(ply_path.read_bytes()), file_format="ply")
    colmap_dir = run_out_dir if (export_colmap and save_outputs) else ""

    trace_info = {
        "backend": "mlx-spatial VGGT-Omega (appautomaton/mlx-spatial, MIT; facebook/VGGT-Omega)",
        "input_frames": int(b_size),
        "precision": str(precision),
        "colmap_dir": colmap_dir,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    return glb_f3d, ply_f3d, colmap_dir, json.dumps(trace_info, indent=2)

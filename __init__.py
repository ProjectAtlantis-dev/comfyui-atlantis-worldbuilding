"""ComfyUI Atlantis Worldbuilding Studio — local 3D worldbuilding & Apple Silicon MLX PBR nodes."""

from __future__ import annotations

import math
import os
from typing import Any

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import ComfyExtension, IO, Types
from typing_extensions import override

from .apple_3d import _FLITO_VARIANTS, run_apple_flito_mlx, run_apple_sharp_mps
from .character_rig_motion import (
    autorig_and_skin_mesh,
    clean_and_loop_bvh,
    run_momask_text_to_motion,
)
from .h3_splat import da3_multiview_to_splat, prep_orbit_subject_on_void
from .hairdeck_mps import run_hairdeck_image_to_hair_glb
from .mesh_parts_vehicle import autorig_vehicle_to_glb, segment_mesh_into_multipart_glb
from .mlx_spatial_nodes import (
    run_mlx_spatial_hyworld2,
    run_mlx_spatial_mapanything,
    run_mlx_spatial_sam3d_objects,
    run_mlx_spatial_trellis2,
    run_mlx_spatial_vggt_omega,
)
from .openpersongs_mlx import (
    run_openpersongs_multiview_register_gate,
    run_openpersongs_offline_viewer_export,
    run_openpersongs_studio_detail_mlx,
    run_openpersongs_turnaround_dewarp,
    run_openpersongs_turntable_calibrate,
)
from .splat_refine_mlx import (
    MLX3D_QUALITY_PRESETS,
    MLX3D_TRAIN_METHODS,
    SURGERY_ACTIONS,
    run_mlx3d_splat_train,
    run_splat_defect_surgery_mlx,
    run_splat_qa_sweep_mlx,
    run_splat_sh2_refine_mlx,
)
from .scene_tools import (
    _vertex_cluster_decimate,
    build_convex_collision_mesh,
    export_engine_lod_pack,
    merge_da3_multiview_to_mesh,
    sample_sharp_keyframes,
    scatter_props_on_terrain,
    split_layered_scene,
)
from .tatami_mlx import make_seamless_separable, run_tatami_pbr_mlx
from .terrain_pro import (
    blend_pbr_sets,
    compute_biome_splatmap,
    export_heightmap_files,
    run_terrain_erosion,
)

_MODEL_CACHE: dict[Any, Any] = {}

_QUANT_OPTIONS: dict[str, int | None] = {
    "8-bit (recommended)": 8,
    "6-bit": 6,
    "4-bit (low RAM)": 4,
    "none (bf16)": None,
}

_NORMAL_CONVENTIONS = [
    "OpenGL (+Y Up — Blender/Godot/Three.js)",
    "DirectX (-Y Down — Unreal/Unity)",
]


def _srgb_to_linear(img: torch.Tensor) -> torch.Tensor:
    return torch.where(
        img <= 0.04045,
        img / 12.92,
        ((img.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4,
    )


def _linear_to_srgb(img: torch.Tensor) -> torch.Tensor:
    img = img.clamp(min=0.0)
    return torch.where(
        img <= 0.0031308,
        img * 12.92,
        1.055 * (img.clamp(min=0.0031308) ** (1.0 / 2.4)) - 0.055,
    ).clamp(0.0, 1.0)


def _write_radiance_hdr(filepath: str, rgb_linear: np.ndarray) -> None:
    """Write a 32-bit float-exponent Radiance RGBE (.hdr) file using pure NumPy."""
    h, w, _ = rgb_linear.shape
    rgb = np.maximum(rgb_linear.astype(np.float32), 0.0)
    max_val = np.max(rgb, axis=2)
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    mask = max_val >= 1e-32
    if np.any(mask):
        mantissa, exponent = np.frexp(max_val[mask])
        scale = (mantissa * 256.0) / max_val[mask]
        rgbe[mask, 0] = np.clip(rgb[mask, 0] * scale, 0, 255).astype(np.uint8)
        rgbe[mask, 1] = np.clip(rgb[mask, 1] * scale, 0, 255).astype(np.uint8)
        rgbe[mask, 2] = np.clip(rgb[mask, 2] * scale, 0, 255).astype(np.uint8)
        rgbe[mask, 3] = np.clip(exponent + 128, 0, 255).astype(np.uint8)

    header = (
        "#?RADIANCE\n"
        "SOFTWARE=ComfyUI Atlantis Worldbuilding Studio\n"
        "FORMAT=32-bit_rle_rgbe\n\n"
        f"-Y {h} +X {w}\n"
    ).encode("ascii")
    with open(filepath, "wb") as f:
        f.write(header)
        f.write(rgbe.tobytes())


def _resize_match(img: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    if int(img.shape[1]) == target_h and int(img.shape[2]) == target_w:
        return img
    return F.interpolate(
        img.permute(0, 3, 1, 2),
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)


def _to_luma(img: torch.Tensor) -> torch.Tensor:
    return img[:, :, :, :3].mean(dim=-1, keepdim=True)


class MLXComfyTatamiPBR(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXComfyTatamiPBR",
            display_name="MLX Comfy Tatami PBR (5 Maps)",
            category="worldbuilding/atlantis",
            description=(
                "Native Apple Silicon MLX port of Comfy-Org/Comfy-Tatami: generates BaseColor, Normal, Height, "
                "Roughness, and Ambient Occlusion PBR maps in 8-bit/4-bit MLX with zero-reload LoRA switching "
                "and optional circular-padding seamless tiling."
            ),
            inputs=[
                IO.Image.Input("image", tooltip="Surface photo or flat top-down texture image."),
                IO.Combo.Input(
                    "quantize",
                    options=list(_QUANT_OPTIONS.keys()),
                    default="8-bit (recommended)",
                    tooltip="8-bit MLX (~24 GB RAM, near-lossless) or 4-bit MLX (~13 GB RAM for 32 GB Macs).",
                ),
                IO.Boolean.Input("generate_basecolor", default=True),
                IO.Boolean.Input("generate_normal", default=True),
                IO.Boolean.Input("generate_height", default=True),
                IO.Boolean.Input("generate_roughness", default=True),
                IO.Boolean.Input("generate_ao", default=True),
                IO.Boolean.Input(
                    "unload_after",
                    default=True,
                    tooltip="Unload MLX transformer and clear Metal cache after generating PBR maps.",
                ),
                IO.Boolean.Input(
                    "seamless_tiling",
                    default=False,
                    optional=True,
                    tooltip="Circular-pad input before VAE/diffusion and cosine-blend wrap borders so all 5 PBR maps tile seamlessly.",
                ),
                IO.Float.Input(
                    "tile_blend_fraction",
                    default=0.15,
                    min=0.05,
                    max=0.40,
                    step=0.01,
                    optional=True,
                    tooltip="Border cross-fade fraction used when seamless_tiling is enabled.",
                ),
            ],
            outputs=[
                IO.Image.Output(display_name="basecolor"),
                IO.Image.Output(display_name="normal"),
                IO.Image.Output(display_name="height"),
                IO.Image.Output(display_name="roughness"),
                IO.Image.Output(display_name="ao"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        quantize: str,
        generate_basecolor: bool,
        generate_normal: bool,
        generate_height: bool,
        generate_roughness: bool,
        generate_ao: bool,
        unload_after: bool,
        seamless_tiling: bool = False,
        tile_blend_fraction: float = 0.15,
    ) -> IO.NodeOutput:
        enabled = [
            name
            for name, flag in (
                ("basecolor", generate_basecolor),
                ("normal", generate_normal),
                ("height", generate_height),
                ("roughness", generate_roughness),
                ("ao", generate_ao),
            )
            if flag
        ]
        if not enabled:
            raise ValueError("Enable at least one PBR map on MLXComfyTatamiPBR.")

        q_bits = _QUANT_OPTIONS[quantize]
        maps = run_tatami_pbr_mlx(
            image=image,
            q_bits=q_bits,
            enabled_maps=enabled,
            cache=_MODEL_CACHE,
            unload_after=unload_after,
            seamless_tiling=seamless_tiling,
            tile_blend_fraction=tile_blend_fraction,
        )
        return IO.NodeOutput(
            maps["basecolor"],
            maps["normal"],
            maps["height"],
            maps["roughness"],
            maps["ao"],
        )


class AtlantisSeamlessPBR(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisSeamlessPBR",
            display_name="Atlantis Seamless PBR & ORM Packer",
            category="worldbuilding/atlantis",
            description=(
                "Synchronized seamless border wrapping across all PBR maps, OpenGL/DirectX normal convention toggle, "
                "glTF/Unreal/Unity ORM channel packing (R=AO, G=Roughness, B=Metallic), and NxN tile preview."
            ),
            inputs=[
                IO.Image.Input("basecolor"),
                IO.Boolean.Input("make_seamless", default=True),
                IO.Float.Input("blend_width", default=0.18, min=0.05, max=0.45, step=0.01),
                IO.Combo.Input("normal_convention", options=_NORMAL_CONVENTIONS, default=_NORMAL_CONVENTIONS[0]),
                IO.Float.Input("default_metallic", default=0.0, min=0.0, max=1.0, step=0.01),
                IO.Int.Input("tile_preview_repeat", default=2, min=1, max=4, step=1),
                IO.Image.Input("normal", optional=True),
                IO.Image.Input("height", optional=True),
                IO.Image.Input("roughness", optional=True),
                IO.Image.Input("ao", optional=True),
                IO.Image.Input("metallic", optional=True),
            ],
            outputs=[
                IO.Image.Output(display_name="basecolor"),
                IO.Image.Output(display_name="normal"),
                IO.Image.Output(display_name="height"),
                IO.Image.Output(display_name="roughness"),
                IO.Image.Output(display_name="ao"),
                IO.Image.Output(display_name="orm_map"),
                IO.Image.Output(display_name="tile_preview"),
            ],
        )

    @classmethod
    def execute(
        cls,
        basecolor: torch.Tensor,
        make_seamless: bool,
        blend_width: float,
        normal_convention: str,
        default_metallic: float,
        tile_preview_repeat: int,
        normal: torch.Tensor | None = None,
        height: torch.Tensor | None = None,
        roughness: torch.Tensor | None = None,
        ao: torch.Tensor | None = None,
        metallic: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        bc = basecolor[:, :, :, :3].to(torch.float32)
        b, h, w, _ = bc.shape
        device = bc.device

        nrm = _resize_match(normal[:, :, :, :3].to(torch.float32), h, w) if normal is not None else torch.tensor([0.5, 0.5, 1.0], device=device).view(1, 1, 1, 3).expand(b, h, w, 3).clone()
        hgt = _resize_match(height[:, :, :, :3].to(torch.float32), h, w) if height is not None else torch.full((b, h, w, 3), 0.5, dtype=torch.float32, device=device)
        rgh = _resize_match(roughness[:, :, :, :3].to(torch.float32), h, w) if roughness is not None else torch.full((b, h, w, 3), 0.5, dtype=torch.float32, device=device)
        ao_map = _resize_match(ao[:, :, :, :3].to(torch.float32), h, w) if ao is not None else torch.ones((b, h, w, 3), dtype=torch.float32, device=device)
        met = _resize_match(metallic[:, :, :, :3].to(torch.float32), h, w) if metallic is not None else torch.full((b, h, w, 3), float(default_metallic), dtype=torch.float32, device=device)

        if make_seamless:
            bc = make_seamless_separable(bc, blend_width, is_normal=False)
            nrm = make_seamless_separable(nrm, blend_width, is_normal=True)
            hgt = make_seamless_separable(hgt, blend_width, is_normal=False)
            rgh = make_seamless_separable(rgh, blend_width, is_normal=False)
            ao_map = make_seamless_separable(ao_map, blend_width, is_normal=False)
            if metallic is not None:
                met = make_seamless_separable(met, blend_width, is_normal=False)

        if normal_convention == _NORMAL_CONVENTIONS[1]:
            nrm = nrm.clone()
            nrm[:, :, :, 1] = 1.0 - nrm[:, :, :, 1]

        orm = torch.cat([_to_luma(ao_map), _to_luma(rgh), _to_luma(met)], dim=-1).clamp(0.0, 1.0)
        rep = int(tile_preview_repeat)
        tile_preview = bc.repeat(1, rep, rep, 1) if rep > 1 else bc

        return IO.NodeOutput(bc, nrm, hgt, rgh, ao_map, orm, tile_preview)


class Atlantis360HDRISkybox(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Atlantis360HDRISkybox",
            display_name="Atlantis 360° HDRI Skybox Builder & Exporter",
            category="worldbuilding/atlantis",
            description=(
                "Repairs horizontal 360° wrap seams and zenith/nadir pole pinching on equirectangular panoramas, "
                "reconstructs linear HDR highlight dynamic range for IBL shadows, and exports a Radiance .hdr file."
            ),
            inputs=[
                IO.Image.Input("image", tooltip="2:1 equirectangular 360° panorama image."),
                IO.Boolean.Input("fix_360_seam", default=True),
                IO.Float.Input("seam_blend_fraction", default=0.08, min=0.02, max=0.25, step=0.01),
                IO.Boolean.Input("fix_poles", default=True),
                IO.Float.Input("pole_blend_fraction", default=0.025, min=0.005, max=0.10, step=0.005),
                IO.Float.Input(
                    "hdr_exposure_stops",
                    default=3.5,
                    min=0.0,
                    max=8.0,
                    step=0.25,
                    tooltip="Dynamic range expansion in EV stops applied to highlights above threshold for directional sun/lamp shadows.",
                ),
                IO.Float.Input("hdr_highlight_threshold", default=0.82, min=0.50, max=0.98, step=0.01),
                IO.Boolean.Input("save_hdr", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/skybox_360"),
            ],
            outputs=[
                IO.Image.Output(display_name="equirect_preview"),
                IO.String.Output(display_name="hdr_path"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        fix_360_seam: bool,
        seam_blend_fraction: float,
        fix_poles: bool,
        pole_blend_fraction: float,
        hdr_exposure_stops: float,
        hdr_highlight_threshold: float,
        save_hdr: bool,
        filename_prefix: str,
    ) -> IO.NodeOutput:
        x = image[:, :, :, :3].to(torch.float32).clamp(0.0, 1.0)
        b, h, w, _ = x.shape

        if fix_360_seam and w >= 16:
            bw = max(2, min(w // 2 - 1, int(round(w * seam_blend_fraction))))
            wx = torch.ones(w, dtype=torch.float32, device=x.device)
            ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, bw, dtype=torch.float32, device=x.device)))
            wx[:bw] = ramp
            wx[-bw:] = ramp.flip(0)
            wx = wx.view(1, 1, w, 1)
            x = x * wx + torch.roll(x, shifts=w // 2, dims=2) * (1.0 - wx)

        if fix_poles and h >= 16:
            pole_rows = max(2, min(h // 6, int(round(h * pole_blend_fraction))))
            t = torch.linspace(0.0, 1.0, pole_rows, dtype=torch.float32, device=x.device)
            alpha = (0.5 * (1.0 + torch.cos(math.pi * t))).view(1, pole_rows, 1, 1)

            x = x.clone()
            top_ring = x[:, :pole_rows, :, :].mean(dim=2, keepdim=True)
            x[:, :pole_rows, :, :] = x[:, :pole_rows, :, :] * (1.0 - alpha) + top_ring * alpha

            bot_alpha = alpha.flip(1)
            bot_ring = x[:, -pole_rows:, :, :].mean(dim=2, keepdim=True)
            x[:, -pole_rows:, :, :] = x[:, -pole_rows:, :, :] * (1.0 - bot_alpha) + bot_ring * bot_alpha

        x = x.clamp(0.0, 1.0)
        linear = _srgb_to_linear(x)
        if hdr_exposure_stops > 0.0:
            luma = 0.2126 * x[:, :, :, 0:1] + 0.7152 * x[:, :, :, 1:2] + 0.0722 * x[:, :, :, 2:3]
            denom = max(1e-4, 1.0 - float(hdr_highlight_threshold))
            t_hi = ((luma - float(hdr_highlight_threshold)) / denom).clamp(0.0, 1.0)
            gain = torch.pow(2.0, float(hdr_exposure_stops) * (t_hi * t_hi))
            linear_hdr = linear * gain
        else:
            linear_hdr = linear

        saved_path = ""
        if save_hdr:
            output_dir = folder_paths.get_output_directory()
            full_output_folder, filename, counter, _, _ = folder_paths.get_save_image_path(
                filename_prefix, output_dir, w, h
            )
            os.makedirs(full_output_folder, exist_ok=True)
            for idx in range(b):
                fname = f"{filename}_{counter + idx:05d}_.hdr"
                out_path = os.path.join(full_output_folder, fname)
                _write_radiance_hdr(out_path, linear_hdr[idx].detach().cpu().numpy())
                if idx == 0:
                    saved_path = out_path

        # Tone-mapped preview (Reinhard on expanded highlights blended smoothly back to sRGB)
        preview = _linear_to_srgb(linear_hdr / (1.0 + 0.15 * linear_hdr))
        return IO.NodeOutput(preview, saved_path)


class AtlantisHeightmapToTerrain(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisHeightmapToTerrain",
            display_name="Atlantis Heightmap to 3D PBR Terrain Mesh",
            category="worldbuilding/atlantis",
            description=(
                "Builds a UV-mapped, normal/tangent-computed watertight 3D terrain mesh directly from a heightmap "
                "and optional PBR textures (BaseColor, Normal, ORM) as a native ComfyUI MESH for Preview3D & SaveGLB."
            ),
            inputs=[
                IO.Image.Input("height", tooltip="Grayscale heightmap or depth map (bright = higher elevation)."),
                IO.Int.Input("grid_resolution", default=192, min=16, max=512, step=16),
                IO.Float.Input("world_size", default=2.0, min=0.25, max=100.0, step=0.25),
                IO.Float.Input("height_scale", default=0.35, min=-10.0, max=10.0, step=0.05),
                IO.Int.Input("smooth_iterations", default=1, min=0, max=8, step=1),
                IO.Boolean.Input("add_skirt", default=True, tooltip="Add solid side walls and bottom cap for a closed diorama slab."),
                IO.Float.Input("uv_tile_repeat", default=1.0, min=0.25, max=8.0, step=0.25),
                IO.Image.Input("basecolor", optional=True),
                IO.Image.Input("normal", optional=True),
                IO.Image.Input("orm_map", optional=True, tooltip="Packed ORM texture (R=AO, G=Roughness, B=Metallic) from AtlantisSeamlessPBR."),
            ],
            outputs=[
                IO.Mesh.Output(display_name="mesh"),
            ],
        )

    @classmethod
    def execute(
        cls,
        height: torch.Tensor,
        grid_resolution: int,
        world_size: float,
        height_scale: float,
        smooth_iterations: int,
        add_skirt: bool,
        uv_tile_repeat: float,
        basecolor: torch.Tensor | None = None,
        normal: torch.Tensor | None = None,
        orm_map: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        n = int(grid_resolution)
        h_gray = height[0:1, :, :, :3].to(torch.float32).mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
        h_grid = F.interpolate(h_gray, size=(n, n), mode="bilinear", align_corners=True)
        for _ in range(int(smooth_iterations)):
            h_grid = F.avg_pool2d(F.pad(h_grid, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        h_arr = h_grid[0, 0].detach().cpu().numpy().astype(np.float32)

        half = float(world_size) * 0.5
        xs = np.linspace(-half, half, n, dtype=np.float32)
        zs = np.linspace(-half, half, n, dtype=np.float32)
        gx, gz = np.meshgrid(xs, zs)
        gy = (h_arr - 0.5) * float(height_scale)

        verts_top = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

        us = np.linspace(0.0, float(uv_tile_repeat), n, dtype=np.float32)
        vs = np.linspace(0.0, float(uv_tile_repeat), n, dtype=np.float32)
        gu, gv = np.meshgrid(us, vs)
        uvs_top = np.stack([gu, gv], axis=-1).reshape(-1, 2)

        # Analytic vertex normals via central finite differences
        step = float(world_size) / max(1, n - 1)
        dh_dz, dh_dx = np.gradient(gy, step, step)
        nx = -dh_dx
        ny = np.ones_like(gy)
        nz = -dh_dz
        n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
        normals_top = np.stack([nx / n_len, ny / n_len, nz / n_len], axis=-1).reshape(-1, 3).astype(np.float32)

        # Analytic vertex tangents aligned with +U (+X), orthonormalized to normal
        t_raw = np.stack([np.ones_like(dh_dx), dh_dx, np.zeros_like(dh_dx)], axis=-1).reshape(-1, 3).astype(np.float32)
        dot_nt = np.sum(normals_top * t_raw, axis=-1, keepdims=True)
        t_orth = t_raw - normals_top * dot_nt
        t_orth /= np.linalg.norm(t_orth, axis=-1, keepdims=True) + 1e-8
        tangents_top = np.concatenate([t_orth, np.ones((verts_top.shape[0], 1), dtype=np.float32)], axis=-1)

        # Top surface triangles with +Y counter-clockwise winding
        rr, cc = np.meshgrid(np.arange(n - 1, dtype=np.int64), np.arange(n - 1, dtype=np.int64), indexing="ij")
        i00 = (rr * n + cc).reshape(-1)
        i01 = i00 + 1
        i10 = i00 + n
        i11 = i10 + 1
        faces_top = np.concatenate(
            [
                np.stack([i00, i10, i01], axis=-1),
                np.stack([i10, i11, i01], axis=-1),
            ],
            axis=0,
        )

        vert_parts = [verts_top]
        uv_parts = [uvs_top]
        norm_parts = [normals_top]
        tang_parts = [tangents_top]
        face_parts = [faces_top]

        if add_skirt:
            y_base = float(np.min(gy)) - max(0.04 * float(world_size), 0.12 * abs(float(height_scale)))
            cur_offset = verts_top.shape[0]

            # Build 4 crisp perimeter walls (edge vertices duplicated so side normals stay sharp)
            borders = [
                # (top_indices_in_order, outward_normal, tangent_dir)
                (np.arange(0, n, dtype=np.int64), np.array([0.0, 0.0, -1.0], dtype=np.float32), np.array([1.0, 0.0, 0.0], dtype=np.float32)),
                (np.arange(n - 1, n * n, n, dtype=np.int64), np.array([1.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, 1.0], dtype=np.float32)),
                (np.arange(n * n - 1, n * (n - 1) - 1, -1, dtype=np.int64), np.array([0.0, 0.0, 1.0], dtype=np.float32), np.array([-1.0, 0.0, 0.0], dtype=np.float32)),
                (np.arange(n * (n - 1), -1, -n, dtype=np.int64), np.array([-1.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32)),
            ]
            for edge_idx, side_n, side_t in borders:
                top_v = verts_top[edge_idx]
                bot_v = top_v.copy()
                bot_v[:, 1] = y_base
                wall_v = np.concatenate([top_v, bot_v], axis=0)

                edge_u = uvs_top[edge_idx]
                wall_uv = np.concatenate([edge_u, edge_u], axis=0)
                wall_n = np.broadcast_to(side_n, wall_v.shape).copy()
                wall_t = np.broadcast_to(np.append(side_t, 1.0).astype(np.float32), (wall_v.shape[0], 4)).copy()

                k = np.arange(n - 1, dtype=np.int64)
                t0 = cur_offset + k
                t1 = cur_offset + k + 1
                b0 = cur_offset + n + k
                b1 = cur_offset + n + k + 1
                wall_f = np.concatenate(
                    [
                        np.stack([t0, t1, b0], axis=-1),
                        np.stack([t1, b1, b0], axis=-1),
                    ],
                    axis=0,
                )
                vert_parts.append(wall_v)
                uv_parts.append(wall_uv)
                norm_parts.append(wall_n)
                tang_parts.append(wall_t)
                face_parts.append(wall_f)
                cur_offset += wall_v.shape[0]

            # Bottom cap (2 triangles facing -Y)
            cap_v = np.array(
                [
                    [-half, y_base, -half],
                    [half, y_base, -half],
                    [half, y_base, half],
                    [-half, y_base, half],
                ],
                dtype=np.float32,
            )
            cap_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
            cap_n = np.broadcast_to(np.array([0.0, -1.0, 0.0], dtype=np.float32), (4, 3)).copy()
            cap_t = np.broadcast_to(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 4)).copy()
            c0 = cur_offset
            cap_f = np.array([[c0, c0 + 1, c0 + 2], [c0, c0 + 2, c0 + 3]], dtype=np.int64)
            vert_parts.append(cap_v)
            uv_parts.append(cap_uv)
            norm_parts.append(cap_n)
            tang_parts.append(cap_t)
            face_parts.append(cap_f)

        all_v = torch.from_numpy(np.concatenate(vert_parts, axis=0)).unsqueeze(0)
        all_f = torch.from_numpy(np.concatenate(face_parts, axis=0)).unsqueeze(0)
        all_uv = torch.from_numpy(np.concatenate(uv_parts, axis=0)).unsqueeze(0)
        all_n = torch.from_numpy(np.concatenate(norm_parts, axis=0)).unsqueeze(0)
        all_t = torch.from_numpy(np.concatenate(tang_parts, axis=0)).unsqueeze(0)

        tex = basecolor[0:1, :, :, :3].to(torch.float32).clamp(0.0, 1.0) if basecolor is not None else None
        nrm_map = normal[0:1, :, :, :3].to(torch.float32).clamp(0.0, 1.0) if normal is not None else None
        mr_map = orm_map[0:1, :, :, :3].to(torch.float32).clamp(0.0, 1.0) if orm_map is not None else None

        mesh = Types.MESH(
            all_v,
            all_f,
            uvs=all_uv,
            normals=all_n,
            tangents=all_t,
            texture=tex,
            normal_map=nrm_map,
            metallic_roughness=mr_map,
            occlusion_in_mr=(mr_map is not None),
        )
        return IO.NodeOutput(mesh)


class AtlantisAppleSHARP(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisAppleSHARP",
            display_name="Apple SHARP Photo to 3D Scene Splat (MPS)",
            category="worldbuilding/atlantis",
            description=(
                "Apple ML Research SHARP (non-commercial research license): predicts a metric-scale 3D Gaussian Splat "
                "scene (.ply + native ComfyUI SPLAT) from a single photograph in ~1 second on Apple Silicon MPS."
            ),
            inputs=[
                IO.Image.Input("image", tooltip="Single scene photograph (room, street, landscape, concept art)."),
                IO.Float.Input(
                    "focal_length_mm",
                    default=30.0,
                    min=0.0,
                    max=200.0,
                    step=1.0,
                    tooltip="35mm-equivalent focal length (0 = auto 30mm wide/standard).",
                ),
                IO.Boolean.Input("unload_after", default=True),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.File3DSplatAny.Output(display_name="ply_file"),
            ],
        )

    @classmethod
    def execute(cls, image: torch.Tensor, focal_length_mm: float, unload_after: bool) -> IO.NodeOutput:
        splat, file3d = run_apple_sharp_mps(
            image=image,
            focal_length_mm=focal_length_mm,
            cache=_MODEL_CACHE,
            unload_after=unload_after,
        )
        return IO.NodeOutput(splat, file3d)


class AtlantisAppleFLiToMLX(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisAppleFLiToMLX",
            display_name="Apple FLiTo Image to 3D Splat (Native MLX)",
            category="worldbuilding/atlantis",
            description=(
                "Pure Apple Silicon MLX runtime for Apple ML Research FLiTo (non-commercial research license): "
                "1-step or 4-step single-image to view-dependent 3D Gaussian Splat (degree-3 SH) — wire into "
                "PreviewGaussianSplat, SaveGaussianSplat, or SplatToMesh -> SaveGLB."
            ),
            inputs=[
                IO.Image.Input("image", tooltip="Object photo or isolated asset render (centered on clean background)."),
                IO.Combo.Input(
                    "model_variant",
                    options=list(_FLITO_VARIANTS.keys()),
                    default=list(_FLITO_VARIANTS.keys())[0],
                ),
                IO.Int.Input("seed", default=42, min=0, max=2**31 - 1, control_after_generate=True),
                IO.Float.Input(
                    "occupancy_threshold",
                    default=0.5,
                    min=0.1,
                    max=0.9,
                    step=0.05,
                    tooltip="Voxel occupancy probability cutoff for 64^3 surface cells.",
                ),
                IO.Boolean.Input("unload_after", default=True),
                IO.Mask.Input(
                    "foreground_mask",
                    optional=True,
                    tooltip="Optional foreground alpha mask (1.0 = object, 0.0 = background).",
                ),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.File3DSplatAny.Output(display_name="ply_file"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        model_variant: str,
        seed: int,
        occupancy_threshold: float,
        unload_after: bool,
        foreground_mask: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        splat, file3d = run_apple_flito_mlx(
            image=image,
            mask=foreground_mask,
            variant=model_variant,
            seed=seed,
            occupancy_threshold=occupancy_threshold,
            cache=_MODEL_CACHE,
            unload_after=unload_after,
        )
        return IO.NodeOutput(splat, file3d)


class AtlantisTerrainErosionAndBiomes(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisTerrainErosionAndBiomes",
            display_name="Atlantis Terrain Erosion, Biomes & UE/Unity Export",
            category="worldbuilding/atlantis",
            description=(
                "Applies hydraulic & thermal erosion to AI heightmaps, computes elevation/slope biome splatmaps "
                "(grass, cliff, valley, snow), and exports 16-bit PNG & Unreal/Unity .r16 RAW landscapes."
            ),
            inputs=[
                IO.Image.Input("height", tooltip="Input grayscale heightmap or depth image."),
                IO.Int.Input("erosion_iterations", default=40, min=0, max=200, step=5),
                IO.Float.Input("erosion_strength", default=0.35, min=0.0, max=1.0, step=0.05),
                IO.Float.Input("thermal_talus", default=0.45, min=0.0, max=2.0, step=0.05),
                IO.Float.Input("ridge_sharpness", default=0.0, min=0.0, max=1.0, step=0.05),
                IO.Float.Input("cliff_slope_threshold", default=0.35, min=0.05, max=1.5, step=0.05),
                IO.Float.Input("snow_altitude", default=0.72, min=0.2, max=0.98, step=0.02),
                IO.Float.Input("beach_altitude", default=0.18, min=0.02, max=0.6, step=0.02),
                IO.Boolean.Input("export_16bit_png", default=True),
                IO.Boolean.Input("export_r16_raw", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/terrain_height"),
            ],
            outputs=[
                IO.Image.Output(display_name="eroded_height"),
                IO.Image.Output(display_name="biome_splatmap_rgb"),
                IO.Mask.Output(display_name="snow_mask"),
                IO.Mask.Output(display_name="cliff_mask"),
                IO.Mask.Output(display_name="valley_mask"),
                IO.String.Output(display_name="export_path"),
            ],
        )

    @classmethod
    def execute(
        cls,
        height: torch.Tensor,
        erosion_iterations: int,
        erosion_strength: float,
        thermal_talus: float,
        ridge_sharpness: float,
        cliff_slope_threshold: float,
        snow_altitude: float,
        beach_altitude: float,
        export_16bit_png: bool,
        export_r16_raw: bool,
        filename_prefix: str,
    ) -> IO.NodeOutput:
        h_in = height[0, :, :, :3].detach().cpu().to(torch.float32).mean(dim=-1).numpy()
        eroded = run_terrain_erosion(h_in, erosion_iterations, erosion_strength, thermal_talus, ridge_sharpness)
        grass, cliff, valley, snow = compute_biome_splatmap(eroded, cliff_slope_threshold, snow_altitude, beach_altitude)
        saved_paths = export_heightmap_files(eroded, filename_prefix, export_16bit_png, export_r16_raw)

        eroded_img = torch.from_numpy(eroded).unsqueeze(0).unsqueeze(-1).repeat(1, 1, 1, 3)
        splat_rgb = torch.from_numpy(np.stack([grass, cliff, valley], axis=-1)).unsqueeze(0).clamp(0.0, 1.0)
        return IO.NodeOutput(
            eroded_img,
            splat_rgb,
            torch.from_numpy(snow).unsqueeze(0),
            torch.from_numpy(cliff).unsqueeze(0),
            torch.from_numpy(valley).unsqueeze(0),
            saved_paths,
        )


class AtlantisPBRMaterialBlend(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisPBRMaterialBlend",
            display_name="Atlantis PBR 2-Material Biome Blender",
            category="worldbuilding/atlantis",
            description=(
                "Height-aware PBR blending between two full material sets (e.g. rock + snow or stone + moss) "
                "driven by a biome/weathering mask, with unit-normal re-normalization and ORM packing."
            ),
            inputs=[
                IO.Image.Input("basecolor_a"),
                IO.Image.Input("basecolor_b"),
                IO.Mask.Input("blend_mask", tooltip="0.0 = Material A, 1.0 = Material B (e.g. snow_mask or cliff_mask)."),
                IO.Float.Input("height_contrast", default=0.35, min=0.0, max=1.0, step=0.05),
                IO.Float.Input("mask_bias", default=0.0, min=-0.5, max=0.5, step=0.02),
                IO.Float.Input("metallic", default=0.0, min=0.0, max=1.0, step=0.05),
                IO.Image.Input("normal_a", optional=True),
                IO.Image.Input("normal_b", optional=True),
                IO.Image.Input("height_a", optional=True),
                IO.Image.Input("height_b", optional=True),
                IO.Image.Input("roughness_a", optional=True),
                IO.Image.Input("roughness_b", optional=True),
                IO.Image.Input("ao_a", optional=True),
                IO.Image.Input("ao_b", optional=True),
            ],
            outputs=[
                IO.Image.Output(display_name="basecolor"),
                IO.Image.Output(display_name="normal"),
                IO.Image.Output(display_name="height"),
                IO.Image.Output(display_name="roughness"),
                IO.Image.Output(display_name="ao"),
                IO.Image.Output(display_name="orm_map"),
            ],
        )

    @classmethod
    def execute(
        cls,
        basecolor_a: torch.Tensor,
        basecolor_b: torch.Tensor,
        blend_mask: torch.Tensor,
        height_contrast: float,
        mask_bias: float,
        metallic: float,
        normal_a: torch.Tensor | None = None,
        normal_b: torch.Tensor | None = None,
        height_a: torch.Tensor | None = None,
        height_b: torch.Tensor | None = None,
        roughness_a: torch.Tensor | None = None,
        roughness_b: torch.Tensor | None = None,
        ao_a: torch.Tensor | None = None,
        ao_b: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        out = blend_pbr_sets(
            basecolor_a=basecolor_a,
            basecolor_b=basecolor_b,
            blend_mask=blend_mask,
            height_contrast=height_contrast,
            mask_bias=mask_bias,
            normal_a=normal_a,
            normal_b=normal_b,
            height_a=height_a,
            height_b=height_b,
            roughness_a=roughness_a,
            roughness_b=roughness_b,
            ao_a=ao_a,
            ao_b=ao_b,
            metallic=metallic,
        )
        return IO.NodeOutput(*out)


class AtlantisSceneScatter(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisSceneScatter",
            display_name="Atlantis Terrain Prop Scatter & Scene Composer",
            category="worldbuilding/atlantis",
            description=(
                "Places, scales, rotates, and snaps 1–3 prop meshes onto exact terrain surface elevation & slope "
                "using Poisson spacing and an optional biome density mask, outputting a unified scene MESH."
            ),
            inputs=[
                IO.Mesh.Input("terrain_mesh"),
                IO.Image.Input("height", tooltip="Same heightmap used to build terrain_mesh."),
                IO.Mesh.Input("prop_mesh_1"),
                IO.Float.Input("world_size", default=2.0, min=0.25, max=100.0, step=0.25),
                IO.Float.Input("height_scale", default=0.35, min=-10.0, max=10.0, step=0.05),
                IO.Int.Input("instance_count", default=35, min=1, max=500, step=1),
                IO.Float.Input("min_scale", default=0.06, min=0.01, max=1.0, step=0.01),
                IO.Float.Input("max_scale", default=0.16, min=0.01, max=1.0, step=0.01),
                IO.Float.Input("max_slope_deg", default=35.0, min=0.0, max=90.0, step=1.0),
                IO.Float.Input("min_spacing", default=0.10, min=0.0, max=5.0, step=0.02),
                IO.Float.Input("align_to_normal", default=0.25, min=0.0, max=1.0, step=0.05),
                IO.Boolean.Input("random_yaw", default=True),
                IO.Float.Input("sink_offset", default=-0.01, min=-0.5, max=0.5, step=0.005),
                IO.Int.Input("seed", default=42, min=0, max=2**31 - 1, control_after_generate=True),
                IO.Mesh.Input("prop_mesh_2", optional=True),
                IO.Mesh.Input("prop_mesh_3", optional=True),
                IO.Mask.Input("density_mask", optional=True),
            ],
            outputs=[
                IO.Mesh.Output(display_name="scene_mesh"),
                IO.Mesh.Output(display_name="props_only_mesh"),
                IO.Int.Output(display_name="placed_count"),
            ],
        )

    @classmethod
    def execute(
        cls,
        terrain_mesh: Types.MESH,
        height: torch.Tensor,
        prop_mesh_1: Types.MESH,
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
        prop_mesh_2: Types.MESH | None = None,
        prop_mesh_3: Types.MESH | None = None,
        density_mask: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        props = [m for m in (prop_mesh_1, prop_mesh_2, prop_mesh_3) if m is not None]
        combined, props_only, count = scatter_props_on_terrain(
            terrain_mesh=terrain_mesh,
            height_img=height,
            prop_meshes=props,
            density_mask=density_mask,
            world_size=world_size,
            height_scale=height_scale,
            instance_count=instance_count,
            min_scale=min_scale,
            max_scale=max_scale,
            max_slope_deg=max_slope_deg,
            min_spacing=min_spacing,
            align_to_normal=align_to_normal,
            random_yaw=random_yaw,
            sink_offset=sink_offset,
            seed=seed,
        )
        return IO.NodeOutput(combined, props_only, count)


class AtlantisLayeredSceneSplit(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisLayeredSceneSplit",
            display_name="Atlantis Layered 3D Scene Depth Splitter",
            category="worldbuilding/atlantis",
            description=(
                "Decomposes an image + depth map (MoGe / Depth Anything 3) into foreground cutout, midground, "
                "sky dome, and dilated background-inpaint mask so 3D parallax worlds avoid rubber-sheet stretching."
            ),
            inputs=[
                IO.Image.Input("image"),
                IO.Image.Input("depth", tooltip="Depth or disparity map from MoGeRender / DA3Render."),
                IO.Float.Input("fg_cutoff", default=0.35, min=0.05, max=0.90, step=0.02),
                IO.Float.Input("bg_cutoff", default=0.78, min=0.10, max=0.98, step=0.02),
                IO.Boolean.Input("invert_depth", default=False, tooltip="Enable if bright pixels represent NEAR objects (disparity)."),
                IO.Int.Input("mask_dilate_px", default=12, min=0, max=64, step=2),
                IO.Int.Input("feather_px", default=4, min=0, max=32, step=1),
            ],
            outputs=[
                IO.Image.Output(display_name="foreground_cutout"),
                IO.Mask.Output(display_name="foreground_mask"),
                IO.Mask.Output(display_name="midground_mask"),
                IO.Mask.Output(display_name="sky_mask"),
                IO.Mask.Output(display_name="background_inpaint_mask"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        depth: torch.Tensor,
        fg_cutoff: float,
        bg_cutoff: float,
        invert_depth: bool,
        mask_dilate_px: int,
        feather_px: int,
    ) -> IO.NodeOutput:
        out = split_layered_scene(image, depth, fg_cutoff, bg_cutoff, invert_depth, mask_dilate_px, feather_px)
        return IO.NodeOutput(*out)


class AtlantisLODAndCollision(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisLODAndCollision",
            display_name="Atlantis Game-Ready LOD Chain & Collision Exporter",
            category="worldbuilding/atlantis",
            description=(
                "Generates LOD0/LOD1/LOD2 decimated meshes + watertight convex hull collision mesh, and optionally "
                "exports a complete engine-named GLB bundle for Unreal (UCX_), Godot (-convcolonly), or Unity."
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Float.Input("lod1_ratio", default=0.40, min=0.05, max=0.90, step=0.05),
                IO.Float.Input("lod2_ratio", default=0.15, min=0.03, max=0.70, step=0.02),
                IO.Combo.Input(
                    "engine_convention",
                    options=[
                        "Unreal Engine (LOD0-2 + UCX_)",
                        "Godot (lod0-2 + -convcolonly)",
                        "Unity / Generic (LOD0-2 + _collision)",
                    ],
                    default="Unreal Engine (LOD0-2 + UCX_)",
                ),
                IO.Boolean.Input("export_engine_pack", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/asset_pack"),
            ],
            outputs=[
                IO.Mesh.Output(display_name="lod0_mesh"),
                IO.Mesh.Output(display_name="lod1_mesh"),
                IO.Mesh.Output(display_name="lod2_mesh"),
                IO.Mesh.Output(display_name="collision_mesh"),
                IO.String.Output(display_name="export_paths"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mesh: Types.MESH,
        lod1_ratio: float,
        lod2_ratio: float,
        engine_convention: str,
        export_engine_pack: bool,
        filename_prefix: str,
    ) -> IO.NodeOutput:
        lod1 = _vertex_cluster_decimate(mesh, lod1_ratio)
        lod2 = _vertex_cluster_decimate(mesh, lod2_ratio)
        collision = build_convex_collision_mesh(mesh)
        saved = (
            export_engine_lod_pack(mesh, lod1, lod2, collision, engine_convention, filename_prefix)
            if export_engine_pack
            else ""
        )
        return IO.NodeOutput(mesh, lod1, lod2, collision, saved)


class AtlantisVideoKeyframeSample(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisVideoKeyframeSample",
            display_name="Atlantis Multi-View Video Keyframe Sampler",
            category="worldbuilding/atlantis",
            description=(
                "Selects the sharpest evenly spaced keyframes from a pan/orbit video batch (auto-skipping motion blur) "
                "for Depth Anything 3 multi-view video-to-3D environment reconstruction."
            ),
            inputs=[
                IO.Image.Input("images", tooltip="Video frame batch from LoadVideo -> GetVideoComponents."),
                IO.Int.Input("target_frames", default=12, min=2, max=48, step=1),
            ],
            outputs=[
                IO.Image.Output(display_name="keyframes"),
            ],
        )

    @classmethod
    def execute(cls, images: torch.Tensor, target_frames: int) -> IO.NodeOutput:
        return IO.NodeOutput(sample_sharp_keyframes(images, target_frames))


class AtlantisMultiViewDA3Merge(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        from comfy_extras.nodes_depth_anything_3 import DA3Geometry

        return IO.Schema(
            node_id="AtlantisMultiViewDA3Merge",
            display_name="Atlantis Multi-View DA3 to Merged 3D Mesh",
            category="worldbuilding/atlantis",
            description=(
                "Merges all world-aligned camera views from Depth Anything 3 (multiview mode) into one unified "
                "vertex-colored 3D environment MESH ready for SaveGLB and AtlantisLODAndCollision."
            ),
            inputs=[
                DA3Geometry.Input("da3_geometry"),
                IO.Int.Input("decimation", default=2, min=1, max=8, step=1),
                IO.Float.Input("discontinuity_threshold", default=0.04, min=0.0, max=1.0, step=0.01),
                IO.Float.Input("confidence_threshold", default=0.15, min=0.0, max=1.0, step=0.02),
                IO.Boolean.Input("use_sky_mask", default=True),
            ],
            outputs=[
                IO.Mesh.Output(display_name="environment_mesh"),
            ],
        )

    @classmethod
    def execute(
        cls,
        da3_geometry: dict,
        decimation: int,
        discontinuity_threshold: float,
        confidence_threshold: float,
        use_sky_mask: bool,
    ) -> IO.NodeOutput:
        mesh = merge_da3_multiview_to_mesh(
            da3_geometry=da3_geometry,
            decimation=decimation,
            discontinuity_threshold=discontinuity_threshold,
            confidence_threshold=confidence_threshold,
            use_sky_mask=use_sky_mask,
        )
        return IO.NodeOutput(mesh)


class AtlantisTextToMotion(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisTextToMotion",
            display_name="MoMask Text to 3D Animation (BVH + GLB, MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MPS + BVH/GLB port of MIT MoMask (EricGuo5513/momask-codes): generates reusable "
                "22-joint 3D character animations directly from text prompts (walk, run, dodge, sword slash, dance) "
                "and exports standard .bvh + playable animated preview .glb without Blender."
            ),
            inputs=[
                IO.String.Input(
                    "prompt",
                    default="a person walks forward steadily and waves their right hand",
                    multiline=True,
                ),
                IO.Float.Input("duration_sec", default=4.0, min=2.0, max=9.8, step=0.2),
                IO.Float.Input("cond_scale", default=4.0, min=1.0, max=8.0, step=0.5),
                IO.Int.Input("timesteps", default=10, min=4, max=24, step=1),
                IO.Int.Input("seed", default=42, min=0, max=2**31 - 1, control_after_generate=True),
                IO.Boolean.Input("save_bvh", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/motion"),
                IO.Boolean.Input("unload_after", default=True),
            ],
            outputs=[
                IO.String.Output(display_name="bvh_text"),
                IO.String.Output(display_name="bvh_path"),
                IO.File3DGLB.Output(display_name="animated_skeleton_glb"),
            ],
        )

    @classmethod
    def execute(
        cls,
        prompt: str,
        duration_sec: float,
        cond_scale: float,
        timesteps: int,
        seed: int,
        save_bvh: bool,
        filename_prefix: str,
        unload_after: bool,
    ) -> IO.NodeOutput:
        bvh_text, saved_path, skel_glb = run_momask_text_to_motion(
            prompt=prompt,
            duration_sec=duration_sec,
            cond_scale=cond_scale,
            timesteps=timesteps,
            seed=seed,
            save_bvh=save_bvh,
            filename_prefix=filename_prefix,
            cache=_MODEL_CACHE,
            unload_after=unload_after,
        )
        return IO.NodeOutput(bvh_text, saved_path, skel_glb)


class AtlantisBVHLoopAndClean(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisBVHLoopAndClean",
            display_name="Atlantis BVH Seamless Loop & Motion Cleaner",
            category="worldbuilding/atlantis",
            description=(
                "Trims, Savitzky-Golay smooths, optionally locks X/Z root drift for in-place game locomotion, "
                "and seamlessly blends frame N back into frame 0 for zero-pop looping .bvh clips."
            ),
            inputs=[
                IO.String.Input("bvh_text", multiline=True),
                IO.Int.Input("start_frame", default=0, min=0, max=10000, step=1),
                IO.Int.Input("end_frame", default=0, min=0, max=10000, step=1, tooltip="0 = keep until last frame."),
                IO.Int.Input("smooth_window", default=5, min=0, max=31, step=2, tooltip="Savitzky-Golay window (0 = off)."),
                IO.Boolean.Input("make_seamless_loop", default=True),
                IO.Int.Input("blend_frames", default=10, min=2, max=60, step=1),
                IO.Boolean.Input("lock_root_xz", default=True, tooltip="Lock X/Z root translation for in-place engine walk/run cycles."),
                IO.Boolean.Input("save_bvh", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/motion_loop"),
            ],
            outputs=[
                IO.String.Output(display_name="bvh_text"),
                IO.String.Output(display_name="bvh_path"),
            ],
        )

    @classmethod
    def execute(
        cls,
        bvh_text: str,
        start_frame: int,
        end_frame: int,
        smooth_window: int,
        make_seamless_loop: bool,
        blend_frames: int,
        lock_root_xz: bool,
        save_bvh: bool,
        filename_prefix: str,
    ) -> IO.NodeOutput:
        out_bvh, saved_path = clean_and_loop_bvh(
            bvh_text=bvh_text,
            start_frame=start_frame,
            end_frame=end_frame,
            smooth_window=smooth_window,
            make_seamless_loop=make_seamless_loop,
            blend_frames=blend_frames,
            lock_root_xz=lock_root_xz,
            save_bvh=save_bvh,
            filename_prefix=filename_prefix,
        )
        return IO.NodeOutput(out_bvh, saved_path)


class AtlantisAutoRigAndSkin(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisAutoRigAndSkin",
            display_name="Atlantis 3D Character Auto-Rig, Heat Skin & Animate (GLB)",
            category="worldbuilding/atlantis",
            description=(
                "Fits an anatomical 22-bone Humanoid (Mixamo/HumanML3D) or 20-bone Quadruped skeleton to any "
                "T-pose/A-pose character MESH, computes sparse Laplacian heat-diffusion skin weights, and exports "
                "a genuine rigged/skinned (and optionally BVH-animated) glTF 2.0 .glb with zero Blender dependency."
            ),
            inputs=[
                IO.Mesh.Input("mesh", tooltip="Character mesh (ideally T-pose or A-pose from TRELLIS.2 / FLiTo)."),
                IO.Combo.Input(
                    "rig_type",
                    options=[
                        "Humanoid 22-Bone (Mixamo / HumanML3D)",
                        "Quadruped 20-Bone (Creature / Animal)",
                    ],
                    default="Humanoid 22-Bone (Mixamo / HumanML3D)",
                ),
                IO.Float.Input("skin_smoothness", default=0.35, min=0.0, max=2.0, step=0.05),
                IO.Boolean.Input("save_rigged_glb", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/rigged_character"),
                IO.String.Input(
                    "bvh_text",
                    default="",
                    multiline=True,
                    optional=True,
                    tooltip="Optional BVH motion clip from AtlantisTextToMotion or AtlantisBVHLoopAndClean to embed as glTF animation.",
                ),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="rigged_glb"),
                IO.String.Output(display_name="glb_path"),
                IO.Int.Output(display_name="bone_count"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mesh: Types.MESH,
        rig_type: str,
        skin_smoothness: float,
        save_rigged_glb: bool,
        filename_prefix: str,
        bvh_text: str = "",
    ) -> IO.NodeOutput:
        rigged_f3d, glb_path, n_bones = autorig_and_skin_mesh(
            mesh=mesh,
            rig_type=rig_type,
            skin_smoothness=skin_smoothness,
            bvh_text=bvh_text,
            save_rigged_glb=save_rigged_glb,
            filename_prefix=filename_prefix,
        )
        return IO.NodeOutput(rigged_f3d, glb_path, n_bones)


class AtlantisOrbitSubjectPrep(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisOrbitSubjectPrep",
            display_name="Atlantis H3 Orbit Subject Prep (Neutral Void)",
            category="worldbuilding/atlantis",
            description=(
                "Centers a BiRefNet-masked subject on a shadowless neutral mid-grey void sized to multiples of 32 "
                "for MiniMax H3 first+last-frame (FL2V) 360-degree orbital turnaround videos."
            ),
            inputs=[
                IO.Image.Input("image", tooltip="Source subject image."),
                IO.Mask.Input("foreground_mask", optional=True, tooltip="Optional foreground mask from RemoveBackground (BiRefNet)."),
                IO.Int.Input("target_width", default=768, min=256, max=2048, step=32),
                IO.Int.Input("target_height", default=768, min=256, max=2048, step=32),
                IO.Float.Input("subject_fill_ratio", default=0.78, min=0.35, max=0.95, step=0.02),
                IO.Float.Input("bg_gray_level", default=0.50, min=0.0, max=1.0, step=0.02),
                IO.Int.Input("mask_feather_px", default=1, min=0, max=8, step=1),
            ],
            outputs=[
                IO.Image.Output(display_name="orbit_image"),
                IO.Mask.Output(display_name="alpha_mask"),
                IO.Int.Output(display_name="width"),
                IO.Int.Output(display_name="height"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        target_width: int,
        target_height: int,
        subject_fill_ratio: float,
        bg_gray_level: float,
        mask_feather_px: int,
        foreground_mask: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        out_img, out_mask, w, h = prep_orbit_subject_on_void(
            image=image,
            foreground_mask=foreground_mask,
            target_width=target_width,
            target_height=target_height,
            subject_fill_ratio=subject_fill_ratio,
            bg_gray_level=bg_gray_level,
            mask_feather_px=mask_feather_px,
        )
        return IO.NodeOutput(out_img, out_mask, w, h)


class AtlantisMultiViewDA3ToSplat(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        from comfy_extras.nodes_depth_anything_3 import DA3Geometry

        return IO.Schema(
            node_id="AtlantisMultiViewDA3ToSplat",
            display_name="Atlantis Multi-View DA3 to 3D Gaussian Splat (+Brush Dataset)",
            category="worldbuilding/atlantis",
            description=(
                "Fuses multi-view Depth Anything 3 poses/depth and optional BiRefNet foreground masks from a "
                "360-degree MiniMax H3 orbit video into an oriented ComfyUI SPLAT (.ply) ready for SplatToMesh -> SaveGLB, "
                "plus optional COLMAP+RGBA dataset export for Metal 3DGS refinement in ArthurBrussee/brush."
            ),
            inputs=[
                DA3Geometry.Input("da3_geometry"),
                IO.Mask.Input("foreground_masks", optional=True, tooltip="Optional per-frame BiRefNet masks matching the sampled keyframes."),
                IO.Float.Input("mask_threshold", default=0.50, min=0.05, max=0.95, step=0.05),
                IO.Int.Input("mask_erode_px", default=2, min=0, max=8, step=1, tooltip="Erode mask edge to strip silhouette depth-bleeding fringes."),
                IO.Float.Input("confidence_threshold", default=0.15, min=0.0, max=1.0, step=0.02),
                IO.Float.Input("edge_gradient_threshold", default=0.05, min=0.0, max=0.5, step=0.01),
                IO.Int.Input("voxel_resolution", default=256, min=64, max=512, step=32),
                IO.Float.Input("point_scale_mult", default=1.20, min=0.5, max=3.0, step=0.05),
                IO.Int.Input("max_gaussians", default=250000, min=10000, max=1000000, step=10000),
                IO.Boolean.Input("export_brush_dataset", default=True, tooltip="Export COLMAP sparse/0 + RGBA frames for optional Metal 3DGS training in Brush."),
                IO.String.Input("dataset_prefix", default="worldbuilding/brush_datasets/h3_orbit"),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.File3DSplatAny.Output(display_name="ply_file"),
                IO.String.Output(display_name="brush_dataset_dir"),
            ],
        )

    @classmethod
    def execute(
        cls,
        da3_geometry: dict,
        mask_threshold: float,
        mask_erode_px: int,
        confidence_threshold: float,
        edge_gradient_threshold: float,
        voxel_resolution: int,
        point_scale_mult: float,
        max_gaussians: int,
        export_brush_dataset: bool,
        dataset_prefix: str,
        foreground_masks: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        splat, ply_file, dataset_dir = da3_multiview_to_splat(
            da3_geometry=da3_geometry,
            foreground_masks=foreground_masks,
            mask_threshold=mask_threshold,
            mask_erode_px=mask_erode_px,
            confidence_threshold=confidence_threshold,
            edge_gradient_threshold=edge_gradient_threshold,
            voxel_resolution=voxel_resolution,
            point_scale_mult=point_scale_mult,
            max_gaussians=max_gaussians,
            export_brush_dataset=export_brush_dataset,
            dataset_prefix=dataset_prefix,
        )
        return IO.NodeOutput(splat, ply_file, dataset_dir)


class AtlantisMeshPartSegmenter(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisMeshPartSegmenter",
            display_name="Atlantis 3D Mesh Auto-Part Segmenter (Multi-Node GLB)",
            category="worldbuilding/atlantis",
            description=(
                "Automatically segments any monolithic 3D MESH into separate selectable objects inside ONE assembled "
                "glTF 2.0 .glb (preserving exact world positions, UVs, and textures like Blender Outliner objects), "
                "using Geometric creases, SAM 2.1 multi-view semantic AI (MPS, Apache-2.0), or Hybrid mode + optional local Qwen3-VL auto-naming."
            ),
            inputs=[
                IO.Mesh.Input("mesh", tooltip="Input 3D MESH (from TRELLIS.2, SplatToMesh, or Load3D -> Get3DComponents)."),
                IO.Combo.Input(
                    "mode",
                    options=[
                        "Hybrid (SAM2 Semantic + Geometric Creases)",
                        "SAM2 Multi-View Semantic AI (MPS, Apache-2.0)",
                        "Geometric (Fast — Shells + Sharp Creases + Spectral)",
                    ],
                    default="Hybrid (SAM2 Semantic + Geometric Creases)",
                ),
                IO.Int.Input("target_parts", default=8, min=2, max=32, step=1),
                IO.Int.Input("num_views", default=8, min=4, max=12, step=2, tooltip="Multi-view renders used by SAM 2.1."),
                IO.Float.Input("crease_angle_deg", default=35.0, min=10.0, max=85.0, step=5.0),
                IO.Int.Input("min_part_faces", default=60, min=4, max=5000, step=10),
                IO.Combo.Input(
                    "pivot_mode",
                    options=[
                        "Part Center (local origin centered, exact world translation)",
                        "Part Bottom Center (resting base pivot)",
                        "World Origin (0,0,0 pivot)",
                    ],
                    default="Part Center (local origin centered, exact world translation)",
                ),
                IO.Boolean.Input("auto_name_with_qwen_vl", default=False, tooltip="Use local Qwen3-VL-8B-4bit (mlx-vlm) to auto-name segmented parts."),
                IO.Boolean.Input("save_glb", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/segmented_parts"),
                IO.Boolean.Input("unload_after", default=True),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="segmented_glb"),
                IO.Mesh.Output(display_name="color_preview_mesh"),
                IO.String.Output(display_name="glb_path"),
                IO.String.Output(display_name="parts_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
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
        unload_after: bool,
    ) -> IO.NodeOutput:
        f3d, preview_mesh, glb_path, parts_json = segment_mesh_into_multipart_glb(
            mesh=mesh,
            mode=mode,
            target_parts=target_parts,
            num_views=num_views,
            crease_angle_deg=crease_angle_deg,
            min_part_faces=min_part_faces,
            pivot_mode=pivot_mode,
            auto_name_with_qwen_vl=auto_name_with_qwen_vl,
            save_glb=save_glb,
            filename_prefix=filename_prefix,
            cache=_MODEL_CACHE,
            unload_after=unload_after,
        )
        return IO.NodeOutput(f3d, preview_mesh, glb_path, parts_json)


class AtlantisVehicleAutoRig(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisVehicleAutoRig",
            display_name="Atlantis 3D Vehicle Auto-Rig & Animator (Cars, Tanks, Aircraft, Drones)",
            category="worldbuilding/atlantis",
            description=(
                "Automatically rigs wheeled vehicles (2/4/6-wheel), tracked tanks (Hull -> Track_L/R, Turret -> GunBarrel), "
                "helicopters (MainRotor + TailRotor), prop aircraft/jets (Propeller + Wings + Tail), and quadcopter/VTOL drones "
                "into a rigid hierarchical glTF 2.0 .glb with centered local pivots, preserved world positions, and optional test animation."
            ),
            inputs=[
                IO.Mesh.Input("mesh", tooltip="Input vehicle MESH (from TRELLIS.2, SplatToMesh, or Load3D -> Get3DComponents)."),
                IO.Combo.Input(
                    "vehicle_layout",
                    options=[
                        "4-Wheel Car / Truck / Rover (FL, FR, RL, RR)",
                        "6-Wheel Truck / APC (FL, FR, ML, MR, RL, RR)",
                        "2-Wheel Motorcycle / Bike (F, R)",
                        "Tracked Vehicle / Tank (Hull -> Tracks, Turret -> GunBarrel)",
                        "Helicopter / Rotorcraft (Fuselage -> MainRotor, TailRotor)",
                        "Prop Aircraft / Jet (Fuselage -> Propeller, Wings, Tail)",
                        "Quadcopter / VTOL Drone (Frame -> 4 Counter-Rotating Rotors)",
                    ],
                    default="4-Wheel Car / Truck / Rover (FL, FR, RL, RR)",
                ),
                IO.Combo.Input("forward_axis", options=["auto", "+Z", "-Z", "+X", "-X"], default="auto"),
                IO.Float.Input("wheel_height_ratio", default=0.42, min=0.15, max=0.65, step=0.02, tooltip="Max normalized vehicle height scanned for wheel centers."),
                IO.Float.Input("wheel_lateral_ratio", default=0.38, min=0.15, max=0.55, step=0.02, tooltip="Outer lateral fraction on left/right sides scanned for wheels."),
                IO.Combo.Input(
                    "engine_convention",
                    options=[
                        "Blender Clean Hierarchy (Vehicle -> Chassis -> Steer -> Wheel)",
                        "Unreal Engine (ChaosVehicle: Root -> Chassis -> Wheel_*)",
                        "Unity (WheelCollider: VehicleRoot -> Body -> Wheel_*)",
                        "Godot (VehicleBody3D: VehicleBody -> Chassis -> Wheel_*)",
                    ],
                    default="Blender Clean Hierarchy (Vehicle -> Chassis -> Steer -> Wheel)",
                ),
                IO.Boolean.Input("bake_drive_animation", default=True, tooltip="Bake a 4s looping test animation (rolling wheels + steering + suspension bob)."),
                IO.Boolean.Input("save_glb", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/vehicle_rigged"),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="rigged_vehicle_glb"),
                IO.Mesh.Output(display_name="color_preview_mesh"),
                IO.String.Output(display_name="glb_path"),
                IO.String.Output(display_name="rig_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mesh: Types.MESH,
        vehicle_layout: str,
        forward_axis: str,
        wheel_height_ratio: float,
        wheel_lateral_ratio: float,
        engine_convention: str,
        bake_drive_animation: bool,
        save_glb: bool,
        filename_prefix: str,
    ) -> IO.NodeOutput:
        f3d, preview_mesh, glb_path, rig_json = autorig_vehicle_to_glb(
            mesh=mesh,
            vehicle_layout=vehicle_layout,
            forward_axis=forward_axis,
            wheel_height_ratio=wheel_height_ratio,
            wheel_lateral_ratio=wheel_lateral_ratio,
            engine_convention=engine_convention,
            bake_drive_animation=bake_drive_animation,
            save_glb=save_glb,
            filename_prefix=filename_prefix,
        )
        return IO.NodeOutput(f3d, preview_mesh, glb_path, rig_json)


class AtlantisHairDeck3D(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisHairDeck3D",
            display_name="HairDeck 3D Hair Cards & Spring Bones (Apache-2.0, MPS)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MPS ComfyUI port of HairDeck (hyz317/HairDeck, Apache-2.0): generates game-ready "
                "UV-mapped 3D hair cards, 16-bin per-card colors (ColorDiT), and rigged spring-bone physics chains "
                "(ChainDiT) from a single character portrait, with optional automatic skull fitting onto a character MESH."
            ),
            inputs=[
                IO.Image.Input("image", tooltip="Character portrait or full-body render."),
                IO.Mask.Input("foreground_mask", optional=True, tooltip="Optional foreground mask from RemoveBackground (BiRefNet)."),
                IO.Mesh.Input("character_mesh", optional=True, tooltip="Optional T-pose/A-pose character MESH to snap hair cards directly onto the head."),
                IO.Int.Input("steps", default=40, min=10, max=100, step=5),
                IO.Float.Input("cfg_scale", default=2.0, min=1.0, max=5.0, step=0.25),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF),
                IO.Float.Input("head_crop_top_fraction", default=1.0, min=0.25, max=1.0, step=0.05, tooltip="1.0 = already head/bust portrait; use 0.35–0.45 if passing a full-body character render."),
                IO.Boolean.Input("predict_colors", default=True, tooltip="Run ColorDiT to predict 16 CIELAB->sRGB colors along each hair card."),
                IO.Boolean.Input("predict_spring_bones", default=True, tooltip="Run ChainDiT to predict rigged spring-bone physics chains."),
                IO.Boolean.Input("include_head_proxy", default=True, tooltip="Include canonical skull proxy when character_mesh is not connected."),
                IO.Boolean.Input("include_spring_tubes_in_glb", default=False, tooltip="Visualize spring-bone chains as orange tubes inside the exported .glb."),
                IO.Float.Input("hair_scale_mult", default=1.0, min=0.5, max=2.0, step=0.05, tooltip="Fine-tune hair scale when snapping onto character_mesh."),
                IO.Float.Input("hair_y_offset", default=0.0, min=-0.5, max=0.5, step=0.02, tooltip="Vertical head-fit nudge (fraction of head height) when snapping onto character_mesh."),
                IO.Boolean.Input("save_glb", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/hairdeck_hair"),
                IO.Boolean.Input("unload_after", default=True),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="hair_glb"),
                IO.Mesh.Output(display_name="hair_mesh"),
                IO.String.Output(display_name="glb_path"),
                IO.String.Output(display_name="chains_json"),
                IO.Int.Output(display_name="card_count"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        steps: int,
        cfg_scale: float,
        seed: int,
        head_crop_top_fraction: float,
        predict_colors: bool,
        predict_spring_bones: bool,
        include_head_proxy: bool,
        include_spring_tubes_in_glb: bool,
        hair_scale_mult: float,
        hair_y_offset: float,
        save_glb: bool,
        filename_prefix: str,
        unload_after: bool,
        foreground_mask: torch.Tensor | None = None,
        character_mesh: Types.MESH | None = None,
    ) -> IO.NodeOutput:
        f3d, hair_mesh, glb_path, chains_json, card_count = run_hairdeck_image_to_hair_glb(
            image=image,
            foreground_mask=foreground_mask,
            character_mesh=character_mesh,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            head_crop_top_fraction=head_crop_top_fraction,
            predict_colors=predict_colors,
            predict_spring_bones=predict_spring_bones,
            include_head_proxy=include_head_proxy,
            include_spring_tubes_in_glb=include_spring_tubes_in_glb,
            hair_scale_mult=hair_scale_mult,
            hair_y_offset=hair_y_offset,
            save_glb=save_glb,
            filename_prefix=filename_prefix,
            cache=_MODEL_CACHE,
            unload_after=unload_after,
        )
        return IO.NodeOutput(f3d, hair_mesh, glb_path, chains_json, card_count)


class AtlantisSplatDefectSurgery(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisSplatDefectSurgery",
            display_name="Atlantis Splat Defect Surgery (MLX Metal, Stage 06A)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MLX + Metal Stage 06A Gaussian Splat defect surgery (inspired by OpenPersonGS): "
                "computes exact per-splat visibility attribution g_i = sum_{p in M} T_i(p) alpha_i(p) on a 2D "
                "defect mask vs. optional protect mask, then prunes, shrinks, pulls inward, attenuates, or "
                "highlights only the offending splats while keeping protected surfaces untouched."
            ),
            inputs=[
                IO.Splat.Input("splat"),
                IO.Mask.Input("defect_mask", tooltip="2D mask covering the defect/floater region in the camera view."),
                IO.Combo.Input(
                    "action",
                    options=SURGERY_ACTIONS,
                    default="prune",
                    tooltip="Use highlight_preview first to dial bad_threshold & keep_ratio_max visually, then switch to prune/shrink/pull/attenuate.",
                ),
                IO.Float.Input("bad_threshold", default=0.25, min=0.01, max=50.0, step=0.05, tooltip="Minimum visibility attribution inside defect_mask to select a splat."),
                IO.Float.Input("keep_ratio_max", default=0.35, min=0.0, max=5.0, step=0.05, tooltip="Maximum allowed ratio g_keep / g_bad so splats heavily visible on protected regions are spared."),
                IO.Float.Input("action_strength", default=0.5, min=0.05, max=0.99, step=0.05, tooltip="Strength for shrink_long_axis, pull_inward, and attenuate_opacity."),
                IO.Int.Input("width", default=512, min=64, max=2048, step=16),
                IO.Int.Input("height", default=512, min=64, max=2048, step=16),
                IO.Float.Input("yaw_deg", default=0.0, min=-360.0, max=360.0, step=1.0, tooltip="Orbit yaw used when camera_info is not connected."),
                IO.Float.Input("pitch_deg", default=0.0, min=-85.0, max=85.0, step=1.0, tooltip="Orbit pitch used when camera_info is not connected."),
                IO.Float.Input("distance_mult", default=1.0, min=0.25, max=4.0, step=0.05),
                IO.Float.Input("fov_deg", default=35.0, min=10.0, max=110.0, step=1.0),
                IO.Color.Input("background", default="#000000"),
                IO.Mask.Input("protect_mask", optional=True, tooltip="Optional 2D mask of regions to protect (defaults to 1 - defect_mask)."),
                IO.Load3DCamera.Input("camera_info", optional=True, tooltip="Optional Load3D / CreateCameraInfo camera matching the defect_mask view."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.Image.Output(display_name="preview_image"),
                IO.Int.Output(display_name="affected_count"),
                IO.String.Output(display_name="report_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        splat: Types.SPLAT,
        defect_mask: torch.Tensor,
        action: str,
        bad_threshold: float,
        keep_ratio_max: float,
        action_strength: float,
        width: int,
        height: int,
        yaw_deg: float,
        pitch_deg: float,
        distance_mult: float,
        fov_deg: float,
        background: str,
        protect_mask: torch.Tensor | None = None,
        camera_info: dict | None = None,
    ) -> IO.NodeOutput:
        out_splat, preview, affected, report = run_splat_defect_surgery_mlx(
            splat=splat,
            defect_mask=defect_mask,
            protect_mask=protect_mask,
            camera_info=camera_info,
            width=width,
            height=height,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            distance_mult=distance_mult,
            fov_deg=fov_deg,
            action=action,
            bad_threshold=bad_threshold,
            keep_ratio_max=keep_ratio_max,
            action_strength=action_strength,
            background=background,
        )
        return IO.NodeOutput(out_splat, preview, affected, report)


class AtlantisSplatSH2RefineMLX(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisSplatSH2RefineMLX",
            display_name="Atlantis Splat SH2 Sheen Refine (MLX Metal, Stage 06B)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MLX + Metal frozen-geometry Stage 06B SH2 directional sheen refinement "
                "(inspired by OpenPersonGS): freezes positions/scales/rotations/opacities and runs exact "
                "analytical Metal-kernel Adam optimization on degree-2 Spherical Harmonics (K=9) across "
                "a COLMAP/Brush dataset or multi-view image batch, optionally freezing protected skin/face splats."
            ),
            inputs=[
                IO.Splat.Input("splat"),
                IO.String.Input("colmap_dataset_dir", default="", tooltip="Optional COLMAP+RGBA dataset directory from AtlantisMultiViewDA3ToSplat (loads exact poses, intrinsics, and RGBA frames)."),
                IO.Int.Input("steps", default=600, min=20, max=3000, step=20, tooltip="Adam optimization steps across views (~150-300 steps/sec on M1 Ultra)."),
                IO.Float.Input("learning_rate", default=0.015, min=0.0005, max=0.2, step=0.001),
                IO.Float.Input("sh_rest_lr_ratio", default=0.35, min=0.05, max=2.0, step=0.05, tooltip="LR multiplier for directional SH bands 1..2 relative to DC band 0."),
                IO.Float.Input("ssim_weight", default=0.2, min=0.0, max=0.8, step=0.05, tooltip="Blend between L1 and 5x5 DSSIM photometric loss."),
                IO.Float.Input("sh_reg_weight", default=0.002, min=0.0, max=0.1, step=0.0005, tooltip="L2 regularization on directional SH bands 1..2 to prevent ringing at novel views."),
                IO.Boolean.Input("freeze_dc", default=False, tooltip="Freeze base albedo (SH band 0) and optimize ONLY view-dependent SH1+SH2 sheen."),
                IO.Float.Input("protect_threshold", default=0.15, min=0.01, max=10.0, step=0.05, tooltip="Freeze any splat whose protect_masks visibility exceeds this threshold."),
                IO.Int.Input("max_views", default=16, min=1, max=64, step=1),
                IO.Int.Input("max_resolution", default=512, min=128, max=1024, step=64),
                IO.Float.Input("orbit_pitch_deg", default=0.0, min=-85.0, max=85.0, step=1.0),
                IO.Float.Input("orbit_distance_mult", default=1.0, min=0.25, max=4.0, step=0.05),
                IO.Float.Input("orbit_fov_deg", default=35.0, min=10.0, max=110.0, step=1.0),
                IO.Color.Input("background", default="#000000"),
                IO.Image.Input("target_images", optional=True, tooltip="Optional multi-view RGB target images when colmap_dataset_dir is not used."),
                IO.Mask.Input("refine_masks", optional=True, tooltip="Optional per-view target region mask (e.g. garment/armor region to add SH2 sheen)."),
                IO.Mask.Input("protect_masks", optional=True, tooltip="Optional per-view protected region mask (e.g. face/skin kept frozen)."),
                IO.Load3DCamera.Input("camera_info", optional=True, tooltip="Optional camera or camera list matching target_images."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.Image.Output(display_name="before_after_target"),
                IO.Float.Output(display_name="initial_psnr"),
                IO.Float.Output(display_name="final_psnr"),
                IO.String.Output(display_name="report_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        splat: Types.SPLAT,
        colmap_dataset_dir: str,
        steps: int,
        learning_rate: float,
        sh_rest_lr_ratio: float,
        ssim_weight: float,
        sh_reg_weight: float,
        freeze_dc: bool,
        protect_threshold: float,
        max_views: int,
        max_resolution: int,
        orbit_pitch_deg: float,
        orbit_distance_mult: float,
        orbit_fov_deg: float,
        background: str,
        target_images: torch.Tensor | None = None,
        refine_masks: torch.Tensor | None = None,
        protect_masks: torch.Tensor | None = None,
        camera_info: Any = None,
    ) -> IO.NodeOutput:
        refined, preview, init_psnr, final_psnr, report = run_splat_sh2_refine_mlx(
            splat=splat,
            colmap_dataset_dir=colmap_dataset_dir,
            target_images=target_images,
            refine_masks=refine_masks,
            protect_masks=protect_masks,
            camera_info=camera_info,
            steps=steps,
            learning_rate=learning_rate,
            sh_rest_lr_ratio=sh_rest_lr_ratio,
            ssim_weight=ssim_weight,
            sh_reg_weight=sh_reg_weight,
            freeze_dc=freeze_dc,
            protect_threshold=protect_threshold,
            max_views=max_views,
            max_resolution=max_resolution,
            orbit_pitch_deg=orbit_pitch_deg,
            orbit_distance_mult=orbit_distance_mult,
            orbit_fov_deg=orbit_fov_deg,
            background=background,
        )
        return IO.NodeOutput(refined, preview, init_psnr, final_psnr, report)


class AtlantisSplatQASweep(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AtlantisSplatQASweep",
            display_name="Atlantis Splat Multi-Elevation QA Sweep (MLX SH2)",
            category="worldbuilding/atlantis",
            description=(
                "Renders a full view-dependent SH2 multi-elevation QA turntable sweep (default 0 / +18 / -15 deg) "
                "using Apple Silicon MLX Metal EWA kernels, outputs a labeled contact sheet + image batch for "
                "video export, and runs PLY geometry/SH health diagnostics."
            ),
            inputs=[
                IO.Splat.Input("splat"),
                IO.Int.Input("width", default=512, min=64, max=2048, step=16),
                IO.Int.Input("height", default=512, min=64, max=2048, step=16),
                IO.Int.Input("yaw_steps", default=8, min=1, max=36, step=1),
                IO.String.Input("elevations_csv", default="0, 18, -15", tooltip="Comma-separated pitch angles in degrees (e.g. '0, 18, -15')."),
                IO.Float.Input("distance_mult", default=1.0, min=0.25, max=4.0, step=0.05),
                IO.Float.Input("fov_deg", default=35.0, min=10.0, max=110.0, step=1.0),
                IO.Float.Input("splat_scale", default=1.0, min=0.1, max=4.0, step=0.05),
                IO.Color.Input("background", default="#808080"),
                IO.Combo.Input("sweep_mode", options=["quick", "full_1080"], default="quick", optional=True, tooltip="quick = 24 views (8 yaws x 3 pitches); full_1080 = OpenPersonGS certified 1,080-view (360 deg x 3 pitches) floater & border audit."),
                IO.Float.Input("seam_gap_start_deg", default=0.0, min=-360.0, max=360.0, step=0.5, optional=True, tooltip="Start yaw (deg) of calibrated open-arc seam gap for 0.5-deg continuity motion probe."),
                IO.Float.Input("seam_gap_end_deg", default=0.0, min=-360.0, max=360.0, step=0.5, optional=True, tooltip="End yaw (deg) of calibrated open-arc seam gap (leave equal to start to skip)."),
                IO.Int.Input("alpha_cutoff_byte", default=117, min=1, max=254, step=1, optional=True, tooltip="Alpha cutoff (0-255, OpenPersonGS default 117) for silhouette/floater/border detection."),
                IO.Splat.Input("before_splat", optional=True, tooltip="Optional baseline A SPLAT for exact same-camera A|B comparison frames & alert diff."),
            ],
            outputs=[
                IO.Image.Output(display_name="sweep_images"),
                IO.Image.Output(display_name="contact_sheet"),
                IO.String.Output(display_name="qa_report_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        splat: Types.SPLAT,
        width: int,
        height: int,
        yaw_steps: int,
        elevations_csv: str,
        distance_mult: float,
        fov_deg: float,
        splat_scale: float,
        background: str,
        sweep_mode: str = "quick",
        seam_gap_start_deg: float = 0.0,
        seam_gap_end_deg: float = 0.0,
        alpha_cutoff_byte: int = 117,
        before_splat: Types.SPLAT | None = None,
    ) -> IO.NodeOutput:
        sweep, sheet, report = run_splat_qa_sweep_mlx(
            splat=splat,
            width=width,
            height=height,
            yaw_steps=yaw_steps,
            elevations_csv=elevations_csv,
            distance_mult=distance_mult,
            fov_deg=fov_deg,
            splat_scale=splat_scale,
            background=background,
            sweep_mode=sweep_mode,
            before_splat=before_splat,
            seam_gap_start_deg=seam_gap_start_deg,
            seam_gap_end_deg=seam_gap_end_deg,
            alpha_cutoff_byte=alpha_cutoff_byte,
        )
        return IO.NodeOutput(sweep, sheet, report)


class MLX3DSplatTrainer(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLX3DSplatTrainer",
            display_name="MLX3D 3DGS Splat Trainer (MIT, Apple Silicon)",
            category="worldbuilding/atlantis",
            description=(
                "Full unfrozen Stage 05 3D Gaussian Splatting / 2DGS / MCMC trainer on Apple Silicon Metal "
                "powered by amirhossein-razlighi/mlx3D (MIT): optimizes positions, scales, rotations, opacities, "
                "and SH (up to degree 3) with adaptive density control (clone/split/prune) and 11x11 Gaussian SSIM "
                "directly from a COLMAP+RGBA dataset (AtlantisMultiViewDA3ToSplat) or multi-view images."
            ),
            inputs=[
                IO.String.Input("colmap_dataset_dir", default="", tooltip="COLMAP+RGBA dataset directory exported by AtlantisMultiViewDA3ToSplat."),
                IO.Combo.Input("method", options=MLX3D_TRAIN_METHODS, default="vanilla", tooltip="vanilla = standard 3DGS; 2dgs = flat surfel disks (cleaner mesh extraction); mcmc = stochastic relocation."),
                IO.Int.Input("steps", default=1500, min=50, max=30000, step=50),
                IO.Int.Input("sh_degree", default=3, min=0, max=3, step=1),
                IO.Int.Input("max_gaussians", default=150000, min=5000, max=2000000, step=5000),
                IO.Float.Input("lambda_dssim", default=0.2, min=0.0, max=0.8, step=0.05),
                IO.Combo.Input("alpha_mode", options=["transparent", "masked"], default="transparent", tooltip="transparent supervises silhouette alpha for clean cutouts; masked ignores background pixels."),
                IO.Float.Input("lambda_alpha", default=1.0, min=0.0, max=5.0, step=0.1),
                IO.Boolean.Input("random_background", default=True, tooltip="Randomize background color per step in transparent mode to prevent halo bleed."),
                IO.Boolean.Input("appearance_compensation", default=True, tooltip="Learn per-view exposure/white-balance correction to absorb turnaround lighting drift."),
                IO.Boolean.Input("antialias", default=True, tooltip="Mip-Splatting opacity antialiasing."),
                IO.Int.Input("densify_from", default=200, min=20, max=10000, step=20),
                IO.Int.Input("densify_until", default=1200, min=0, max=25000, step=50),
                IO.Int.Input("densify_every", default=100, min=25, max=1000, step=25),
                IO.Int.Input("max_views", default=20, min=1, max=120, step=1),
                IO.Int.Input("max_resolution", default=512, min=128, max=1024, step=64),
                IO.Float.Input("orbit_pitch_deg", default=0.0, min=-85.0, max=85.0, step=1.0),
                IO.Float.Input("orbit_distance_mult", default=1.0, min=0.25, max=4.0, step=0.05),
                IO.Float.Input("orbit_fov_deg", default=35.0, min=10.0, max=110.0, step=1.0),
                IO.Boolean.Input("low_memory", default=False, tooltip="Cap MLX cache after densification events for 16 GB Macs."),
                IO.Splat.Input("init_splat", optional=True, tooltip="Optional initial SPLAT (e.g. from OpenPersonGSTurntableCalibrate or AtlantisMultiViewDA3ToSplat) to warm-start."),
                IO.Image.Input("target_images", optional=True, tooltip="Optional multi-view RGB images when colmap_dataset_dir is blank."),
                IO.Mask.Input("target_masks", optional=True, tooltip="Optional foreground masks matching target_images."),
                IO.Load3DCamera.Input("camera_info", optional=True, tooltip="Optional camera or camera list matching target_images."),
                IO.Combo.Input("quality_preset", options=list(MLX3D_QUALITY_PRESETS.keys()), default="custom", optional=True, tooltip="OpenPersonGS hardware-verified quality presets (custom uses manual sliders; openpersongs_v2_studio = 1024px, 10K steps, 60 views, 1.65M SH2)."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.Image.Output(display_name="before_after_target"),
                IO.Float.Output(display_name="initial_psnr"),
                IO.Float.Output(display_name="final_psnr"),
                IO.String.Output(display_name="report_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        colmap_dataset_dir: str,
        method: str,
        steps: int,
        sh_degree: int,
        max_gaussians: int,
        lambda_dssim: float,
        alpha_mode: str,
        lambda_alpha: float,
        random_background: bool,
        appearance_compensation: bool,
        antialias: bool,
        densify_from: int,
        densify_until: int,
        densify_every: int,
        max_views: int,
        max_resolution: int,
        orbit_pitch_deg: float,
        orbit_distance_mult: float,
        orbit_fov_deg: float,
        low_memory: bool,
        init_splat: Types.SPLAT | None = None,
        target_images: torch.Tensor | None = None,
        target_masks: torch.Tensor | None = None,
        camera_info: Any = None,
        quality_preset: str = "custom",
    ) -> IO.NodeOutput:
        splat, preview, init_psnr, final_psnr, report = run_mlx3d_splat_train(
            colmap_dataset_dir=colmap_dataset_dir,
            init_splat=init_splat,
            target_images=target_images,
            target_masks=target_masks,
            camera_info=camera_info,
            method=method,
            quality_preset=quality_preset,
            steps=steps,
            sh_degree=sh_degree,
            max_gaussians=max_gaussians,
            lambda_dssim=lambda_dssim,
            alpha_mode=alpha_mode,
            lambda_alpha=lambda_alpha,
            random_background=random_background,
            appearance_compensation=appearance_compensation,
            antialias=antialias,
            densify_from=densify_from,
            densify_until=densify_until,
            densify_every=densify_every,
            max_views=max_views,
            max_resolution=max_resolution,
            orbit_pitch_deg=orbit_pitch_deg,
            orbit_distance_mult=orbit_distance_mult,
            orbit_fov_deg=orbit_fov_deg,
            low_memory=low_memory,
        )
        return IO.NodeOutput(splat, preview, init_psnr, final_psnr, report)


class MLXSpatialSAM3DObjects(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXSpatialSAM3DObjects",
            display_name="MLX-Spatial SAM 3D Objects (Image+Mask -> Splat & GLB, MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MLX ComfyUI node wrapping appautomaton/mlx-spatial (MIT) for SAM 3D Objects: "
                "reconstructs any masked object, vehicle, or character from a single image into both a 3D Gaussian "
                "Splat (.ply) and a cleaned, UV-unwrapped, texture-baked game-ready .glb."
            ),
            inputs=[
                IO.Image.Input("image", tooltip="Single photo or concept render containing the object."),
                IO.String.Input("weights_subdir", default="sam-3d-objects-mlx", tooltip="Subfolder inside models/worldbuilding/ holding appautomaton/sam-3d-objects-mlx."),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF),
                IO.Int.Input("stage1_steps", default=25, min=4, max=50, step=1),
                IO.Int.Input("stage2_steps", default=25, min=4, max=50, step=1),
                IO.Combo.Input("memory_profile", options=["balanced", "compact", "large"], default="balanced"),
                IO.Boolean.Input("export_glb", default=True, tooltip="Extract mesh, simplify to glb_target_faces, xatlas UV unwrap, and bake Gaussian texture to .glb."),
                IO.Int.Input("glb_target_faces", default=100000, min=5000, max=300000, step=5000, tooltip="Target polygon budget for the exported game-ready .glb."),
                IO.Int.Input("glb_texture_size", default=1024, min=256, max=2048, step=256),
                IO.Boolean.Input("save_glb", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/sam3d_mlx"),
                IO.Boolean.Input("unload_after", default=True),
                IO.Mask.Input("mask", optional=True, tooltip="Object foreground mask (e.g. from RemoveBackground / BiRefNet)."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.File3DSplatAny.Output(display_name="ply_file"),
                IO.Mesh.Output(display_name="mesh"),
                IO.File3DGLB.Output(display_name="glb_file"),
                IO.String.Output(display_name="glb_path"),
                IO.String.Output(display_name="trace_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        weights_subdir: str,
        seed: int,
        stage1_steps: int,
        stage2_steps: int,
        memory_profile: str,
        export_glb: bool,
        glb_target_faces: int,
        glb_texture_size: int,
        save_glb: bool,
        filename_prefix: str,
        unload_after: bool,
        mask: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        splat, ply_f3d, mesh, glb_f3d, glb_path, trace = run_mlx_spatial_sam3d_objects(
            image=image,
            mask=mask,
            weights_subdir=weights_subdir,
            seed=seed,
            stage1_steps=stage1_steps,
            stage2_steps=stage2_steps,
            memory_profile=memory_profile,
            export_glb=export_glb,
            glb_target_faces=glb_target_faces,
            glb_texture_size=glb_texture_size,
            save_glb=save_glb,
            filename_prefix=filename_prefix,
            unload_after=unload_after,
        )
        return IO.NodeOutput(splat, ply_f3d, mesh, glb_f3d, glb_path, trace)


class MLXSpatialHYWorldMirror2(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXSpatialHYWorldMirror2",
            display_name="MLX-Spatial HY-WorldMirror 2.0 (Scene -> Depth, Normals & Points, MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MLX ComfyUI node wrapping appautomaton/mlx-spatial (MIT) for Tencent HY-WorldMirror 2.0: "
                "reconstructs scene depth maps, normal maps, and a 3D point-cloud .ply from a single photo or multi-view batch."
            ),
            inputs=[
                IO.Image.Input("images", tooltip="Single scene image or multi-view frame batch."),
                IO.String.Input("weights_subdir", default="hy-world-2", tooltip="Subfolder inside models/worldbuilding/ holding HY-WorldMirror-2.0 weights."),
                IO.Combo.Input("memory_profile", options=["large", "balanced", "compact"], default="large"),
                IO.Boolean.Input("save_ply", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/hyworld2_mlx"),
                IO.Boolean.Input("unload_after", default=True),
            ],
            outputs=[
                IO.Image.Output(display_name="depth_images"),
                IO.Image.Output(display_name="normal_images"),
                IO.File3DSplatAny.Output(display_name="points_ply"),
                IO.String.Output(display_name="ply_path"),
                IO.String.Output(display_name="trace_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        weights_subdir: str,
        memory_profile: str,
        save_ply: bool,
        filename_prefix: str,
        unload_after: bool,
    ) -> IO.NodeOutput:
        depth, normal, ply_f3d, ply_path, trace = run_mlx_spatial_hyworld2(
            images=images,
            weights_subdir=weights_subdir,
            memory_profile=memory_profile,
            save_ply=save_ply,
            filename_prefix=filename_prefix,
            unload_after=unload_after,
        )
        return IO.NodeOutput(depth, normal, ply_f3d, ply_path, trace)


class MLXSpatialTRELLIS2(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXSpatialTRELLIS2",
            display_name="MLX-Spatial TRELLIS.2 (Image -> Textured PBR GLB, MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MLX ComfyUI node wrapping appautomaton/mlx-spatial (MIT) for Microsoft TRELLIS.2-4B (MIT): "
                "reconstructs a single masked image into a textured, UV-unwrapped PBR .glb using native Metal SpatialKit "
                "QEM simplification and Metal texture baking."
            ),
            inputs=[
                IO.Image.Input("image", tooltip="Object/character/vehicle image."),
                IO.String.Input("weights_subdir", default="trellis2", tooltip="Subfolder inside models/worldbuilding/ holding microsoft/TRELLIS.2-4B."),
                IO.String.Input("dino_subdir", default="hairdeck/dinov3_vitl16", tooltip="Subfolder inside models/worldbuilding/ holding facebook/dinov3-vitl16-pretrain-lvd1689m."),
                IO.Combo.Input("pipeline_type", options=["512", "1024", "1024_cascade"], default="512"),
                IO.Int.Input("slat_steps", default=0, min=0, max=50, step=1, tooltip="0 uses model config default (recommended)."),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF),
                IO.Int.Input("texture_size", default=1024, min=256, max=2048, step=256),
                IO.Int.Input("glb_target_faces", default=100000, min=5000, max=300000, step=5000),
                IO.Boolean.Input("save_glb", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/trellis2_mlx"),
                IO.Boolean.Input("unload_after", default=True),
                IO.Mask.Input("mask", optional=True, tooltip="Optional foreground mask (e.g. from RemoveBackground / BiRefNet)."),
            ],
            outputs=[
                IO.Mesh.Output(display_name="mesh"),
                IO.File3DGLB.Output(display_name="glb_file"),
                IO.String.Output(display_name="glb_path"),
                IO.String.Output(display_name="trace_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        weights_subdir: str,
        dino_subdir: str,
        pipeline_type: str,
        slat_steps: int,
        seed: int,
        texture_size: int,
        glb_target_faces: int,
        save_glb: bool,
        filename_prefix: str,
        unload_after: bool,
        mask: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        mesh, glb_f3d, glb_path, trace = run_mlx_spatial_trellis2(
            image=image,
            mask=mask,
            weights_subdir=weights_subdir,
            dino_subdir=dino_subdir,
            pipeline_type=pipeline_type,
            slat_steps=slat_steps,
            seed=seed,
            texture_size=texture_size,
            glb_target_faces=glb_target_faces,
            save_glb=save_glb,
            filename_prefix=filename_prefix,
            unload_after=unload_after,
        )
        return IO.NodeOutput(mesh, glb_f3d, glb_path, trace)


class MLXSpatialMapAnything(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXSpatialMapAnything",
            display_name="MLX-Spatial MapAnything (Multi-View -> Depth & Points, CC-BY-NC)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MLX ComfyUI node wrapping appautomaton/mlx-spatial (MIT) for Meta MapAnything "
                "(facebook/map-anything, CC-BY-NC-4.0 non-commercial weights): predicts multi-view metric depth maps "
                "and a fused colored 3D point cloud .ply."
            ),
            inputs=[
                IO.Image.Input("images", tooltip="Single image or multi-view scene frame batch."),
                IO.String.Input("weights_subdir", default="map-anything", tooltip="Subfolder inside models/worldbuilding/ holding facebook/map-anything."),
                IO.Int.Input("size", default=518, min=224, max=1024, step=14),
                IO.Float.Input("confidence_percentile", default=20.0, min=0.0, max=90.0, step=5.0),
                IO.Int.Input("max_points", default=300000, min=10000, max=2000000, step=10000),
                IO.Boolean.Input("save_ply", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/mapanything_mlx"),
                IO.Boolean.Input("unload_after", default=True),
            ],
            outputs=[
                IO.Image.Output(display_name="depth_images"),
                IO.File3DSplatAny.Output(display_name="points_ply"),
                IO.String.Output(display_name="ply_path"),
                IO.String.Output(display_name="trace_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        weights_subdir: str,
        size: int,
        confidence_percentile: float,
        max_points: int,
        save_ply: bool,
        filename_prefix: str,
        unload_after: bool,
    ) -> IO.NodeOutput:
        depth, ply_f3d, ply_path, trace = run_mlx_spatial_mapanything(
            images=images,
            weights_subdir=weights_subdir,
            size=size,
            confidence_percentile=confidence_percentile,
            max_points=max_points,
            save_ply=save_ply,
            filename_prefix=filename_prefix,
            unload_after=unload_after,
        )
        return IO.NodeOutput(depth, ply_f3d, ply_path, trace)


class MLXSpatialVGGTOmega(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MLXSpatialVGGTOmega",
            display_name="MLX-Spatial VGGT-Omega (Multi-View -> Scene GLB, Points & COLMAP, MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MLX ComfyUI node wrapping appautomaton/mlx-spatial (MIT) for Meta VGGT-Omega "
                "(facebook/VGGT-Omega, manually gated on HF): reconstructs multi-view frames into scene.glb, "
                "points.ply, and an optional COLMAP dataset (wireable into MLX3DSplatTrainer) with in-RAM INT8 MLX quantization."
            ),
            inputs=[
                IO.Image.Input("images", tooltip="Multi-view scene frame batch."),
                IO.String.Input("weights_subdir", default="vggt-omega", tooltip="Subfolder inside models/worldbuilding/ holding approved facebook/VGGT-Omega checkpoint."),
                IO.Combo.Input("precision", options=["int8", "bf16"], default="int8"),
                IO.Int.Input("image_resolution", default=512, min=224, max=1024, step=14),
                IO.Combo.Input("mode", options=["balanced", "fast", "high"], default="balanced"),
                IO.Boolean.Input("export_colmap", default=True, tooltip="Export COLMAP sparse/0 poses for MLX3DSplatTrainer or Brush."),
                IO.Float.Input("conf_percentile", default=20.0, min=0.0, max=90.0, step=5.0),
                IO.Int.Input("max_points", default=500000, min=10000, max=2000000, step=10000),
                IO.Boolean.Input("save_outputs", default=True),
                IO.String.Input("filename_prefix", default="worldbuilding/vggt_omega_mlx"),
                IO.Boolean.Input("unload_after", default=True),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="scene_glb"),
                IO.File3DSplatAny.Output(display_name="points_ply"),
                IO.String.Output(display_name="colmap_dir"),
                IO.String.Output(display_name="trace_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        weights_subdir: str,
        precision: str,
        image_resolution: int,
        mode: str,
        export_colmap: bool,
        conf_percentile: float,
        max_points: int,
        save_outputs: bool,
        filename_prefix: str,
        unload_after: bool,
    ) -> IO.NodeOutput:
        glb_f3d, ply_f3d, colmap_dir, trace = run_mlx_spatial_vggt_omega(
            images=images,
            weights_subdir=weights_subdir,
            precision=precision,
            image_resolution=image_resolution,
            mode=mode,
            export_colmap=export_colmap,
            conf_percentile=conf_percentile,
            max_points=max_points,
            save_outputs=save_outputs,
            filename_prefix=filename_prefix,
            unload_after=unload_after,
        )
        return IO.NodeOutput(glb_f3d, ply_f3d, colmap_dir, trace)


class OpenPersonGSTurnaroundDewarp(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenPersonGSTurnaroundDewarp",
            display_name="OpenPersonGS Turnaround Limb Dewarp (MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon Stage 04 non-rigid turnaround stabilization (methodology credited to "
                "justianbuilds/OpenPersonGS, MIT): stabilizes ankle lateral sway, vertical sole bobbing, "
                "and upper-body high-frequency jitter using bidirectional DIS optical flow before 3DGS training, "
                "eliminating horizontal leg slicing and doubled heels."
            ),
            inputs=[
                IO.Image.Input("images", tooltip="Full-frame turnaround video frames (preserving optical center)."),
                IO.Mask.Input("masks", tooltip="Foreground alpha masks matching images (e.g. from RemoveBackground / BiRefNet)."),
                IO.Float.Input("dewarp_strength", default=0.85, min=0.0, max=1.0, step=0.05),
                IO.Float.Input("lower_body_split", default=0.58, min=0.35, max=0.85, step=0.02, tooltip="Vertical body fraction where lower-body/ankle stabilization ramps in."),
                IO.Int.Input("smooth_window", default=9, min=3, max=25, step=2),
                IO.Boolean.Input("enable_upper_dis_flow", default=True, tooltip="Apply smooth low-frequency bidirectional DIS flow jitter damping on the upper body."),
                IO.Float.Input("max_shift_px", default=24.0, min=2.0, max=80.0, step=2.0),
            ],
            outputs=[
                IO.Image.Output(display_name="dewarped_images"),
                IO.Mask.Output(display_name="dewarped_masks"),
                IO.Image.Output(display_name="before_after_preview"),
                IO.String.Output(display_name="dewarp_report_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        masks: torch.Tensor,
        dewarp_strength: float,
        lower_body_split: float,
        smooth_window: int,
        enable_upper_dis_flow: bool,
        max_shift_px: float,
    ) -> IO.NodeOutput:
        out_imgs, out_msks, preview, report = run_openpersongs_turnaround_dewarp(
            images=images,
            masks=masks,
            dewarp_strength=dewarp_strength,
            lower_body_split=lower_body_split,
            smooth_window=smooth_window,
            enable_upper_dis_flow=enable_upper_dis_flow,
            max_shift_px=max_shift_px,
        )
        return IO.NodeOutput(out_imgs, out_msks, preview, report)


class OpenPersonGSTurntableCalibrate(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenPersonGSTurntableCalibrate",
            display_name="OpenPersonGS Open-Arc Calibrate & Hull (MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon Stage 02-03 open-arc turntable calibration, camera_check numerical audit, "
                "and multi-view silhouette Visual Hull carving (methodology credited to justianbuilds/OpenPersonGS, MIT): "
                "keeps real open-arc spans (e.g. 342 deg) instead of forcing broken 360-deg closure, exports a clean "
                "COLMAP+RGBA dataset + Visual Hull surfel SPLAT for MLX3DSplatTrainer, and outputs the seam-gap range."
            ),
            inputs=[
                IO.Image.Input("images", tooltip="Full-frame turnaround images (optionally stabilized by OpenPersonGSTurnaroundDewarp)."),
                IO.Mask.Input("masks", tooltip="Foreground alpha masks matching images."),
                IO.Int.Input("train_views", default=60, min=8, max=120, step=2),
                IO.Int.Input("holdout_views", default=12, min=0, max=32, step=2),
                IO.Int.Input("work_height", default=576, min=256, max=1024, step=64),
                IO.Float.Input("fov_deg", default=32.0, min=12.0, max=75.0, step=1.0),
                IO.Float.Input("pitch_deg", default=0.0, min=-45.0, max=45.0, step=1.0),
                IO.Int.Input("hull_grid_xz", default=56, min=24, max=128, step=4),
                IO.Int.Input("hull_grid_y", default=96, min=32, max=192, step=8),
                IO.Float.Input("hull_alpha_threshold", default=0.45, min=0.1, max=0.9, step=0.05),
                IO.Float.Input("hull_min_view_ratio", default=0.88, min=0.5, max=1.0, step=0.02),
                IO.Int.Input("max_init_gaussians", default=120000, min=5000, max=300000, step=5000),
                IO.Boolean.Input("allow_open_arc", default=True, tooltip="Keep true open-arc angular span (recommended by OpenPersonGS) instead of stretching to 360 deg."),
                IO.String.Input("dataset_prefix", default="openpersongs_colmap"),
            ],
            outputs=[
                IO.Splat.Output(display_name="init_splat"),
                IO.String.Output(display_name="colmap_dataset_dir"),
                IO.Image.Output(display_name="selected_images"),
                IO.Mask.Output(display_name="selected_masks"),
                IO.Float.Output(display_name="seam_gap_start_deg"),
                IO.Float.Output(display_name="seam_gap_end_deg"),
                IO.String.Output(display_name="camera_check_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        masks: torch.Tensor,
        train_views: int,
        holdout_views: int,
        work_height: int,
        fov_deg: float,
        pitch_deg: float,
        hull_grid_xz: int,
        hull_grid_y: int,
        hull_alpha_threshold: float,
        hull_min_view_ratio: float,
        max_init_gaussians: int,
        allow_open_arc: bool,
        dataset_prefix: str,
    ) -> IO.NodeOutput:
        splat, ds_dir, sel_imgs, sel_msks, g_start, g_end, report = run_openpersongs_turntable_calibrate(
            images=images,
            masks=masks,
            train_views=train_views,
            holdout_views=holdout_views,
            work_height=work_height,
            fov_deg=fov_deg,
            pitch_deg=pitch_deg,
            hull_grid_xz=hull_grid_xz,
            hull_grid_y=hull_grid_y,
            hull_alpha_threshold=hull_alpha_threshold,
            hull_min_view_ratio=hull_min_view_ratio,
            max_init_gaussians=max_init_gaussians,
            allow_open_arc=allow_open_arc,
            dataset_prefix=dataset_prefix,
        )
        return IO.NodeOutput(splat, ds_dir, sel_imgs, sel_msks, g_start, g_end, report)


class OpenPersonGSMultiViewRegisterGate(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenPersonGSMultiViewRegisterGate",
            display_name="OpenPersonGS Multi-View Register Gate (MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Stage 05 geometry-guided multi-view candidate registration and 6-metric quality gate "
                "(credited to justianbuilds/OpenPersonGS, MIT): aligns refined/inpainted elevated views "
                "to base PLY guides via rigid scale/translation + bidirectional DIS optical flow, rejecting "
                "misaligned or drifted candidates before training."
            ),
            inputs=[
                IO.Image.Input("base_guide_images", tooltip="Guide renders from accepted base SPLAT."),
                IO.Mask.Input("base_guide_masks", tooltip="Foreground alpha masks of the base guide renders."),
                IO.Image.Input("candidate_images", tooltip="Refined/inpainted candidate detail images."),
                IO.Mask.Input("candidate_masks", tooltip="Foreground alpha masks of the candidate images."),
                IO.Float.Input("min_initial_iou", default=0.68, min=0.0, max=1.0, step=0.02),
                IO.Float.Input("min_aligned_iou", default=0.83, min=0.0, max=1.0, step=0.02),
                IO.Float.Input("max_mean_gray_diff", default=50.0, min=5.0, max=255.0, step=2.0),
                IO.Float.Input("min_reliable_area", default=0.54, min=0.0, max=1.0, step=0.02),
                IO.Float.Input("min_width_ratio", default=0.67, min=0.2, max=1.0, step=0.02),
                IO.Float.Input("max_width_ratio", default=1.32, min=1.0, max=2.5, step=0.02),
                IO.Float.Input("max_median_flow_1024", default=16.0, min=1.0, max=64.0, step=1.0),
                IO.Float.Input("flow_warp_strength", default=0.75, min=0.0, max=1.0, step=0.05),
            ],
            outputs=[
                IO.Image.Output(display_name="accepted_images"),
                IO.Mask.Output(display_name="accepted_masks"),
                IO.Image.Output(display_name="audit_preview"),
                IO.Int.Output(display_name="accepted_count"),
                IO.String.Output(display_name="registration_report_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        base_guide_images: torch.Tensor,
        base_guide_masks: torch.Tensor,
        candidate_images: torch.Tensor,
        candidate_masks: torch.Tensor,
        min_initial_iou: float,
        min_aligned_iou: float,
        max_mean_gray_diff: float,
        min_reliable_area: float,
        min_width_ratio: float,
        max_width_ratio: float,
        max_median_flow_1024: float,
        flow_warp_strength: float,
    ) -> IO.NodeOutput:
        acc_i, acc_m, prev, count, rep = run_openpersongs_multiview_register_gate(
            base_guide_images=base_guide_images,
            base_guide_masks=base_guide_masks,
            candidate_images=candidate_images,
            candidate_masks=candidate_masks,
            min_initial_iou=min_initial_iou,
            min_aligned_iou=min_aligned_iou,
            max_mean_gray_diff=max_mean_gray_diff,
            min_reliable_area=min_reliable_area,
            min_width_ratio=min_width_ratio,
            max_width_ratio=max_width_ratio,
            max_median_flow_1024=max_median_flow_1024,
            flow_warp_strength=flow_warp_strength,
        )
        return IO.NodeOutput(acc_i, acc_m, prev, count, rep)


class OpenPersonGSStudioDetailMLX(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenPersonGSStudioDetailMLX",
            display_name="OpenPersonGS Studio Detail Skin/Hair (MLX, MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Apple Silicon MLX/Metal Stage 06 Studio V2 detail passes (methodology credited to "
                "justianbuilds/OpenPersonGS, MIT): (1) skin_micro_texture transfers high-frequency "
                "surface skin detail (RGB - GaussianBlur(sigma=1.75)) onto unoccluded splats without "
                "baking shadows; (2) hair_strand_splats places anisotropic structure-tensor hair strand "
                "splats and multi-view votes against foreground silhouettes to prune floaters."
            ),
            inputs=[
                IO.Splat.Input("splat"),
                IO.Combo.Input("mode", options=["skin_micro_texture", "hair_strand_splats"], default="skin_micro_texture"),
                IO.Image.Input("reference_image", tooltip="High-resolution reference view (e.g. source photo or curated back hair view)."),
                IO.Mask.Input("zone_mask", tooltip="Skin mask (for skin_micro_texture) or hair mask (for hair_strand_splats)."),
                IO.Float.Input("yaw_deg", default=0.0, min=-360.0, max=360.0, step=1.0),
                IO.Float.Input("pitch_deg", default=0.0, min=-85.0, max=85.0, step=1.0),
                IO.Float.Input("distance_mult", default=1.0, min=0.25, max=4.0, step=0.05),
                IO.Float.Input("fov_deg", default=35.0, min=10.0, max=110.0, step=1.0),
                IO.Float.Input("detail_strength", default=0.70, min=0.0, max=1.5, step=0.05),
                IO.Float.Input("sigma_blur", default=1.75, min=0.5, max=5.0, step=0.05, tooltip="Gaussian blur sigma for skin high-frequency separation (OpenPersonGS default: 1.75)."),
                IO.Float.Input("target_hf_std", default=1.54, min=0.2, max=4.0, step=0.05, tooltip="Target skin micro-texture std (OpenPersonGS V2 benchmark: 1.54)."),
                IO.Float.Input("strand_density", default=1.0, min=0.25, max=3.0, step=0.25),
                IO.Float.Input("strand_aspect", default=4.5, min=1.5, max=10.0, step=0.5),
                IO.Mask.Input("protect_mask", optional=True, tooltip="Optional mask protecting eyes/lips/face from edits or piercing strands."),
                IO.Load3DCamera.Input("camera_info", optional=True),
                IO.String.Input("colmap_dataset_dir", default="", optional=True, tooltip="Optional calibrated COLMAP dataset dir for multi-view hair strand silhouette voting."),
            ],
            outputs=[
                IO.Splat.Output(display_name="refined_splat"),
                IO.Image.Output(display_name="before_after_ref"),
                IO.String.Output(display_name="detail_report_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        splat: Types.SPLAT,
        mode: str,
        reference_image: torch.Tensor,
        zone_mask: torch.Tensor,
        yaw_deg: float,
        pitch_deg: float,
        distance_mult: float,
        fov_deg: float,
        detail_strength: float,
        sigma_blur: float,
        target_hf_std: float,
        strand_density: float,
        strand_aspect: float,
        protect_mask: torch.Tensor | None = None,
        camera_info: Any = None,
        colmap_dataset_dir: str = "",
    ) -> IO.NodeOutput:
        out_splat, preview, report = run_openpersongs_studio_detail_mlx(
            splat=splat,
            mode=mode,
            reference_image=reference_image,
            zone_mask=zone_mask,
            protect_mask=protect_mask,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            distance_mult=distance_mult,
            fov_deg=fov_deg,
            camera_info=camera_info,
            colmap_dataset_dir=colmap_dataset_dir,
            detail_strength=detail_strength,
            sigma_blur=sigma_blur,
            target_hf_std=target_hf_std,
            strand_density=strand_density,
            strand_aspect=strand_aspect,
        )
        return IO.NodeOutput(out_splat, preview, report)


class OpenPersonGSOfflineViewerExport(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenPersonGSOfflineViewerExport",
            display_name="OpenPersonGS Offline WebGL Viewer Export (MIT)",
            category="worldbuilding/atlantis",
            description=(
                "Stage 08 self-contained single-file offline interactive WebGL2 Gaussian Splatting HTML viewer "
                "(inspired by justianbuilds/OpenPersonGS viewer/build.py, MIT): zero external network requests, "
                "embeds gzipped splats + optional A/B baseline + source photo overlay, with live A/B toggle, "
                "G (SH2 sheen vs SH0), I (source photo), T (pitch presets), Space (orbit), and SHA-256 verification."
            ),
            inputs=[
                IO.Splat.Input("splat", tooltip="Final refined SPLAT (Model B)."),
                IO.String.Input("title", default="OpenPersonGS · Apple Silicon MLX Viewer"),
                IO.String.Input("label_a", default="Baseline A"),
                IO.String.Input("label_b", default="Refined B (SH2)"),
                IO.Color.Input("background", default="#2b282a"),
                IO.Int.Input("max_viewer_splats", default=350000, min=5000, max=1650000, step=10000),
                IO.String.Input("filename_prefix", default="openpersongs_viewer"),
                IO.Splat.Input("before_splat", optional=True, tooltip="Optional Baseline A SPLAT for instant same-camera A/B comparison."),
                IO.Image.Input("reference_image", optional=True, tooltip="Optional source input photo for the 'I' overlay toggle."),
            ],
            outputs=[
                IO.String.Output(display_name="viewer_html_path"),
                IO.String.Output(display_name="export_report_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        splat: Types.SPLAT,
        title: str,
        label_a: str,
        label_b: str,
        background: str,
        max_viewer_splats: int,
        filename_prefix: str,
        before_splat: Types.SPLAT | None = None,
        reference_image: torch.Tensor | None = None,
    ) -> IO.NodeOutput:
        html_path, report = run_openpersongs_offline_viewer_export(
            splat=splat,
            before_splat=before_splat,
            reference_image=reference_image,
            title=title,
            label_a=label_a,
            label_b=label_b,
            background_hex=background,
            max_viewer_splats=max_viewer_splats,
            filename_prefix=filename_prefix,
        )
        return IO.NodeOutput(html_path, report)


class AtlantisWorldbuildingExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            MLXComfyTatamiPBR,
            AtlantisSeamlessPBR,
            Atlantis360HDRISkybox,
            AtlantisHeightmapToTerrain,
            AtlantisAppleSHARP,
            AtlantisAppleFLiToMLX,
            AtlantisTerrainErosionAndBiomes,
            AtlantisPBRMaterialBlend,
            AtlantisSceneScatter,
            AtlantisLayeredSceneSplit,
            AtlantisLODAndCollision,
            AtlantisVideoKeyframeSample,
            AtlantisMultiViewDA3Merge,
            AtlantisTextToMotion,
            AtlantisBVHLoopAndClean,
            AtlantisAutoRigAndSkin,
            AtlantisOrbitSubjectPrep,
            AtlantisMultiViewDA3ToSplat,
            AtlantisMeshPartSegmenter,
            AtlantisVehicleAutoRig,
            AtlantisHairDeck3D,
            AtlantisSplatDefectSurgery,
            AtlantisSplatSH2RefineMLX,
            AtlantisSplatQASweep,
            MLX3DSplatTrainer,
            MLXSpatialSAM3DObjects,
            MLXSpatialHYWorldMirror2,
            MLXSpatialTRELLIS2,
            MLXSpatialMapAnything,
            MLXSpatialVGGTOmega,
            OpenPersonGSTurnaroundDewarp,
            OpenPersonGSTurntableCalibrate,
            OpenPersonGSMultiViewRegisterGate,
            OpenPersonGSStudioDetailMLX,
            OpenPersonGSOfflineViewerExport,
        ]


async def comfy_entrypoint() -> AtlantisWorldbuildingExtension:
    return AtlantisWorldbuildingExtension()

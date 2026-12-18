"""Terrain hydraulic/thermal erosion, biome splatmaps, 16-bit UE/Unity export, and 2-material PBR blending."""

from __future__ import annotations

import os

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def run_terrain_erosion(
    height_2d: np.ndarray,
    iterations: int,
    erosion_strength: float,
    thermal_talus: float,
    ridge_sharpness: float,
) -> np.ndarray:
    """Fast vectorized thermal + hydraulic runoff erosion on a [0, 1] heightfield."""
    h = np.clip(height_2d.astype(np.float32), 0.0, 1.0).copy()
    if ridge_sharpness > 0.0:
        ridged = 1.0 - np.abs(2.0 * h - 1.0)
        h = (1.0 - ridge_sharpness) * h + ridge_sharpness * (ridged ** 1.35)

    n_iter = max(0, int(iterations))
    if n_iter == 0:
        return np.clip(h, 0.0, 1.0)

    # Cell spacing normalized so parameters behave consistently across 256..2048px grids
    cell = 1.0 / max(64.0, float(min(h.shape)))
    talus = float(thermal_talus) * cell * 4.0
    rain_rate = 0.015 * float(erosion_strength)
    erode_k = 0.28 * float(erosion_strength)
    deposit_k = 0.22 * float(erosion_strength)

    water = np.zeros_like(h, dtype=np.float32)
    sediment = np.zeros_like(h, dtype=np.float32)

    shifts = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
              (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]

    for _ in range(n_iter):
        padded = np.pad(h, 1, mode="edge")
        # 1. Thermal erosion (talus slippage creates realistic cliffs & scree slopes)
        diffs = []
        pos_sum = np.zeros_like(h)
        max_diff = np.zeros_like(h)
        for dy, dx, dist in shifts:
            nb = padded[1 + dy : 1 + dy + h.shape[0], 1 + dx : 1 + dx + h.shape[1]]
            d = (h - nb) / dist
            excess = np.maximum(0.0, d - talus)
            diffs.append((dy, dx, excess))
            pos_sum += excess
            max_diff = np.maximum(max_diff, d)

        if talus > 0.0:
            move_total = 0.35 * np.maximum(0.0, max_diff - talus)
            safe_sum = np.where(pos_sum > 1e-8, pos_sum, 1.0)
            delta_h = np.zeros_like(h)
            for dy, dx, excess in diffs:
                flow = move_total * (excess / safe_sum)
                delta_h -= flow
                # Push material into neighbor cell (reverse shift)
                shifted_in = np.pad(flow, 1, mode="edge")[
                    1 - dy : 1 - dy + h.shape[0], 1 - dx : 1 - dx + h.shape[1]
                ]
                delta_h += shifted_in
            h = h + delta_h

        # 2. Hydraulic runoff erosion (carves channels & deposits valley plains)
        if erosion_strength > 0.0:
            water += rain_rate
            total_surf = h + water * 0.25
            tp = np.pad(total_surf, 1, mode="edge")
            out_weights = []
            w_sum = np.zeros_like(h)
            for dy, dx, dist in shifts[:4]:
                nb = tp[1 + dy : 1 + dy + h.shape[0], 1 + dx : 1 + dx + h.shape[1]]
                slope = np.maximum(0.0, (total_surf - nb) / dist)
                out_weights.append((dy, dx, slope))
                w_sum += slope

            safe_w = np.where(w_sum > 1e-8, w_sum, 1.0)
            outflow = np.minimum(water, w_sum * 0.5)
            capacity = np.clip(outflow * w_sum * 18.0, 0.0, 0.04)

            can_erode = np.maximum(0.0, capacity - sediment) * erode_k
            must_deposit = np.maximum(0.0, sediment - capacity) * deposit_k
            h = h - can_erode + must_deposit
            sediment = sediment + can_erode - must_deposit

            new_water = water - outflow
            new_sed = sediment * np.where(water > 1e-8, np.clip(1.0 - outflow / np.maximum(water, 1e-8), 0.0, 1.0), 1.0)
            sed_out = sediment - new_sed
            for dy, dx, slope in out_weights:
                frac = np.where(w_sum > 1e-8, slope / safe_w, 0.0)
                w_move = outflow * frac
                s_move = sed_out * frac
                new_water += np.pad(w_move, 1, mode="edge")[
                    1 - dy : 1 - dy + h.shape[0], 1 - dx : 1 - dx + h.shape[1]
                ]
                new_sed += np.pad(s_move, 1, mode="edge")[
                    1 - dy : 1 - dy + h.shape[0], 1 - dx : 1 - dx + h.shape[1]
                ]
            water = new_water * 0.85
            sediment = new_sed * 0.92

    h_min = float(np.min(h))
    h_max = float(np.max(h))
    if h_max - h_min > 1e-6:
        h = (h - h_min) / (h_max - h_min)
    return np.clip(h, 0.0, 1.0).astype(np.float32)


def compute_biome_splatmap(
    height_2d: np.ndarray,
    cliff_slope_threshold: float,
    snow_altitude: float,
    beach_altitude: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive normalized biome masks (grass, cliff, valley/sand, snow) from elevation & slope."""
    gy, gx = np.gradient(height_2d * 25.0)
    slope = np.sqrt(gx * gx + gy * gy)
    slope_norm = np.clip(slope / max(0.05, float(cliff_slope_threshold) * 2.5), 0.0, 1.0)

    def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - edge0) / max(1e-5, edge1 - edge0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    cliff = _smoothstep(0.35, 0.85, slope_norm)
    snow = _smoothstep(snow_altitude - 0.10, snow_altitude + 0.10, height_2d) * (1.0 - 0.65 * cliff)
    valley = (1.0 - _smoothstep(beach_altitude - 0.06, beach_altitude + 0.08, height_2d)) * (1.0 - cliff)
    grass = np.clip(1.0 - np.maximum.reduce([cliff, snow, valley]), 0.0, 1.0)

    total = grass + cliff + valley + snow + 1e-6
    return (
        (grass / total).astype(np.float32),
        (cliff / total).astype(np.float32),
        (valley / total).astype(np.float32),
        (snow / total).astype(np.float32),
    )


def export_heightmap_files(
    height_2d: np.ndarray,
    filename_prefix: str,
    export_16bit: bool,
    export_r16_raw: bool,
) -> str:
    """Save 16-bit PNG and/or Unreal/Unity raw .r16 heightmap under ComfyUI/output."""
    if not export_16bit and not export_r16_raw:
        return ""
    h, w = height_2d.shape
    output_dir = folder_paths.get_output_directory()
    full_folder, filename, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, output_dir, w, h)
    os.makedirs(full_folder, exist_ok=True)

    u16 = np.clip(np.round(height_2d * 65535.0), 0, 65535).astype("<u2")
    saved: list[str] = []
    if export_16bit:
        png_path = os.path.join(full_folder, f"{filename}_{counter:05d}_16bit.png")
        Image.fromarray(u16).save(png_path)
        saved.append(png_path)
    if export_r16_raw:
        r16_path = os.path.join(full_folder, f"{filename}_{counter:05d}_{w}x{h}.r16")
        with open(r16_path, "wb") as f:
            f.write(u16.tobytes())
        saved.append(r16_path)
    return " | ".join(saved)


def _match_size(img: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if int(img.shape[1]) == h and int(img.shape[2]) == w:
        return img
    return F.interpolate(img.permute(0, 3, 1, 2), size=(h, w), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)


def blend_pbr_sets(
    basecolor_a: torch.Tensor,
    basecolor_b: torch.Tensor,
    blend_mask: torch.Tensor,
    height_contrast: float,
    mask_bias: float,
    normal_a: torch.Tensor | None = None,
    normal_b: torch.Tensor | None = None,
    height_a: torch.Tensor | None = None,
    height_b: torch.Tensor | None = None,
    roughness_a: torch.Tensor | None = None,
    roughness_b: torch.Tensor | None = None,
    ao_a: torch.Tensor | None = None,
    ao_b: torch.Tensor | None = None,
    metallic: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Height-aware PBR material blend with unit-vector normal re-normalization and ORM packing."""
    bc_a = basecolor_a[:, :, :, :3].to(torch.float32)
    b, h, w, _ = bc_a.shape
    device = bc_a.device
    bc_b = _match_size(basecolor_b[:, :, :, :3].to(torch.float32).to(device), h, w)

    m = blend_mask.to(torch.float32).to(device)
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(-1)
    elif m.ndim == 3:
        m = m.unsqueeze(-1)
    if int(m.shape[1]) != h or int(m.shape[2]) != w:
        m = _match_size(m, h, w)
    if m.shape[0] != b:
        m = m[0:1].expand(b, -1, -1, -1)

    flat_n = torch.tensor([0.5, 0.5, 1.0], device=device).view(1, 1, 1, 3).expand(b, h, w, 3)
    n_a = _match_size(normal_a[:, :, :, :3].to(torch.float32).to(device), h, w) if normal_a is not None else flat_n
    n_b = _match_size(normal_b[:, :, :, :3].to(torch.float32).to(device), h, w) if normal_b is not None else flat_n
    h_a = _match_size(height_a[:, :, :, :3].to(torch.float32).to(device), h, w) if height_a is not None else torch.full((b, h, w, 3), 0.5, device=device)
    h_b = _match_size(height_b[:, :, :, :3].to(torch.float32).to(device), h, w) if height_b is not None else torch.full((b, h, w, 3), 0.5, device=device)
    r_a = _match_size(roughness_a[:, :, :, :3].to(torch.float32).to(device), h, w) if roughness_a is not None else torch.full((b, h, w, 3), 0.5, device=device)
    r_b = _match_size(roughness_b[:, :, :, :3].to(torch.float32).to(device), h, w) if roughness_b is not None else torch.full((b, h, w, 3), 0.5, device=device)
    a_a = _match_size(ao_a[:, :, :, :3].to(torch.float32).to(device), h, w) if ao_a is not None else torch.ones((b, h, w, 3), device=device)
    a_b = _match_size(ao_b[:, :, :, :3].to(torch.float32).to(device), h, w) if ao_b is not None else torch.ones((b, h, w, 3), device=device)

    # Height-modulated blending (e.g. snow/moss settles into crevices or peaks cleanly)
    ha_l = h_a.mean(dim=-1, keepdim=True)
    hb_l = h_b.mean(dim=-1, keepdim=True)
    if height_contrast > 0.0:
        weight = torch.sigmoid(((m + float(mask_bias) - 0.5) + (hb_l - ha_l) * float(height_contrast)) * (4.0 + 10.0 * float(height_contrast)))
    else:
        weight = (m + float(mask_bias)).clamp(0.0, 1.0)

    out_bc = (bc_a * (1.0 - weight) + bc_b * weight).clamp(0.0, 1.0)
    out_h = (h_a * (1.0 - weight) + h_b * weight).clamp(0.0, 1.0)
    out_r = (r_a * (1.0 - weight) + r_b * weight).clamp(0.0, 1.0)
    out_ao = (a_a * (1.0 - weight) + a_b * weight).clamp(0.0, 1.0)

    na_v = n_a * 2.0 - 1.0
    nb_v = n_b * 2.0 - 1.0
    out_n = ((F.normalize(na_v * (1.0 - weight) + nb_v * weight, dim=-1) + 1.0) * 0.5).clamp(0.0, 1.0)

    met = torch.full((b, h, w, 1), float(metallic), dtype=torch.float32, device=device)
    orm = torch.cat([out_ao.mean(dim=-1, keepdim=True), out_r.mean(dim=-1, keepdim=True), met], dim=-1).clamp(0.0, 1.0)
    return out_bc, out_n, out_h, out_r, out_ao, orm

"""Native Apple Silicon MLX runtime for Comfy-Org/Comfy-Tatami 5-map PBR estimation."""

from __future__ import annotations

import gc
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import comfy.latent_formats
import comfy.sd
import comfy.utils
import folder_paths
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
import torch.nn.functional as F
from mlx.utils import tree_unflatten

_TATAMI_HF_REPO = "Comfy-Org/Comfy-Tatami"

_MFLUX_BASE_REPOS: dict[int, str] = {
    8: "mflux-community/qwen-image-edit-2509-mflux-q8",
    6: "mflux-community/qwen-image-edit-2509-mflux-q6",
    4: "mflux-community/qwen-image-edit-2509-mflux-q4",
}

_MAP_SPECS: dict[str, tuple[str, str, str | None]] = {
    "basecolor": ("comfy_tatami_basecolor.safetensors", "albedo", "albedo"),
    "normal": ("comfy_tatami_normal.safetensors", "normals", "normals"),
    "height": ("comfy_tatami_height.safetensors", "depth", "depth"),
    "roughness": ("comfy_tatami_roughness.safetensors", "albedo", "grayscale"),
    "ao": ("comfy_tatami_ao.safetensors", "depth", "grayscale"),
}

_BRANCH_FILES: dict[str, tuple[str, str]] = {
    "albedo": ("marigold_v2_albedo_vae.safetensors", "marigold_v2_albedo_conditioning.safetensors"),
    "depth": ("marigold_v2_depth_log_stage2_vae.safetensors", "marigold_v2_depth_conditioning.safetensors"),
    "normals": ("marigold_v2_normals_vae.safetensors", "marigold_v2_normals_conditioning.safetensors"),
}

_KEY_REMAP = (
    (".attn.to_out.0", ".attn.attn_to_out.0"),
    (".img_mlp.net.0.proj", ".img_ff.mlp_in"),
    (".img_mlp.net.2", ".img_ff.mlp_out"),
    (".img_mod.1", ".img_mod_linear"),
    (".txt_mlp.net.0.proj", ".txt_ff.mlp_in"),
    (".txt_mlp.net.2", ".txt_ff.mlp_out"),
    (".txt_mod.1", ".txt_mod_linear"),
)


@dataclass
class _TatamiShapeConfig:
    height: int
    width: int


def _remap_qwen_key(key: str) -> str:
    if key.startswith("diffusion_model."):
        key = key[len("diffusion_model.") :]
    for old, new in _KEY_REMAP:
        if old in key:
            key = key.replace(old, new)
    return key


class _DynamicLoRALinear(nn.Module):
    """Wraps a frozen (possibly quantized) MLX Linear so Tatami LoRAs swap in <0.2s with zero base reload."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.lora_a: mx.array | None = None
        self.lora_b: mx.array | None = None
        self.scale: float = 1.0

    def set_lora(self, lora_a: mx.array | None, lora_b: mx.array | None, scale: float = 1.0) -> None:
        self.lora_a = lora_a
        self.lora_b = lora_b
        self.scale = scale

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        if self.lora_a is not None and self.lora_b is not None:
            delta = (x @ self.lora_a.T) @ self.lora_b.T
            if self.scale != 1.0:
                delta = delta * self.scale
            y = y + delta
        return y


def _wrap_transformer_linears(root: nn.Module) -> dict[str, _DynamicLoRALinear]:
    """Replace every Linear / QuantizedLinear in QwenTransformer with _DynamicLoRALinear and index by path."""
    registry: dict[str, _DynamicLoRALinear] = {}

    def _visit(module: Any, prefix: str) -> None:
        if isinstance(module, list):
            for idx, item in enumerate(module):
                path = f"{prefix}.{idx}" if prefix else str(idx)
                if isinstance(item, (nn.Linear, nn.QuantizedLinear)):
                    wrapper = _DynamicLoRALinear(item)
                    module[idx] = wrapper
                    registry[path] = wrapper
                else:
                    _visit(item, path)
            return

        if not isinstance(module, nn.Module):
            return

        for name, child in list(module.items()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, _DynamicLoRALinear):
                registry[path] = child
            elif isinstance(child, (nn.Linear, nn.QuantizedLinear)):
                wrapper = _DynamicLoRALinear(child)
                setattr(module, name, wrapper)
                registry[path] = wrapper
            elif isinstance(child, (nn.Module, list)):
                _visit(child, path)

    _visit(root, "")
    return registry


def _resolve_tatami_asset(folder_name: str, hf_subdir: str, filename: str) -> str:
    local_dir = Path(os.path.abspath(folder_paths.models_dir)) / folder_name
    local_path = local_dir / filename
    if local_path.exists():
        return str(local_path)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=_TATAMI_HF_REPO, filename=f"{hf_subdir}/{filename}")


def _load_qwen_transformer_mlx(q_bits: int | None) -> tuple[Any, dict[str, _DynamicLoRALinear]]:
    from mflux.models.qwen.model.qwen_transformer.qwen_transformer import QwenTransformer

    transformer = QwenTransformer()
    local_bf16 = Path(os.path.abspath(folder_paths.models_dir)) / "diffusion_models" / "qwen_image_edit_2509_bf16.safetensors"

    if local_bf16.exists():
        raw = mx.load(str(local_bf16))
        mapped = [(_remap_qwen_key(k), v.astype(mx.bfloat16)) for k, v in raw.items()]
        del raw
        transformer.update(tree_unflatten(mapped))
        del mapped
        if q_bits is not None:
            nn.quantize(transformer, bits=q_bits, group_size=64)
        mx.synchronize()
    else:
        from huggingface_hub import snapshot_download

        target_bits = q_bits if q_bits in _MFLUX_BASE_REPOS else 8
        repo_id = _MFLUX_BASE_REPOS[target_bits]
        snap_dir = snapshot_download(repo_id=repo_id, allow_patterns=["transformer/*.safetensors"])
        tf_dir = Path(snap_dir) / "transformer"
        merged: list[tuple[str, mx.array]] = []
        for shard in sorted(tf_dir.glob("*.safetensors")):
            part = mx.load(str(shard))
            for k, v in part.items():
                merged.append((k, v))
        nn.quantize(transformer, bits=target_bits, group_size=64)
        transformer.update(tree_unflatten(merged))
        del merged
        mx.synchronize()

    lora_targets = _wrap_transformer_linears(transformer)
    return transformer, lora_targets


def _apply_tatami_lora(lora_targets: dict[str, _DynamicLoRALinear], lora_path: str) -> None:
    for wrapper in lora_targets.values():
        wrapper.set_lora(None, None)

    weights = mx.load(lora_path)
    by_layer: dict[str, dict[str, mx.array]] = {}
    for k, v in weights.items():
        if ".lora_A." in k:
            layer = _remap_qwen_key(k.split(".lora_A.")[0])
            by_layer.setdefault(layer, {})["a"] = v.astype(mx.bfloat16)
        elif ".lora_B." in k:
            layer = _remap_qwen_key(k.split(".lora_B.")[0])
            by_layer.setdefault(layer, {})["b"] = v.astype(mx.bfloat16)
        elif ".alpha" in k:
            layer = _remap_qwen_key(k.rsplit(".alpha", 1)[0])
            by_layer.setdefault(layer, {})["alpha"] = v

    for layer, pair in by_layer.items():
        wrapper = lora_targets.get(layer)
        if wrapper is None or "a" not in pair or "b" not in pair:
            continue
        lora_a = pair["a"]
        lora_b = pair["b"]
        rank = int(lora_a.shape[0])
        scale = float(np.asarray(pair["alpha"]).item()) / rank if "alpha" in pair else 1.0
        wrapper.set_lora(lora_a, lora_b, scale=scale)


def _patchify_latent(z: torch.Tensor) -> tuple[mx.array, tuple[int, int, int, int, int]]:
    # z: (B, 16, 1, H_lat, W_lat) -> (B, (H_lat//2)*(W_lat//2), 64)
    bs, c, t, h, w = z.shape
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        z = F.pad(z, (0, pad_w, 0, pad_h), mode="replicate")
    padded_shape = tuple(z.shape)
    _, _, _, hp, wp = padded_shape
    x = z.reshape(bs, c, t, hp // 2, 2, wp // 2, 2).permute(0, 2, 3, 5, 1, 4, 6).reshape(bs, t * (hp // 2) * (wp // 2), c * 4)
    return mx.array(x.detach().cpu().to(torch.float32).numpy()).astype(mx.bfloat16), padded_shape


def _unpatchify_latent(tokens: mx.array, padded_shape: tuple[int, int, int, int, int], orig_h: int, orig_w: int) -> torch.Tensor:
    bs, c, t, hp, wp = padded_shape
    arr = np.asarray(tokens.astype(mx.float32), dtype=np.float32)
    z = torch.from_numpy(arr).reshape(bs, t, hp // 2, wp // 2, c, 2, 2).permute(0, 4, 1, 2, 5, 3, 6).reshape(bs, c, t, hp, wp)
    return z[:, :, :, :orig_h, :orig_w]


def _raised_cosine_window_1d(length: int, blend_fraction: float, device: torch.device) -> torch.Tensor:
    """Returns 1D weight in [0, 1]: 0 at edges (0 and length-1), 1 across interior."""
    bw = max(2, min(length // 2 - 1, int(round(length * blend_fraction))))
    w = torch.ones(length, dtype=torch.float32, device=device)
    ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, bw, dtype=torch.float32, device=device)))
    w[:bw] = ramp
    w[-bw:] = ramp.flip(0)
    return w


def make_seamless_separable(img: torch.Tensor, blend_fraction: float, is_normal: bool = False) -> torch.Tensor:
    """Separable 2-pass raised-cosine periodic blend across both X and Y borders."""
    x = img.to(torch.float32)
    if is_normal:
        x = x * 2.0 - 1.0
    _, h, w, _ = x.shape

    wx = _raised_cosine_window_1d(w, blend_fraction, x.device).view(1, 1, w, 1)
    rolled_x = torch.roll(x, shifts=w // 2, dims=2)
    x = x * wx + rolled_x * (1.0 - wx)

    wy = _raised_cosine_window_1d(h, blend_fraction, x.device).view(1, h, 1, 1)
    rolled_y = torch.roll(x, shifts=h // 2, dims=1)
    x = x * wy + rolled_y * (1.0 - wy)

    if is_normal:
        x = (F.normalize(x, dim=-1) + 1.0) * 0.5
    return x.clamp(0.0, 1.0)


def _postprocess_tatami_map(img: torch.Tensor, mode: str | None) -> torch.Tensor:
    img = img.to(torch.float32)
    if mode == "normals":
        return ((F.normalize(img * 2.0 - 1.0, dim=-1) + 1.0) * 0.5).clamp(0.0, 1.0)
    if mode == "albedo":
        return torch.where(
            img <= 0.0031308,
            img * 12.92,
            1.055 * img.clamp(min=0.0031308) ** (1.0 / 2.4) - 0.055,
        ).clamp(0.0, 1.0)
    if mode == "depth":
        d = img.mean(dim=-1, keepdim=True)
        lo = d.amin(dim=(1, 2, 3), keepdim=True)
        hi = d.amax(dim=(1, 2, 3), keepdim=True)
        return (((hi - d) / (hi - lo).clamp(min=1e-6)).repeat(1, 1, 1, 3)).clamp(0.0, 1.0)
    if mode == "grayscale":
        return img.mean(dim=-1, keepdim=True).repeat(1, 1, 1, 3).clamp(0.0, 1.0)
    return img.clamp(0.0, 1.0)


def run_tatami_pbr_mlx(
    image: torch.Tensor,
    q_bits: int | None,
    enabled_maps: list[str],
    cache: dict[tuple[str, str, int | None], Any],
    unload_after: bool,
    seamless_tiling: bool = False,
    tile_blend_fraction: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Run Comfy Tatami 5-map PBR estimation on Apple Silicon MLX using Qwen-Image-Edit-2509."""
    img = image.to(torch.float32)
    if img.ndim == 3:
        img = img.unsqueeze(0)
    orig_h, orig_w = int(img.shape[1]), int(img.shape[2])

    crop_y = 0
    crop_x = 0
    if seamless_tiling:
        # Ensure input wraps smoothly and pad circularly so VAE + transformer see periodic neighbors
        img_work = make_seamless_separable(img[:, :, :, :3], max(0.05, float(tile_blend_fraction)), is_normal=False)
        circ_y = max(32, min(orig_h // 2, ((orig_h // 4) // 16) * 16 or 32))
        circ_x = max(32, min(orig_w // 2, ((orig_w // 4) // 16) * 16 or 32))
        img_circ = F.pad(img_work.permute(0, 3, 1, 2), (circ_x, circ_x, circ_y, circ_y), mode="circular").permute(0, 2, 3, 1)
        crop_y = circ_y
        crop_x = circ_x
        cur_h, cur_w = int(img_circ.shape[1]), int(img_circ.shape[2])
        pad_h = (16 - (cur_h % 16)) % 16
        pad_w = (16 - (cur_w % 16)) % 16
        if pad_h or pad_w:
            img_padded = F.pad(img_circ.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h), mode="circular").permute(0, 2, 3, 1)
        else:
            img_padded = img_circ
    else:
        pad_h = (16 - (orig_h % 16)) % 16
        pad_w = (16 - (orig_w % 16)) % 16
        if pad_h or pad_w:
            img_padded = F.pad(img.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h), mode="replicate").permute(0, 2, 3, 1)
        else:
            img_padded = img
    h_pad, w_pad = int(img_padded.shape[1]), int(img_padded.shape[2])

    latent_fmt = comfy.latent_formats.Wan21()
    cache_key = ("tatami_qwen", "qwen_image_edit_2509", q_bits)
    if cache_key not in cache:
        cache.clear()
        gc.collect()
        mx.clear_cache()
        cache[cache_key] = _load_qwen_transformer_mlx(q_bits)

    transformer, lora_targets = cache[cache_key]
    shape_cfg = _TatamiShapeConfig(height=h_pad, width=w_pad)

    needed_branches = sorted({_MAP_SPECS[m][1] for m in enabled_maps})
    vaes: dict[str, comfy.sd.VAE] = {}
    branch_latents: dict[str, tuple[mx.array, tuple[int, int, int, int, int], int, int]] = {}
    branch_conds: dict[str, tuple[mx.array, mx.array]] = {}

    try:
        for branch in needed_branches:
            vae_file, cond_file = _BRANCH_FILES[branch]
            vae_path = _resolve_tatami_asset("vae", "vae", vae_file)
            cond_path = _resolve_tatami_asset("embeddings", "embeddings", cond_file)

            vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
            vaes[branch] = vae

            z_raw = vae.encode(img_padded[:, :, :, :3])
            if z_raw.ndim == 4:
                z_raw = z_raw.unsqueeze(2)
            z_in = latent_fmt.process_in(z_raw)
            lat_h, lat_w = int(z_in.shape[-2]), int(z_in.shape[-1])
            tokens_in, padded_shape = _patchify_latent(z_in)
            branch_latents[branch] = (tokens_in, padded_shape, lat_h, lat_w)

            cond_dict = mx.load(cond_path)
            cond_arr = next(iter(cond_dict.values())).astype(mx.bfloat16)
            if cond_arr.ndim == 2:
                cond_arr = cond_arr[None, :, :]
            if cond_arr.shape[0] != img_padded.shape[0]:
                cond_arr = mx.broadcast_to(cond_arr, (img_padded.shape[0], cond_arr.shape[1], cond_arr.shape[2]))
            mask_arr = mx.ones((cond_arr.shape[0], cond_arr.shape[1]), dtype=mx.int32)
            branch_conds[branch] = (cond_arr, mask_arr)

        results: dict[str, torch.Tensor] = {}
        blank = torch.zeros((img.shape[0], orig_h, orig_w, 3), dtype=torch.float32)

        for map_name in ("basecolor", "normal", "height", "roughness", "ao"):
            if map_name not in enabled_maps:
                results[map_name] = blank
                continue
            lora_file, branch, post_mode = _MAP_SPECS[map_name]
            lora_path = _resolve_tatami_asset("loras", "loras", lora_file)
            _apply_tatami_lora(lora_targets, lora_path)

            tokens_in, padded_shape, lat_h, lat_w = branch_latents[branch]
            cond_arr, mask_arr = branch_conds[branch]

            # Exact ComfyUI IMG_TO_IMG_VELOCITY 1-step Euler at sigma=0.5 -> 0.0: x_out = x_in - v
            v_pred = transformer(
                t=0.5,
                config=shape_cfg,
                hidden_states=tokens_in,
                encoder_hidden_states=cond_arr,
                encoder_hidden_states_mask=mask_arr,
            )
            tokens_out = tokens_in - v_pred
            z_out_norm = _unpatchify_latent(tokens_out, padded_shape, lat_h, lat_w)
            z_out = latent_fmt.process_out(z_out_norm)
            decoded = vaes[branch].decode(z_out)
            if decoded.ndim == 5:
                decoded = decoded[:, 0]
            decoded = decoded[:, crop_y : crop_y + orig_h, crop_x : crop_x + orig_w, :3]
            out_map = _postprocess_tatami_map(decoded, post_mode)
            if seamless_tiling:
                out_map = make_seamless_separable(
                    out_map,
                    blend_fraction=max(0.04, float(tile_blend_fraction) * 0.5),
                    is_normal=(post_mode == "normals"),
                )
            results[map_name] = out_map

        for wrapper in lora_targets.values():
            wrapper.set_lora(None, None)
        return results
    finally:
        vaes.clear()
        branch_latents.clear()
        branch_conds.clear()
        if unload_after:
            cache.clear()
            gc.collect()
            mx.clear_cache()
        else:
            mx.clear_cache()

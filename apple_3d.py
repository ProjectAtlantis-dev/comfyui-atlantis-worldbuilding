"""Apple ML Research 3D runtimes for ComfyUI on Apple Silicon:
- Apple SHARP (apple-aiml-research/ml-sharp, Apple AMLR research-only checkpoint): <1s single-photo to metric 3D Gaussian Splat scene on MPS.
- Apple FLiTo (apple-aiml-research/ml-flito, Apple AMLR research-only checkpoint): pure Apple Silicon MLX 1-step/4-step image-to-3D Gaussians (zero pytorch3d/open3d/lightning required).
"""

from __future__ import annotations

import gc
import math
import os
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

import comfy.ldm.trellis2.vae as trellis_vae
import comfy.model_management as mm
import comfy.utils
import folder_paths
import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mx_utils
import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import Types
from comfy_extras.nodes_gaussian_splat import File3DToSplat, SplatToFile3D

_SHARP_HF_REPO = "apple/Sharp"
_SHARP_FILENAME = "sharp_2572gikvuh.pt"

_FLITO_HF_REPO = "apple/FLiTo"
_FLITO_VARIANTS: dict[str, tuple[str, int]] = {
    "flito_1step (3s, 1-step MLX)": ("flito_1step.ckpt", 1),
    "flito_4step_dmdinit (8s, 4-step MLX)": ("flito_4step_dmdinit.ckpt", 4),
}

_SS_DEC_HF_REPO = "microsoft/TRELLIS-image-large"
_SS_DEC_HF_FILE = "ckpts/ss_dec_conv3d_16l8_fp16.safetensors"
_SS_DEC_LOCAL = "ss_dec_conv3d_16l8_fp16.safetensors"


def _resolve_worldbuilding_file(local_name: str, hf_repo: str, hf_filename: str) -> str:
    local_dir = Path(os.path.abspath(folder_paths.models_dir)) / "worldbuilding"
    local_path = local_dir / local_name
    if local_path.exists():
        return str(local_path)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=hf_repo, filename=hf_filename)


# ---------------------------------------------------------------------------
# 1. Apple SHARP (Single Photo -> Metric 3D Scene Gaussian Splat on MPS)
# ---------------------------------------------------------------------------


def run_apple_sharp_mps(
    image: torch.Tensor,
    focal_length_mm: float,
    cache: dict[str, Any],
    unload_after: bool,
) -> tuple[Types.SPLAT, Types.File3D]:
    """Run Apple SHARP single-image 3D scene Gaussian Splat prediction on Apple Silicon MPS."""
    from sharp.models import PredictorParams, create_predictor
    from sharp.utils.gaussians import save_ply, unproject_gaussians

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache_key = "apple_sharp_predictor"

    if cache_key not in cache:
        ckpt_path = _resolve_worldbuilding_file(_SHARP_FILENAME, _SHARP_HF_REPO, _SHARP_FILENAME)
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        predictor = create_predictor(PredictorParams())
        predictor.load_state_dict(state_dict)
        predictor.train(False)
        predictor.to(device)
        cache[cache_key] = predictor

    predictor = cache[cache_key]

    try:
        img_np = (image[0, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
        height, width = img_np.shape[:2]
        f_mm = float(focal_length_mm) if focal_length_mm > 0.0 else 30.0
        # Convert 35mm equivalent focal length to pixels
        f_px = f_mm * math.sqrt(float(width * width + height * height)) / math.sqrt(36.0 * 36.0 + 24.0 * 24.0)

        internal_shape = (1536, 1536)
        image_pt = torch.from_numpy(img_np.copy()).float().to(device).permute(2, 0, 1) / 255.0
        disparity_factor = torch.tensor([f_px / width], dtype=torch.float32, device=device)
        image_resized = F.interpolate(
            image_pt.unsqueeze(0),
            size=(internal_shape[1], internal_shape[0]),
            mode="bilinear",
            align_corners=True,
        )

        gaussians_ndc = predictor(image_resized, disparity_factor)
        intrinsics = torch.tensor(
            [
                [f_px, 0.0, width / 2.0, 0.0],
                [0.0, f_px, height / 2.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=device,
        )
        intrinsics_resized = intrinsics.clone()
        intrinsics_resized[0] *= internal_shape[0] / width
        intrinsics_resized[1] *= internal_shape[1] / height

        gaussians = unproject_gaussians(
            gaussians_ndc,
            torch.eye(4, dtype=torch.float32, device=device),
            intrinsics_resized,
            internal_shape,
        )

        # Serialize to standard 3DGS PLY and parse into native ComfyUI Types.SPLAT + File3D
        with tempfile.TemporaryDirectory() as tmpdir:
            ply_path = Path(tmpdir) / "sharp_scene.ply"
            save_ply(gaussians, f_px, (height, width), ply_path)
            ply_bytes = ply_path.read_bytes()

        file3d = Types.File3D(BytesIO(ply_bytes), file_format="ply")
        splat = File3DToSplat.execute(model_3d=file3d).args[0]
        return splat, file3d
    finally:
        if unload_after:
            cache.pop(cache_key, None)
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# 2. Apple FLiTo (Pure Apple Silicon MLX: 1-step / 4-step Image -> 3D Splat)
# ---------------------------------------------------------------------------


def _t2mx(t: torch.Tensor) -> mx.array:
    return mx.array(t.detach().cpu().float().numpy())


class _MLXPerceiverAttention(nn.Module):
    def __init__(self, dim_q: int, dim_kv: int, dim_qkv: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_qkv // num_heads
        self.layernorm_q = nn.LayerNorm(dim_q)
        self.layernorm_kv = nn.LayerNorm(dim_kv)
        self.linear_q = nn.Linear(dim_q, dim_qkv, bias=True)
        self.linear_kv = nn.Linear(dim_kv, dim_qkv * 2, bias=True)
        self.linear_out = nn.Linear(dim_qkv, dim_q, bias=True)
        self.rmsnorm_q = nn.RMSNorm(dim_qkv)
        self.rmsnorm_k = nn.RMSNorm(dim_qkv)

    def __call__(self, q: mx.array, kv: mx.array) -> mx.array:
        b, nq, _ = q.shape
        nk = kv.shape[1]
        q_proj = self.rmsnorm_q(self.linear_q(self.layernorm_q(q)))
        kv_proj = self.linear_kv(self.layernorm_kv(kv))
        k_proj, v_proj = mx.split(kv_proj, 2, axis=-1)
        k_proj = self.rmsnorm_k(k_proj)

        qh = q_proj.reshape(b, nq, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        kh = k_proj.reshape(b, nk, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        vh = v_proj.reshape(b, nk, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=self.head_dim ** -0.5)
        out = out.transpose(0, 2, 1, 3).reshape(b, nq, -1)
        return self.linear_out(out)


class _MLXSelfAttention(nn.Module):
    def __init__(self, dim: int, dim_qkv: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_qkv // num_heads
        self.linear_qkv = nn.Linear(dim, dim_qkv * 3, bias=True)
        self.linear_out = nn.Linear(dim_qkv, dim, bias=True)
        self.rmsnorm_q = nn.RMSNorm(dim_qkv)
        self.rmsnorm_k = nn.RMSNorm(dim_qkv)

    def __call__(self, x: mx.array) -> mx.array:
        b, n, _ = x.shape
        qkv = self.linear_qkv(x)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = self.rmsnorm_q(q).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.rmsnorm_k(k).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        return self.linear_out(out.transpose(0, 2, 1, 3).reshape(b, n, -1))


class _MLXTimmMlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class _MLXVoxelPerceiverBlock(nn.Module):
    def __init__(self, dim: int = 512, dim_qkv: int = 1024, num_heads: int = 8, num_sa: int = 2, mlp_ratio: int = 4):
        super().__init__()
        self.ca_layer = _MLXPerceiverAttention(dim, dim, dim_qkv, num_heads)
        self.ca_ln = nn.LayerNorm(dim)
        self.ca_mlp = _MLXTimmMlp(dim, dim * mlp_ratio)
        self.ln1_layers = [nn.LayerNorm(dim) for _ in range(num_sa)]
        self.sa_layers = [_MLXSelfAttention(dim, dim_qkv, num_heads) for _ in range(num_sa)]
        self.ln2_layers = [nn.LayerNorm(dim) for _ in range(num_sa)]
        self.mlp_layers = [_MLXTimmMlp(dim, dim * mlp_ratio) for _ in range(num_sa)]

    def __call__(self, latents: mx.array, tokens: mx.array) -> mx.array:
        latents = latents + self.ca_layer(latents, tokens)
        latents = latents + self.ca_mlp(self.ca_ln(latents))
        for ln1, sa, ln2, mlp in zip(self.ln1_layers, self.sa_layers, self.ln2_layers, self.mlp_layers):
            latents = latents + sa(ln1(latents))
            latents = latents + mlp(ln2(latents))
        return latents


class _MLXFinalLayer(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim_in)
        self.linear = nn.Linear(dim_in, dim_out, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(self.norm_final(x))


class _MLXSSLatentDecoder(nn.Module):
    """Pure-MLX port of LiTo's SSLatentDecoder (4-block Perceiver: (B, 8192, 32) -> (B, 8, 16, 16, 16))."""

    def __init__(self, res: int = 16, dim_latent: int = 32, dim: int = 512, dim_qkv: int = 1024, num_blocks: int = 4, dim_out: int = 8):
        super().__init__()
        self.res = res
        self.input_linear = nn.Linear(dim_latent, dim, bias=True)
        self.init_query = mx.zeros((res, res, res, dim), dtype=mx.float32)
        self.freq_bands = mx.zeros((128,), dtype=mx.float32)
        self.init_query_linear = nn.Linear(771, dim, bias=True)
        self.blocks = [_MLXVoxelPerceiverBlock(dim=dim, dim_qkv=dim_qkv, num_heads=8, num_sa=2, mlp_ratio=4) for _ in range(num_blocks)]
        self.final_layer = _MLXFinalLayer(dim, dim_out)

    def __call__(self, latent_tokens: mx.array) -> mx.array:
        b = latent_tokens.shape[0]
        r = self.res
        tokens = self.input_linear(latent_tokens)

        coords_1d = (mx.arange(r, dtype=mx.float32) + 0.5) * (2.0 / r) - 1.0
        zz, yy, xx = mx.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
        zyx = mx.stack([zz, yy, xx], axis=-1)  # (16, 16, 16, 3)

        # Fourier embed (include_input=True, 128 freq_bands) -> 3 + 3*128*2 = 771
        angles = zyx[..., None] * self.freq_bands.reshape(1, 1, 1, 1, -1)
        pos_enc = mx.concatenate([zyx, mx.sin(angles).reshape(r, r, r, -1), mx.cos(angles).reshape(r, r, r, -1)], axis=-1)
        pos_enc = pos_enc.astype(latent_tokens.dtype)

        latents = self.init_query.astype(latent_tokens.dtype) + self.init_query_linear(pos_enc)
        latents = mx.broadcast_to(latents[None], (b, r, r, r, latents.shape[-1])).reshape(b, r * r * r, -1)

        for blk in self.blocks:
            latents = blk(latents, tokens)
        out = self.final_layer(latents).reshape(b, r, r, r, -1)
        return out.transpose(0, 4, 1, 2, 3)  # (B, 8, 16, 16, 16)


def _build_voxel_attn_info_mlx(coords_np: np.ndarray, cell_width: float, shift: float) -> dict[str, Any]:
    """Pure-NumPy localized voxel bucketing matching plibs.ppoint.get_bijk_info for MLXGaussianDecoderXv."""
    shifted = coords_np + shift
    ijk = np.floor(shifted / cell_width).astype(np.int64)
    # Lexicographic sort by (i, j, k)
    ijk_min = ijk.min(axis=0)
    ijk_rel = ijk - ijk_min
    strides = np.array([1_000_000, 1_000, 1], dtype=np.int64)
    keys = (ijk_rel * strides).sum(axis=-1)

    forward_idxs = np.argsort(keys, kind="stable").astype(np.int32)
    backward_idxs = np.empty_like(forward_idxs)
    backward_idxs[forward_idxs] = np.arange(forward_idxs.shape[0], dtype=np.int32)

    sorted_keys = keys[forward_idxs]
    _, counts = np.unique(sorted_keys, return_counts=True)
    cu = np.zeros(counts.shape[0] + 1, dtype=np.int32)
    np.cumsum(counts, out=cu[1:])
    return {
        "forward_idxs": mx.array(forward_idxs),
        "backward_idxs": mx.array(backward_idxs),
        "cu_seq_lens": [mx.array(cu)],
        "max_seq_lens": [int(counts.max()) if counts.size else 0],
        "chunk_start_idxs": [0, int(coords_np.shape[0])],
    }


def _load_dinov2_mlx_weights(target_ph: int = 37, target_pw: int = 37) -> list[tuple[str, mx.array]]:
    """Load stock Meta DINOv2 ViT-L/14+reg weights via timm and convert directly to MLX SpatialDinov2 pairs."""
    import timm

    model = timm.create_model("vit_large_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0)
    sd = model.state_dict()

    # Prebake pos_embed to target_ph x target_pw (37x37 = 518px native!)
    pe = sd["pos_embed"]  # (1, 1370, 1024) or (1, 1369, 1024)
    if pe.shape[1] == 1 + target_ph * target_pw:
        pos_embed_baked = pe
    else:
        has_cls = (pe.shape[1] - 1) == int(round((pe.shape[1] - 1) ** 0.5)) ** 2
        if has_cls:
            cls_pe, patch_pe = pe[:, :1], pe[:, 1:]
        else:
            cls_pe = torch.zeros((1, 1, pe.shape[2]), dtype=pe.dtype)
            patch_pe = pe
        s = int(round(patch_pe.shape[1] ** 0.5))
        patch_pe = patch_pe.reshape(1, s, s, -1).permute(0, 3, 1, 2)
        patch_pe = F.interpolate(patch_pe.float(), size=(target_ph, target_pw), mode="bicubic", antialias=True).to(pe.dtype)
        patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, target_ph * target_pw, -1)
        pos_embed_baked = torch.cat([cls_pe, patch_pe], dim=1)

    pairs: list[tuple[str, mx.array]] = [
        ("dinov2_model.model.cls_token", _t2mx(sd["cls_token"])),
        ("dinov2_model.model.pos_embed", _t2mx(pos_embed_baked)),
        ("dinov2_model.model.patch_embed.proj.weight", _t2mx(sd["patch_embed.proj.weight"].permute(0, 2, 3, 1).contiguous())),
        ("dinov2_model.model.patch_embed.proj.bias", _t2mx(sd["patch_embed.proj.bias"])),
        ("dinov2_model.model.norm.weight", _t2mx(sd["norm.weight"])),
        ("dinov2_model.model.norm.bias", _t2mx(sd["norm.bias"])),
    ]
    if "reg_token" in sd:
        pairs.append(("dinov2_model.model.register_tokens", _t2mx(sd["reg_token"])))
    elif "register_tokens" in sd:
        pairs.append(("dinov2_model.model.register_tokens", _t2mx(sd["register_tokens"])))

    for i in range(24):
        p = f"blocks.{i}."
        mp = f"dinov2_model.model.blocks.{i}."
        pairs += [
            (mp + "norm1.weight", _t2mx(sd[p + "norm1.weight"])),
            (mp + "norm1.bias", _t2mx(sd[p + "norm1.bias"])),
            (mp + "attn.linear_qkv.weight", _t2mx(sd[p + "attn.qkv.weight"])),
            (mp + "attn.linear_qkv.bias", _t2mx(sd[p + "attn.qkv.bias"])),
            (mp + "attn.linear_out.weight", _t2mx(sd[p + "attn.proj.weight"])),
            (mp + "attn.linear_out.bias", _t2mx(sd[p + "attn.proj.bias"])),
            (mp + "ls1.gamma", _t2mx(sd[p + "ls1.gamma"])),
            (mp + "norm2.weight", _t2mx(sd[p + "norm2.weight"])),
            (mp + "norm2.bias", _t2mx(sd[p + "norm2.bias"])),
            (mp + "mlp.fc1.weight", _t2mx(sd[p + "mlp.fc1.weight"])),
            (mp + "mlp.fc1.bias", _t2mx(sd[p + "mlp.fc1.bias"])),
            (mp + "mlp.fc2.weight", _t2mx(sd[p + "mlp.fc2.weight"])),
            (mp + "mlp.fc2.bias", _t2mx(sd[p + "mlp.fc2.bias"])),
            (mp + "ls2.gamma", _t2mx(sd[p + "ls2.gamma"])),
        ]
    return pairs


def _build_flito_bundle_mlx(ckpt_name: str) -> dict[str, Any]:
    """Load FLiTo checkpoint into 100% pure Apple Silicon MLX modules + ComfyUI SparseStructureDecoder."""
    from lito.mlx.models.dit_imf import MultiHeadFullSelfDiffusionTransformer
    from lito.mlx.models.gaussian_decoder import (
        MLXGaussianDecoderXv,
        MLXOutputMLP,
        MLXSPointPerceiverEncoder,
        MLXSPointPerceiverEncoderBlock,
    )
    from lito.mlx.models.layers import FourierEmbed
    from lito.mlx.models.spatial_dino import MLXSpatialDinov2

    ckpt_path = _resolve_worldbuilding_file(ckpt_name, _FLITO_HF_REPO, ckpt_name)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]
    sd = ckpt["state_dict"]

    # 1. MLX SpatialDinov2 (518x518 -> 37x37 patches)
    dino = MLXSpatialDinov2(
        embed_dim=1024, patch_size=14, num_heads=16, num_blocks=24, num_register_tokens=4,
        target_ph=37, target_pw=37, dino_layer_idxs=[4, 11, 17, 23],
        dino_normalize_tokens=False, dino_normalize_concat_tokens=True,
        dino_use_cls=True, dino_use_registers=True,
        learnable_model_type="linear", learnable_in_channels=4, learnable_out_channels=1024,
        learnable_input_types=("rgb", "alpha"), learnable_add_layer_norm=False,
        learnable_model_first_transforms_rgb=False, learnable_add_joint_layernorm=False,
    )
    dino_pairs = _load_dinov2_mlx_weights(37, 37)
    dino_pairs.append(("learnable_model.weight", _t2mx(sd["patch_encoder.learnable_model.weight"].permute(0, 2, 3, 1).contiguous())))
    dino_pairs.append(("learnable_model.bias", _t2mx(sd["patch_encoder.learnable_model.bias"])))
    dino_pairs.append(("learnable_paddings", _t2mx(sd["patch_encoder.learnable_paddings"])))
    dino.load_weights(dino_pairs)

    # 2. MLX MultiHeadFullSelfDiffusionTransformer (velocity_estimator_ema)
    ve_cfg = hp["velocity_estimator_config"]["params"]
    dit = MultiHeadFullSelfDiffusionTransformer(
        num_latent=int(hp["num_latent"]),
        dim_latent=32,
        dim_hidden=int(ve_cfg["dim_hidden"]),
        dim_cond_token=int(ve_cfg["dim_cond_token"]),
        patch_size=int(ve_cfg["patch_size"]),
        num_time_start_tokens=int(ve_cfg["num_time_start_tokens"]),
        num_time_end_tokens=int(ve_cfg["num_time_end_tokens"]),
        num_time_delta_tokens=int(ve_cfg["num_time_delta_tokens"]),
        num_cfg_scale_tokens=int(ve_cfg.get("num_cfg_scale_tokens", 0)),
        num_cfg_start_time_tokens=int(ve_cfg.get("num_cfg_start_time_tokens", 0)),
        num_cfg_end_time_tokens=int(ve_cfg.get("num_cfg_end_time_tokens", 0)),
        use_adaln_time_start=bool(ve_cfg.get("use_adaln_time_start", False)),
        use_adaln_time_end=bool(ve_cfg.get("use_adaln_time_end", False)),
        use_adaln_time_delta=bool(ve_cfg.get("use_adaln_time_delta", False)),
        num_shared_blocks=int(ve_cfg["num_shared_blocks"]),
        num_modality_blocks=int(ve_cfg["num_modality_blocks"]),
        num_modalities=int(ve_cfg["num_modalities"]),
        num_self_heads=int(ve_cfg["num_self_heads"]),
        use_rmsnorm=bool(ve_cfg["use_rmsnorm"]),
        use_swiglu=bool(ve_cfg["use_swiglu"]),
        mlp_ratio=float(ve_cfg["mlp_ratio"]),
        norm_type=str(ve_cfg.get("norm_type", "rmsnorm")),
    )
    ve_prefix = "velocity_estimator_ema.module." if any(k.startswith("velocity_estimator_ema.module.") for k in sd) else "velocity_estimator."
    dit_pairs = []
    for k, v in sd.items():
        if not k.startswith(ve_prefix):
            continue
        nk = k[len(ve_prefix) :].replace(".mlp.0.", ".mlp_linear1.").replace(".mlp.2.", ".mlp_linear2.")
        dit_pairs.append((nk, _t2mx(v).astype(mx.bfloat16)))
    dit.load_weights(dit_pairs)

    # 3. MLX SSLatentDecoder (voxel_decoder)
    vox_dec = _MLXSSLatentDecoder(res=16, dim_latent=32, dim=512, dim_qkv=1024, num_blocks=4, dim_out=8)
    vox_prefix = "pretrained_tokenizer.voxel_decoder."
    vox_pairs = []
    for k, v in sd.items():
        if not k.startswith(vox_prefix):
            continue
        nk = k[len(vox_prefix) :]
        if nk.startswith("net.encoder.blocks."):
            nk = nk[len("net.encoder.") :]
            nk = nk.replace(".rmsnorm_q.scale", ".rmsnorm_q.weight").replace(".rmsnorm_k.scale", ".rmsnorm_k.weight")
        elif nk == "net.init_query":
            nk = "init_query"
        elif nk == "net.zyx_pos_encoder.freq_bands":
            nk = "freq_bands"
        elif nk.startswith("net.init_query_linear."):
            nk = nk[len("net.") :]
        vox_pairs.append((nk, _t2mx(v).astype(mx.bfloat16)))
    vox_dec.load_weights(vox_pairs)

    # 4. ComfyUI SparseStructureDecoder (16^3 x 8 -> 64^3 occupancy)
    ss_path = _resolve_worldbuilding_file(_SS_DEC_LOCAL, _SS_DEC_HF_REPO, _SS_DEC_HF_FILE)
    ss_dec = trellis_vae.SparseStructureDecoder(
        out_channels=1, latent_channels=8, num_res_blocks=2, channels=[512, 128, 32], num_res_blocks_middle=2
    )
    ss_sd = comfy.utils.load_torch_file(ss_path)
    ss_dec.load_state_dict(ss_sd, strict=True)
    ss_dec.train(False)
    ss_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ss_dec.to(device=ss_dev, dtype=torch.float32)

    # 5. MLX GaussianDecoderXv
    xyz_enc = FourierEmbed(dim_pos=3, include_input=False, min_freq_log2=0, max_freq_log2=12, num_freqs=32, log_sampling=True)
    point_linear = nn.Linear(195, 512, bias=True)
    point_mlp = MLXOutputMLP(num_layers=1, dim_in=512, dim_hidden=512, dim_out=512, mlp_type="swiglu", mlp_add_bias=False, contract=False)
    p_blocks = [
        MLXSPointPerceiverEncoderBlock(
            dim_latent=512, dim_token=32, dim_qkv=512, num_self_attn=2,
            num_self_heads=8, num_cross_heads=8, cross_attn_type="global",
            self_attn_type="localized_voxel", use_rmsnorm=True, mlp_ratio=4.0,
            mlp_type="swiglu", linear_in_attn_add_bias=True, mlp_add_bias=False, add_kv_linear=True,
        )
        for _ in range(6)
    ]
    gs_dec = MLXGaussianDecoderXv(
        xyz_encoding=xyz_enc,
        point_linear=point_linear,
        point_mlp=point_mlp,
        perceiver=MLXSPointPerceiverEncoder(blocks=p_blocks),
        gs_output_shape_mlp=MLXOutputMLP(num_layers=1, dim_in=512, dim_hidden=512, dim_out=640, mlp_type="swiglu", mlp_add_bias=False, contract=False),
        gs_output_color_mlp=MLXOutputMLP(num_layers=1, dim_in=512, dim_hidden=512, dim_out=3136, mlp_type="swiglu", mlp_add_bias=False, contract=False),
        gs_expansion_ratio=64,
        given_point_inputs=["xyz", "xyz_encoded"],
    )
    gs_prefix = "pretrained_tokenizer.gs_decoder."

    def _remap_gs_key(k: str) -> str | None:
        for seq_p in ("gs_output_shape_mlp", "gs_output_color_mlp", "point_mlp"):
            if k.startswith(seq_p + "."):
                rest = k[len(seq_p) + 1 :]
                idx_str, tail = rest.split(".", 1)
                idx = int(idx_str)
                if idx == 0:
                    return f"{seq_p}.norms.0.{tail}"
                if idx == 1:
                    return f"{seq_p}.mlps.0.{tail}"
                if idx == 2:
                    return f"{seq_p}.final_layer.{tail}"
                return None
        if k.startswith(("perceiver.", "point_linear.", "xyz_encoding.")):
            return k
        return None

    gs_pairs = []
    for k, v in sd.items():
        if not k.startswith(gs_prefix):
            continue
        nk = k[len(gs_prefix) :]
        if ".w12." in nk:
            pre, suf = nk.split(".w12.", 1)
            r1 = _remap_gs_key(f"{pre}.w1.{suf}")
            if r1 is None:
                continue
            r2 = r1.replace(".w1.", ".w2.")
            half = v.shape[0] // 2
            gs_pairs.append((r1, _t2mx(v[:half]).astype(mx.bfloat16)))
            gs_pairs.append((r2, _t2mx(v[half:]).astype(mx.bfloat16)))
        else:
            rm = _remap_gs_key(nk)
            if rm is not None:
                gs_pairs.append((rm, _t2mx(v).astype(mx.bfloat16)))
    gs_dec.load_weights(gs_pairs)

    del ckpt, sd
    gc.collect()
    mx.synchronize()

    return {
        "dino": dino,
        "dit": dit,
        "vox_dec": vox_dec,
        "ss_dec": ss_dec,
        "ss_dev": ss_dev,
        "gs_dec": gs_dec,
        "num_latent": int(hp["num_latent"]),
        "latent_mean": float(hp["latent_mean"]),
        "latent_std": float(hp["latent_std"]),
        "t_eps": float(hp.get("t_eps", 0.0)),
    }


def _prepare_flito_rgba(image: torch.Tensor, mask: torch.Tensor | None) -> tuple[mx.array, mx.array]:
    """Center-crop and resize foreground RGB + alpha to FLiTo's native 518x518."""
    rgb = image[0, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0)
    h, w, _ = rgb.shape
    if mask is not None:
        m = mask[0].detach().cpu().to(torch.float32)
        if m.ndim == 3:
            m = m.mean(dim=-1)
        if m.shape[0] != h or m.shape[1] != w:
            m = F.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        # ComfyUI LoadImage mask is inverted (1=transparent); accept standard foreground mask (1=fg)
        alpha = m.clamp(0.0, 1.0)
    else:
        # Auto foreground estimate if image has clean white/black uniform background
        corners = torch.stack([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]], dim=0)
        if corners.std(dim=0).max().item() < 0.05:
            bg = corners.mean(dim=0, keepdim=True).unsqueeze(0)
            dist = (rgb - bg).abs().max(dim=-1).values
            alpha = ((dist - 0.04) / 0.06).clamp(0.0, 1.0)
        else:
            alpha = torch.ones((h, w), dtype=torch.float32)

    # Pad to square on white background then resize to 518x518
    side = max(h, w)
    pad_t = (side - h) // 2
    pad_b = side - h - pad_t
    pad_l = (side - w) // 2
    pad_r = side - w - pad_l
    rgb_sq = F.pad(rgb.permute(2, 0, 1).unsqueeze(0), (pad_l, pad_r, pad_t, pad_b), mode="constant", value=1.0)
    alp_sq = F.pad(alpha.unsqueeze(0).unsqueeze(0), (pad_l, pad_r, pad_t, pad_b), mode="constant", value=0.0)

    rgb_518 = F.interpolate(rgb_sq, size=(518, 518), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    alp_518 = F.interpolate(alp_sq, size=(518, 518), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

    # Premultiplied RGB on black background in NCHW (1, 3, 518, 518) / (1, 1, 518, 518)
    premult = (rgb_518 * alp_518).numpy()
    alp_nchw = alp_518.numpy()
    return mx.array(premult, dtype=mx.float32), mx.array(alp_nchw, dtype=mx.float32)


def run_apple_flito_mlx(
    image: torch.Tensor,
    mask: torch.Tensor | None,
    variant: str,
    seed: int,
    occupancy_threshold: float,
    cache: dict[str, Any],
    unload_after: bool,
) -> tuple[Types.SPLAT, Types.File3D]:
    """Run Apple FLiTo 1-step/4-step image-to-3D Gaussian Splat generation in pure Apple Silicon MLX."""
    ckpt_name, num_steps = _FLITO_VARIANTS[variant]
    cache_key = f"apple_flito_mlx::{ckpt_name}"

    if cache_key not in cache:
        cache.clear()
        gc.collect()
        mx.clear_cache()
        cache[cache_key] = _build_flito_bundle_mlx(ckpt_name)

    b = cache[cache_key]
    try:
        # 1. Image conditioning via MLX SpatialDinov2 (518x518 RGBA)
        premult_rgb, alpha = _prepare_flito_rgba(image, mask)
        dino_out = b["dino"](premultiplied_rgb=premult_rgb, alpha=alpha)
        cond_tokens = dino_out["out_tokens"].astype(mx.bfloat16)  # (1, 1374, 5120)
        mx.synchronize()

        # 2. Mean-flow Euler latent sampling in MLX bfloat16
        mx.random.seed(int(seed) & 0xFFFFFFFF)
        x = mx.random.normal(shape=(1, b["num_latent"], 32), dtype=mx.float32)
        ts = mx.linspace(b["t_eps"], 1.0, num_steps + 1)
        cfg_1 = mx.full((1,), 1.0, dtype=mx.float32)
        cfg_0 = mx.full((1,), 0.0, dtype=mx.float32)

        for i in range(num_steps):
            t_start = mx.broadcast_to(ts[i], (1,))
            t_end = mx.broadcast_to(ts[i + 1], (1,))
            outs = b["dit"](
                tokens=x.astype(mx.bfloat16),
                t_start=t_start,
                t_end=t_end,
                cfg_scale=cfg_1,
                cfg_start_time=cfg_0,
                cfg_end_time=cfg_1,
                cond=cond_tokens,
                cond_drop_mask=None,
                modality_idxs=[0],
            )
            u = outs[0].astype(mx.float32)
            x = x + (t_end - t_start).reshape(1, 1, 1) * u
            mx.synchronize()

        latents = x * b["latent_std"] + b["latent_mean"]  # (1, 8192, 32)

        # 3. Voxel occupancy decoding: MLX SSLatentDecoder -> ComfyUI SparseStructureDecoder (64^3)
        ss_latent_mx = b["vox_dec"](latents.astype(mx.bfloat16)).astype(mx.float32)  # (1, 8, 16, 16, 16)
        mx.synchronize()
        ss_latent_pt = torch.from_numpy(np.asarray(ss_latent_mx, dtype=np.float32)).to(b["ss_dev"])
        occ_logits = b["ss_dec"](ss_latent_pt)  # (1, 1, 64, 64, 64)
        occ_mask = (torch.sigmoid(occ_logits)[0, 0] >= float(occupancy_threshold)).cpu()

        # Occupied voxel center coordinates in [-1, 1]^3 (matching LiTo's (x, y, z) permute(2,1,0))
        ijk = torch.nonzero(occ_mask.permute(2, 1, 0), as_tuple=False)
        if ijk.shape[0] == 0:
            # Fallback to top-2048 highest logits so we never crash on blank inputs
            flat = occ_logits[0, 0].permute(2, 1, 0).reshape(-1).cpu()
            top_idx = torch.topk(flat, k=min(2048, flat.numel())).indices
            ix = top_idx // (64 * 64)
            iy = (top_idx % (64 * 64)) // 64
            iz = top_idx % 64
            ijk = torch.stack([ix, iy, iz], dim=-1)

        cell_w = 2.0 / 64.0
        init_coords_np = ((ijk.float().numpy() + 0.5) * cell_w - 1.0).astype(np.float32)  # (M, 3)

        # 4. Localized voxel attention indexing + MLX GaussianDecoderXv
        vox_info_0 = _build_voxel_attn_info_mlx(init_coords_np, cell_width=0.25, shift=0.0)
        vox_info_1 = _build_voxel_attn_info_mlx(init_coords_np, cell_width=0.25, shift=0.125)
        voxel_infos = [[vox_info_0, vox_info_1] for _ in range(6)]

        latent_packed = latents.reshape(-1, 32).astype(mx.bfloat16)
        coords_mx = mx.array(init_coords_np).astype(mx.bfloat16)
        shape_mx, color_mx = b["gs_dec"](
            latent=latent_packed,
            init_query_coord=coords_mx,
            q_seq_lens=[int(init_coords_np.shape[0])],
            kv_seq_lens=[b["num_latent"]],
            voxel_infos_per_block=voxel_infos,
        )
        mx.synchronize()

        # 5. Decode 64 Gaussians per voxel into ComfyUI Types.SPLAT
        shape_pt = torch.from_numpy(np.asarray(shape_mx.astype(mx.float32), dtype=np.float32)).reshape(-1, 64, 10)
        color_pt = torch.from_numpy(np.asarray(color_mx.astype(mx.float32), dtype=np.float32)).reshape(-1, 64, 49)
        init_pt = torch.from_numpy(init_coords_np).unsqueeze(1)  # (M, 1, 3)

        xyz = (torch.sigmoid(shape_pt[..., 0:3]) * 2.0 - 1.0) * 0.05 + init_pt
        rot = F.normalize(shape_pt[..., 3:7], dim=-1)  # wxyz
        scale_raw = torch.sigmoid(shape_pt[..., 7:10]) * 0.01
        scale = torch.sqrt(scale_raw * scale_raw + 0.001 * 0.001)
        opacity = torch.sigmoid(color_pt[..., 0:1] + 0.1)
        sh = color_pt[..., 1:49].reshape(-1, 16, 3)

        # Filter out near-invisible Gaussians for cleaner/faster preview & mesh extraction
        n_total = xyz.shape[0] * 64
        pos_f = xyz.reshape(n_total, 3)
        scl_f = scale.reshape(n_total, 3)
        rot_f = rot.reshape(n_total, 4)
        opa_f = opacity.reshape(n_total, 1)
        keep = opa_f[:, 0] > 0.02
        if int(keep.sum().item()) > 128:
            pos_f = pos_f[keep]
            scl_f = scl_f[keep]
            rot_f = rot_f[keep]
            opa_f = opa_f[keep]
            sh = sh[keep]

        splat = Types.SPLAT(
            positions=pos_f.unsqueeze(0),
            scales=scl_f.unsqueeze(0),
            rotations=rot_f.unsqueeze(0),
            opacities=opa_f.unsqueeze(0),
            sh=sh.unsqueeze(0),
        )
        file3d = SplatToFile3D.execute(splat=splat, format="ply").args[0]
        return splat, file3d
    finally:
        if unload_after:
            cache.pop(cache_key, None)
            gc.collect()
            mx.clear_cache()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        else:
            mx.clear_cache()

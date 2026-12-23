"""Apple Silicon MPS ComfyUI integration for HairDeck (hyz317/HairDeck, Apache-2.0):

Generates game-ready 3D hair cards (per-card UVs + 16-bin ColorDiT vertex colors) and rigged spring-bone
physics chains (ChainDiT) from a single character portrait on Apple Silicon MPS using transformers DINOv3ViTModel
(zero CUDA extensions, zero Blender, zero torch.hub git clones), with optional automatic skull fitting onto
any character MESH in an assembled multi-node glTF 2.0 .glb.
"""

from __future__ import annotations

import gc
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import folder_paths
import numpy as np
import torch
import trimesh
from comfy_api.latest import Types
from PIL import Image

from .mesh_parts_vehicle import _extract_mesh_arrays, _pack_multipart_glb

_HAIRDECK_HF_REPO = "hyz317/HairDeck"
_HAIRDECK_FILES = [
    "ckpt/card_vae/model.safetensors",
    "ckpt/card_vae/latent_stats_head.json",
    "ckpt/card_vae/stats.json",
    "ckpt/image_model/model.safetensors",
    "ckpt/color_model/model.safetensors",
    "ckpt/chain_model/model.safetensors",
    "data/spring/chain_stats_head.json",
    "data/token_stats_head.json",
    "data/head_frame_train.npz",
]


def _ensure_hairdeck_assets() -> Path:
    """Ensure Apache-2.0 HairDeck checkpoints exist under models/worldbuilding/hairdeck/."""
    base = Path(os.path.abspath(folder_paths.models_dir)) / "worldbuilding" / "hairdeck"
    base.mkdir(parents=True, exist_ok=True)
    missing = [rel for rel in _HAIRDECK_FILES if not (base / rel).exists()]
    if missing:
        from huggingface_hub import hf_hub_download

        for rel in missing:
            hf_hub_download(repo_id=_HAIRDECK_HF_REPO, filename=rel, local_dir=str(base))

    dino_weights = base / "dinov3_vitl16" / "model.safetensors"
    if not dino_weights.exists():
        raise FileNotFoundError(
            f"HairDeck requires DINOv3 ViT-L/16 weights at {dino_weights} "
            "(facebook/dinov3-vitl16-pretrain-lvd1689m model.safetensors + config.json)."
        )
    return base


def _prepare_portrait_crop(
    image: torch.Tensor,
    foreground_mask: Optional[torch.Tensor],
    res: int,
    head_crop_top_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Composite portrait onto white background and crop cleanly to (res, res) matching HairDeck's crop_white input."""
    img_np = (image[0, :, :, :3].detach().cpu().to(torch.float32).clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    h, w = img_np.shape[:2]

    if foreground_mask is not None:
        m = foreground_mask.detach().cpu().to(torch.float32).clamp(0.0, 1.0)
        if m.ndim == 3:
            m = m[0]
        if m.shape[0] != h or m.shape[1] != w:
            m = torch.nn.functional.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        alpha = m.numpy()
    else:
        # Estimate foreground matte against near-white or near-uniform studio background if no mask provided
        bg_sample = np.median(np.concatenate([img_np[0, :], img_np[-1, :], img_np[:, 0], img_np[:, -1]], axis=0), axis=0)
        dist = np.linalg.norm(img_np.astype(np.float32) - bg_sample[None, None, :], axis=-1)
        alpha = np.clip((dist - 14.0) / 18.0, 0.0, 1.0).astype(np.float32)
        if float(alpha.mean()) < 0.05 or float(alpha.mean()) > 0.98:
            alpha = np.ones((h, w), dtype=np.float32)

    # Composite onto crisp white background
    white_comp = np.clip(
        np.round(img_np.astype(np.float32) * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None])),
        0,
        255,
    ).astype(np.uint8)

    ys, xs = np.where(alpha > 0.15)
    if len(ys) > 32:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        # Optional top-portrait crop when user feeds a full-body character render
        top_frac = float(np.clip(head_crop_top_fraction, 0.20, 1.0))
        if top_frac < 0.99:
            y1 = max(y0 + 16, int(round(y0 + (y1 - y0) * top_frac)))
        bw, bh = x1 - x0, y1 - y0
        side = int(round(max(bw, bh) * 1.18))
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        sx0 = int(round(cx - side * 0.5))
        sy0 = int(round(cy - side * 0.5))
        canvas = np.full((side, side, 3), 255, dtype=np.uint8)
        m_canvas = np.zeros((side, side), dtype=np.uint8)

        src_x0 = max(0, sx0)
        src_y0 = max(0, sy0)
        src_x1 = min(w, sx0 + side)
        src_y1 = min(h, sy0 + side)
        dst_x0 = src_x0 - sx0
        dst_y0 = src_y0 - sy0
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)

        if src_x1 > src_x0 and src_y1 > src_y0:
            canvas[dst_y0:dst_y1, dst_x0:dst_x1] = white_comp[src_y0:src_y1, src_x0:src_x1]
            m_canvas[dst_y0:dst_y1, dst_x0:dst_x1] = (alpha[src_y0:src_y1, src_x0:src_x1] > 0.5).astype(np.uint8) * 255
    else:
        side = max(h, w)
        canvas = np.full((side, side, 3), 255, dtype=np.uint8)
        m_canvas = np.full((side, side), 255, dtype=np.uint8)
        py, px = (side - h) // 2, (side - w) // 2
        canvas[py : py + h, px : px + w] = white_comp

    pil_crop = Image.fromarray(canvas, mode="RGB").resize((res, res), Image.Resampling.LANCZOS)
    pil_matte = Image.fromarray(m_canvas, mode="L").resize((res, res), Image.Resampling.NEAREST)

    crop_np = np.asarray(pil_crop, dtype=np.uint8)
    matte_np = np.asarray(pil_matte, dtype=np.uint8) > 127

    # Estimate fallback mean hair color from upper portion of foreground pixels
    upper_fg = matte_np.copy()
    upper_fg[int(res * 0.55) :, :] = False
    if np.count_nonzero(upper_fg) > 32:
        mean_rgb = crop_np[upper_fg].mean(axis=0) / 255.0
    else:
        mean_rgb = np.array([0.28, 0.22, 0.18], dtype=np.float32)

    img_t = torch.from_numpy(crop_np.copy()).permute(2, 0, 1).unsqueeze(0)  # (1, 3, res, res) uint8
    matte_t = torch.from_numpy(matte_np.copy()).unsqueeze(0)                # (1, res, res) bool
    return img_t, matte_t, mean_rgb.astype(np.float32)


def _compute_head_snap_transform(
    char_verts: np.ndarray,
    head_proxy_mesh: trimesh.Trimesh,
    hair_scale_mult: float,
    hair_y_offset: float,
) -> tuple[float, np.ndarray]:
    """Compute uniform scale and translation mapping HairDeck's canonical head_proxy onto a character MESH's head."""
    lo, hi = char_verts.min(axis=0), char_verts.max(axis=0)
    char_h = max(float(hi[1] - lo[1]), 1e-4)

    # Top 13.5% of a standing T-pose/A-pose character corresponds to the cranium/head
    head_verts = char_verts[char_verts[:, 1] >= (hi[1] - 0.135 * char_h)]
    if len(head_verts) < 16:
        head_verts = char_verts[char_verts[:, 1] >= (hi[1] - 0.20 * char_h)]
    h_lo, h_hi = head_verts.min(axis=0), head_verts.max(axis=0)
    target_head_center = 0.5 * (h_lo + h_hi)
    target_head_h = max(float(h_hi[1] - h_lo[1]), 0.08 * char_h)
    target_head_w = max(float(h_hi[0] - h_lo[0]), 0.06 * char_h)

    proxy_v = np.asarray(head_proxy_mesh.vertices, dtype=np.float32)
    p_lo, p_hi = proxy_v.min(axis=0), proxy_v.max(axis=0)
    proxy_center = 0.5 * (p_lo + p_hi)
    proxy_h = max(float(p_hi[1] - p_lo[1]), 1e-4)
    proxy_w = max(float(p_hi[0] - p_lo[0]), 1e-4)

    scale = 0.5 * ((target_head_h / proxy_h) + (target_head_w / proxy_w)) * float(hair_scale_mult)
    shift = target_head_center - proxy_center * scale
    shift[1] += float(hair_y_offset) * target_head_h
    return float(scale), shift.astype(np.float32)


def _trimesh_to_comfy_mesh(m: trimesh.Trimesh) -> Types.MESH:
    """Convert a HairDeck trimesh (with UVs + vertex colors) into a ComfyUI Types.MESH."""
    v = np.asarray(m.vertices, dtype=np.float32)
    f = np.asarray(m.faces, dtype=np.int64)
    n = np.asarray(m.vertex_normals, dtype=np.float32)
    uv = None
    if hasattr(m.visual, "uv") and m.visual.uv is not None:
        uv = np.asarray(m.visual.uv, dtype=np.float32)

    vcols = None
    if hasattr(m.visual, "vertex_attributes") and "color" in m.visual.vertex_attributes:
        c = np.asarray(m.visual.vertex_attributes["color"], dtype=np.float32)
        if c.max() > 1.0:
            c = c / 255.0
        vcols = c[:, :3].astype(np.float32)
    elif hasattr(m.visual, "vertex_colors") and m.visual.vertex_colors is not None:
        c = np.asarray(m.visual.vertex_colors, dtype=np.float32) / 255.0
        vcols = c[:, :3].astype(np.float32)

    return Types.MESH(
        torch.from_numpy(v)[None],
        torch.from_numpy(f)[None],
        normals=torch.from_numpy(n)[None],
        uvs=torch.from_numpy(uv)[None] if uv is not None else None,
        vertex_colors=torch.from_numpy(vcols)[None] if vcols is not None else None,
    )


def _pack_character_with_hair_glb(
    char_mesh: Types.MESH,
    hair_trimesh_obj: trimesh.Trimesh,
    chains_trimesh_obj: Optional[trimesh.Trimesh],
) -> bytes:
    """Pack character body (preserving original PBR textures/UVs) + snapped HairDeck hair cards into ONE multi-node .glb."""
    char_data = _extract_mesh_arrays(char_mesh)
    sc = trimesh.Scene()

    # Build character trimesh with original textures/UVs preserved
    c_verts = char_data["verts"]
    c_faces = char_data["faces"]
    c_uvs = char_data["uvs"]
    c_tex_img = Image.open(BytesIO(char_data["base_tex_png"])) if char_data.get("base_tex_png") else None
    if c_uvs is not None and c_tex_img is not None:
        mat = trimesh.visual.material.PBRMaterial(
            name="CharacterMaterial", baseColorTexture=c_tex_img, metallicFactor=0.0, roughnessFactor=0.8, doubleSided=True
        )
        char_tm = trimesh.Trimesh(c_verts, c_faces, process=False, visual=trimesh.visual.TextureVisuals(uv=c_uvs, material=mat))
    elif char_data.get("colors") is not None:
        c_u8 = np.clip(np.round(char_data["colors"] * 255.0), 0, 255).astype(np.uint8)
        c_rgba = np.concatenate([c_u8, np.full((len(c_u8), 1), 255, dtype=np.uint8)], axis=-1)
        char_tm = trimesh.Trimesh(c_verts, c_faces, process=False, vertex_colors=c_rgba)
    else:
        char_tm = trimesh.Trimesh(c_verts, c_faces, process=False)

    sc.add_geometry(char_tm, node_name="CharacterBody", geom_name="CharacterBody")
    sc.add_geometry(hair_trimesh_obj, node_name="HairCards", geom_name="HairCards")
    if chains_trimesh_obj is not None:
        sc.add_geometry(chains_trimesh_obj, node_name="SpringChains", geom_name="SpringChains")
    return sc.export(file_type="glb")


def run_hairdeck_image_to_hair_glb(
    image: torch.Tensor,
    foreground_mask: Optional[torch.Tensor],
    character_mesh: Optional[Types.MESH],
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
    cache: dict[str, Any],
    unload_after: bool,
) -> tuple[Types.File3D, Types.MESH, str, str, int]:
    """Run Apache-2.0 HairDeck on Apple Silicon MPS -> colored UV-mapped 3D hair cards + spring-bone chains."""
    from .vendor_hairdeck import dev as hd_dev
    from .vendor_hairdeck.cards.tokens import LatentDecoder, clean_tokens, sign_token_normals, tokens_to_cards
    from .vendor_hairdeck.infer.glb import chain_trimesh, hair_trimesh, head_trimesh
    from .vendor_hairdeck.models.colormodel import lab_to_srgb, load_color_dit
    from .vendor_hairdeck.models.imgmodel import DinoEncoder, load_img_dit
    from .vendor_hairdeck.sampling.flow import fm_sample
    from .vendor_hairdeck.spring.chaindit import chain_stats, decode as decode_chains, load_chain_dit

    base = _ensure_hairdeck_assets()
    device = hd_dev.select("favour")
    cache_key = "atlantis_hairdeck_mps"

    if cache_key not in cache:
        img_dit, tok, img_args = load_img_dit(str(base / "ckpt" / "image_model" / "model.safetensors"), device=device)
        res = int(getattr(img_args, "res", 448))
        dino = DinoEncoder(
            name=str(getattr(img_args, "dino", "vitl16")),
            res=res,
            repo=str(base / "dinov3_vitl16"),
        ).to(device)
        vae_dec = LatentDecoder(str(base / "ckpt" / "card_vae"), device=device)
        color_dit, _ = load_color_dit(str(base / "ckpt" / "color_model" / "model.safetensors"), tok.dim, device=device)
        chain_dit, chain_args, chain_dim = load_chain_dit(str(base / "ckpt" / "chain_model" / "model.safetensors"), device=device)
        c_stats = chain_stats()

        cache[cache_key] = {
            "img_dit": img_dit,
            "tok": tok,
            "img_args": img_args,
            "res": res,
            "dino": dino,
            "vae_dec": vae_dec,
            "color_dit": color_dit,
            "chain_dit": chain_dit,
            "chain_args": chain_args,
            "chain_dim": chain_dim,
            "chain_stats": c_stats,
            "device": device,
        }

    b = cache[cache_key]
    try:
        img_u8, matte_bool, fallback_rgb = _prepare_portrait_crop(
            image=image,
            foreground_mask=foreground_mask,
            res=b["res"],
            head_crop_top_fraction=head_crop_top_fraction,
        )
        img_dev = img_u8.to(device)
        matte_dev = matte_bool.to(device)

        # 1. DINOv3 ViT-L/16 visual tokens
        dino_tok = b["dino"](img_dev)

        # 2. Sample hair card tokens via ImgSetDiT (Euler CFG)
        n_card_slots = int(getattr(b["img_args"], "nmax", 192))
        gen = hd_dev.generator(device, seed=int(seed))
        with hd_dev.amp(device):
            ctx_img = b["img_dit"].encode_cond(dino_tok)
            raw_tokens = fm_sample(
                b["img_dit"],
                ctx_img,
                n_tokens=n_card_slots,
                token_dim=b["tok"].dim,
                steps=max(5, int(steps)),
                cfg=float(cfg_scale),
                generator=gen,
            )

        # 3. Clean tokens + decode cards via CardVAE
        cleaned = sign_token_normals(b["tok"], clean_tokens(b["tok"], raw_tokens))
        cards = tokens_to_cards(b["tok"], cleaned, b["vae_dec"])[0]
        if not cards:
            raise RuntimeError("HairDeck produced zero hair cards; try a different seed or adjust head_crop_top_fraction.")

        # 4. Predict 16-bin CIELAB per-card colors via ColorDiT
        card_srgb = None
        if predict_colors:
            with hd_dev.amp(device):
                ctx_col = b["color_dit"].encode_ctx(dino_tok, img_dev.float(), matte_dev)
                lab_all = b["color_dit"](cleaned, ctx_col)[0].detach().cpu().float().numpy()
            ex_mask = (cleaned[0, :, b["tok"].groups["exist"]][:, 0] > 0).detach().cpu().numpy()
            lab_cards = lab_all[ex_mask]
            card_srgb = np.clip(lab_to_srgb(lab_cards), 0.0, 1.0).astype(np.float32)

        # 5. Predict spring-bone physics chains via ChainDiT
        chains: list[dict[str, Any]] = []
        if predict_spring_bones:
            n_chain_slots = int(b["chain_args"].get("nmax", 48))
            gen_ch = hd_dev.generator(device, seed=int(seed) + 1)
            with hd_dev.amp(device):
                ctx_ch = b["chain_dit"].encode_cond(cleaned)
                ch_tok = fm_sample(
                    b["chain_dit"],
                    ctx_ch,
                    n_tokens=n_chain_slots,
                    token_dim=b["chain_dim"],
                    steps=max(5, int(steps)),
                    cfg=float(cfg_scale),
                    generator=gen_ch,
                )
            chains = decode_chains(ch_tok[0].detach().cpu().float().numpy(), b["chain_stats"])

        hd_dev.sync(device)

        # 6. Build hair card mesh + optional head proxy / spring-bone tubes + optional character skull snap
        hair_tm = hair_trimesh(cards, fallback_rgb, card_srgb=card_srgb)
        if hair_tm is None:
            raise RuntimeError("HairDeck card meshing produced empty geometry.")

        proxy_tm = head_trimesh()

        if character_mesh is not None:
            char_data = _extract_mesh_arrays(character_mesh)
            snap_scale, snap_shift = _compute_head_snap_transform(
                char_data["verts"], proxy_tm, hair_scale_mult=hair_scale_mult, hair_y_offset=hair_y_offset
            )
            hair_tm.apply_scale(snap_scale)
            hair_tm.apply_translation(snap_shift)
            for c in chains:
                c["path"] = (np.asarray(c["path"], dtype=np.float32) * snap_scale + snap_shift[None, :]).tolist()
                c["joints"] = (np.asarray(c["joints"], dtype=np.float32) * snap_scale + snap_shift[None, :]).tolist()
            chains_tm = chain_trimesh(chains, radius=max(0.0015, 0.0022 * snap_scale)) if (chains and include_spring_tubes_in_glb) else None
            glb_bytes = _pack_character_with_hair_glb(character_mesh, hair_tm, chains_tm)
        else:
            chains_tm = chain_trimesh(chains) if (chains and include_spring_tubes_in_glb) else None
            sc = trimesh.Scene()
            sc.add_geometry(hair_tm, node_name="hair_cards", geom_name="hair_cards")
            if include_head_proxy:
                sc.add_geometry(proxy_tm, node_name="head_proxy", geom_name="head_proxy")
            if chains_tm is not None:
                sc.add_geometry(chains_tm, node_name="spring_chains", geom_name="spring_chains")
            glb_bytes = sc.export(file_type="glb")

        saved_path = ""
        if save_glb:
            out_dir = folder_paths.get_output_directory()
            full_folder, base_name, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
            os.makedirs(full_folder, exist_ok=True)
            saved_path = os.path.join(full_folder, f"{base_name}_{counter:05d}.glb")
            with open(saved_path, "wb") as f:
                f.write(glb_bytes)

        hair_comfy_mesh = _trimesh_to_comfy_mesh(hair_tm)
        chains_payload = {
            "n_cards": len(cards),
            "n_spring_chains": len(chains),
            "attached_to_character": character_mesh is not None,
            "chains": chains,
        }
        return (
            Types.File3D(BytesIO(glb_bytes), file_format="glb"),
            hair_comfy_mesh,
            saved_path,
            json.dumps(chains_payload, indent=2),
            len(cards),
        )
    finally:
        if unload_after:
            cache.pop(cache_key, None)
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

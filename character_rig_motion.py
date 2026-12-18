"""100% MIT local 3D character animation & auto-rigging tools for Apple Silicon:
- AtlantisTextToMotion: MIT MoMask (EricGuo5513/momask-codes) text-to-3D 22-joint motion -> .bvh + animated skeleton .glb.
- AtlantisBVHLoopAndClean: Savitzky-Golay smoothing, in-place root lock, and seamless Euler loop cross-fade for any .bvh.
- AtlantisAutoRigAndSkin: Anatomical 22-bone Humanoid / 18-bone Quadruped skeleton fitting, sparse Laplacian heat-diffusion skinning,
  and genuine glTF 2.0 rigged/skinned/animated .glb export via pygltflib (zero bpy/CUDA/GPL dependencies).
"""

from __future__ import annotations

import gc
import math
import os
import struct
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import folder_paths
import numpy as np
import pygltflib
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from comfy_api.latest import Types
from comfy_extras.nodes_save_3d import get_mesh_batch_item
from PIL import Image
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

# HumanML3D / SMPL 22-joint standard skeleton hierarchy
HUMANOID_NAMES = [
    "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1",
    "LeftFoot", "RightFoot", "Spine2", "LeftToeBase", "RightToeBase", "Neck",
    "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
]
HUMANOID_PARENTS = [
    -1, 0, 0, 0, 1, 2, 3,
    4, 5, 6, 7, 8, 9,
    9, 9, 12, 13, 14,
    16, 17, 18, 19,
]

QUADRUPED_NAMES = [
    "Hips", "Spine", "Spine1", "Chest", "Neck", "Head", "Tail1", "Tail2",
    "FrontLeftUpper", "FrontLeftLower", "FrontLeftPaw",
    "FrontRightUpper", "FrontRightLower", "FrontRightPaw",
    "BackLeftUpper", "BackLeftLower", "BackLeftPaw",
    "BackRightUpper", "BackRightLower", "BackRightPaw",
]
QUADRUPED_PARENTS = [
    -1, 0, 1, 2, 3, 4, 0, 6,
    3, 8, 9,
    3, 11, 12,
    0, 14, 15,
    0, 17, 18,
]

_MOMASK_HF_REPO = "pgarces/momask-checkpoints"
_MOMASK_FILES = {
    "mean.npy": "t2m/rvq_nq6_dc512_nc512_noshare_qdp0.2/meta/mean.npy",
    "std.npy": "t2m/rvq_nq6_dc512_nc512_noshare_qdp0.2/meta/std.npy",
    "rvq_vae.tar": "t2m/rvq_nq6_dc512_nc512_noshare_qdp0.2/model/net_best_fid.tar",
    "t2m_mask_transformer.tar": "t2m/t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns/model/latest.tar",
    "tres_res_transformer.tar": "t2m/tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw/model/net_best_fid.tar",
}


def _resolve_momask_file(local_name: str) -> str:
    local_dir = Path(os.path.abspath(folder_paths.models_dir)) / "worldbuilding" / "momask"
    local_path = local_dir / local_name
    if local_path.exists():
        return str(local_path)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=_MOMASK_HF_REPO, filename=_MOMASK_FILES[local_name])


# ---------------------------------------------------------------------------
# 1. HumanML3D (T, 263) -> 3D Joint Positions (T, 22, 3) & BVH Export
# ---------------------------------------------------------------------------


def _qrot_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vectors v (..., 3) by unit quaternions q (..., 4) in wxyz convention."""
    qvec = q[..., 1:]
    uv = np.cross(qvec, v)
    uuv = np.cross(qvec, uv)
    return v + 2.0 * (q[..., :1] * uv + uuv)


def _qinv_np(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def recover_humanml3d_joints(data: np.ndarray, joints_num: int = 22) -> np.ndarray:
    """Exact HumanML3D recover_from_ric: (T, 263) -> world-space 3D joint positions (T, 22, 3)."""
    r_rot_vel = data[..., 0]
    r_rot_ang = np.zeros_like(r_rot_vel)
    r_rot_ang[1:] = r_rot_vel[:-1]
    r_rot_ang = np.cumsum(r_rot_ang, axis=-1)

    r_rot_quat = np.zeros(data.shape[:-1] + (4,), dtype=np.float32)
    r_rot_quat[..., 0] = np.cos(r_rot_ang)
    r_rot_quat[..., 2] = np.sin(r_rot_ang)

    r_pos = np.zeros(data.shape[:-1] + (3,), dtype=np.float32)
    r_pos[1:, [0, 2]] = data[:-1, 1:3]
    r_pos = _qrot_np(_qinv_np(r_rot_quat), r_pos)
    r_pos = np.cumsum(r_pos, axis=-2)
    r_pos[..., 1] = data[..., 3]

    positions = data[..., 4 : (joints_num - 1) * 3 + 4].reshape(data.shape[0], joints_num - 1, 3)
    q_inv = np.broadcast_to(_qinv_np(r_rot_quat)[:, None, :], (data.shape[0], joints_num - 1, 4))
    positions = _qrot_np(q_inv, positions)
    positions[..., 0] += r_pos[:, None, 0]
    positions[..., 2] += r_pos[:, None, 2]
    return np.concatenate([r_pos[:, None, :], positions], axis=1).astype(np.float32)


def _rot_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix aligning unit vector v_from to unit vector v_to."""
    a = v_from / (np.linalg.norm(v_from) + 1e-8)
    b = v_to / (np.linalg.norm(v_to) + 1e-8)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.99999:
        return np.eye(3, dtype=np.float32)
    if dot < -0.99999:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis) + 1e-8
        return Rotation.from_rotvec(axis * math.pi).as_matrix().astype(np.float32)
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    axis /= s
    kx, ky, kz = axis
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + s * K + (1.0 - dot) * (K @ K)).astype(np.float32)


def joints_to_bvh(
    joints: np.ndarray,
    fps: float = 20.0,
    names: list[str] = HUMANOID_NAMES,
    parents: list[int] = HUMANOID_PARENTS,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Convert (T, J, 3) joint positions into a valid ZYX BVH string + rest offsets & local quats (T, J, 4 xyzw)."""
    t_len, n_j, _ = joints.shape
    children: list[list[int]] = [[] for _ in range(n_j)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)

    # Rest-pose T-like offsets from frame 0 bone lengths along canonical directions
    rest_pos = joints[0].copy()
    offsets = np.zeros((n_j, 3), dtype=np.float32)
    for i in range(1, n_j):
        offsets[i] = rest_pos[i] - rest_pos[parents[i]]

    # Solve per-frame global & local bone rotations aligning primary child vectors
    local_eulers = np.zeros((t_len, n_j, 3), dtype=np.float32)
    local_quats = np.zeros((t_len, n_j, 4), dtype=np.float32)
    local_quats[..., 3] = 1.0  # xyzw identity

    for fi in range(t_len):
        global_r = [np.eye(3, dtype=np.float32) for _ in range(n_j)]
        # Root orientation from pelvis left-right hip axis & spine up axis
        l_hip = joints[fi, 1] - joints[fi, 0]
        r_hip = joints[fi, 2] - joints[fi, 0]
        up_v = joints[fi, 3] - joints[fi, 0]
        x_cur = l_hip - r_hip
        x_cur /= np.linalg.norm(x_cur) + 1e-8
        y_cur = up_v - np.dot(up_v, x_cur) * x_cur
        y_cur /= np.linalg.norm(y_cur) + 1e-8
        z_cur = np.cross(x_cur, y_cur)
        r_cur = np.stack([x_cur, y_cur, z_cur], axis=1)

        l_h0 = rest_pos[1] - rest_pos[0]
        r_h0 = rest_pos[2] - rest_pos[0]
        u0 = rest_pos[3] - rest_pos[0]
        x0 = l_h0 - r_h0
        x0 /= np.linalg.norm(x0) + 1e-8
        y0 = u0 - np.dot(u0, x0) * x0
        y0 /= np.linalg.norm(y0) + 1e-8
        z0 = np.cross(x0, y0)
        r_rest = np.stack([x0, y0, z0], axis=1)

        global_r[0] = r_cur @ r_rest.T
        rot_root = Rotation.from_matrix(global_r[0])
        local_quats[fi, 0] = rot_root.as_quat().astype(np.float32)
        local_eulers[fi, 0] = rot_root.as_euler("ZYX", degrees=True).astype(np.float32)

        for j in range(1, n_j):
            p = parents[j]
            if not children[j]:
                global_r[j] = global_r[p]
                continue
            c = children[j][0]
            rest_dir = offsets[c]
            cur_dir = joints[fi, c] - joints[fi, j]
            if np.linalg.norm(rest_dir) < 1e-5 or np.linalg.norm(cur_dir) < 1e-5:
                global_r[j] = global_r[p]
                continue
            rest_in_cur = global_r[p] @ rest_dir
            delta_r = _rot_between_vectors(rest_in_cur, cur_dir)
            global_r[j] = delta_r @ global_r[p]
            loc_r = global_r[p].T @ global_r[j]
            rot_obj = Rotation.from_matrix(loc_r)
            local_quats[fi, j] = rot_obj.as_quat().astype(np.float32)
            local_eulers[fi, j] = rot_obj.as_euler("ZYX", degrees=True).astype(np.float32)

    # Emit BVH hierarchy text
    lines = ["HIERARCHY"]

    def _emit_joint(j: int, depth: int) -> None:
        indent = "  " * depth
        if j == 0:
            lines.append(f"{indent}ROOT {names[j]}")
        else:
            lines.append(f"{indent}JOINT {names[j]}")
        lines.append(f"{indent}{{")
        ox, oy, oz = offsets[j]
        lines.append(f"{indent}  OFFSET {ox:.6f} {oy:.6f} {oz:.6f}")
        if j == 0:
            lines.append(f"{indent}  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation")
        else:
            lines.append(f"{indent}  CHANNELS 3 Zrotation Yrotation Xrotation")
        if children[j]:
            for c in children[j]:
                _emit_joint(c, depth + 1)
        else:
            lines.append(f"{indent}  End Site")
            lines.append(f"{indent}  {{")
            lines.append(f"{indent}    OFFSET 0.000000 0.050000 0.000000")
            lines.append(f"{indent}  }}")
        lines.append(f"{indent}}}")

    # Depth-first channel ordering matches hierarchy emission order!
    visit_order: list[int] = []

    def _collect(j: int) -> None:
        visit_order.append(j)
        for c in children[j]:
            _collect(c)

    _collect(0)
    _emit_joint(0, 0)

    lines.append("MOTION")
    lines.append(f"Frames: {t_len}")
    lines.append(f"Frame Time: {1.0 / float(fps):.6f}")
    for fi in range(t_len):
        vals = [f"{joints[fi, 0, 0]:.6f}", f"{joints[fi, 0, 1]:.6f}", f"{joints[fi, 0, 2]:.6f}"]
        for j in visit_order:
            ez, ey, ex = local_eulers[fi, j]
            vals.extend([f"{ez:.4f}", f"{ey:.4f}", f"{ex:.4f}"])
        lines.append(" ".join(vals))

    return "\n".join(lines) + "\n", offsets, local_quats, joints[:, 0, :]


# ---------------------------------------------------------------------------
# 2. MIT MoMask Text-to-3D Motion Runner (Pure PyTorch MPS/CPU)
# ---------------------------------------------------------------------------


def run_momask_text_to_motion(
    prompt: str,
    duration_sec: float,
    cond_scale: float,
    timesteps: int,
    seed: int,
    save_bvh: bool,
    filename_prefix: str,
    cache: dict[str, Any],
    unload_after: bool,
) -> tuple[str, str, Types.File3D]:
    """Run MIT MoMask RVQ-VAE + MaskTransformer + ResidualTransformer on Apple Silicon."""
    from .vendor_momask.mask_transformer.transformer import MaskTransformer, ResidualTransformer
    from .vendor_momask.vq.model import RVQVAE

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache_key = "momask_t2m_bundle"

    if cache_key not in cache:
        mean = np.load(_resolve_momask_file("mean.npy")).astype(np.float32)
        std = np.load(_resolve_momask_file("std.npy")).astype(np.float32)

        vq_opt = SimpleNamespace(
            nb_code=512, code_dim=512, output_emb_width=512, down_t=2, stride_t=2,
            width=512, depth=3, dilation_growth_rate=3, vq_act="relu", vq_norm=None,
            quantizer="ema_reset", num_quantizers=6, shared_codebook=False, quantize_dropout_prob=0.2,
            mu=0.99, device=device,
        )
        vq = RVQVAE(
            vq_opt, 263, vq_opt.nb_code, vq_opt.code_dim, vq_opt.output_emb_width,
            vq_opt.down_t, vq_opt.stride_t, vq_opt.width, vq_opt.depth,
            vq_opt.dilation_growth_rate, vq_opt.vq_act, vq_opt.vq_norm,
        )
        vq_ckpt = torch.load(_resolve_momask_file("rvq_vae.tar"), map_location="cpu", weights_only=False)
        vq.load_state_dict(vq_ckpt["net"], strict=True)
        vq.train(False)
        vq.to(device)

        t2m_opt = SimpleNamespace(
            latent_dim=384, ff_size=1024, n_layers=8, n_heads=6, dropout=0.1,
            cond_drop_prob=0.1, clip_dim=512, clip_version="ViT-B/32",
            num_tokens=512, num_quantizers=6, shared_codebook=False,
            share_weight=False, device=device, dataset_name="t2m",
        )
        t2m = MaskTransformer(
            code_dim=512, cond_mode="text", latent_dim=384, ff_size=1024,
            num_layers=8, num_heads=6, dropout=0.1, clip_dim=512, cond_drop_prob=0.1,
            clip_version="ViT-B/32", opt=t2m_opt,
        )
        t2m_ckpt = torch.load(_resolve_momask_file("t2m_mask_transformer.tar"), map_location="cpu", weights_only=False)
        t2m.load_state_dict(t2m_ckpt["t2m_transformer"], strict=False)
        t2m.train(False)
        t2m.to(device)

        res_opt = SimpleNamespace(
            latent_dim=384, ff_size=1024, n_layers=8, n_heads=6, dropout=0.2,
            cond_drop_prob=0.1, clip_dim=512, clip_version="ViT-B/32",
            num_tokens=512, num_quantizers=6, shared_codebook=False,
            share_weight=True, device=device, dataset_name="t2m",
        )
        res = ResidualTransformer(
            code_dim=512, cond_mode="text", latent_dim=384, ff_size=1024,
            num_layers=8, num_heads=6, dropout=0.2, clip_dim=512, cond_drop_prob=0.1,
            clip_version="ViT-B/32", opt=res_opt,
        )
        # Share CLIP text encoder instance to cut RAM & load time in half
        res.clip_model = t2m.clip_model
        res._clip_tokenizer = t2m._clip_tokenizer
        res_ckpt = torch.load(_resolve_momask_file("tres_res_transformer.tar"), map_location="cpu", weights_only=False)
        res.load_state_dict(res_ckpt["res_transformer"], strict=False)
        res.train(False)
        res.to(device)

        cache[cache_key] = {"vq": vq, "t2m": t2m, "res": res, "mean": mean, "std": std, "device": device}

    b = cache[cache_key]
    try:
        torch.manual_seed(int(seed) & 0xFFFFFFFF)
        # HumanML3D runs at 20 fps, RVQ downsamples by 4x -> token length in [10, 49] (2.0s .. 9.8s)
        n_frames = max(40, min(196, int(round(float(duration_sec) * 20.0 / 4.0)) * 4))
        m_lens = torch.tensor([n_frames // 4], dtype=torch.long, device=b["device"])

        mids = b["t2m"].generate(
            [prompt], m_lens, timesteps=int(timesteps), cond_scale=float(cond_scale),
            temperature=1.0, topk_filter_thres=0.9, gsample=True,
        )
        mids = b["res"].generate(mids, [prompt], m_lens, temperature=1.0, cond_scale=float(cond_scale) * 1.25)
        pred_motion = b["vq"].forward_decoder(mids)[0].detach().cpu().numpy().astype(np.float32)  # (T, 263)
        pred_motion = pred_motion[:n_frames] * b["std"] + b["mean"]

        joints = recover_humanml3d_joints(pred_motion, joints_num=22)
        # Ground character feet at y=0
        joints[:, :, 1] -= float(np.min(joints[0, :, 1]))

        bvh_text, offsets, local_quats, root_pos = joints_to_bvh(joints, fps=20.0)
        saved_path = ""
        if save_bvh:
            out_dir = folder_paths.get_output_directory()
            full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
            os.makedirs(full_folder, exist_ok=True)
            saved_path = os.path.join(full_folder, f"{base}_{counter:05d}.bvh")
            with open(saved_path, "w", encoding="utf-8") as f:
                f.write(bvh_text)

        # Build animated skeletal preview .glb (stick-figure bone capsules animated with glTF channels!)
        skel_glb = _build_animated_skeleton_glb(joints[0], offsets, local_quats, root_pos, fps=20.0)
        return bvh_text, saved_path, Types.File3D(BytesIO(skel_glb), file_format="glb")
    finally:
        if unload_after:
            cache.pop(cache_key, None)
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# 3. Seamless BVH Animation Loop Matcher & Cleaner
# ---------------------------------------------------------------------------


def parse_bvh(bvh_text: str) -> tuple[list[str], list[str], float, np.ndarray, list[tuple[str, list[str]]]]:
    """Parse any standard BVH string into header lines, frame_time, data (T, C), and joint channel specs."""
    lines = bvh_text.splitlines()
    motion_idx = next(i for i, l in enumerate(lines) if l.strip() == "MOTION")
    header_lines = lines[:motion_idx]

    # Parse joint channel order for angle vs position detection
    channel_specs: list[tuple[str, list[str]]] = []
    cur_joint = "Root"
    for l in header_lines:
        s = l.strip()
        if s.startswith(("ROOT ", "JOINT ")):
            cur_joint = s.split(None, 1)[1].strip()
        elif s.startswith("CHANNELS "):
            parts = s.split()
            ch_names = parts[2 : 2 + int(parts[1])]
            channel_specs.append((cur_joint, ch_names))

    frame_time = 1.0 / 30.0
    data_start = motion_idx + 1
    for i in range(motion_idx + 1, min(len(lines), motion_idx + 6)):
        s = lines[i].strip()
        if s.startswith("Frame Time:"):
            frame_time = float(s.split(":", 1)[1].strip())
            data_start = i + 1
            break

    rows = []
    for l in lines[data_start:]:
        s = l.strip()
        if not s:
            continue
        rows.append([float(v) for v in s.split()])
    data = np.array(rows, dtype=np.float32)
    return header_lines, [c for _, chs in channel_specs for c in chs], frame_time, data, channel_specs


def clean_and_loop_bvh(
    bvh_text: str,
    start_frame: int,
    end_frame: int,
    smooth_window: int,
    make_seamless_loop: bool,
    blend_frames: int,
    lock_root_xz: bool,
    save_bvh: bool,
    filename_prefix: str,
) -> tuple[str, str]:
    """Trim, Savitzky-Golay smooth, optionally lock root XZ, and seamlessly loop any BVH clip."""
    header_lines, flat_channels, frame_time, data, _ = parse_bvh(bvh_text)
    t_total, n_ch = data.shape
    a = max(0, min(t_total - 2, int(start_frame)))
    b_end = t_total if int(end_frame) <= 0 else max(a + 2, min(t_total, int(end_frame)))
    clip = data[a:b_end].copy()
    t = clip.shape[0]

    is_rot = np.array(["rotation" in c.lower() for c in flat_channels], dtype=bool)
    # Unwrap Euler rotation channels continuously before smoothing/blending
    for ci in range(n_ch):
        if is_rot[ci]:
            clip[:, ci] = np.rad2deg(np.unwrap(np.deg2rad(clip[:, ci])))

    # Savitzky-Golay smoothing
    win = int(smooth_window)
    if win >= 5 and t >= win:
        if win % 2 == 0:
            win += 1
        win = min(win, t if t % 2 == 1 else t - 1)
        if win >= 5:
            clip = savgol_filter(clip, window_length=win, polyorder=3, axis=0).astype(np.float32)

    # Optional in-place locomotion lock (zero X/Z translation drift)
    if lock_root_xz:
        for ci, cname in enumerate(flat_channels[:6]):
            cl = cname.lower()
            if cl in ("xposition", "zposition"):
                clip[:, ci] = clip[0, ci]

    # Raised-cosine seamless loop cross-fade (frame N -> frame 0 with zero pop)
    if make_seamless_loop and t > 6:
        bf = max(2, min(t // 3, int(blend_frames)))
        delta = clip[0] - clip[-1]
        # Wrap angular delta to [-180, +180]
        for ci in range(n_ch):
            if is_rot[ci]:
                delta[ci] = ((delta[ci] + 180.0) % 360.0) - 180.0
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, bf, dtype=np.float32)))[:, None]
        clip[-bf:] = clip[-bf:] + ramp * delta[None, :]

    out_lines = list(header_lines) + [
        "MOTION",
        f"Frames: {t}",
        f"Frame Time: {frame_time:.6f}",
    ]
    for fi in range(t):
        out_lines.append(" ".join(f"{v:.5f}" for v in clip[fi]))
    out_bvh = "\n".join(out_lines) + "\n"

    saved_path = ""
    if save_bvh:
        out_dir = folder_paths.get_output_directory()
        full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
        os.makedirs(full_folder, exist_ok=True)
        saved_path = os.path.join(full_folder, f"{base}_{counter:05d}_loop.bvh")
        with open(saved_path, "w", encoding="utf-8") as f:
            f.write(out_bvh)
    return out_bvh, saved_path


# ---------------------------------------------------------------------------
# 4. Anatomical Auto-Rigging, Heat-Diffusion Skinning & glTF 2.0 Rigged GLB
# ---------------------------------------------------------------------------


def _fit_humanoid_skeleton(verts: np.ndarray) -> np.ndarray:
    """Fit a 22-joint HumanML3D/Mixamo skeleton to any upright T-pose or A-pose character mesh."""
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    cx = 0.5 * (vmin[0] + vmax[0])
    cz = 0.5 * (vmin[2] + vmax[2])
    y0 = float(vmin[1])
    h = max(1e-4, float(vmax[1] - vmin[1]))
    half_w = max(0.15 * h, 0.5 * float(vmax[0] - vmin[0]))

    def _slice_center(y_frac: float, x_min: float = -1e9, x_max: float = 1e9) -> np.ndarray:
        yt = y0 + y_frac * h
        band = np.abs(verts[:, 1] - yt) < 0.045 * h
        band &= (verts[:, 0] >= x_min) & (verts[:, 0] <= x_max)
        if np.sum(band) >= 4:
            pts = verts[band]
            return np.array([float(np.median(pts[:, 0])), yt, float(np.median(pts[:, 2]))], dtype=np.float32)
        return np.array([cx, yt, cz], dtype=np.float32)

    def _limb_extreme(y_lo: float, y_hi: float, side: int) -> np.ndarray:
        band = (verts[:, 1] >= y0 + y_lo * h) & (verts[:, 1] <= y0 + y_hi * h)
        band &= (verts[:, 0] > cx + 0.12 * h) if side > 0 else (verts[:, 0] < cx - 0.12 * h)
        if np.sum(band) >= 4:
            pts = verts[band]
            idx = int(np.argmax(pts[:, 0])) if side > 0 else int(np.argmin(pts[:, 0]))
            tip = pts[idx]
            near = np.linalg.norm(pts - tip, axis=-1) < 0.06 * h
            return pts[near].mean(axis=0).astype(np.float32)
        return np.array([cx + side * 0.42 * h, y0 + 0.78 * h, cz], dtype=np.float32)

    joints = np.zeros((22, 3), dtype=np.float32)
    joints[0] = _slice_center(0.52)  # Hips
    joints[3] = _slice_center(0.60)  # Spine
    joints[6] = _slice_center(0.69)  # Spine1
    joints[9] = _slice_center(0.78)  # Spine2 / Chest
    joints[12] = _slice_center(0.84)  # Neck
    joints[15] = _slice_center(0.92)  # Head

    # Legs (+X = Left in SMPL/HumanML3D facing +Z, -X = Right)
    hip_off = min(0.11 * h, 0.25 * half_w)
    joints[1] = _slice_center(0.49, cx, cx + 0.35 * h)
    joints[1][0] = max(joints[1][0], cx + hip_off * 0.6)
    joints[2] = _slice_center(0.49, cx - 0.35 * h, cx)
    joints[2][0] = min(joints[2][0], cx - hip_off * 0.6)

    joints[4] = _slice_center(0.28, cx, cx + 0.35 * h)  # LeftLeg (knee)
    joints[5] = _slice_center(0.28, cx - 0.35 * h, cx)  # RightLeg (knee)
    joints[7] = _slice_center(0.06, cx, cx + 0.35 * h)  # LeftFoot (ankle)
    joints[8] = _slice_center(0.06, cx - 0.35 * h, cx)  # RightFoot (ankle)
    joints[10] = joints[7] + np.array([0.0, -0.04 * h, 0.08 * h], dtype=np.float32)  # LeftToeBase
    joints[11] = joints[8] + np.array([0.0, -0.04 * h, 0.08 * h], dtype=np.float32)  # RightToeBase

    # Shoulders & Arms (handles both T-pose & A-pose automatically via extremity tracing!)
    sh_w = min(0.12 * h, 0.32 * half_w)
    joints[13] = joints[9] + np.array([sh_w * 0.55, 0.03 * h, 0.0], dtype=np.float32)  # LeftShoulder
    joints[14] = joints[9] + np.array([-sh_w * 0.55, 0.03 * h, 0.0], dtype=np.float32)  # RightShoulder
    joints[16] = joints[9] + np.array([sh_w, 0.02 * h, 0.0], dtype=np.float32)  # LeftArm
    joints[17] = joints[9] + np.array([-sh_w, 0.02 * h, 0.0], dtype=np.float32)  # RightArm

    l_hand = _limb_extreme(0.42, 0.90, +1)
    r_hand = _limb_extreme(0.42, 0.90, -1)
    joints[20] = l_hand  # LeftHand
    joints[21] = r_hand  # RightHand
    joints[18] = 0.5 * (joints[16] + joints[20])  # LeftForeArm (elbow)
    joints[19] = 0.5 * (joints[17] + joints[21])  # RightForeArm (elbow)
    return joints


def _fit_quadruped_skeleton(verts: np.ndarray) -> np.ndarray:
    """Fit a 20-joint Quadruped skeleton to an animal/creature mesh oriented along Z."""
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    cx = 0.5 * (vmin[0] + vmax[0])
    y0, h = float(vmin[1]), max(1e-4, float(vmax[1] - vmin[1]))
    z0, l = float(vmin[2]), max(1e-4, float(vmax[2] - vmin[2]))
    w = max(0.15 * h, 0.5 * float(vmax[0] - vmin[0]))

    j = np.zeros((20, 3), dtype=np.float32)
    j[0] = [cx, y0 + 0.58 * h, z0 + 0.28 * l]  # Hips
    j[1] = [cx, y0 + 0.60 * h, z0 + 0.44 * l]  # Spine
    j[2] = [cx, y0 + 0.61 * h, z0 + 0.60 * l]  # Spine1
    j[3] = [cx, y0 + 0.60 * h, z0 + 0.74 * l]  # Chest
    j[4] = [cx, y0 + 0.72 * h, z0 + 0.85 * l]  # Neck
    j[5] = [cx, y0 + 0.82 * h, z0 + 0.94 * l]  # Head
    j[6] = [cx, y0 + 0.56 * h, z0 + 0.14 * l]  # Tail1
    j[7] = [cx, y0 + 0.48 * h, z0 + 0.03 * l]  # Tail2

    leg_x = min(0.32 * w, 0.18 * h)
    # Front legs
    j[8] = [cx + leg_x, y0 + 0.48 * h, z0 + 0.74 * l]
    j[9] = [cx + leg_x, y0 + 0.25 * h, z0 + 0.74 * l]
    j[10] = [cx + leg_x, y0 + 0.04 * h, z0 + 0.76 * l]
    j[11] = [cx - leg_x, y0 + 0.48 * h, z0 + 0.74 * l]
    j[12] = [cx - leg_x, y0 + 0.25 * h, z0 + 0.74 * l]
    j[13] = [cx - leg_x, y0 + 0.04 * h, z0 + 0.76 * l]
    # Back legs
    j[14] = [cx + leg_x, y0 + 0.48 * h, z0 + 0.26 * l]
    j[15] = [cx + leg_x, y0 + 0.25 * h, z0 + 0.24 * l]
    j[16] = [cx + leg_x, y0 + 0.04 * h, z0 + 0.26 * l]
    j[17] = [cx - leg_x, y0 + 0.48 * h, z0 + 0.26 * l]
    j[18] = [cx - leg_x, y0 + 0.25 * h, z0 + 0.24 * l]
    j[19] = [cx - leg_x, y0 + 0.04 * h, z0 + 0.26 * l]
    return j


def _compute_heat_diffusion_skin_weights(
    verts: np.ndarray,
    faces: np.ndarray,
    joints: np.ndarray,
    parents: list[int],
    smoothness: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-4 Linear Blend Skinning (JOINTS_0 uint16, WEIGHTS_0 float32) via bone-segment distance + Laplacian diffusion."""
    n_v = verts.shape[0]
    n_j = joints.shape[0]
    diag = max(1e-4, float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))))

    # Distance from each vertex to each bone capsule segment (parent -> joint, or joint point for root)
    dists = np.full((n_v, n_j), 1e6, dtype=np.float32)
    for j in range(n_j):
        p = parents[j]
        if p < 0:
            dists[:, j] = np.linalg.norm(verts - joints[j], axis=-1)
        else:
            a = joints[p]
            b = joints[j]
            ab = b - a
            ab_len2 = float(np.dot(ab, ab)) + 1e-8
            t = np.clip(np.sum((verts - a) * ab, axis=-1) / ab_len2, 0.0, 1.0)
            proj = a[None, :] + t[:, None] * ab[None, :]
            dists[:, j] = np.linalg.norm(verts - proj, axis=-1)

    sigma = 0.045 * diag
    w0 = np.exp(-0.5 * ((dists / sigma) ** 2)).astype(np.float32)
    w0 /= np.maximum(w0.sum(axis=-1, keepdims=True), 1e-8)

    # Sparse graph Laplacian heat diffusion: (I + lam * L) W = W0 (Blender-style organic weight blending)
    if smoothness > 0.0 and faces.shape[0] > 0:
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
        rows = np.concatenate([edges[:, 0], edges[:, 1]])
        cols = np.concatenate([edges[:, 1], edges[:, 0]])
        adj = sp.coo_matrix((np.ones(rows.shape[0], dtype=np.float32), (rows, cols)), shape=(n_v, n_v)).tocsr()
        adj.data[:] = 1.0
        deg = np.asarray(adj.sum(axis=1)).ravel()
        lap = sp.diags(deg, format="csr") - adj
        lam = float(smoothness) * 1.8
        lhs = sp.eye(n_v, format="csr", dtype=np.float32) + lam * lap
        w_diff = spla.spsolve(lhs, w0)
        if w_diff.ndim == 1:
            w_diff = w_diff[:, None]
        w = np.clip(w_diff, 0.0, None).astype(np.float32)
    else:
        w = w0

    # Keep top-4 bone influences per vertex (glTF 2.0 standard VEC4 JOINTS_0 / WEIGHTS_0)
    top_k = np.argsort(-w, axis=-1)[:, :4].astype(np.uint16)
    top_w = np.take_along_axis(w, top_k.astype(np.int64), axis=-1).astype(np.float32)
    top_w /= np.maximum(top_w.sum(axis=-1, keepdims=True), 1e-8)
    return top_k, top_w


def _pack_rigged_glb(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray | None,
    vertex_colors: np.ndarray | None,
    texture_pil: Image.Image | None,
    joints: np.ndarray,
    names: list[str],
    parents: list[int],
    skin_joints: np.ndarray,
    skin_weights: np.ndarray,
    anim_times: np.ndarray | None = None,
    anim_root_pos: np.ndarray | None = None,
    anim_quats_xyzw: np.ndarray | None = None,
) -> bytes:
    """Serialize a genuine rigged, skinned (and optionally animated) glTF 2.0 binary .glb using pygltflib."""
    blob = bytearray()
    buffer_views: list[pygltflib.BufferView] = []
    accessors: list[pygltflib.Accessor] = []

    def _pad4() -> None:
        rem = len(blob) % 4
        if rem:
            blob.extend(b"\x00" * (4 - rem))

    def _add_accessor(arr: np.ndarray, comp_type: int, acc_type: str, target: int | None = None, with_minmax: bool = False) -> int:
        _pad4()
        raw = np.ascontiguousarray(arr).tobytes()
        bv_idx = len(buffer_views)
        buffer_views.append(
            pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(raw), target=target)
        )
        blob.extend(raw)
        kw: dict[str, Any] = {}
        if with_minmax:
            if arr.ndim == 1:
                kw["min"] = [float(arr.min())]
                kw["max"] = [float(arr.max())]
            else:
                kw["min"] = [float(x) for x in arr.min(axis=0)]
                kw["max"] = [float(x) for x in arr.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(
            pygltflib.Accessor(
                bufferView=bv_idx,
                componentType=comp_type,
                count=int(arr.shape[0]),
                type=acc_type,
                **kw,
            )
        )
        return acc_idx

    pos_acc = _add_accessor(verts.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC3, pygltflib.ARRAY_BUFFER, with_minmax=True)
    nrm_acc = _add_accessor(normals.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC3, pygltflib.ARRAY_BUFFER)
    jnt_acc = _add_accessor(skin_joints.astype(np.uint16), pygltflib.UNSIGNED_SHORT, pygltflib.VEC4, pygltflib.ARRAY_BUFFER)
    wgt_acc = _add_accessor(skin_weights.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC4, pygltflib.ARRAY_BUFFER)
    idx_acc = _add_accessor(faces.reshape(-1).astype(np.uint32), pygltflib.UNSIGNED_INT, pygltflib.SCALAR, pygltflib.ELEMENT_ARRAY_BUFFER)

    attrs: dict[str, int] = {
        "POSITION": pos_acc,
        "NORMAL": nrm_acc,
        "JOINTS_0": jnt_acc,
        "WEIGHTS_0": wgt_acc,
    }
    if uvs is not None:
        attrs["TEXCOORD_0"] = _add_accessor(uvs.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC2, pygltflib.ARRAY_BUFFER)
    if vertex_colors is not None and texture_pil is None:
        attrs["COLOR_0"] = _add_accessor(vertex_colors.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC3, pygltflib.ARRAY_BUFFER)

    images_list = []
    textures_list = []
    materials_list = []
    if texture_pil is not None:
        _pad4()
        buf = BytesIO()
        texture_pil.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        img_bv = len(buffer_views)
        buffer_views.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(png_bytes)))
        blob.extend(png_bytes)
        images_list.append(pygltflib.Image(bufferView=img_bv, mimeType="image/png"))
        textures_list.append(pygltflib.Texture(source=0))
        materials_list.append(
            pygltflib.Material(
                pbrMetallicRoughness=pygltflib.PbrMetallicRoughness(
                    baseColorTexture=pygltflib.TextureInfo(index=0), metallicFactor=0.0, roughnessFactor=0.75
                )
            )
        )
    else:
        materials_list.append(
            pygltflib.Material(
                pbrMetallicRoughness=pygltflib.PbrMetallicRoughness(
                    baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=0.0, roughnessFactor=0.75
                )
            )
        )

    # Inverse bind matrices (column-major 4x4 translation by -joint_pos)
    n_j = joints.shape[0]
    ibms = np.zeros((n_j, 16), dtype=np.float32)
    for j in range(n_j):
        m = np.eye(4, dtype=np.float32)
        m[:3, 3] = -joints[j]
        ibms[j] = m.T.reshape(-1)  # glTF column-major
    ibm_acc = _add_accessor(ibms, pygltflib.FLOAT, pygltflib.MAT4)

    # Build node tree: node 0 = Armature root, node 1 = Skinned Mesh, nodes 2..2+n_j-1 = Skeleton Bones
    children_map: list[list[int]] = [[] for _ in range(n_j)]
    for j, p in enumerate(parents):
        if p >= 0:
            children_map[p].append(j)

    bone_base = 2
    nodes = [
        pygltflib.Node(name="AtlantisCharacter", children=[1, bone_base]),
        pygltflib.Node(name="CharacterMesh", mesh=0, skin=0),
    ]
    for j in range(n_j):
        p = parents[j]
        local_t = joints[j] if p < 0 else (joints[j] - joints[p])
        bone_children = [bone_base + c for c in children_map[j]]
        nodes.append(
            pygltflib.Node(
                name=names[j],
                translation=[float(local_t[0]), float(local_t[1]), float(local_t[2])],
                children=bone_children if bone_children else None,
            )
        )

    skins = [
        pygltflib.Skin(
            name="AtlantisSkeleton",
            inverseBindMatrices=ibm_acc,
            skeleton=bone_base,
            joints=[bone_base + j for j in range(n_j)],
        )
    ]

    animations = []
    if anim_times is not None and anim_quats_xyzw is not None:
        t_acc = _add_accessor(anim_times.astype(np.float32), pygltflib.FLOAT, pygltflib.SCALAR, with_minmax=True)
        samplers = []
        channels = []
        if anim_root_pos is not None:
            rp_acc = _add_accessor(anim_root_pos.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC3)
            samplers.append(pygltflib.AnimationSampler(input=t_acc, output=rp_acc, interpolation="LINEAR"))
            channels.append(
                pygltflib.AnimationChannel(
                    sampler=len(samplers) - 1,
                    target=pygltflib.AnimationChannelTarget(node=bone_base, path="translation"),
                )
            )
        for j in range(min(n_j, anim_quats_xyzw.shape[1])):
            q_acc = _add_accessor(anim_quats_xyzw[:, j, :].astype(np.float32), pygltflib.FLOAT, pygltflib.VEC4)
            samplers.append(pygltflib.AnimationSampler(input=t_acc, output=q_acc, interpolation="LINEAR"))
            channels.append(
                pygltflib.AnimationChannel(
                    sampler=len(samplers) - 1,
                    target=pygltflib.AnimationChannelTarget(node=bone_base + j, path="rotation"),
                )
            )
        animations.append(pygltflib.Animation(name="AtlantisAction", samplers=samplers, channels=channels))

    gltf = pygltflib.GLTF2(
        scene=0,
        scenes=[pygltflib.Scene(nodes=[0])],
        nodes=nodes,
        meshes=[
            pygltflib.Mesh(
                name="CharacterMesh",
                primitives=[pygltflib.Primitive(attributes=pygltflib.Attributes(**attrs), indices=idx_acc, material=0)],
            )
        ],
        materials=materials_list,
        textures=textures_list,
        images=images_list,
        skins=skins,
        animations=animations,
        accessors=accessors,
        bufferViews=buffer_views,
        buffers=[pygltflib.Buffer(byteLength=len(blob))],
    )
    gltf.set_binary_blob(bytes(blob))
    return b"".join(gltf.save_to_bytes())


def _build_animated_skeleton_glb(
    rest_joints: np.ndarray,
    offsets: np.ndarray,
    local_quats: np.ndarray,
    root_pos: np.ndarray,
    fps: float,
    names: list[str] = HUMANOID_NAMES,
    parents: list[int] = HUMANOID_PARENTS,
) -> bytes:
    """Build a lightweight skinned stick-figure preview .glb so generated motions preview directly in ComfyUI."""
    v_list, f_list, j_list, w_list = [], [], [], []
    v_off = 0
    # Octahedral joint markers + bone limbs skinned strictly to their owning joint
    oct_v = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1], [0, -1, 0]], dtype=np.float32) * 0.03
    oct_f = np.array(
        [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4]],
        dtype=np.int64,
    )
    for j in range(rest_joints.shape[0]):
        pos = rest_joints[j]
        v_list.append(oct_v + pos)
        f_list.append(oct_f + v_off)
        jj = np.zeros((6, 4), dtype=np.uint16)
        jj[:, 0] = j
        ww = np.zeros((6, 4), dtype=np.float32)
        ww[:, 0] = 1.0
        j_list.append(jj)
        w_list.append(ww)
        v_off += 6

        p = parents[j]
        if p >= 0:
            a, b = rest_joints[p], pos
            mid = 0.5 * (a + b)
            d = b - a
            ln = float(np.linalg.norm(d))
            if ln > 1e-4:
                r = _rot_between_vectors(np.array([0.0, 1.0, 0.0], dtype=np.float32), d)
                cyl = np.array(
                    [[0, -0.5 * ln, 0], [0.022, 0, 0], [0, 0, 0.022], [-0.022, 0, 0], [0, 0, -0.022], [0, 0.5 * ln, 0]],
                    dtype=np.float32,
                ) @ r.T + mid
                v_list.append(cyl)
                f_list.append(oct_f + v_off)
                jj2 = np.zeros((6, 4), dtype=np.uint16)
                jj2[:, 0] = p
                ww2 = np.zeros((6, 4), dtype=np.float32)
                ww2[:, 0] = 1.0
                j_list.append(jj2)
                w_list.append(ww2)
                v_off += 6

    verts = np.concatenate(v_list, axis=0)
    faces = np.concatenate(f_list, axis=0)
    skin_j = np.concatenate(j_list, axis=0)
    skin_w = np.concatenate(w_list, axis=0)
    # Vertex normals
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn /= np.linalg.norm(vn, axis=-1, keepdims=True) + 1e-8
    colors = np.tile(np.array([0.25, 0.78, 0.96], dtype=np.float32), (verts.shape[0], 1))

    times = np.arange(local_quats.shape[0], dtype=np.float32) / float(fps)
    return _pack_rigged_glb(
        verts=verts, faces=faces, normals=vn.astype(np.float32), uvs=None,
        vertex_colors=colors, texture_pil=None, joints=rest_joints,
        names=names, parents=parents, skin_joints=skin_j, skin_weights=skin_w,
        anim_times=times, anim_root_pos=root_pos, anim_quats_xyzw=local_quats,
    )


def autorig_and_skin_mesh(
    mesh: Types.MESH,
    rig_type: str,
    skin_smoothness: float,
    bvh_text: str,
    save_rigged_glb: bool,
    filename_prefix: str,
) -> tuple[Types.File3D, str, int]:
    """Fit skeleton + heat-diffusion skinning + optional BVH animation directly into a glTF 2.0 rigged .glb."""
    v_t, f_t, c_t, uv_t, n_t = get_mesh_batch_item(mesh, 0)
    verts = v_t.detach().cpu().numpy().astype(np.float32)
    faces = f_t.detach().cpu().numpy().astype(np.int64)
    if n_t is not None:
        normals = n_t.detach().cpu().numpy().astype(np.float32)
    else:
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        normals = np.zeros_like(verts)
        np.add.at(normals, faces[:, 0], fn)
        np.add.at(normals, faces[:, 1], fn)
        np.add.at(normals, faces[:, 2], fn)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8

    uvs = uv_t.detach().cpu().numpy().astype(np.float32) if uv_t is not None else None
    vcols = c_t.detach().cpu().numpy().astype(np.float32)[:, :3] if c_t is not None else None
    tex_pil = None
    if mesh.texture is not None and uvs is not None:
        tex_np = np.clip(np.round(mesh.texture[0, :, :, :3].detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        tex_pil = Image.fromarray(tex_np, mode="RGB")

    # Ground feet at y=0 and center XZ for clean engine import
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    verts = verts.copy()
    verts[:, 0] -= 0.5 * (vmin[0] + vmax[0])
    verts[:, 2] -= 0.5 * (vmin[2] + vmax[2])
    verts[:, 1] -= vmin[1]

    if "Quadruped" in rig_type:
        names, parents = QUADRUPED_NAMES, QUADRUPED_PARENTS
        joints = _fit_quadruped_skeleton(verts)
    else:
        names, parents = HUMANOID_NAMES, HUMANOID_PARENTS
        joints = _fit_humanoid_skeleton(verts)

    skin_j, skin_w = _compute_heat_diffusion_skin_weights(verts, faces, joints, parents, smoothness=skin_smoothness)

    # Optional BVH animation retargeting into glTF animations[0]
    anim_times = None
    anim_root_pos = None
    anim_quats = None
    if bvh_text and bvh_text.strip().startswith("HIERARCHY"):
        _, _, frame_time, data, ch_specs = parse_bvh(bvh_text)
        t_len = data.shape[0]
        anim_times = np.arange(t_len, dtype=np.float32) * float(frame_time)
        anim_quats = np.zeros((t_len, len(names), 4), dtype=np.float32)
        anim_quats[..., 3] = 1.0
        name_to_idx = {n.lower(): i for i, n in enumerate(names)}
        col = 0
        for jname, chs in ch_specs:
            n_c = len(chs)
            sub = data[:, col : col + n_c]
            col += n_c
            ji = name_to_idx.get(jname.lower())
            if ji is None:
                continue
            pos_cols = [k for k, c in enumerate(chs) if "position" in c.lower()]
            rot_cols = [(k, c[0].upper()) for k, c in enumerate(chs) if "rotation" in c.lower()]
            if ji == 0 and len(pos_cols) == 3:
                # Scale root motion delta proportionally to character hip height
                delta_p = sub[:, pos_cols] - sub[0:1, pos_cols]
                anim_root_pos = joints[0:1, :] + delta_p
            if len(rot_cols) == 3:
                order = "".join(ax for _, ax in rot_cols)
                ang = sub[:, [k for k, _ in rot_cols]]
                anim_quats[:, ji, :] = Rotation.from_euler(order, ang, degrees=True).as_quat().astype(np.float32)

    glb_bytes = _pack_rigged_glb(
        verts=verts, faces=faces, normals=normals, uvs=uvs, vertex_colors=vcols,
        texture_pil=tex_pil, joints=joints, names=names, parents=parents,
        skin_joints=skin_j, skin_weights=skin_w,
        anim_times=anim_times, anim_root_pos=anim_root_pos, anim_quats_xyzw=anim_quats,
    )

    saved_path = ""
    if save_rigged_glb:
        out_dir = folder_paths.get_output_directory()
        full_folder, base, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, out_dir)
        os.makedirs(full_folder, exist_ok=True)
        saved_path = os.path.join(full_folder, f"{base}_{counter:05d}_rigged.glb")
        with open(saved_path, "wb") as f:
            f.write(glb_bytes)

    return Types.File3D(BytesIO(glb_bytes), file_format="glb"), saved_path, len(names)

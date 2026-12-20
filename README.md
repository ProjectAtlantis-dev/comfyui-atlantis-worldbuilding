# ComfyUI Atlantis Worldbuilding Studio

Local 3D worldbuilding, PBR material synthesis, 360° HDRI skyboxes, Apple Silicon MLX/MPS 3D Gaussian Splats, terrain erosion & biome export, prop scattering, layered parallax scene splitting, multi-view video-to-3D reconstruction, and game-ready LOD/collision export for ComfyUI — **100% local, zero external API calls**.

## Nodes (`worldbuilding/atlantis`)

### PBR Materials & 360° Skyboxes
1. **`MLX Comfy Tatami PBR (5 Maps)` (`MLXComfyTatamiPBR`)** — Native Apple Silicon **MLX** port of [`Comfy-Org/Comfy-Tatami`](https://huggingface.co/Comfy-Org/Comfy-Tatami) (Apache-2.0) running `Qwen-Image-Edit-2509` in 8-bit/6-bit/4-bit MLX with zero-reload LoRA switching (`~2.65s/map` warm on M1 Ultra, **6.6× faster** than BF16 MPS) and optional circular-padded **`seamless_tiling`**.
2. **`Atlantis Seamless PBR & ORM Packer` (`AtlantisSeamlessPBR`)** — Synchronized 2-pass periodic seam-blending across all 5 PBR maps, **OpenGL ↔ DirectX** normal Y-flip, **ORM channel packing** (`R=AO, G=Roughness, B=Metallic`), and `NxN` tile preview.
3. **`Atlantis PBR 2-Material Biome Blender` (`AtlantisPBRMaterialBlend`)** — Height-aware PBR blending between two full material sets (e.g., rock + snow or stone + moss) with unit-normal re-normalization and ORM packing.
4. **`Atlantis 360° HDRI Skybox Builder & Exporter` (`Atlantis360HDRISkybox`)** — 360° horizontal seam repair, zenith/nadir pole blending, linear HDR highlight expansion, and pure-NumPy **Radiance `.hdr` (32-bit RGBE)** export.

### Apple ML Research 3D Gaussian Splats (Local MLX + MPS)
5. **`Apple FLiTo Image to 3D Splat (Native MLX)` (`AtlantisAppleFLiToMLX`)** — Pure Apple Silicon **MLX** runtime for [`apple-aiml-research/ml-flito`](https://github.com/apple-aiml-research/ml-flito) (zero `pytorch3d`, `open3d`, or `lightning` required): 1-step (`~5.8s` warm on M1 Ultra) or 4-step single-image → view-dependent degree-3 SH 3D Gaussian Splat (`SPLAT` + `.ply`), wireable into ComfyUI's `SplatToMesh` → `SaveGLB`.
6. **`Apple SHARP Photo to 3D Scene Splat (MPS)` (`AtlantisAppleSHARP`)** — Local MPS runtime for [`apple-aiml-research/ml-sharp`](https://github.com/apple-aiml-research/ml-sharp): single scene photo → metric-scale 3D Gaussian Splat scene (`~1.18M` Gaussians, `SPLAT` + `.ply`).

> **License Notice (Apple AMLR):** `apple/FLiTo` and `apple/Sharp` pretrained checkpoints are released by Apple under the **Apple Machine Learning Research Model License (non-commercial research and testing only)**. For commercial production assets, use the included MIT-licensed `TRELLIS.2`, `MoGe`, and `Depth Anything 3` workflows.

### Terrain, Scene Assembly, Parallax Worlds, Video-to-3D & Engine Export
7. **`Atlantis Terrain Erosion, Biomes & UE/Unity Export` (`AtlantisTerrainErosionAndBiomes`)** — Vectorized hydraulic & thermal erosion, elevation/slope biome splatmaps (`grass`, `cliff`, `valley`, `snow`), plus true **16-bit PNG** and **Unreal/Unity `.r16` RAW** heightmap export.
8. **`Atlantis Heightmap to 3D PBR Terrain Mesh` (`AtlantisHeightmapToTerrain`)** — Displaced UV-mapped, normal/tangent-computed watertight PBR `MESH` with optional solid skirt/base.
9. **`Atlantis Terrain Prop Scatter & Scene Composer` (`AtlantisSceneScatter`)** — Poisson-spaced prop scattering snapped onto exact terrain surface height & slope with optional biome density masks, merging terrain + instances into one unified scene `MESH`.
10. **`Atlantis Layered 3D Scene Depth Splitter` (`AtlantisLayeredSceneSplit`)** — Splits image + depth into foreground cutout, midground, sky dome, and dilated background-inpaint mask to eliminate rubber-sheet stretching in parallax 3D scenes.
11. **`Atlantis Multi-View Video Keyframe Sampler` (`AtlantisVideoKeyframeSample`)** — Selects the sharpest evenly spaced frames (Laplacian blur scoring) from a pan/orbit video for multi-view 3D reconstruction.
12. **`Atlantis Multi-View DA3 to Merged 3D Mesh` (`AtlantisMultiViewDA3Merge`)** — Merges all world-aligned camera views from ComfyUI's built-in `Depth Anything 3 (multiview)` into one unified 3D environment `MESH` (`.glb`).
13. **`Atlantis H3 Orbit Subject Prep (Neutral Void)` (`AtlantisOrbitSubjectPrep`)** — Centers a BiRefNet-masked subject on a shadowless neutral mid-grey void sized to multiples of 32 for MiniMax H3 first+last-frame (`FL2V`) 360° orbital turnarounds.
14. **`Atlantis Multi-View DA3 to 3D Gaussian Splat (+Brush Dataset)` (`AtlantisMultiViewDA3ToSplat`)** — Fuses multi-view Depth Anything 3 poses/depth and per-frame BiRefNet foreground masks from a 360° orbit video into an oriented ComfyUI `SPLAT` (`.ply`) wired directly into `SplatToMesh` → `SaveGLB`, plus optional COLMAP `sparse/0` + RGBA dataset export for Metal 3DGS refinement via `ArthurBrussee/brush`.
15. **`Atlantis Game-Ready LOD Chain & Collision Exporter` (`AtlantisLODAndCollision`)** — Generates `LOD0` / `LOD1` / `LOD2` decimated meshes + watertight convex hull collision mesh and exports engine-named bundles for **Unreal (`UCX_`)**, **Godot (`-convcolonly`)**, or **Unity**.

### 3D Character Rigging & Animation (100% MIT, Zero Blender)
16. **`Atlantis Text to 3D Character Animation (MoMask MIT)` (`AtlantisTextToMotion`)** — Runs MIT [`EricGuo5513/momask-codes`](https://github.com/EricGuo5513/momask-codes) RVQ-VAE + Masked/Residual Transformers on Apple Silicon MPS: prompt → 22-joint HumanML3D animation exported as standard **`.bvh`** + **animated skeletal `.glb`** preview.
17. **`Atlantis BVH Seamless Loop & Motion Cleaner` (`AtlantisBVHLoopAndClean`)** — Trims, Savitzky-Golay smooths, locks X/Z root drift for in-place game locomotion, and smoothly wraps frame `N` back to frame `0` (raised-cosine Euler angle blend) for any `.bvh` (from `AtlantisTextToMotion` or `SAM 3D Body`).
18. **`Atlantis 3D Character Auto-Rig, Heat Skin & Animate (GLB)` (`AtlantisAutoRigAndSkin`)** — Fits an anatomical 22-bone Humanoid (Mixamo/HumanML3D) or 20-bone Quadruped skeleton to any T-pose/A-pose character `MESH`, computes sparse Laplacian heat-diffusion skin weights (`scipy.sparse`), and exports a genuine rigged/skinned (and optionally BVH-animated) glTF 2.0 `.glb` via `pygltflib`.

## Included Workflows (`example_workflows/`)

| Workflow | Pipeline |
| --- | --- |
| `3D_MiniMax_H3_MLX_Image_to_Splat_and_GLB.json` | Single photo → BiRefNet Neutral Void → MiniMax H3 MLX 360° Orbit → DA3 Multiview (`fp32`) → 3D Gaussian Splat `.ply` + `SplatToMesh` → `.glb` + Brush COLMAP/RGBA dataset |
| `3D_Brush_Trained_Splat_to_GLB.json` | Load Metal-trained Brush `.ply` (`Load3D`) → `File3DToSplat` → Orbit Video Preview + `SplatToMesh` → LODs/Collision `.glb` |
| `3D_Character_Text_to_Animation_and_AutoRig_GLB.json` | Prompt → T-Pose Character → MIT MoMask Text-to-Motion → Seamless BVH Loop → Rigged & Animated `.glb` |
| `3D_Character_TPose_Turnaround_Sheet.json` | Prompt → T-Pose Front + Back + Side Orthographic Turnaround Sheet via Qwen-Image 2.1 MLX |
| `3D_Apple_FLiTo_MLX_Image_to_3D_Splat_and_GLB.json` | Single image → Apple FLiTo (pure MLX) → 3D Splat `.ply` + `SplatToMesh` → LODs/Collision `.glb` |
| `3D_Apple_SHARP_Photo_to_3D_Scene_Splat.json` | Single scene photo → Apple SHARP (MPS) → metric 3D Gaussian Splat `.ply` |
| `3D_World_Terrain_Erosion_Biomes_and_UE_Export.json` | Prompt → Tatami PBR → Hydraulic Erosion + Biome Splatmap + 16-bit/.r16 → PBR Terrain + Unreal LODs |
| `3D_World_Seamless_PBR_and_Terrain_GLB.json` | Prompt → Seamless MLX Tatami PBR → ORM Pack + 2×2 Preview → Displaced PBR Terrain `.glb` |
| `3D_World_360_HDRI_Skybox.json` | Prompt → 2:1 360° Panorama → Seam/Pole Fix → Radiance `.hdr` Skybox |
| `3D_World_Layered_Parallax_Scene_Split.json` | Photo → Depth Anything 3 → FG/Mid/Sky Split + Dilated Inpaint Mask → MLX Background Inpaint |
| `3D_World_Video_to_3D_Environment_DA3.json` | Pan/Orbit Video → Sharp Keyframes → DA3 Multiview (`fp32`) → Merged 3D Environment `.glb` |
| `3D_TRELLIS2_Pixal3D_Image_to_PBR_GLB.json` | Single image → ComfyUI native `Pixal3D` + `TRELLIS.2` (BF16) → PBR `.glb` |
| `3D_UltraTex_Mesh_Retexture.json` | Untextured `.glb` + style ref → ComfyUI native `UltraTex` (BF16) → PBR texture bake |
| `3D_MoGe_360_Panorama_to_World_Mesh.json` | 360° panorama → ComfyUI native `MoGe 2` → 3D environment shell `.glb` |
| `3D_TripoSplat_Image_to_Gaussian_Splat.json` | Single image → ComfyUI native `TripoSplat` → 3D Gaussian Splat `.ply` |
| `3D_SAM3DBody_Video_to_3D_Mocap.json` | Video/image → ComfyUI native `SAM 3D Body` → 3D pose, `.bvh` & skeletal `.glb` |
| `MLX_PBR_Comfy_Tatami_Image_to_Material.json` | Surface photo → 5 PBR maps via `MLXComfyTatamiPBR` |
| `MLX_PBR_Comfy_Tatami_Text_to_Material.json` | Prompt → `MLXImageGenerate` → 5 PBR maps via `MLXComfyTatamiPBR` |

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ProjectAtlantis-dev/comfyui-atlantis-worldbuilding.git
pip install --no-deps mflux
pip install scipy plyfile
# Optional (for Apple FLiTo & SHARP nodes — Apple AMLR research license):
pip install --no-deps "https://github.com/apple-aiml-research/ml-sharp/archive/refs/heads/main.tar.gz"
pip install --no-deps "https://github.com/apple-aiml-research/ml-flito/archive/refs/heads/main.tar.gz"
```

## Credits & Upstream Licenses

This repository contains MIT-licensed original wrapper/utility code and integrates with or adapts workflows for the following upstream projects:

- **[`EricGuo5513/momask-codes`](https://github.com/EricGuo5513/momask-codes)** (MIT, Copyright (c) 2023 Chuan Guo; checkpoints via `pgarces/momask-checkpoints`) — RVQ-VAE, Masked Transformer, and Residual Transformer architecture in `vendor_momask/` powering `AtlantisTextToMotion`.
- **[`Comfy-Org/Comfy-Tatami`](https://huggingface.co/Comfy-Org/Comfy-Tatami)** (Apache-2.0) — Tatami PBR LoRA weights, Marigold v2 VAEs, and conditioning embeddings.
- **[`filipstrand/mflux`](https://github.com/filipstrand/mflux)** (MIT) — Apple Silicon MLX `QwenTransformer` implementation and quantization primitives.
- **[`apple-aiml-research/ml-flito`](https://github.com/apple-aiml-research/ml-flito)** (Apple AMLR Model License — non-commercial research/testing only) — FLiTo MLX model architecture and checkpoints (`apple/FLiTo`).
- **[`apple-aiml-research/ml-sharp`](https://github.com/apple-aiml-research/ml-sharp)** (Apple AMLR Model License — non-commercial research/testing only) — SHARP monocular 3D Gaussian Splat predictor (`apple/Sharp`).
- **[`microsoft/TRELLIS`](https://huggingface.co/microsoft/TRELLIS-image-large)** & **[`microsoft/TRELLIS.2-4B`](https://huggingface.co/microsoft/TRELLIS.2-4B)** (MIT) — Sparse structure decoder & 3D PBR generation weights.
- **[`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2)** via `timm` (Apache-2.0) — DINOv2 ViT-L/14 backbone weights.
- **[`tazmannner/ComfyUI-H3-Splat`](https://github.com/tazmannner/ComfyUI-H3-Splat)** (MIT) — Community inspiration for the neutral-void MiniMax H3 360° orbit → 3D Gaussian Splat pipeline, adapted here into a CUDA-free Apple Silicon MLX/MPS + Depth Anything 3 workflow.
- **[`ArthurBrussee/brush`](https://github.com/ArthurBrussee/brush)** (Apache-2.0) — Cross-platform WebGPU/Metal 3D Gaussian Splatting trainer compatible with the COLMAP + RGBA datasets exported by `AtlantisMultiViewDA3ToSplat`.
- **[`Comfy-Org/ComfyUI`](https://github.com/comfyanonymous/ComfyUI)** (GPL-3.0, host application) — Built-in native 3D nodes & reference workflows (`Pixal3D`, `UltraTex`, `MoGe`, `TripoSplat`, `Depth Anything 3`, `SAM 3D Body`, `SplatToMesh`, `RenderSplat`).

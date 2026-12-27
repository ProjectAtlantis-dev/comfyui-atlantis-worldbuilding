# ComfyUI Atlantis Worldbuilding Studio

Local 3D worldbuilding, PBR material synthesis, 360° HDRI skyboxes, Apple Silicon MLX/MPS 3D Gaussian Splats, MiniMax H3 360° orbit-to-splat-to-GLB reconstruction, terrain erosion & biome export, prop scattering, layered parallax scene splitting, multi-view video-to-3D, and 3D character animation & auto-rigging for ComfyUI — **100% local on Apple Silicon (M1–M5), zero external API calls**.

## Apple Silicon Hardware & Unified RAM Guide

All nodes and workflows run on **Apple Silicon Macs (M1, M2, M3, M4, M5 — Pro, Max, and Ultra)** with macOS Metal (MLX + PyTorch MPS). Nothing is hardcoded to a single chip generation; the main constraint across workflows is **Unified RAM**:

| Unified RAM Tier | What Runs Smoothly |
| --- | --- |
| **16 GB – 24 GB** | All pure geometry/terrain/PBR utility nodes, `MoMask` text-to-motion, `AtlantisAutoRigAndSkin`, `DA3` multiview (`fp32`), `MoGe 2`, `TripoSplat`, `Brush` Metal 3DGS, `Apple FLiTo` (MLX), `Apple SHARP` (MPS), and `MLXComfyTatamiPBR` (`4-bit`). |
| **32 GB – 48 GB** | Everything above plus `MLXComfyTatamiPBR` (`8-bit`), `Qwen-Image 2.1 Turbo` (`8-bit`), `TRELLIS.2` + `Pixal3D` BF16, `UltraTex` BF16, and `SAM 3D Body`. |
| **64 GB – 128+ GB** | Full studio suite including **MiniMax H3 MLX INT8** 360° orbit-to-splat-to-GLB (`stream_blocks=False` keeps all 50 DiT blocks resident; 48 GB Macs can enable `stream_blocks=True` with smaller `stream_block_group_size`). |

## Nodes (`worldbuilding/atlantis`)

### PBR Materials & 360° Skyboxes
1. **`MLX Comfy Tatami PBR (5 Maps)` (`MLXComfyTatamiPBR`)** — Native Apple Silicon **MLX** port of [`Comfy-Org/Comfy-Tatami`](https://huggingface.co/Comfy-Org/Comfy-Tatami) (Apache-2.0) running `Qwen-Image-Edit-2509` in 8-bit/6-bit/4-bit MLX with zero-reload LoRA switching (`~2.65s/map` warm on M1 Ultra, **6.6× faster** than BF16 MPS) and optional circular-padded **`seamless_tiling`**.
2. **`Atlantis Seamless PBR & ORM Packer` (`AtlantisSeamlessPBR`)** — Synchronized 2-pass periodic seam-blending across all 5 PBR maps, **OpenGL ↔ DirectX** normal Y-flip, **ORM channel packing** (`R=AO, G=Roughness, B=Metallic`), and `NxN` tile preview.
3. **`Atlantis PBR 2-Material Biome Blender` (`AtlantisPBRMaterialBlend`)** — Height-aware PBR blending between two full material sets (e.g., rock + snow or stone + moss) with unit-normal re-normalization and ORM packing.
4. **`Atlantis 360° HDRI Skybox Builder & Exporter` (`Atlantis360HDRISkybox`)** — 360° horizontal seam repair, zenith/nadir pole blending, linear HDR highlight expansion, and pure-NumPy **Radiance `.hdr` (32-bit RGBE)** export.

### Apple ML Research 3D Gaussian Splats (Local MLX + MPS)
5. **`Apple FLiTo Image to 3D Splat (Native MLX)` (`AtlantisAppleFLiToMLX`)** — Pure Apple Silicon **MLX** re-implementation for [`apple-aiml-research/ml-flito`](https://github.com/apple-aiml-research/ml-flito) (zero `pytorch3d`, `open3d`, or `lightning` required): 1-step (`~5.8s` warm on M1 Ultra) or 4-step single-image → view-dependent degree-3 SH 3D Gaussian Splat (`SPLAT` + `.ply`), wireable into ComfyUI's `SplatToMesh` → `SaveGLB`.
6. **`Apple SHARP Photo to 3D Scene Splat (MPS)` (`AtlantisAppleSHARP`)** — Local MPS ComfyUI wrapper for [`apple-aiml-research/ml-sharp`](https://github.com/apple-aiml-research/ml-sharp): single scene photo → metric-scale 3D Gaussian Splat scene (`~1.18M` Gaussians, `SPLAT` + `.ply`).

> **NON-COMMERCIAL LICENSE WARNING (Apple AMLR):** `apple/FLiTo` and `apple/Sharp` pretrained checkpoints are released by Apple under the **Apple Machine Learning Research Model License (non-commercial research and testing only)**. Do **not** use outputs from these two nodes in commercial products. For commercial production assets, use the MIT / Apache-2.0 workflows below (`TRELLIS.2`, `MoGe 2`, `Depth Anything 3`, `Brush`, `Comfy-Tatami`, `MoMask`).

### Terrain, Scene Assembly, Parallax Worlds, H3-to-Splat, Video-to-3D & Engine Export
7. **`Atlantis Terrain Erosion, Biomes & UE/Unity Export` (`AtlantisTerrainErosionAndBiomes`)** — Vectorized hydraulic & thermal erosion, elevation/slope biome splatmaps (`grass`, `cliff`, `valley`, `snow`), plus true **16-bit PNG** and **Unreal/Unity `.r16` RAW** heightmap export.
8. **`Atlantis Heightmap to 3D PBR Terrain Mesh` (`AtlantisHeightmapToTerrain`)** — Displaced UV-mapped, normal/tangent-computed watertight PBR `MESH` with optional solid skirt/base.
9. **`Atlantis Terrain Prop Scatter & Scene Composer` (`AtlantisSceneScatter`)** — Poisson-spaced prop scattering snapped onto exact terrain surface height & slope with optional biome density masks, merging terrain + instances into one unified scene `MESH`.
10. **`Atlantis Layered 3D Scene Depth Splitter` (`AtlantisLayeredSceneSplit`)** — Splits image + depth into foreground cutout, midground, sky dome, and dilated background-inpaint mask to eliminate rubber-sheet stretching in parallax 3D scenes.
11. **`Atlantis Multi-View Video Keyframe Sampler` (`AtlantisVideoKeyframeSample`)** — Selects the sharpest evenly spaced frames (Laplacian blur scoring) from a pan/orbit video for multi-view 3D reconstruction.
12. **`Atlantis Multi-View DA3 to Merged 3D Mesh` (`AtlantisMultiViewDA3Merge`)** — Merges all world-aligned camera views from ComfyUI's built-in `Depth Anything 3 (multiview)` into one unified 3D environment `MESH` (`.glb`).
13. **`Atlantis H3 Orbit Subject Prep (Neutral Void)` (`AtlantisOrbitSubjectPrep`)** — Centers a BiRefNet-masked subject on a shadowless neutral mid-grey void sized to multiples of 32 for MiniMax H3 first+last-frame (`FL2V`) 360° orbital turnarounds.
14. **`Atlantis Multi-View DA3 to 3D Gaussian Splat (+Brush Dataset)` (`AtlantisMultiViewDA3ToSplat`)** — Fuses multi-view Depth Anything 3 poses/depth and per-frame BiRefNet foreground masks from a 360° orbit video into an oriented ComfyUI `SPLAT` (`.ply`) wired directly into `SplatToMesh` → `SaveGLB`, plus optional COLMAP `sparse/0` + RGBA dataset export for Metal 3DGS refinement via `ArthurBrussee/brush`.
15. **`Atlantis Game-Ready LOD Chain & Collision Exporter` (`AtlantisLODAndCollision`)** — Generates `LOD0` / `LOD1` / `LOD2` decimated meshes + watertight convex hull collision mesh and exports engine-named bundles for **Unreal (`UCX_`)**, **Godot (`-convcolonly`)**, or **Unity**.

### 3D Character Rigging, Animation, Part Segmentation & Vehicle Rigging (100% MIT / Apache-2.0, Zero Blender)
16. **`MoMask Text to 3D Animation (BVH + GLB, MIT)` (`AtlantisTextToMotion`)** — Apple Silicon MPS + BVH/GLB ComfyUI port of MIT [`EricGuo5513/momask-codes`](https://github.com/EricGuo5513/momask-codes) (`RVQ-VAE` + `MaskTransformer` + `ResidualTransformer`): prompt → 22-joint HumanML3D animation exported as standard **`.bvh`** + **animated skeletal `.glb`** preview without Blender.
17. **`Atlantis BVH Seamless Loop & Motion Cleaner` (`AtlantisBVHLoopAndClean`)** — Trims, Savitzky-Golay smooths, locks X/Z root drift for in-place game locomotion, and smoothly wraps frame `N` back to frame `0` (raised-cosine Euler angle blend) for any `.bvh` (from MoMask or `SAM 3D Body`).
18. **`Atlantis 3D Character Auto-Rig, Heat Skin & Animate (GLB)` (`AtlantisAutoRigAndSkin`)** — Fits an anatomical 22-bone Humanoid (Mixamo/HumanML3D) or 20-bone Quadruped skeleton to any T-pose/A-pose character `MESH`, computes sparse Laplacian heat-diffusion skin weights (`scipy.sparse`), and exports a genuine rigged/skinned (and optionally BVH-animated) glTF 2.0 `.glb` via `pygltflib`.
19. **`Atlantis 3D Mesh Auto-Part Segmenter (Multi-Node GLB)` (`AtlantisMeshPartSegmenter`)** — Automatically decomposes any monolithic `.glb` mesh into separate selectable objects inside **one assembled glTF 2.0 `.glb`** (preserving exact world positions, centered local pivots, UVs, and PBR textures like Blender's Outliner). Supports **Geometric** (shells + sharp creases + spectral), **SAM 2.1 Multi-View Semantic AI** (`facebook/sam2.1-hiera-small` via `transformers` on MPS, Apache-2.0), and **Hybrid** modes, plus optional local **Qwen3-VL** (`mlx-vlm`) automatic part naming.
20. **`Atlantis 3D Vehicle Auto-Rig & Animator (Cars, Tanks, Aircraft, Drones)` (`AtlantisVehicleAutoRig`)** — Automatically rigs **2/4/6-wheel ground vehicles** (`Chassis -> Steer -> Wheel_*`), **tracked tanks** (`Hull -> Track_L/R, Turret -> GunBarrel`), **helicopters** (`MainRotor + TailRotor`), **prop aircraft/jets** (`Propeller + Wing_L/R + Tail`), and **quadcopters/VTOL drones** (4 counter-rotating rotors) into a rigid glTF 2.0 hierarchy for Blender, Unreal (`ChaosVehicle`), Unity (`WheelCollider`), or Godot (`VehicleBody3D`), with optional baked spinning/steering/turret test animation.
21. **`HairDeck 3D Hair Cards & Spring Bones (Apache-2.0, MPS)` (`AtlantisHairDeck3D`)** — Apple Silicon MPS ComfyUI port of [`hyz317/HairDeck`](https://github.com/hyz317/HairDeck) (Apache-2.0 code & weights): generates game-ready UV-mapped 3D hair cards (`ImgSetDiT` + `CardVAE`), per-card 16-bin hair colors (`ColorDiT`), and rigged spring-bone physics chains (`ChainDiT`) from a single character portrait, with optional automatic skull-fitting onto any character `MESH` in one assembled multi-node `.glb`.

### Apple Silicon MLX Stage 06 Gaussian Splat Surgery, SH2 Refinement & QA (MIT, Zero CUDA)
22. **`Atlantis Splat Defect Surgery (MLX Metal, Stage 06A)` (`AtlantisSplatDefectSurgery`)** — Clean-room Apple Silicon **MLX Metal compute kernel** (`16×16` tiled EWA + hardware `atomic_float`) inspired by [`justianbuilds/OpenPersonGS`](https://github.com/justianbuilds/OpenPersonGS): computes exact per-splat visibility attribution $g_i = \sum_{p \in M} T_i(p)\alpha_i(p)$ on a 2D defect mask vs. protect mask and prunes, shrinks, pulls inward, attenuates, or visually highlights offending splats without touching protected surfaces.
23. **`Atlantis Splat SH2 Sheen Refine (MLX Metal, Stage 06B)` (`AtlantisSplatSH2RefineMLX`)** — Frozen-geometry differentiable **MLX Metal** SH2 (`K=9`) optimizer: freezes `positions`/`scales`/`rotations`/`opacities` and runs exact analytical Metal-kernel Adam optimization (`L1 + 5×5 DSSIM + directional SH L2 reg`) directly against a COLMAP+RGBA dataset (from `AtlantisMultiViewDA3ToSplat`) or multi-view images, optionally freezing protected skin/face splats while adding view-dependent fabric/armor sheen.
24. **`Atlantis Splat Multi-Elevation QA Sweep (MLX SH2)` (`AtlantisSplatQASweep`)** — Full view-dependent SH2 multi-elevation turntable QA renderer (`0° / +18° / -15°`) producing an image batch, labeled contact sheet, and JSON geometry/SH health report.

## Included Workflows (`example_workflows/`)

> **Note:** Zero third-party custom node packs are required. Workflows that generate initial concept images or MiniMax H3 orbit videos use sibling `ProjectAtlantis-dev` packs listed in the **Prerequisite Packs / Deps** column below (all available in ComfyUI Manager under publisher `projectatlantis`).

| Workflow | Pipeline | Prerequisite Packs / Deps | Min Unified RAM | Model License / Commercial Use |
| --- | --- | --- | --- | --- |
| `3D_MiniMax_H3_MLX_Image_to_Splat_and_GLB.json` | Single photo → BiRefNet Neutral Void → MiniMax H3 MLX 360° Orbit → DA3 Multiview (`fp32`) → 3D Gaussian Splat `.ply` + `SplatToMesh` → `.glb` + Brush COLMAP/RGBA dataset | [`ComfyUI-MiniMax-H3-MLX`](https://github.com/ProjectAtlantis-dev/ComfyUI-MiniMax-H3-MLX) (`minimax-h3-mac`) | **64 GB** (`48 GB` w/ `stream_blocks`) | MiniMax H3 Community + Apache-2.0 (DA3) + MIT (BiRefNet) |
| `3D_OpenPersonGS_Human_Turnaround_and_MLX_Refine.json` | Human portrait → Fixed-camera 360° self-rotation MiniMax H3 MLX turnaround → BiRefNet + DA3 Multiview → Splat + COLMAP dataset → **MLX Metal Stage 06B SH2 Sheen Refine** → **Multi-Elevation QA Contact Sheet (`0° / +18° / -15°`)** + `.ply` & `.glb` | [`ComfyUI-MiniMax-H3-MLX`](https://github.com/ProjectAtlantis-dev/ComfyUI-MiniMax-H3-MLX) (`minimax-h3-mac`) | **64 GB** (`48 GB` w/ `stream_blocks`; Stage 06 refine/QA alone: **16 GB**) | MiniMax H3 Community + Apache-2.0 (DA3) + MIT (BiRefNet & MLX Stage 06) |
| `3D_Brush_Trained_Splat_to_GLB.json` | Load Metal-trained Brush `.ply` (`Load3D`) → `File3DToSplat` → 360° Turntable Video + `SplatToMesh` → LODs/Collision `.glb` | External [`ArthurBrussee/brush`](https://github.com/ArthurBrussee/brush) CLI to train `.ply` (graph itself: none) | **16 GB** | Apache-2.0 (`ArthurBrussee/brush`) — Commercial-Safe |
| `3D_Mesh_Auto_Part_Segmentation_GLB.json` | Load any `.glb` → `AtlantisMeshPartSegmenter` (SAM 2.1 MPS + Geometric + optional Qwen3-VL naming) → Multi-Node Assembled `.glb` + Color Preview | None (this pack + ComfyUI built-ins; optional `mlx-vlm` for Qwen3-VL naming) | **16 GB** (Geometric/SAM2) / **24 GB** (w/ Qwen3-VL) | Apache-2.0 (SAM 2.1 & Qwen3-VL) + MIT — Commercial-Safe |
| `3D_Vehicle_AutoRig_and_Wheel_Animation_GLB.json` | Load any vehicle `.glb` → `AtlantisVehicleAutoRig` → Rigid `Chassis -> Steer -> Wheel_*` `.glb` + Rolling/Steering Test Animation | None (this pack + ComfyUI built-ins) | **8 GB** | MIT (Original Project Atlantis code) — Commercial-Safe |
| `3D_Character_HairDeck_HairCards_and_SpringBones_GLB.json` | Character portrait + optional character `.glb` → `RemoveBackground` (BiRefNet) → `HairDeck` (MPS) → UV-Mapped Colored Hair Cards `.glb` + Spring-Bone Physics JSON | None (this pack + ComfyUI built-ins; requires `dinov3_vitl16` weights under `models/worldbuilding/hairdeck/`) | **16 GB** | Apache-2.0 (`hyz317/HairDeck`) + DINOv3 License — Commercial-Safe |
| `3D_Character_Text_to_Animation_and_AutoRig_GLB.json` | Load any T-Pose `.glb` (`Load3D`) + Prompt → MoMask Text-to-Motion → Seamless BVH Loop → Rigged & Animated `.glb` | None (this pack + ComfyUI built-ins) | **16 GB** | MIT (`momask-codes` + original auto-rigger) — Commercial-Safe |
| `3D_Character_TPose_Turnaround_Sheet.json` | Prompt → T-Pose Front + Back + Side Orthographic Turnaround Sheet via Qwen-Image 2.1 MLX | [`comfyui-mlx-vision`](https://github.com/ProjectAtlantis-dev/comfyui-mlx-vision) (`MLXImageGenerate`, `MLXImageEdit`) | **32 GB** (`24 GB` at 4-bit) | Apache-2.0 (Qwen-Image) — Commercial-Safe |
| `3D_Apple_FLiTo_MLX_Image_to_3D_Splat_and_GLB.json` | Single image → Apple FLiTo (pure MLX) → 3D Splat `.ply` + `SplatToMesh` → LODs/Collision `.glb` | Optional pip: `ml-flito` + `plibs` | **16 GB** | **Apple AMLR — Non-Commercial Research Only** |
| `3D_Apple_SHARP_Photo_to_3D_Scene_Splat.json` | Single scene photo → Apple SHARP (MPS) → metric 3D Gaussian Splat `.ply` | Optional pip: `ml-sharp` | **16 GB** | **Apple AMLR — Non-Commercial Research Only** |
| `3D_World_Terrain_Erosion_Biomes_and_UE_Export.json` | Prompt → Tatami PBR → Hydraulic Erosion + Biome Splatmap + 16-bit/`.r16` → PBR Terrain + Unreal LODs | [`comfyui-mlx-vision`](https://github.com/ProjectAtlantis-dev/comfyui-mlx-vision) (`MLXImageGenerate`) | **24 GB** (`16 GB` at 4-bit) | Apache-2.0 (Comfy-Tatami) + MIT — Commercial-Safe |
| `3D_World_Seamless_PBR_and_Terrain_GLB.json` | Prompt → Seamless MLX Tatami PBR → ORM Pack + 2×2 Preview → Displaced PBR Terrain `.glb` | [`comfyui-mlx-vision`](https://github.com/ProjectAtlantis-dev/comfyui-mlx-vision) (`MLXImageGenerate`) | **24 GB** (`16 GB` at 4-bit) | Apache-2.0 (Comfy-Tatami) + MIT — Commercial-Safe |
| `3D_World_360_HDRI_Skybox.json` | Prompt → 2:1 360° Panorama → Seam/Pole Fix → Radiance `.hdr` Skybox | [`comfyui-mlx-vision`](https://github.com/ProjectAtlantis-dev/comfyui-mlx-vision) (`MLXImageGenerate`) | **24 GB** (`16 GB` at 4-bit) | Apache-2.0 (Qwen-Image) + MIT — Commercial-Safe |
| `3D_World_Layered_Parallax_Scene_Split.json` | Photo → Depth Anything 3 → FG/Mid/Sky Split + Dilated Inpaint Mask → MLX Background Inpaint | [`comfyui-mlx-vision`](https://github.com/ProjectAtlantis-dev/comfyui-mlx-vision) (`MLXImageEdit`) | **24 GB** (`16 GB` at 4-bit) | Apache-2.0 (DA3 & Qwen) + MIT — Commercial-Safe |
| `3D_World_Video_to_3D_Environment_DA3.json` | Pan/Orbit Video → Sharp Keyframes → DA3 Multiview (`fp32`) → Merged 3D Environment `.glb` | None (this pack + ComfyUI built-ins) | **16 GB** | Apache-2.0 (Depth Anything 3) + MIT — Commercial-Safe |
| `MLX_PBR_Comfy_Tatami_Image_to_Material.json` | Surface photo → 5 PBR maps via `MLXComfyTatamiPBR` | None (this pack + ComfyUI built-ins) | **24 GB** (`16 GB` at 4-bit) | Apache-2.0 (Comfy-Tatami) — Commercial-Safe |
| `MLX_PBR_Comfy_Tatami_Text_to_Material.json` | Prompt → `MLXImageGenerate` → 5 PBR maps via `MLXComfyTatamiPBR` | [`comfyui-mlx-vision`](https://github.com/ProjectAtlantis-dev/comfyui-mlx-vision) (`MLXImageGenerate`) | **24 GB** (`16 GB` at 4-bit) | Apache-2.0 (Comfy-Tatami) — Commercial-Safe |
| `3D_TRELLIS2_Pixal3D_Image_to_PBR_GLB.json` | Single image → ComfyUI native `Pixal3D` + `TRELLIS.2` (BF16) → PBR `.glb` | None (ComfyUI built-in nodes) | **32 GB** | MIT (`TRELLIS.2`) — Commercial-Safe |
| `3D_UltraTex_Mesh_Retexture.json` | Untextured `.glb` + style ref → ComfyUI native `UltraTex` (BF16) → PBR texture bake | None (ComfyUI built-in nodes) | **32 GB** | Check upstream UltraTex model license |
| `3D_MoGe_360_Panorama_to_World_Mesh.json` | 360° panorama → ComfyUI native `MoGe 2` → 3D environment shell `.glb` | None (ComfyUI built-in nodes) | **16 GB** | MIT (`microsoft/MoGe`) — Commercial-Safe |
| `3D_TripoSplat_Image_to_Gaussian_Splat.json` | Single image → ComfyUI native `TripoSplat` → 3D Gaussian Splat `.ply`/`.spz` | None (ComfyUI built-in nodes) | **16 GB** | Check upstream `VAST-AI/TripoSplat` license |
| `3D_SAM3DBody_Video_to_3D_Mocap.json` | Video/image → ComfyUI native `SAM 3D Body` → 3D pose, `.bvh` & skeletal `.glb` | None (ComfyUI built-in nodes) | **24 GB** | SAM License (`facebook/sam-3d-body`) |

## What We Built vs. Upstream Models & Code

We keep strict separation between original Project Atlantis code, our Apple Silicon ports/adapters, and third-party models:

- **100% Original Project Atlantis Code (MIT, zero copied upstream code):**
  - `h3_splat.py` (`AtlantisOrbitSubjectPrep`, `AtlantisMultiViewDA3ToSplat` — neutral-void prep, oriented surfel-normal voxel-merged DA3-to-SPLAT, and COLMAP+RGBA dataset exporter for Brush)
  - `splat_refine_mlx.py` (`AtlantisSplatDefectSurgery`, `AtlantisSplatSH2RefineMLX`, `AtlantisSplatQASweep` — clean-room Apple Silicon MLX custom Metal compute kernels with `16×16` tiled EWA rasterization and hardware `atomic_float` scatter for exact Stage 06A visibility attribution, frozen-geometry Stage 06B differentiable SH2 refinement, and multi-elevation SH2 QA sweeps)
  - `terrain_pro.py` (`AtlantisTerrainErosionAndBiomes`, `AtlantisPBRMaterialBlend`)
  - `scene_tools.py` (`AtlantisSceneScatter`, `AtlantisLayeredSceneSplit`, `AtlantisLODAndCollision`, `AtlantisVideoKeyframeSample`, `AtlantisMultiViewDA3Merge`)
  - `character_rig_motion.py` (`AtlantisBVHLoopAndClean`, `AtlantisAutoRigAndSkin` — anatomical skeleton fitting, sparse Laplacian heat-diffusion skinning, and `pygltflib` rigged/animated glTF 2.0 export)
  - `mesh_parts_vehicle.py` (`AtlantisMeshPartSegmenter`, `AtlantisVehicleAutoRig` — headless OpenCV face-ID multi-view renderer, 3D superpatch SAM 2.1 graph lifting, multi-node assembled glTF 2.0 pivot/hierarchy packer, and rigid wheel/steer/chassis vehicle rigger + drive animator)
  - `__init__.py` utility nodes (`AtlantisSeamlessPBR`, `Atlantis360HDRISkybox`, `AtlantisHeightmapToTerrain`)
- **Project Atlantis Apple Silicon MLX / MPS Ports & Exporters (for upstream model weights):**
  - `tatami_mlx.py` (`MLXComfyTatamiPBR`) — Original MLX inference engine with zero-reload LoRA switching & circular-padded seamless tiling loading `Comfy-Org/Comfy-Tatami` weights.
  - `apple_3d.py` (`AtlantisAppleFLiToMLX`) — Clean-room pure-MLX re-implementation of FLiTo's DINOv2 + Perceiver + sparse/Gaussian decoder (eliminating CUDA/`pytorch3d`/`open3d`/`lightning`) loading `apple/FLiTo` weights; plus `AtlantisAppleSHARP`, an MPS ComfyUI wrapper for Apple's `sharp` package.
  - `character_rig_motion.py` + `vendor_momask/` (`AtlantisTextToMotion`) — Vendors MIT model classes from `EricGuo5513/momask-codes` (original `LICENSE` preserved); **our engineering work** replaced legacy `git+clip` with Hugging Face `transformers` CLIP for Apple Silicon MPS & Python 3.14, deduplicated CLIP in RAM across both transformers, wrote `joints_to_bvh()` (pelvis/bone ZYX rotation solver + `.bvh` writer), and wrote `_build_animated_skeleton_glb()` (zero-Blender playable animated glTF 2.0 preview).
  - `hairdeck_mps.py` + `vendor_hairdeck/` (`AtlantisHairDeck3D`) — Vendors Apache-2.0 inference modules from `hyz317/HairDeck` (original `LICENSE` preserved); **our engineering work** replaced the `torch.hub` `facebookresearch/dinov3` git clone with `transformers.DINOv3ViTModel`, removed SAM 3 / Blender / `pyrender` dependencies in favor of ComfyUI's built-in BiRefNet + white-void portrait framing, cleaned YARA triggers, and added automatic character-skull fitting into an assembled multi-node `.glb`.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ProjectAtlantis-dev/comfyui-atlantis-worldbuilding.git
pip install --no-deps mflux
pip install scipy plyfile pygltflib
# Optional (for Apple FLiTo & SHARP nodes — Apple AMLR non-commercial research license):
pip install --no-deps "https://github.com/apple-aiml-research/ml-sharp/archive/refs/heads/main.tar.gz"
pip install --no-deps "https://github.com/apple-aiml-research/ml-flito/archive/refs/heads/main.tar.gz"
```

## Credits & Upstream Licenses

- **[`hyz317/HairDeck`](https://github.com/hyz317/HairDeck)** (Apache-2.0 code & checkpoints) — `CardVAE`, `ImgSetDiT`, `ColorDiT`, and `ChainDiT` hair-card & spring-bone physics inference architecture in `vendor_hairdeck/`.
- **[`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)** (DINOv3 License) — Visual feature encoder used by HairDeck (`transformers.DINOv3ViTModel`).
- **[`EricGuo5513/momask-codes`](https://github.com/EricGuo5513/momask-codes)** (MIT, Copyright (c) 2023 Chuan Guo; checkpoints via `pgarces/momask-checkpoints`) — RVQ-VAE, Masked Transformer, and Residual Transformer architecture in `vendor_momask/`.
- **[`Comfy-Org/Comfy-Tatami`](https://huggingface.co/Comfy-Org/Comfy-Tatami)** (Apache-2.0) — Tatami PBR LoRA weights, Marigold v2 VAEs, and conditioning embeddings.
- **[`filipstrand/mflux`](https://github.com/filipstrand/mflux)** (MIT) — Apple Silicon MLX `QwenTransformer` implementation and quantization primitives.
- **[`apple-aiml-research/ml-flito`](https://github.com/apple-aiml-research/ml-flito)** (Apple AMLR Model License — **non-commercial research/testing only**) — FLiTo architecture and checkpoints (`apple/FLiTo`).
- **[`apple-aiml-research/ml-sharp`](https://github.com/apple-aiml-research/ml-sharp)** (Apple AMLR Model License — **non-commercial research/testing only**) — SHARP monocular 3D Gaussian Splat predictor (`apple/Sharp`).
- **[`justianbuilds/OpenPersonGS`](https://github.com/justianbuilds/OpenPersonGS)** (MIT) — Algorithmic inspiration for the fixed-camera 360° human self-rotation turnaround prompt, Stage 06A per-splat visibility-attribution defect surgery, Stage 06B frozen-geometry SH2 directional sheen refinement, and `0° / +18° / -15°` multi-elevation QA sweep, re-implemented from scratch in Apple Silicon MLX Metal compute kernels (`splat_refine_mlx.py`) with zero CUDA/`gsplat`.
- **[`tazmannner/ComfyUI-H3-Splat`](https://github.com/tazmannner/ComfyUI-H3-Splat)** (MIT) — Community inspiration for the neutral-void MiniMax H3 360° orbit → 3D Gaussian Splat pipeline, adapted here into a CUDA-free Apple Silicon MLX/MPS + Depth Anything 3 workflow.
- **[`ArthurBrussee/brush`](https://github.com/ArthurBrussee/brush)** (Apache-2.0) — Cross-platform WebGPU/Metal 3D Gaussian Splatting trainer compatible with the COLMAP + RGBA datasets exported by `AtlantisMultiViewDA3ToSplat`.
- **[`microsoft/TRELLIS`](https://huggingface.co/microsoft/TRELLIS-image-large)** & **[`microsoft/TRELLIS.2-4B`](https://huggingface.co/microsoft/TRELLIS.2-4B)** (MIT) — Sparse structure decoder & 3D PBR generation weights.
- **[`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2)** via `timm` (Apache-2.0) — DINOv2 ViT-L/14 backbone weights.
- **[`facebook/sam2.1-hiera-small`](https://huggingface.co/facebook/sam2.1-hiera-small)** via `transformers` (Apache-2.0) — Semantic 2D multi-view part mask generator powering `AtlantisMeshPartSegmenter`'s SAM2 & Hybrid modes on Apple Silicon MPS.
- **[`gtangg12/samesh`](https://github.com/gtangg12/samesh)** (MIT) — Algorithmic inspiration for lifting multi-view SAM2 2D masks onto 3D mesh faces.
- **[`Comfy-Org/ComfyUI`](https://github.com/comfyanonymous/ComfyUI)** (GPL-3.0, host application) — Built-in native 3D nodes & reference workflows (`Pixal3D`, `UltraTex`, `MoGe`, `TripoSplat`, `Depth Anything 3`, `SAM 3D Body`, `SplatToMesh`, `RenderSplat`, `Get3DComponents`).

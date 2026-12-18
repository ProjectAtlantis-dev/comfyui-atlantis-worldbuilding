# ComfyUI Atlantis Worldbuilding Studio

Local 3D worldbuilding, game-ready PBR material synthesis, 360° HDRI skyboxes, and 3D terrain export for ComfyUI — engineered for **Apple Silicon (Metal MLX + MPS)** with zero external API calls.

## Nodes (`worldbuilding/atlantis`)

### 1. `MLX Comfy Tatami PBR (5 Maps)` (`MLXComfyTatamiPBR`)
- Native Apple Silicon **MLX** port of [`Comfy-Org/Comfy-Tatami`](https://huggingface.co/Comfy-Org/Comfy-Tatami) (Apache-2.0) running the 60-layer `Qwen-Image-Edit-2509` transformer in **8-bit MLX** (`~24 GB` peak RAM, `0.99993` correlation vs BF16) or **4-bit MLX** (`~13 GB` RAM for 32 GB Macs).
- Dynamic zero-reload LoRA switching generates all **5 matched PBR maps** (`basecolor`, `normal`, `height`, `roughness`, `ao`) from **one node** (`~2.65s/map` warm on M1 Ultra — **6.6× faster** than BF16 MPS).
- Includes optional **`seamless_tiling`** mode using circular-padded VAE + diffusion context so all 5 PBR maps wrap smoothly across tile boundaries.
- Automatically uses local `models/diffusion_models/qwen_image_edit_2509_bf16.safetensors` when present, or auto-downloads pre-quantized `mflux-community/qwen-image-edit-2509-mflux-q{8,4}` transformer shards and `Comfy-Org/Comfy-Tatami` LoRAs/VAEs/embeddings on first run.

### 2. `Atlantis Seamless PBR & ORM Packer` (`AtlantisSeamlessPBR`)
- Synchronized 2-pass separable raised-cosine periodic border wrapping across all 5 PBR maps (`basecolor`, `normal`, `height`, `roughness`, `ao`, `metallic`) with unit-vector normal re-normalization.
- **OpenGL (`+Y Up` — Blender / Godot / Three.js) ↔ DirectX (`-Y Down` — Unreal / Unity)** normal-map convention switch.
- Packs **`orm_map`** (`R = AO`, `G = Roughness`, `B = Metallic`) for glTF/GLB, Unreal Engine, Unity, Godot, and Three.js, plus an `NxN` **`tile_preview`** sheet to verify seamless repetition.

### 3. `Atlantis 360° HDRI Skybox Builder & Exporter` (`Atlantis360HDRISkybox`)
- Eliminates horizontal 360° wrap seams and zenith/nadir polar pinching on 2:1 equirectangular panoramas.
- Decodes sRGB to linear light and expands bright sky/sun highlights by configurable EV stops (`hdr_exposure_stops`) so 3D engine IBL lighting casts crisp directional shadows.
- Writes native **Radiance `.hdr` (32-bit RGBE)** files directly to `ComfyUI/output/`.

### 4. `Atlantis Heightmap to 3D PBR Terrain Mesh` (`AtlantisHeightmapToTerrain`)
- Converts any heightmap/depth map plus optional `basecolor`, `normal`, and `orm_map` into a UV-mapped, normal/tangent-computed watertight **ComfyUI `MESH`** (with optional solid side-wall skirt & bottom cap).
- Connects directly into ComfyUI's built-in `SaveGLB` and `MeshToFile3D` nodes.

## Included Workflows (`example_workflows/`)

All workflows run **100% locally** on Apple Silicon (MLX + MPS) with zero external APIs:

| Workflow | Pipeline |
| --- | --- |
| `MLX_PBR_Comfy_Tatami_Image_to_Material.json` | Surface photo → 5 PBR maps via `MLXComfyTatamiPBR` |
| `MLX_PBR_Comfy_Tatami_Text_to_Material.json` | Prompt → `MLXImageGenerate` → 5 PBR maps via `MLXComfyTatamiPBR` |
| `3D_World_Seamless_PBR_and_Terrain_GLB.json` | Prompt → Seamless MLX Tatami PBR → ORM Pack + 2×2 Preview → Displaced PBR Terrain `.glb` |
| `3D_World_360_HDRI_Skybox.json` | Prompt → 2:1 360° Panorama → Seam/Pole Fix → Radiance `.hdr` Skybox |
| `3D_TRELLIS2_Pixal3D_Image_to_PBR_GLB.json` | Single image → ComfyUI native `Pixal3D` + `TRELLIS.2` (BF16) → Remesh/UV/Bake → PBR `.glb` |
| `3D_UltraTex_Mesh_Retexture.json` | Untextured `.glb` + style image → ComfyUI native `UltraTex` (BF16) → 2K/4K PBR texture bake |
| `3D_MoGe_360_Panorama_to_World_Mesh.json` | 360° panorama → ComfyUI native `MoGe 2` → 3D environment shell `.glb` |
| `3D_TripoSplat_Image_to_Gaussian_Splat.json` | Single image → ComfyUI native `TripoSplat` → 3D Gaussian Splat `.ply` |
| `3D_SAM3DBody_Video_to_3D_Mocap.json` | Video/image → ComfyUI native `SAM 3D Body` → 3D pose, face expression, `.bvh` & skeletal `.glb` |

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ProjectAtlantis-dev/comfyui-atlantis-worldbuilding.git
pip install --no-deps mflux
```

> **Note:** For Text-to-Material, Terrain, and 360° Skybox workflows that start with `MLXImageGenerate`, also install [`ProjectAtlantis-dev/comfyui-mlx-vision`](https://github.com/ProjectAtlantis-dev/comfyui-mlx-vision). All native 3D mesh/splat/mocap workflows require ComfyUI v0.47+.

## Credits & Upstream Licenses

This repository is MIT-licensed original wrapper/utility code and builds upon or pairs with the following upstream open-source projects and open-weight models:

- **[`Comfy-Org/Comfy-Tatami`](https://huggingface.co/Comfy-Org/Comfy-Tatami)** (Apache-2.0) — Tatami PBR LoRA weights, Marigold v2 VAEs, and conditioning embeddings.
- **[`filipstrand/mflux`](https://github.com/filipstrand/mflux)** (MIT) — Apple Silicon MLX `QwenTransformer` implementation and quantization primitives used by `MLXComfyTatamiPBR`.
- **[`Comfy-Org/ComfyUI`](https://github.com/comfyanonymous/ComfyUI)** (GPL-3.0, core host application) — Built-in native 3D nodes and reference workflow templates adapted for Apple Silicon BF16/FP16 execution in `example_workflows/`:
  - **TRELLIS.2** ([`microsoft/TRELLIS.2-4B`](https://huggingface.co/microsoft/TRELLIS.2-4B), MIT / [`Comfy-Org/TRELLIS.2`](https://huggingface.co/Comfy-Org/TRELLIS.2)) & **Pixal3D** ([`Comfy-Org/Pixal3D`](https://huggingface.co/Comfy-Org/Pixal3D))
  - **UltraTex** ([`Comfy-Org/UltraTex`](https://huggingface.co/Comfy-Org/UltraTex))
  - **MoGe** ([`microsoft/MoGe`](https://github.com/microsoft/MoGe), MIT / [`Comfy-Org/MoGe`](https://huggingface.co/Comfy-Org/MoGe))
  - **TripoSplat** ([`VAST-AI/TripoSplat`](https://huggingface.co/VAST-AI/TripoSplat))
  - **SAM 3D Body** ([`facebook/sam-3d-body`](https://huggingface.co/facebook/sam-3d-body) / [`Comfy-Org/sam-3d-body`](https://huggingface.co/Comfy-Org/sam-3d-body))

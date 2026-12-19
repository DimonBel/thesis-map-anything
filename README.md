# Meta MapAnything on thesis scenes — showcase

Local run of **Meta MapAnything** (Apache 2.0 checkpoint) on the thesis `templeRing` scene, with an honest record of what fit on the 4 GB GPU, what did not, and how it compares with the existing photogrammetry baseline.

- **Live site:** https://dimonbel.github.io/thesis-map-anything/
- **Repository:** https://github.com/DimonBel/thesis-map-anything
- **Primary result:** `templeRing_2v518_hybrid_h32` — 2 masked views, 518×392, finite outputs, 5.80 MB vertex-colored GLB.
- **Machine-readable results:** [`results.json`](results.json)
- **Everything was run locally** (no cloud inference, no image uploads). Only `showcase/map-anything/` and this repo were written; data and the `obj3d-agents` venv were read-only.

## 1. What ran

| Run tag (`outputs/<tag>/`) | Views (frame indices) | Input res (H×W) | Status | Valid pixels | Mesh verts / tris | GLB / PLY | Inference | Total wall | Peak RAM | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `templeRing_2v518_hybrid_h32` **(primary)** | 2 (0, 12 → frames 1, 13) | 392×518 | finite, valid; postprocessed offline after a PNG-save bug | 113,367 | 113,044 / 219,294 | 5,799,216 B / 1,814,115 B | 33.8 s | 174.7 s | 6,905 MB | 3,240 MiB reserved (3,067 alloc.); device +3,317 MiB over both run-start baseline and sampled min (381 MiB) |
| `templeRing_4v392_arc_hybrid_h32` | 4 (0, 4, 8, 12 → frames 1, 5, 9, 13) | 294×392 | finite, valid; **messy** (overlapping sheets, black streaks) | 114,697 | 114,370 / 219,502 | 5,840,924 B / 1,835,395 B | 22.6 s | 100.8 s | 7,492 MB | 3,106 MiB reserved (2,937.5 alloc.); device +3,177 MiB over run-start 370 MiB baseline / +3,188 MiB over sampled 359 MiB min |
| `templeRing_4v392_hybrid_h32` | 4 (0, 12, 24, 36 → frames 1, 13, 25, 37) | 294×392 | finite, valid; **4 disconnected shells** (too little overlap) | 116,541 | 116,133 / 223,376 | 5,936,788 B / 1,864,899 B | 41.8 s | 136.9 s | 5,339 MB | 3,106 MiB reserved (2,937.5 alloc.); device +3,196 MiB over run-start 381 MiB baseline / +3,227 MiB over sampled 350 MiB min |

- Total wall = script start to result save, including cold/warm model load from local weights (132.4 s, 73.4 s, 84.0 s respectively). Peak RAM = this process's peak working set during that process (includes loading; the machine had other workers).
- VRAM peak = `torch.cuda.max_memory_reserved()`; sampled device total from `nvidia-smi` minus the used memory at the start of the run (`gpu_total_used_peak_delta_over_baseline_mib`) or minus the sampled minimum (`gpu_total_used_peak_delta_over_min_mib`) is reported as "device +…"; other processes held ~350–381 MiB at run start. The 2-view 518 run peaked at **3,240 MiB = 3.16 GiB (≈3.40 GB decimal)** reserved, marginally above the ~3.2 GB soft target; the 4-view runs stayed at 3,106 MiB = 3.03 GiB reserved / ~3.11–3.15 GiB device delta over the sampled minimum.
- Per-run GPU deltas (MiB): run-start baseline / sampled minimum / sampled peak total / delta over baseline / delta over sampled min = 381 / 381 / 3,698 / 3,317 / 3,317 (2v518); 370 / 359 / 3,547 / 3,177 / 3,188 (arc 4v); 381 / 350 / 3,577 / 3,196 / 3,227 (90° 4v). Torch peak allocated values: 3,067.0 / 2,937.5 / 2,937.5 MiB. Weights on GPU after loading: 2,545 MiB.
- Every run applied the dataset object masks to the input frames (background set to black), used image-only mode (no COLMAP intrinsics/poses), `apply_mask=True`, `mask_edges=True`, `apply_confidence_mask=False`.
- Metrics per view (from `runtime.json`):
  - 2v518: view0 50,884 valid px (25.1%), median z 12.037; view1 62,483 px (30.8%), median z 9.584; metric scaling factor 6.4736.
  - 4v arc: 26,703 (23.2%), 32,504 (28.2%), 21,675 (18.8%), 33,815 (29.3%); metric scaling factor 6.3343.
  - 4v 90°: 26,879 (23.3%), 33,794 (29.3%), 26,569 (23.1%), 29,299 (25.4%); metric scaling factor 6.2008.

### Honest quality read

- **2v518 (primary):** recognizable front of the temple, cleanest of the three; still only one side, pale vertex-colored pixel-grid sheets, a few isolated floaters, and openings partly filled in view 0. It looks lighter/yellower than the baseline.
- **4v arc (frames 1, 5, 9, 13):** one rough block (bbox extent 6.68 × 5.01 × 5.92 units) but stacked misaligned sheets and black streaks from masked/background pixels; not render-ready.
- **4v 90° (frames 1, 13, 25, 37):** four separate partial shells that do not align; bbox extent 7.67 × 6.53 × 11.22 units (depth nearly 2× the 2-view result). Useful negative evidence for view spacing without global alignment.
- No quantitative accuracy (Chamfer, F-score, pose error, PSNR) was computed. **Visual similarity is not geometric accuracy.**

## 2. Model, weights and data

- **Model:** `facebook/map-anything-apache` (Apache 2.0), HF revision `00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a`, released 20 Jan 2026 per model card.
  - `weights/model.safetensors`: 4,914,062,480 B, F32, 736 tensors, SHA-256 `fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201`.
  - `weights/config.json`: 5,776 B; `weights/README.md`: 1,374 B.
  - Code: https://github.com/facebookresearch/map-anything at commit `b9e220cd778b8559e8a868a553bc6890e684ae94` (package version 1.1.4), cloned to `repo/` and installed editable **unmodified**.
  - Model architecture per config: DINOv2 ViT-g/14 24-layer encoder (1536-d), 16-layer multi-view attention (`aat_16_layers_dinov2_vitg_init`), DPT+pose heads; 1,261.87 M parameters by meta state-dict count. The `dpt_feature_head.*` state-dict keys are aliases of `dense_head.0.*`; 76 alias keys were mapped via safetensors metadata.
  - Other variant `facebook/map-anything` is CC-BY-NC 4.0 and was not used.
- **Data (read-only external thesis input):** `obj3d-agents/output/scenes/templeRing/` (a sibling of `showcase/` in the thesis workspace; not part of this repo). `scripts/run_inference.py` resolves that sibling root by default and accepts `OBJ3D_SCENES_DIR` to point elsewhere.
  - 47 selected input PNGs at 640×480; matching 47 object masks (255 = object); COLMAP sparse model present but **not used** as model input.
  - Baseline comparison: `final/object_display.glb` (61,913,056 B; 819,427 faces; 2,458,281 vertices) and its shared web copy `_shared/baseline/templeRing.glb` (1,952,752 B; 64,979 faces; 32,551 vertices; vertex-color bake, no texture, per `_shared/baseline/baseline.json`; copied into the site as `assets/baseline_templeRing.glb`).
  - Baseline stage stats from the scene's read-only `stats.json` files: cameras 102.778 s (peak RSS 612.2 MB, VRAM 409 MB), photogrammetry reconstruct 220.836 s (741.6 MB, 609 MB), export 374.447 s (8219.1 MB, 650 MB), all 47 views.
- **Second scene (`bust`):** not attempted (time/VRAM budget; only `templeRing` was run).

## 3. Environment and installation

Machine: Windows 10, Intel i3-10100 (4c/8t), 16 GB RAM, NVIDIA GTX 1650 SUPER 4 GB (sm_75, ~3.4–3.55 GB free at idle), Python 3.12.10.

Run from the project directory (`showcase/map-anything/`):

```powershell
git clone --depth 1 https://github.com/facebookresearch/map-anything.git repo
# repo HEAD: b9e220cd778b8559e8a868a553bc6890e684ae94

# own venv (never touched the sibling obj3d-agents/.venv)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -e .\repo
# ^ pip's resolution replaced the cu126 torch/torchvision with PyPI torch 2.16.0 / torchvision 0.29.2.
# Fix (cached wheels, --no-deps):
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.9.1+cu126 torchvision==0.24.1+cu126 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -c "import torch,torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
# -> 2.9.1+cu126 0.24.1+cu126 True
```

Resulting packages: mapanything 1.1.4 (editable), uniception 0.1.7, huggingface_hub 2.8.0, safetensors 0.8.0, transformers 5.27.1 (not used directly), timm 1.0.32, trimesh 5.2.5, opencv-python-headless 4.10.0.84, rerun-sdk 0.46.1, numpy 2.5.5.

Weights were downloaded directly into the project dir (not the global HF cache):

```powershell
# from the project directory (showcase/map-anything)
New-Item -ItemType Directory -Force .\weights
$base = "https://huggingface.co/facebook/map-anything-apache/resolve/00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
curl.exe -L -sS -o .\weights\config.json "$base/config.json"
curl.exe -L -sS -o .\weights\README.md "$base/README.md"
curl.exe -L -C - --retry 5 --retry-delay 5 -o .\weights\model.safetensors "$base/model.safetensors"
# completed size 4,914,062,480 B (~9–10 MB/s)
```

Install notes:
- Free disk before download: ~801.7 GB. Download 4.9 GB < 5 GB limit; never exceeded 5 GB per file.
- A pip invocation initially replaced cu126 torch with PyPI torch 2.16.0; it was restored before any inference (`torch.cuda.is_available() == True`).
- An early direct `MapAnything(**config)` call omitted `torch_hub_pretrained=False`, so upstream began downloading `dinov2_vitg14_pretrain.pth` (~3.2 GB partial); it was killed, the partial removed, and the constructor fixed to match `from_pretrained`'s `_from_pretrained` behavior. Final runs read weights only from `weights/model.safetensors`.
- `XFORMERS_DISABLED=1` was set, so PyTorch SDPA/eager attention paths were used. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` produced `UserWarning: expandable_segments not supported on this platform` and deprecation warnings; it had no measurable effect.

## 4. Low-memory strategy and exact failure history

`MapAnything.infer` wrapped the fp32 model in `torch.autocast`, but upstream explicitly disables autocast for (a) the geometric-input encoders and fusion and (b) the downstream dense/pose/scale heads. Those blocks assume fp32 weights. The final working configuration is a **hybrid**:

- Build the model on the `meta` device under `torch.device("meta")` (no RAM for random init), then stream the 736 F32 checkpoint tensors and keep them in fp32 (`ray_dirs_encoder`, `depth_encoder`, `cam_rot_encoder`, `cam_trans_encoder`, `cam_trans_scale_encoder`, `depth_scale_encoder`, `fusion_norm_layer`, `dense_head`, `dpt_feature_head`, `dpt_regressor_head`, `pose_head`, `scale_head` → 168 keys with aliases) or convert to fp16 (`encoder.*` DINOv2, `info_sharing.*`, `scale_token` → 568 keys). Load with `assign=True`; GPU holds 2,545 MiB of weights.
- Run DINOv2 + info-sharing under `torch.autocast("cuda", dtype=torch.float16)` with fp16 weights; cast features to fp32 at the entry of the disabled geometric block and back to fp16 at its exit; cast head inputs to fp32 and keep heads fp32.
- In-memory patches in `scripts/run_inference.py` (no edits to `repo/`):
  1. `convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap`: uses a float32 `torch.eye(4)` (upstream) which breaks mixed-dtype einsum with half tensors; replaced with a dtype-aware equivalent using the tensors' own dtype.
  2. `recover_pinhole_intrinsics_from_ray_directions`: `torch.linalg.solve` does not work on fp16 CUDA tensors; run it in float32 with a geometric-calculation fallback.

Chronological evidence (logs preserved in `outputs/logs_archive/`):

| Attempt | Configuration | Result / exact error | Log |
|---|---|---|---|
| A | All weights fp16 on GPU, standard `model.infer` | `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half` in `cam_trans_encoder` linear (autocast disabled block). 202.7 s wall, peak WS 7055 MB, sampled GPU peak 3875 MiB. | `run_templeRing_2v518_fp16.log` |
| B | All fp16 + forward pre-hooks casting inputs of every parameter-owning module to fp16 | Forward ran further; `RuntimeError: expected scalar type Half but found Float` in `convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap` (`einsum` fp32 `torch.eye` × half points). 221.9 s, 5663.5 MB, GPU peak 3477 MiB. | `run_templeRing_2v518_fp16_b.log` |
| C | All fp16 + hooks + in-memory dtype/intrinsics patches | No exception in forward (45.3 s, torch VRAM 2742.6/3004.0 MiB, total 206.4 s, RAM 5335.2 MB), but **all dense outputs NaN**: `depth_along_ray` NaN = 203,056/203,056, `conf` NaN = 203,056/203,056 per view; postprocess intrinsics regression failed (`singular`), geometric fallback produced 0 valid pixels. Stored `runtime.json` has `status: ok` only because no exception escaped. | `run_templeRing_2v518_fp16_d.log`, `outputs/templeRing_2v518_fp16/runtime.json` |
| D | Hybrid: fp16 DINOv2+info-sharing, fp32 geometric encoders, **fp16 heads**, fp32 inputs to disabled blocks | Forward finite for pose (`cam_trans`, `cam_quats`) and metric scale, but dense outputs still all NaN (`depth_along_ray`/`conf` 203,056 NaN per view, 0 valid pixels). 26.7 s inference, 193.1 s total, 4870.4 MB, torch VRAM 2888/3114 MiB. Stored `status: ok` because no exception escaped. | `run_templeRing_2v518_hybrid.log`, `outputs/templeRing_2v518_hybrid/runtime.json` |
| E | Hybrid + **fp32 heads** (`--fp32-heads`), 2 views @ 518×392 | Finite raw outputs (0 NaN / 0 Inf); inference 33.8 s, 174.7 s total, 6905.1 MB, torch VRAM 3067/3240 MiB. Saving then crashed: `TypeError: NumPy boolean array indexing assignment requires a 0 or 1-dimensional input, input has 2 dimensions` in `colorize_depth` (`vis` was 2-D, needed H×W×3). `raw_forward.pt` was already written. Bug fixed; `postprocess_from_raw.py` ran upstream `postprocess_model_outputs_for_inference` offline on `raw_forward.pt` + same masked views/args → 50,884 + 62,483 valid pixels. No inference rerun. | `run_templeRing_2v518_hybrid_h32.log`, `outputs/templeRing_2v518_hybrid_h32/runtime.json` |
| F | Same as E, 4 views (0,4,8,12) @ 392×294 | Complete success (exit 0), 22.6 s inference, 100.8 s total, 7491.6 MB, torch VRAM 2937.5/3106.0 MiB. No postprocess workaround needed. | `run_templeRing_4v392_arc_hybrid_h32.log` |
| G | Same as E, 4 views (0,12,24,36) @ 392×294 | Complete success (exit 0), 41.8 s inference, 136.9 s total, 5338.6 MB, torch VRAM 2937.5/3106.0 MiB. | `run_templeRing_4v392_hybrid_h32.log` |

No CUDA OOM occurred with the hybrid fp32-heads configuration; earlier attempts failed on dtype/NaN, not OOM. Attempts A–D are also recorded in `results.json → failed_attempts`.

**Record hygiene:** `outputs/<tag>/runtime.json` (and `views_meta.json` / `export/export_stats.json`) are strict JSON. Non-finite floats (for example `std` of single-element tensors such as `metric_scaling_factor` or camera translations) were rewritten as `null`; the NaN counts used as failure evidence remain integer fields in `raw_output_stats` and in `results.json`. `scripts/run_inference.py` and `scripts/postprocess_from_raw.py` now sanitize and write with `allow_nan=False`. Separately, the logs published under `site/evidence/logs/` are path-redacted copies (`<project>`, `<thesis>`, `<user>`, and `<path>` for residual truncated path fragments) of the unmodified logs kept locally in `outputs/logs_archive/`; `results.json` tracebacks are redacted the same way.

## 5. Exact commands that produced the results

Run from the project directory (`showcase/map-anything/`) using `.\.venv\Scripts\python.exe` (PowerShell). `--inputs masked` multiplies each chosen PNG by its dataset mask and writes masked copies to `work/inputs/templeRing_masked/`. By default the scripts read the read-only scene data from the sibling `../../obj3d-agents/output/scenes/`; set `OBJ3D_SCENES_DIR` to override that root.

```powershell
# Primary: 2 views, native 518 mapping -> 518x392, hybrid fp32 heads
.\.venv\Scripts\python.exe -u .\scripts\run_inference.py --scene templeRing --indices 0,12 `
  --tag templeRing_2v518_hybrid_h32 --res 518 --inputs masked --fp32-heads `
  --wait-gpu-free-mb 3100 --wait-gpu-timeout-s 300
# -> inference + raw_forward.pt OK; saving crashed on colorize_depth TypeError (bug fixed in script afterwards)

# Offline postprocess of the saved raw outputs for the primary run (no GPU inference)
.\.venv\Scripts\python.exe -u .\scripts\postprocess_from_raw.py --tag templeRing_2v518_hybrid_h32 `
  --scene templeRing --indices 0,12 --res 518 --inputs masked

# 4 views ~90 degree arc at 392x294
.\.venv\Scripts\python.exe -u .\scripts\run_inference.py --scene templeRing --indices 0,4,8,12 `
  --tag templeRing_4v392_arc_hybrid_h32 --res 392 --inputs masked --fp32-heads `
  --wait-gpu-free-mb 3100 --wait-gpu-timeout-s 180

# 4 views 90 degrees apart at 392x294
.\.venv\Scripts\python.exe -u .\scripts\run_inference.py --scene templeRing --indices 0,12,24,36 `
  --tag templeRing_4v392_hybrid_h32 --res 392 --inputs masked --fp32-heads `
  --wait-gpu-free-mb 3100 --wait-gpu-timeout-s 300

# Export each run to colored PLY + per-view vertex-colored mesh GLB
.\.venv\Scripts\python.exe .\scripts\export_glb.py --tag templeRing_2v518_hybrid_h32 --scene templeRing --name mapanything_templeRing_2v518
.\.venv\Scripts\python.exe .\scripts\export_glb.py --tag templeRing_4v392_arc_hybrid_h32 --scene templeRing --name mapanything_templeRing_4v392_arc
.\.venv\Scripts\python.exe .\scripts\export_glb.py --tag templeRing_4v392_hybrid_h32 --scene templeRing --name mapanything_templeRing_4v392

# Assemble results.json
py -3.12 .\scripts\build_results.py
```

Failed attempts A–D used the same `run_inference.py` before the listed fixes/flags were added; their exact stdout/stderr is preserved in `outputs/logs_archive/run_templeRing_2v518_fp16.log`, `…_fp16_b.log`, `…_fp16_c.log`, `…_fp16_d.log`, `…_hybrid.log`. (Attempt C's `runtime.json` is what remains in `outputs/templeRing_2v518_fp16/`; A/B were overwritten by later runs with the same tag, so only logs remain for them.) `work/check_model.log` records the meta-init/key-mapping probe (812 state keys, 736 checkpoint keys, 76 mapped aliases, 0 unmapped, 1,261.87 M params).

## 6. Export format

- Per-view world points are computed from `depth_z`, predicted `intrinsics` and `camera_poses` (same formula as upstream `depthmap_to_world_frame` / the demo) on valid masked pixels (`mask & depth_z > 0`).
- Meshes are built with the upstream `image_mesh` idea: each valid 2×2 pixel quad → 2 triangles, vertex colors from the input pixels (0–255). All views are placed in MapAnything's predicted world frame, then transformed with `(x, -y, -z)` (upstream `predictions_to_glb`'s 180° rotation about X).
- GLBs: one mesh node per view (`view00…`), `POSITION`, `COLOR_0` (RGBA uint8 normalized), smooth cached `NORMAL`, one white PBR material (`baseColorFactor [1,1,1,1]`, `metallicFactor 0`, `roughnessFactor 1`, `doubleSided true`). No textures, no Draco/meshopt, no simplification. GLB sizes 5.80–5.94 MB (<15 MB target).
- PLYs: colored point clouds of all valid points (`plyfile`/`trimesh` binary PLY via `trimesh.PointCloud.export`), 1.81–1.86 MB.
- Site assets are copies under `site/assets/`; `site/model-viewer.min.js` is an unmodified copy of `showcase/_shared/model-viewer.min.js` (955,556 B).

## 7. Baseline comparison facts (not a benchmark)

| Fact | MapAnything 2v518 (this run) | Baseline (obj3d photogrammetry, pre-existing) |
|---|---|---|
| Views | 2 of 47 (frames 1, 13), masked, no cameras given | 47 of 47, COLMAP sparse cameras + masks |
| Viewer GLB | 5,799,216 B; 113,044 verts; 219,294 tris; 2 per-view meshes | 1,952,752 B (web copy); 32,551 verts; 64,979 tris; single mesh |
| Original source | raw `.npz` per view + `raw_forward.pt`; no GLB simplification | `object_display.glb`: 61,913,056 B; 819,427 faces; 2,458,281 verts |
| Encoding | vertex color × white double-sided material, smooth normals | web copy: baked linear vertex color (no texture); original: textured atlas |
| Visual coverage | one side only; back unseen; small floaters; openings partly filled (view 0) | full 360° isolated object, complete silhouette |
| Time / memory | inference 33.8 s (+132.4 s cold load); 6,905 MB own peak WS; 3,240 MiB torch VRAM reserved | cameras 102.8 s, reconstruct 220.8 s, export 374.4 s; VRAM 409–650 MB; peak RSS 8,219 MB in export |
| Accuracy | not measured | not measured here |

Why the baseline web copy is vertex-colored: per `showcase/_shared/README.md` and `baseline.json`, templeRing's source atlas is fragmented into per-corner patches, so the shared tooling baked texture color into linear vertex colors and simplified to 64,979 faces; high-frequency texture detail is smoothed. Numbers for the baseline web copy were taken from `_shared/baseline/baseline.json`; stage times/memory from the scene's `stats.json` files. The two methods' resource numbers are not apples-to-apples.

## 8. Caveats and known gaps

1. **Budget-limited, not a full evaluation.** Only 2 views at native 518 or 4 views at 392×294; 47-view, native-518 multi-view, and second scenes were not attempted. No test of larger-GPU settings was possible here.
2. **Precision hacks.** Hybrid fp16/fp32 and two in-memory upstream patches were required; pure fp16 and fp16-head variants were unusable (all-NaN dense outputs, see table). The precision split may slightly change numerics compared with upstream's all-fp32/AMP reference; no reference comparison was possible on this GPU.
3. **Primary run saving bug.** 2v518 raw outputs were recovered offline from `raw_forward.pt`; its `runtime.json` still lists the original `TypeError` in `errors` (status updated to `ok`). The depth maps and npz files for that run come from `postprocess_from_raw.py`, not from the crashed script's save loop.
4. **4-view outputs are not good reconstructions.** No alignment/refinement; 90° spacing gives disconnected shells, arc spacing gives stacked sheets and black streaks. The model is not a substitute for COLMAP + MVS in this low-view image-only configuration.
5. **Inputs were masked** with dataset masks (not raw RGB frames), no calibration/pose inputs were given. Valid pixels are 18.8–30.8% per view; confidence mask off. Depth colormap PNGs are per-view normalized and absolute metric scale was not validated.
6. **Visual comparison only.** No ground-truth geometry/scale alignment, Chamfer/F-score, camera-pose error or PSNR. The viewer auto-frames each asset, so on-screen size says nothing about metric scale. MapAnything's predicted units/scale factor are not verified against the real object.
7. **One scene only.** `bust` (52 images) and other scenes were not run.
8. **No raw photos or checkpoint tensors are published on the site.** Site media assets are only derived GLBs, the PLY point cloud and depth PNGs (plus the docs, scripts and failure logs listed below); weights, input frames and raw prediction tensors remain outside `site/`.
9. `expandable_segments` is unsupported on Windows 10 in this PyTorch build (warning); xFormers was disabled.

## 9. Files created (all under `showcase/map-anything/` unless noted)

- `README.md`, `results.json`, `site/` (GitHub Pages static site, own repo at `https://github.com/DimonBel/thesis-map-anything`).
- `scripts/run_inference.py` (meta-init fp16/fp32 hybrid inference, monitoring, raw-saving, in-memory patches), `scripts/postprocess_from_raw.py`, `scripts/export_glb.py`, `scripts/build_results.py`, `scripts/check_model.py`.
- `repo/` (shallow clone of upstream), `.venv/` (own venv), `weights/` (local HF snapshot files, 4.9 GB).
- `outputs/<tag>/` for five tags (`templeRing_2v518_fp16`, `templeRing_2v518_hybrid`, `templeRing_2v518_hybrid_h32`, `templeRing_4v392_arc_hybrid_h32`, `templeRing_4v392_hybrid_h32`), each with `runtime.json`, `run.log` and/or `raw_forward.pt`; successful runs also have `raw/*.npz`, `view_png/`, `depth_png/`, `export/*.glb`, `export/*.ply`, `export/export_stats.json`; plus `outputs/logs_archive/`.
- `work/` scratch/evidence: failed-run and successful-run logs, masked inputs, viewer test HTML/PNGs, local site screenshots.
- Site assets: `site/model-viewer.min.js`, `site/index.html`, `site/assets/*.glb`, `site/assets/mapanything_templeRing_2v518_points.ply`, `site/assets/depth/*.png`.
- Published alongside the site in the same GitHub repo (inside `site/`): `README.md`, `results.json`, `scripts/*.py`, and `evidence/logs/run_*.log` (~100 KB; path-redacted copies of the exact failure/run logs — local absolute paths replaced by `<project>`, `<thesis>`, `<user>`, `<path>`). Published docs/scripts/results use repo-relative paths only; raw `.npz` predictions, `raw_forward.pt`, weights and input frames are not published in the repo.

# Meta MapAnything on thesis scenes — showcase

Local run of **Meta MapAnything** (Apache 2.0 checkpoint) on the thesis scenes: a deep-dive on `templeRing` (2-view native 518 plus two 4-view failure probes) and the same hybrid-precision **2-view recipe on all eleven further scenes** (`bust`, `ganesha`, `fine_dino_skull`, `fine_octopus`, `fine_plant`, `dinoRing`, `fine_fence`, `fine_flower`, `templeSparse`, `dinoSparse`, `ignatius`) — **12 / 12 scenes covered** — plus an off-machine **Colab Tesla T4 8-view upgrade** for `templeRing` (§1c), with an honest record of what fit on the 4 GB GPU, what did not, and how each result compares with the existing photogrammetry baseline.

- **Live site:** https://dimonbel.github.io/thesis-map-anything/
- **Repository:** https://github.com/DimonBel/thesis-map-anything
- **Primary result:** `templeRing_2v518_hybrid_h32` — 2 masked views, 518×392, finite outputs, 5.80 MB vertex-colored GLB.
- **Coverage:** 12 of 12 thesis scenes (templeRing + 11 further scenes) with MapAnything 2-view results; per-scene outcomes and honest reads are in §1b and `results.json → scenes_2v518`.
- **Colab T4 8-view upgrade:** `templeRing_8v518_hybrid_h32` — 8 views @ 518×392, 438,415 valid px, 148,876 verts / 284,725 tris, 7.59 MB GLB, 8.9 s inference / 124.1 s total, 4,312 MiB VRAM reserved on a Tesla T4; see §1c and `results.json → colab_t4_upgrade`.
- **Machine-readable results:** [`results.json`](results.json)
- **2–4-view runs were local** (no hosted inference API, no image uploads); the **8-view upgrade ran on a Colab Tesla T4** (§1c) and its artifacts were copied locally. Only `showcase/map-anything/` and this repo were written; data and the `obj3d-agents` venv were read-only.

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

### 1b. Additional scenes - opposite-view 2-view runs (same hybrid recipe)

All **11 further scenes** (12 / 12 scenes with templeRing) used **2 background-masked views chosen roughly opposite around the ring** from `cameras/camera_models.json` azimuths (active registered views; azimuth gaps 178.6-180.0 deg). Inputs use native `longest_side=518` mapping, so the shorter side depends on image aspect. Image-only mode (no cameras/depth passed), `apply_mask=True`, `mask_edges=True`, fp32 geometric encoders **and heads**. Each run completed end-to-end with finite outputs and used the fixed save path; none needed offline postprocessing. Timings include waiting for GPU/RAM contended by other workers. `fine_flower`'s 2,249.9 s model-load time was a 36-minute system stall (20:43-21:21 local), not compute (inference 35.7 s); the final three runs also waited for a GPU held by another worker (templeSparse total 399.3 s, dinoSparse 283.8 s, ignatius 467.2 s).

| Scene | Selected frames (sorted-image indices; azimuth gap) | Input WxH | Valid px | Mesh verts / tris (GLB) | GLB / PLY | Inference / total wall | Peak RAM / torch VRAM reserved | Honest read |
|---|---|---|---:|---|---:|---:|---:|---|
| `bust` | 19.jpg & 41.jpg (indices 10, 35; 179.97 deg) | 336x518 | 146,766 | 107,441 / 211,998 (from 289,914 tris) | 5.55 MB / 2.35 MB | 41.3 s / 376.2 s | 4,083 MB / 3,228 MiB | single-side sheets |
| `ganesha` | IMG_20230210_154341_jpg.rf.d2e4c8534c90ef99052c4d41d9b1c0a0.jpg & IMG_20230210_154449_jpg.rf.38e93d74de03bc24857babc1bf0cb1a4.jpg (indices 1, 21; 179.97 deg) | 252x518 | 25,755 | 25,662 / 49,928 | 1.32 MB / 0.41 MB | 26.7 s / 537.8 s | 3,733 MB / 3,130 MiB | low-res single shell |
| `fine_dino_skull` | 029.png & 039.png (indices 29, 39; 179.77 deg) | 518x518 | 91,056 | 90,753 / 175,016 | 4.64 MB / 1.46 MB | 45.1 s / 408.9 s | 5,338 MB / 3,516 MiB | single-side profile |
| `fine_octopus` | 038.png & 045.png (indices 38, 45; 179.96 deg) | 518x518 | 38,635 | 38,152 / 69,230 | 1.90 MB / 0.62 MB | 38.6 s / 441.2 s | 5,977 MB / 3,516 MiB | washed-out lacy sheet |
| `fine_plant` | 002.png & 013.png (indices 2, 13; 179.79 deg) | 518x518 | 105,497 | 103,860 / 186,238 | 5.15 MB / 1.69 MB | 72.3 s / 356.7 s | 5,795 MB / 3,516 MiB | single-side + inverted baseline |
| `dinoRing` | dinoR0002.png & dinoR0025.png (indices 1, 24; 179.89 deg) | 518x392 | 178,586 | 109,373 / 211,999 (from 347,590 tris) | 5.61 MB / 2.86 MB | 45.6 s / 269.3 s | 5,322 MB / 3,240 MiB | washed-out single sheet |
| `fine_fence` | 017.png & 045.png (indices 17, 45; 179.64 deg) | 518x518 | 83,523 | 82,296 / 148,482 | 4.09 MB / 1.34 MB | 39.8 s / 228.2 s | 6,593 MB / 3,516 MiB | bleached single sheet |
| `fine_flower` | 030.png & 040.png (indices 30, 40; 178.64 deg) | 518x336 | 42,253 | 41,229 / 71,496 | 2.01 MB / 0.68 MB | 35.7 s / 2310.7 s | 3,971 MB / 3,228 MiB | single-side bouquet; degraded baseline |
| `templeSparse` | templeSR0003.png & templeSR0007.png (indices 2, 6; 179.57 deg) | 518x392 | 87,288 | 87,050 / 169,734 | 4.48 MB / 1.40 MB | 35.2 s / 399.3 s | 3,876 MB / 3,240 MiB | single-side temple front |
| `dinoSparse` | dinoSR0004.png & dinoSR0012.png (indices 3, 11; 179.84 deg) | 518x392 | 142,511 | 109,155 / 211,998 (from 276,924 tris) | 5.60 MB / 2.28 MB | 41.4 s / 283.8 s | 3,698 MB / 3,240 MiB | torn single-side sheet |
| `ignatius` | 000073.jpg & 000157.jpg (indices 18, 39; 180.0 deg) | 518x294 | 45,495 | 45,169 / 86,754 | 2.31 MB / 0.73 MB | 37.5 s / 467.2 s | 3,968 MB / 3,112 MiB | washed-out seated figure |

Source frames and original sizes: `work/scene_view_selection.json`; full per-view metrics: `results.json -> scenes_2v518` and `outputs/<scene>_2v518_hybrid_h32/runtime.json`. Sparse/legacy masks: `templeSparse` from `scenes/templeSparseRing/masks`, `dinoSparse` from `scenes/dinoSparseRing/masks`, `ignatius` from `iter2_coverage/masks`.

VRAM/GPU sampling note: other workers held the GPU during most added runs. Torch allocated/reserved values are our process; `gpu_total_used_peak_delta_over_min_mib` (sampled `nvidia-smi` total peak minus the minimum seen while our run was alive) is 3,395 (bust), 3,440 (ganesha), 3,490 (fine_dino_skull), 3,539 (fine_octopus), 3,567 (fine_plant), 3,586 (dinoRing), 3,604 (fine_fence), 3,900 (fine_flower), 3,458 (templeSparse), 3,439 (dinoSparse), 3,524 (ignatius). Run-start baselines are recorded in each `runtime.json` but often include another worker, so the sampled-min delta is the more meaningful estimate.

### 1c. Colab T4 8-view upgrade — templeRing at 518×392 (8 views)

A second, off-machine run upgraded the primary templeRing result from 2 views on the local 4 GB card to **8 views on a Google Colab Tesla T4** (`tag: templeRing_8v518_hybrid_h32`). It uses the same hybrid-precision recipe (fp16 DINOv2/info-sharing backbone, fp32 geometric encoders and fp32 dense/pose/scale heads; image-only, masked inputs; confidence mask off) and the same checkpoint (`facebook/map-anything-apache` @ `00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a`, 4,914,062,480 B; downloaded in 49.9 s). Artifacts were copied into the project (`colab_upgrade/` metadata copies; GLB/PLY in `site/assets/`; `outputs/templeRing_8v518_hybrid_h32/` record copies); the source files remain in read-only `showcase/colab_upgrade/ma_8v/`.

- **Environment:** Colab Tesla T4 (reported 14,912.7 MiB ≈ 16 GB class; capability [7,5]), host RAM reported 13.61 GB (10.01 GB available), torch 2.9.1+cu128, torchvision 0.24.1+cu128, CUDA 12.8, Python 3.11.18. Different hardware from the local GTX 1650 SUPER 4 GB / torch 2.9.1+cu126 / Python 3.12.10, so timings are not apples-to-apples.
- **Views:** 8 of 47, chosen by azimuth max–min gap DP (`theta = atan2(C_y - mean_y, C_x - mean_x)`): indices `0, 1, 4, 27, 33, 42, 45, 46`; azimuth gaps 46.85/39.65/40.33/48.25/51.84/42.09/44.70/46.29° (min 39.65°, max 51.84°, ideal 45°, RMS gap deviation 3.9°). Input files: `templeR0001.png`, `templeR0002.png`, `templeR0005.png`, `templeR0028.png`, `templeR0034.png`, `templeR0043.png`, `templeR0046.png`, `templeR0047.png`; input resolution 518×392.
- **Validity:** **438,415 valid pixels total** (48,157–65,028 per view; 23.7–32.0% of each 392×518 frame). All raw outputs finite (NaN = 0, Inf = 0 across all 8 views). Predicted metric scaling factor 5.691 (same for all 8 views).
- **Geometry / files:** GLB **7,593,932 B (7.59 MB)**; PLY 7,014,883 B (7.01 MB, all 438,415 points); GLB has **148,876 vertices / 284,725 triangles** after quadric simplification from **437,466 vertices / 850,906 triangles** (ratio 0.3346) to meet the Colab export budget `--max-glb-mb 8.0` (`fast_simplification`, nearest-original-vertex colors, smooth normals). Bounding-box extent 7.80 × 6.77 × 7.21 units (upstream 180° X rotation convention).
- **Timing / memory (from `run_info.json`):** weight download 49.9 s, model load 32.1 s, input prep 1.6 s, **inference 8.9 s**, postprocess 5.6 s, export 7.5 s, **total 124.1 s**. Peak RAM: ru_maxrss **5,029.6 MB** (sampled RSS 4,965.4 MB). Peak VRAM: torch **4,312 MiB reserved / 3,535.1 MiB allocated**; weights allocated 2,545 MiB. No OOM.
- **Comparison with local 2-view:** local `templeRing_2v518_hybrid_h32` used 2 of 47 views (81.58° apart), 113,367 valid pixels, 113,044 verts / 219,294 tris (unsimplified), 5.80 MB GLB, 33.8 s inference / 174.7 s total, 6,905 MB peak working set, 3,240 MiB torch VRAM reserved. The 8-view run has ~3.9× the valid pixels, more vertices/triangles, a 7.59 MB GLB (8 MB budget vs local 6 MB), and faster inference on the T4 — different hardware and view count.
- **Honest visual read:** inspected renders at 0°, 60°, 120°, 180°, 240° and 300° (`work/test_colab8v_orbits.png`, 3-way comparison `work/test_colab8v_compare.png`). The 8-view result is **visibly fuller and taller**: at 0° it shows three tiers of columns and more right-hand mass than the 2-view sheet, and at ~120°/180° it reveals side/back structure the 2-view result never had. It is still **not a clean/watertight object**: the surface is pale/overexposed, the perimeter is ragged and spiky, black gaps show through the colonnade, and overlapping per-view sheets/floating shards remain (60°/240° look especially torn). The 47-view baseline is still cleaner and more solid-looking. **Visual judgement only — no accuracy metric was computed.**
- **Files:** `site/assets/mapanything_templeRing_8v518.glb`, `site/assets/mapanything_templeRing_8v518_points.ply`; metadata copies `colab_upgrade/run_info.json` and `colab_upgrade/export_stats.json` (also under `outputs/templeRing_8v518_hybrid_h32/`); summary in `results.json → colab_t4_upgrade`.

## 2. Model, weights and data

- **Model:** `facebook/map-anything-apache` (Apache 2.0), HF revision `00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a`, released 20 Jan 2026 per model card.
  - `weights/model.safetensors`: 4,914,062,480 B, F32, 736 tensors, SHA-256 `fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201`.
  - `weights/config.json`: 5,776 B; `weights/README.md`: 1,374 B.
  - Code: https://github.com/facebookresearch/map-anything at commit `b9e220cd778b8559e8a868a553bc6890e684ae94` (package version 1.1.4), cloned to `repo/` and installed editable **unmodified**.
  - Model architecture per config: DINOv2 ViT-g/14 24-layer encoder (1536-d), 16-layer multi-view attention (`aat_16_layers_dinov2_vitg_init`), DPT+pose heads; 1,261.87 M parameters by meta state-dict count. The `dpt_feature_head.*` state-dict keys are aliases of `dense_head.0.*`; 76 alias keys were mapped via safetensors metadata.
  - Other variant `facebook/map-anything` is CC-BY-NC 4.0 and was not used.
- **Data (read-only external thesis input):** `obj3d-agents/output/scenes/<scene>/` (a sibling of `showcase/` in the thesis workspace; not part of this repo). `scripts/run_inference.py` resolves that sibling root by default and accepts `OBJ3D_SCENES_DIR` to point elsewhere.
  - **templeRing:** 47 selected input PNGs at 640×480; matching 47 object masks (255 = object); COLMAP sparse model present but **not used** as model input.
    - Baseline comparison: `final/object_display.glb` (61,913,056 B; 819,427 faces; 2,458,281 vertices) and its shared web copy `_shared/baseline/templeRing.glb` (1,952,752 B; 64,979 faces; 32,551 vertices; vertex-color bake, no texture, per `_shared/baseline/baseline.json`; copied into the site as `assets/baseline_templeRing.glb`).
  - **Additional scenes (2-view runs, 11 scenes):** `bust` (52 JPGs, 48 registered), `ganesha` (55 JPGs), `fine_dino_skull` (66 PNGs), `fine_octopus` (51 PNGs), `fine_plant` (45 PNGs), `dinoRing` (48 PNGs), `fine_fence` (53 PNGs), `fine_flower` (60 PNGs), `templeSparse` (16 PNGs), `dinoSparse` (16 PNGs), `ignatius` (66 JPGs at 1920×1080). Masks are PNG keyed by image stem; inputs are JPG or PNG depending on scene. Two views roughly opposite around the ring were chosen from `cameras/camera_models.json` azimuths (active registered views; 178.6–180.0° gap); exact names/indices/azimuths are in `work/scene_view_selection.json` and `results.json → scenes_2v518`.
  - **Masks for the three sparse/legacy scenes live outside `scenes/<scene>/masks`:** `templeSparse` uses `scenes/templeSparseRing/masks`, `dinoSparse` uses `scenes/dinoSparseRing/masks`, and `ignatius` uses `iter2_coverage/masks`; `scripts/run_inference.py → scene_mask_dir` resolves these. Selected views: `templeSparse` 2,6 (`templeSR0003.png`, `templeSR0007.png`; 179.57° gap); `dinoSparse` 3,11 (`dinoSR0004.png`, `dinoSR0012.png`; 179.84° gap); `ignatius` 18,39 (`000073.jpg`, `000157.jpg`; 180.0° gap).
  - Baseline web assets for the added scenes: shared `_shared/baseline/{bust,ganesha,fine_octopus,fine_plant,dinoRing}.glb`; `fine_dino_skull`, `templeSparse`, `dinoSparse` and `ignatius` reuse `showcase/triposr/site/baseline/<scene>.glb` (fine_dino_skull 9,574,656 B / 154,302 faces; templeSparse 3,409,164 B / 60,000 faces; dinoSparse 3,012,564 B / 60,000 faces; ignatius 1,677,628 B / 58,120 faces; all textured WebP); `fine_fence` and `fine_flower` were built locally in this task from the scene `final/object_display.glb` with the read-only shared tooling `build_glb.mjs` in sloppy mode (fence: 59,340 faces, 1,152,012 B; flower: 248,160 faces, 7,003,988 B) because topology-aware simplification stalled at 286k / 490k faces (17 / 31 MB).
  - Baseline stage stats from the scene's read-only `stats.json` files: cameras 102.778 s (peak RSS 612.2 MB, VRAM 409 MB), photogrammetry reconstruct 220.836 s (741.6 MB, 609 MB), export 374.447 s (8219.1 MB, 650 MB), all 47 views.
- **Coverage:** all 12 thesis scenes in the comparison set are covered (templeRing + 11 further scenes, including the sparse and legacy sets). No scene in the 12-scene matrix was skipped.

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

Resulting packages: mapanything 1.1.4 (editable), uniception 0.1.7, huggingface_hub 2.8.0, safetensors 0.8.0, transformers 5.27.1 (not used directly), timm 1.0.32, trimesh 5.2.5, opencv-python-headless 4.10.0.84, rerun-sdk 0.46.1, numpy 2.5.5. For the added-scene GLB size budget, `fast-simplification 0.2.0` was installed into the project venv (`pip install fast-simplification`; used only by `scripts/export_glb.py --max-glb-mb 6.0`, not by the model).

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

Additional scenes (same hybrid recipe, 2 opposite masked views, native 518 mapping; run sequentially, each waits for ≥3,050–3,450 MiB free GPU before moving the model, because other workers used the GPU concurrently):

```powershell
# bust was launched individually (frames 19.jpg & 41.jpg, sorted indices 10 & 35)
.\.venv\Scripts\python.exe -u .\scripts\run_inference.py --scene bust --indices 10,35 `
  --tag bust_2v518_hybrid_h32 --res 518 --inputs masked --fp32-heads `
  --wait-gpu-free-mb 3100 --wait-gpu-timeout-s 600
.\.venv\Scripts\python.exe .\scripts\export_glb.py --tag bust_2v518_hybrid_h32 --scene bust `
  --name mapanything_bust_2v518 --max-glb-mb 6.0

# remaining scenes (batch runner runs inference + export sequentially and records work/batch_results.json)
.\.venv\Scripts\python.exe -u .\scripts\run_batch_scenes.py --scenes ganesha,fine_dino_skull,fine_octopus,fine_plant --min-free-mb 3050 --gpu-wait-s 900
.\.venv\Scripts\python.exe -u .\scripts\run_batch_scenes.py --scenes dinoRing,fine_fence,fine_flower --min-free-mb 3450 --gpu-wait-s 900

# final three scenes (sparse/legacy masks resolved from sibling dirs by scene_mask_dir)
.\.venv\Scripts\python.exe -u .\scripts\run_batch_scenes.py --scenes templeSparse,dinoSparse,ignatius --min-free-mb 3400 --gpu-wait-s 600

# site cards + results (run from project dir or py -3.12; scripts are pure stdlib)
py -3.12 .\scripts\build_results.py
py -3.12 .\scripts\build_site.py
```

The batch runner calls `run_inference.py` with `--indices` from `work/scene_view_selection.json` (`ganesha 1,21`; `fine_dino_skull 29,39`; `fine_octopus 38,45`; `fine_plant 2,13`; `dinoRing 1,24`; `fine_fence 17,45`; `fine_flower 30,40`; `templeSparse 2,6`; `dinoSparse 3,11`; `ignatius 18,39`) and `export_glb.py --max-glb-mb 6.0`. `run_inference.py`/`make_masked_inputs` were extended to accept PNG and JPG frames (masks are PNG keyed by stem); the save path already contained the PNG-colorize fix, so none of the added scenes needed offline postprocessing. `build_site.py` replaces the block between `<!-- SCENES_BEGIN -->` and `<!-- SCENES_END -->` in `site/index.html` with per-scene comparison cards generated from `results.json`.

Failed attempts A–D used the same `run_inference.py` before the listed fixes/flags were added; their exact stdout/stderr is preserved in `outputs/logs_archive/run_templeRing_2v518_fp16.log`, `…_fp16_b.log`, `…_fp16_c.log`, `…_fp16_d.log`, `…_hybrid.log`. (Attempt C's `runtime.json` is what remains in `outputs/templeRing_2v518_fp16/`; A/B were overwritten by later runs with the same tag, so only logs remain for them.) `work/check_model.log` records the meta-init/key-mapping probe (812 state keys, 736 checkpoint keys, 76 mapped aliases, 0 unmapped, 1,261.87 M params).

## 6. Export format

- Per-view world points are computed from `depth_z`, predicted `intrinsics` and `camera_poses` (same formula as upstream `depthmap_to_world_frame` / the demo) on valid masked pixels (`mask & depth_z > 0`).
- Meshes are built with the upstream `image_mesh` idea: each valid 2×2 pixel quad → 2 triangles, vertex colors from the input pixels (0–255). All views are placed in MapAnything's predicted world frame, then transformed with `(x, -y, -z)` (upstream `predictions_to_glb`'s 180° rotation about X).
- GLBs: one mesh node per view (`view00…`), `POSITION`, `COLOR_0` (RGBA uint8 normalized), smooth cached `NORMAL`, one white PBR material (`baseColorFactor [1,1,1,1]`, `metallicFactor 0`, `roughnessFactor 1`, `doubleSided true`). No textures, no Draco/meshopt.
  - The three original templeRing runs are unsimplified (5.80–5.94 MB; 219,294–223,376 tris).
  - Added scenes use `export_glb.py --max-glb-mb 6.0`. If the estimated GLB size (`vertices*28 + triangles*12 + ~150 KB`) exceeds 6 MB, each view mesh is quadric-decimated with `fast_simplification.simplify(agg=7.0)` to a proportional target, and colors are copied from the nearest original vertex via `scipy.spatial.cKDTree`; trimesh then recomputes smooth normals. Applied to: bust (289,914→211,998 tris, 7.59→5.55 MB), dinoRing (347,590→211,999 tris, 9.30→5.61 MB estimated/actual), and fine_flower (see §1b). PLY point clouds always keep all valid points.
  - Unsimplified added-scene GLBs: ganesha 1.32 MB, fine_dino_skull 4.64 MB, fine_octopus 1.90 MB, fine_plant 5.15 MB, fine_fence 4.09 MB. All added-scene GLBs are ≤6 MB except the shared baseline copies used for comparison (fine_dino_skull baseline 9.57 MB).
- PLYs: colored point clouds of all valid points (`trimesh.PointCloud.export` binary PLY), 0.41–2.86 MB per scene run.
- Site assets are copies under `site/assets/`; `site/model-viewer.min.js` is an unmodified copy of `showcase/_shared/model-viewer.min.js` (955,556 B). New scene assets: `site/assets/mapanything_<scene>_2v518.glb`, `site/assets/baseline_<scene>.glb`, `site/assets/depth/<scene>_view{0,1}.png` (inferno depth PNGs; two per added scene).
- Per-scene viewer camera orbits: cards use default orbits except the fine_fence and fine_flower baselines (set to `60deg 75deg auto`; the sloppy-simplified fence is edge-on at 0° and the flower cluster reads better at 60°).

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

### Baseline web assets used on the site

| Scene | Baseline web GLB | Bytes | Faces | Verts | Views | Encoding | Origin |
|---|---|---:|---:|---:|---:|---|---|
| `templeRing` | `assets/baseline_templeRing.glb` | 1,952,752 | 64,979 | 32,551 | 47 | vertex-colour (COLOR_0), no texture | shared _shared/baseline (web-optimized copy) |
| `bust` | `assets/baseline_bust.glb` | 2,182,604 | 60,000 | 54,537 | 47 | texture:(1024, 354) RGB | shared _shared/baseline (web-optimized copy) |
| `ganesha` | `assets/baseline_ganesha.glb` | 3,096,844 | 59,996 | 70,850 | 55 | texture:(1024, 303) RGB | shared _shared/baseline (web-optimized copy) |
| `fine_dino_skull` | `assets/baseline_fine_dino_skull.glb` | 9,574,656 | 154,302 | 236,720 | 66 | texture:(1024, 347) RGB (WebP baseColor) | reused showcase/triposr/site/baseline/fine_dino_skull.glb (built with shared tooling; quadric simplification stopped at 154,302 faces with target 60,000, error 0.002) |
| `fine_octopus` | `assets/baseline_fine_octopus.glb` | 2,929,320 | 60,000 | 66,880 | 51 | texture:(1024, 351) RGB | shared _shared/baseline (web-optimized copy) |
| `fine_plant` | `assets/baseline_fine_plant.glb` | 1,683,068 | 45,122 | 40,608 | 45 | texture:(1024, 382) RGB | shared _shared/baseline (web-optimized copy) |
| `dinoRing` | `assets/baseline_dinoRing.glb` | 1,953,964 | 64,999 | 32,578 | 48 | vertex-colour (COLOR_0), no texture | shared _shared/baseline (web-optimized copy) |
| `fine_fence` | `assets/baseline_fine_fence.glb` | 1,152,012 | 59,340 | 20,565 | 32 | texture (WebP baseColor, max 1024 px) | built locally from the scene final/object_display.glb with shared build_glb.mjs --faces 60000 --tex 1024 --quality 82 --sloppy 1 (topology-aware simplification stalled at 286,053 faces / 17.3 MB; sloppy mode reached 59,340 faces, 1.15 MB) |
| `fine_flower` | `assets/baseline_fine_flower.glb` | 7,003,988 | 248,160 | 116,757 | 60 | texture (WebP baseColor, max 1024 px) | built locally from the scene final/object_display.glb with shared build_glb.mjs --faces 250000 --tex 1024 --quality 82 --sloppy 1 (topology-aware simplification stalled at 489,947 faces / 30.6 MB; sloppy 60k lost flower color, so 250k target / 7.00 MB was used; appears browner/less detailed than unsimplified baseline) |
| `templeSparse` | `assets/baseline_templeSparse.glb` | 3,409,164 | 60,000 | 78,889 | 16 | texture:(1024, 550) RGB (WebP baseColor) | reused showcase/triposr/site/baseline/templeSparse.glb (built with shared build_glb.mjs --faces 60000 --tex 1024 --quality 82 --error 0.002 from scenes/templeSparseRing/final/object_display.glb) |
| `dinoSparse` | `assets/baseline_dinoSparse.glb` | 3,012,564 | 60,000 | 67,916 | 16 | texture:(1024, 604) RGB (WebP baseColor) | reused showcase/triposr/site/baseline/dinoSparse.glb (built with shared build_glb.mjs --faces 60000 --tex 1024 --quality 82 --error 0.002 from scenes/dinoSparseRing/final/object_display.glb) |
| `ignatius` | `assets/baseline_ignatius.glb` | 1,677,628 | 58,120 | 38,260 | 66 | texture:(1024, 603) RGB (WebP baseColor) | reused showcase/triposr/site/baseline/ignatius.glb (built with shared build_glb.mjs --faces 0 --tex 1024 --quality 82 --error 0.002 from iter2_coverage/final/object.glb; 58,120 faces kept, no decimation, baseColor resized to 1024 WebP) |

Source-object sizes for fence/flower (actual files): 143,364,100 B / 1,951,094 faces / 5,853,282 vertices and 176,012,328 B / 2,379,158 faces / 7,137,474 vertices. MapAnything 2-view GLBs and baseline GLBs are auto-framed independently in every viewer; their on-screen sizes are not comparable.

## 8. Caveats and known gaps

1. **Budget-limited, not a full evaluation.** Locally: 2 views per scene (native 518 mapping) plus two templeRing 4-view runs at 392x294. One off-machine **Colab Tesla T4 8-view templeRing upgrade** (§1c) is the only larger run; full-ring MapAnything runs (45–66 views) and local native-518 multi-view were not attempted. **12 / 12 thesis scenes are covered** (templeRing + all 11 further scenes, including the sparse/legacy sets); no scene in the 12-scene matrix was skipped. No larger-GPU settings were tested locally.
2. **Precision hacks.** Hybrid fp16/fp32 and two in-memory upstream patches were required; pure fp16 and fp16-head variants were unusable (all-NaN dense outputs, see table). The precision split may slightly change numerics compared with upstream's all-fp32/AMP reference; no reference comparison was possible on this GPU.
3. **Primary run saving bug, fixed for added scenes.** The 2v518 templeRing raw outputs were recovered offline from `raw_forward.pt`; its `runtime.json` still lists the original `TypeError` in `errors` (status updated to `ok`). All eleven added scenes ran after the save fix and needed no offline recovery.
4. **Added scenes use opposite views (~179–180° apart).** With little pixel overlap, MapAnything does not fuse the two views into a closed object. Outcomes (details per card / `scenes_2v518`):
   - **bust:** convincing front head-and-shoulders cut-out at default orbit, but two intersecting non-fused sheets when orbited; GLB simplified 289,914→211,998 tris (7.59→5.55 MB).
   - **ganesha:** statue occupies ~10% of each 518×252 input (25,755 valid px total); small washed-out pastel shell, spiky edges, no legible face/trunk; 1.32 MB GLB.
   - **fine_dino_skull:** recognizable but very pale side profile; thin sheet with dark holes/jagged jaw; 4.64 MB.
   - **fine_octopus:** about 7.2% valid pixels; near-white lacy broken silhouette with large holes, reads as a flattened sheet rather than the brown octopus; 1.90 MB.
   - **fine_plant:** upright recognizable potted plant on its stand, pale lacy single-side surface with floating scraps; the shared baseline GLB appears upside-down (pot/stand above leaves) at the default viewer orbit; 5.15 MB.
   - **dinoRing:** washed-out spiky white fan/shell, torn edges and floating fragments; GLB simplified 347,590→211,999 tris (9.30 MB estimated→5.61 MB).
   - **fine_fence:** recognizable diagonal ornamental fence/pale bleached panel with stray dark ground shadows; 4.09 MB; baseline locally sloppy-simplified to 59,340 faces / 1.15 MB and shown at 60° orbit.
   - **fine_flower:** clearly recognizable pink bouquet, thin single-side lacy sheet with specks; 2.01 MB; baseline locally sloppy-simplified to 248,160 faces / 7.00 MB, which loses most pink texture and appears brown (the 60k sloppy version lost the blossoms entirely, so 250k was used).
   - **templeSparse:** recognisable pale temple front with both columns and roof, ragged top edge and black streaks, single-side sheet; 4.48 MB, 169,734 tris, unsimplified. Baseline is a complete gold colonnade sitting nearly edge-on at its default orbit.
   - **dinoSparse:** pale rough dinosaur-shaped sheet with frill/back-plate bumps, badly torn crest/back with large black gaps and hanging shards; GLB simplified 276,924→211,998 tris (76.6%→5.60 MB).
   - **ignatius:** pale washed-out seated figure seen mostly from behind/side (torso, bent legs, draped seat readable; no clear face/front); only 45,495 valid pixels across the two 294×518 frames (32,305 + 13,190); 2.31 MB, 86,754 tris, unsimplified.
5. **4-view outputs are not good reconstructions.** No alignment/refinement; 90° spacing gives disconnected shells, arc spacing gives stacked sheets and black streaks. The model is not a substitute for COLMAP + MVS in these low-view image-only configurations.
6. **Inputs were masked** with dataset masks (not raw RGB frames), no calibration/pose inputs were given. Valid model-masked pixels range from ~7.2% (fine_octopus, 518×518) to ~42.2% overall on bust (336×518; 47.7% in view 0); confidence mask off. Depth colormap PNGs are per-view normalized and absolute metric scale was not validated. Predicted metric scaling factors for added scenes (same for both views within a run): bust 2.069, ganesha 4.931, fine_dino_skull 6.721, fine_octopus 6.261, fine_plant 1.753, dinoRing 2.280, fine_fence 1.753, fine_flower 4.061, templeSparse 5.994, dinoSparse 2.372, ignatius 4.541.
7. **Visual comparison only.** No ground-truth geometry/scale alignment, Chamfer/F-score, camera-pose error or PSNR. The viewer auto-frames each asset, so on-screen size says nothing about metric scale. MapAnything's predicted units/scale factors are not verified against the real objects.
8. **Baseline caveats.** The shared copies for bust, ganesha, fine_octopus, fine_plant and dinoRing are web-optimized derivatives (see `_shared/baseline/baseline.json`); fine_dino_skull (9.57 MB, 154,302 faces), templeSparse (3.41 MB, 60,000 faces), dinoSparse (3.01 MB, 60,000 faces) and ignatius (1.68 MB, 58,120 faces) reuse `showcase/triposr/site/baseline/<scene>.glb` copies built with the shared tooling from the corresponding pipeline outputs. fine_fence and fine_flower baselines were built in this task with read-only shared `build_glb.mjs` in sloppy mode because topology-aware simplification stalled at 286,053 / 489,947 faces (17.3 / 30.6 MB); sloppy outputs preserve silhouettes but degrade texture detail (especially flower colour). Source `object_display.glb` sizes: fine_fence 143,364,100 B / 1,951,094 faces; fine_flower 176,012,328 B / 2,379,158 faces. The fine_plant baseline's upside-down default appearance and the templeSparse baseline's nearly edge-on default view are in the baseline assets, not introduced here.
9. **Added-scene GPU/RAM contention.** Other workers used the GPU and RAM concurrently; added runs waited for free VRAM, and `fine_flower`'s 2,249.9 s “model load” was a 36-minute system stall (20:43→21:21 local) during CPU weight loading, not GPU compute (inference 35.7 s). Final three runs: templeSparse total 399.3 s (load 287.5 s, inference 35.2 s), dinoSparse 283.8 s (load 183.0 s, inference 41.4 s), ignatius 467.2 s (load 234.0 s, inference 37.5 s), each including a wait for GPU held by another worker. VRAM deltas use sampled `nvidia-smi` peak over the sampled minimum; run-start baselines are also recorded. `fine_dino_skull`, `fine_octopus`, `fine_plant` and `fine_fence` reached 3,516 MiB torch reserved (3.43 GiB) on 518×518 inputs, above the earlier 3.24 GiB high-water mark; the three new scenes stayed at 3,112–3,240 MiB reserved.
10. **No raw photos or checkpoint tensors are published on the site.** Site media assets are only derived GLBs, the templeRing PLY, and depth PNGs; weights, input frames, raw `.npz` predictions and `raw_forward.pt` remain local. Only the README, results, scripts and path-redacted templeRing failure logs are published alongside the site.
11. `expandable_segments` is unsupported on Windows 10 in this PyTorch build (warning); xFormers was disabled. `fast-simplification 0.2.0` was installed into the project venv for export size budgets only.
12. **Colab 8-view upgrade caveats.** The 8-view `templeRing` run used a 16 GB-class Tesla T4 / torch 2.9.1+cu128 / Python 3.11.18 (not the local 4 GB card), so its 8.9 s inference, 5,029.6 MB peak RAM and 4,312 MiB reserved VRAM are not directly comparable to the local 2-view numbers. Its GLB is 7.59 MB after simplification from 850,906 to 284,725 triangles (8 MB budget, 148,876 verts) and its PLY is 7.01 MB (all 438,415 valid points). It is visibly fuller around the ring (front shows three tiers of columns; orbiting reveals side/back structure) but remains ragged, pale, gappy and non-watertight, less clean than the 47-view baseline. No accuracy metric was computed; full 47-view MapAnything inference was still not run.

## 9. Files created (all under `showcase/map-anything/` unless noted)

- `README.md`, `results.json`, `site/` (GitHub Pages static site, own repo at `https://github.com/DimonBel/thesis-map-anything`).
- `scripts/run_inference.py` (meta-init fp16/fp32 hybrid inference, monitoring, strict-JSON raw-saving, PNG/JPG masked inputs, `scene_mask_dir` override for sparse/legacy masks, in-memory patches), `scripts/postprocess_from_raw.py`, `scripts/export_glb.py` (colored PLY + vertex-colored GLB; optional `--max-glb-mb` quadric simplification), `scripts/run_batch_scenes.py` (sequential 2-view batch with GPU-free wait and batch_results.json), `scripts/build_results.py`, `scripts/build_site.py` (generates the 11 per-scene comparison cards between `SCENES_BEGIN`/`SCENES_END`), `scripts/check_model.py`.
- `repo/` (shallow clone of upstream), `.venv/` (own venv; includes `fast-simplification 0.2.0`), `weights/` (local HF snapshot files, 4.9 GB).
- `outputs/<tag>/` for sixteen tags:
  - templeRing (5): `templeRing_2v518_fp16`, `templeRing_2v518_hybrid` (failed precision probes), `templeRing_2v518_hybrid_h32` (primary), `templeRing_4v392_arc_hybrid_h32`, `templeRing_4v392_hybrid_h32`.
  - added scenes (11): `<scene>_2v518_hybrid_h32` for `bust`, `ganesha`, `fine_dino_skull`, `fine_octopus`, `fine_plant`, `dinoRing`, `fine_fence`, `fine_flower`, `templeSparse`, `dinoSparse`, `ignatius`; each with `runtime.json`, `run.log`, raw `.npz`, `view_png/`, `depth_png/`, `export/*.glb`, `export/*.ply`, `export/export_stats.json`.
  - plus `outputs/logs_archive/`.
- `work/` scratch/evidence: run logs, `batch_priority.log`, `batch_extra.log`, `batch_final3.log`, `batch_results.json`, `scene_view_selection.json`, `scene_notes.json`, `baseline_meta.json`, baseline build logs/outputs, masked inputs, viewer test HTML/PNGs, local/live QA screenshots.
- Colab upgrade record: `colab_upgrade/run_info.json`, `colab_upgrade/export_stats.json`, `outputs/templeRing_8v518_hybrid_h32/` copies; orbit/compare test renders `work/test_colab8v_orbits.png`, `work/test_colab8v_compare.png`.
- Site assets: `site/model-viewer.min.js`, `site/index.html`, 3 local templeRing MapAnything GLBs (primary, arc, 90°) + Colab 8-view GLB (`assets/mapanything_templeRing_8v518.glb`) + 11 added-scene MapAnything GLBs + 12 baseline GLBs (`assets/mapanything_*.glb`, `assets/baseline_*.glb`), `site/assets/mapanything_templeRing_2v518_points.ply`, `site/assets/mapanything_templeRing_8v518_points.ply`, and 32 depth PNGs under `site/assets/depth/` (10 templeRing, 2 per added scene).
- Published alongside the site in the same GitHub repo (inside `site/`): `README.md`, `results.json`, `scripts/*.py`, and `evidence/logs/run_*.log` (8 original templeRing logs; path-redacted copies of the exact logs — local absolute paths replaced by `<project>`, `<thesis>`, `<user>`, `<path>`). Published docs/scripts/results use repo-relative paths only; raw `.npz` predictions, `raw_forward.pt`, weights, masked inputs and the added-scene run logs remain local.

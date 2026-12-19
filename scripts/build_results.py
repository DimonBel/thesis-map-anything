"""Assemble results.json from measured runtime/export JSON files and archived logs."""
import json
import math
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def load(tag, name):
    return json.loads((OUT / tag / name).read_text(encoding="utf-8"))


def redact_text(s):
    """Replace local absolute paths with portable placeholders for published JSON."""
    s = re.sub(r"[A-Za-z]:\\[^\s\"']*?\\showcase\\map-anything\\", "<project>\\\\", s)
    s = re.sub(r"[A-Za-z]:\\[^\s\"']*?\\obj3d-agents\\", "<thesis>\\\\obj3d-agents\\\\", s)
    s = re.sub(r"[A-Za-z]:\\[^\s\"']*", "<path>", s)
    s = re.sub(r"/(?:Users|home)/[^/\s\"']+", "<user>", s)
    return s


def json_safe(obj):
    """Recursively replace non-finite floats with None and redact local paths -> strict, publishable JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def compact_run(tag, role, outcome, notes):
    rt = load(tag, "runtime.json")
    ex = load(tag, "export/export_stats.json")
    keep_rt = [
        "args", "status", "started_at", "finished_at", "postprocess_finished_at", "input_resolution_hw",
        "num_views", "input_files", "model_load_s", "inference_s", "runtime_total_s",
        "ram_before_infer_ws_mb", "ram_peak_ws_mb", "vram_weights_torch_mib",
        "vram_torch_max_allocated_mib", "vram_torch_max_reserved_mib",
        "gpu_used_baseline_mib", "gpu_used_min_mib_sampled", "gpu_used_after_mib",
        "gpu_total_used_peak_mib_sampled", "gpu_total_used_peak_delta_over_baseline_mib",
        "gpu_total_used_peak_delta_over_min_mib", "checkpoint_keys", "fp32_keys", "fp16_keys",
        "fp32_heads", "alias_keys", "unmapped_missing_keys", "input_resolution_hw", "views",
        "errors", "postprocess_note",
    ]
    run = {
        "tag": tag,
        "role": role,
        "outcome": outcome,
        "notes": notes,
        "runtime": {k: rt.get(k) for k in keep_rt if k in rt},
        "raw_output_nan_counts": [
            {"view": i, "depth_along_ray_nan": s.get("depth_along_ray", {}).get("nan"), "depth_along_ray_numel": None,
             "conf_nan": s.get("conf", {}).get("nan"), "pts3d_nan": s.get("pts3d", {}).get("nan")}
            for i, s in enumerate(rt.get("raw_output_stats", []))
        ],
        "export": {k: ex[k] for k in ex if k not in ("glb", "ply")},
    }
    return run


def main():
    runs = [
        compact_run(
            "templeRing_2v518_hybrid_h32", "primary", "ok",
            "2 views (indices 0,12; frames 1,13), masked inputs, 518x392 native mapping, hybrid fp16 backbone + fp32 geom encoders + fp32 heads. "
            "All raw outputs finite; GPU forward 33.8 s. Saving crashed on a PNG colorize indexing bug after raw_forward.pt was written; "
            "per-view npz/depth PNGs were produced offline from raw_forward.pt via postprocess_from_raw.py with identical postprocessing args. "
            "runtime.errors still records the original saving TypeError; runtime.status was updated to ok after offline postprocessing.",
        ),
        compact_run(
            "templeRing_4v392_arc_hybrid_h32", "variant_arc_4v392", "ok",
            "4 views (indices 0,4,8,12; frames 1,5,9,13) spanning a ~90 degree arc, 392x294 reduced input, hybrid fp32-heads config. "
            "Finite outputs, completed end-to-end. Result is one rough block with stacked overlapping per-view sheets and black streak artifacts; not fused.",
        ),
        compact_run(
            "templeRing_4v392_hybrid_h32", "variant_90deg_4v392", "ok",
            "4 views (indices 0,12,24,36; frames 1,13,25,37) ~90 degrees apart, 392x294 reduced input, hybrid fp32-heads config. "
            "Finite outputs, completed end-to-end. Result is four disconnected partial shells that do not align into one object because adjacent views barely overlap.",
        ),
    ]

    failed = [
        {
            "tag": "templeRing_2v518_fp16 (attempt A: all-fp16 weights, no input casting)",
            "outcome": "failed_dtype_mismatch",
            "log": "outputs/logs_archive/run_templeRing_2v518_fp16.log",
            "error": "RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half",
            "where": "cam_trans_encoder/global_rep_encoder -> F.linear during _encode_and_fuse_geometric_inputs (upstream disables autocast there)",
            "runtime_s": 202.7, "ram_peak_ws_mb": 7055.0, "gpu_total_used_peak_mib": 3875,
            "note": "runtime.json with tag templeRing_2v518_fp16 was later overwritten by attempt C; this attempt's evidence is the log.",
        },
        {
            "tag": "templeRing_2v518_fp16 (attempt B: all-fp16 weights + forward pre-hooks casting all module inputs to fp16)",
            "outcome": "failed_dtype_mismatch",
            "log": "outputs/logs_archive/run_templeRing_2v518_fp16_b.log",
            "error": "RuntimeError: expected scalar type Half but found Float",
            "where": "convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap: einsum(pose_mat fp32 from torch.eye, pts3d_homo fp16)",
            "runtime_s": 221.9, "ram_peak_ws_mb": 5663.5, "gpu_total_used_peak_mib": 3477,
            "note": "Evidence is the log; runtime.json overwritten by attempt C.",
        },
        {
            "tag": "templeRing_2v518_fp16 (attempt C: all-fp16 weights + hooks + in-memory dtype patches)",
            "outcome": "failed_nan_outputs",
            "log": "outputs/logs_archive/run_templeRing_2v518_fp16_d.log",
            "runtime_json": "outputs/templeRing_2v518_fp16/runtime.json",
            "error": "No exception in forward, but every dense output was NaN; postprocess intrinsics solve hit singular matrix, fallback produced no valid pixels.",
            "nan_depth_values_per_view": 203056, "pixels_per_view": 203056,
            "inference_s": 45.3, "runtime_total_s": 206.4, "ram_peak_ws_mb": 5335.2,
            "vram_torch_max_allocated_mib": 2742.6, "vram_torch_max_reserved_mib": 3004.0,
            "note": "Stored runtime.json says status=ok because no exception escaped, but views have 0 valid pixels and raw_output_stats show all NaN. Attempts A/B share the same tag and overwrote each other; logs retained.",
        },
        {
            "tag": "templeRing_2v518_hybrid (attempt D: fp16 DINOv2+info-sharing, fp32 geometric encoders, fp16 dense/pose/scale heads)",
            "outcome": "failed_nan_dense_outputs",
            "log": "outputs/logs_archive/run_templeRing_2v518_hybrid.log",
            "runtime_json": "outputs/templeRing_2v518_hybrid/runtime.json",
            "error": "Dense outputs (ray_directions, depth_along_ray, conf, non_ambiguous_mask_logits, pts3d) all NaN; cam_trans and cam_quats finite.",
            "nan_depth_values_per_view": 203056, "pixels_per_view": 203056,
            "inference_s": 26.7, "runtime_total_s": 193.1, "ram_peak_ws_mb": 4870.4,
            "vram_torch_max_allocated_mib": 2888.0, "vram_torch_max_reserved_mib": 3114.0,
            "note": "Stored runtime.json says status=ok because no exception escaped, but views have 0 valid pixels. Keeping the downstream dense/pose/scale heads in fp32 fixed the NaNs (attempt E).",
        },
    ]

    # --- Additional scenes: established hybrid-precision 2-view run (opposite views) ---
    added_order = ["bust", "ganesha", "fine_dino_skull", "fine_octopus", "fine_plant", "dinoRing", "fine_fence", "fine_flower",
                   "templeSparse", "dinoSparse", "ignatius"]
    baseline_meta = json.loads((ROOT / "work" / "baseline_meta.json").read_text(encoding="utf-8"))
    selection = json.loads((ROOT / "work" / "scene_view_selection.json").read_text(encoding="utf-8"))
    notes_path = ROOT / "work" / "scene_notes.json"
    scene_notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    scenes = []
    added_runs = []
    for scene in added_order:
        tag = f"{scene}_2v518_hybrid_h32"
        rt_path = OUT / tag / "runtime.json"
        if not rt_path.exists():
            continue
        rt = json.loads(rt_path.read_text(encoding="utf-8"))
        ex_path = OUT / tag / "export" / "export_stats.json"
        ex = json.loads(ex_path.read_text(encoding="utf-8")) if ex_path.exists() else None
        valid = sum(int(v.get("valid_depth_pixels") or 0) for v in rt.get("views", []))
        sel = selection.get(scene, {})
        note = scene_notes.get(scene, {})
        entry = {
            "scene": scene,
            "selection_method": "2 views roughly opposite around the ring, chosen from cameras/camera_models.json azimuths (active registered views); masked inputs",
            "available_images": sel.get("available_images"),
            "available_masks": sel.get("available_masks"),
            "registered_active_views": sel.get("registered_active_views"),
            "selected_indices": sel.get("selected_indices"),
            "selected_files": sel.get("selected_files"),
            "selected_original_sizes": sel.get("selected_original_sizes"),
            "selected_azimuth_diff_deg": sel.get("selected_azimuth_diff_deg"),
            "masks_dir": sel.get("masks_dir"),
            "input_resolution_hw": rt.get("input_resolution_hw"),
            "run_tag": tag,
            "input_files_masked": rt.get("input_files"),
            "per_view": rt.get("views"),
            "valid_pixels": valid,
            "inference_s": rt.get("inference_s"),
            "runtime_total_s": rt.get("runtime_total_s"),
            "model_load_s": rt.get("model_load_s"),
            "ram_peak_ws_mb": rt.get("ram_peak_ws_mb"),
            "vram_torch_max_allocated_mib": rt.get("vram_torch_max_allocated_mib"),
            "vram_torch_max_reserved_mib": rt.get("vram_torch_max_reserved_mib"),
            "gpu_used_baseline_mib": rt.get("gpu_used_baseline_mib"),
            "gpu_used_min_mib_sampled": rt.get("gpu_used_min_mib_sampled"),
            "gpu_total_used_peak_mib_sampled": rt.get("gpu_total_used_peak_mib_sampled"),
            "gpu_total_used_peak_delta_over_baseline_mib": rt.get("gpu_total_used_peak_delta_over_baseline_mib"),
            "gpu_total_used_peak_delta_over_min_mib": rt.get("gpu_total_used_peak_delta_over_min_mib"),
            "gpu_note": "run-start GPU use can include other workers; sampled device peak minus sampled minimum is the available estimate. See runtime.json.",
            "baseline": baseline_meta.get(scene),
            "site_assets": {"mapanything_glb": f"assets/mapanything_{scene}_2v518.glb", "baseline_glb": f"assets/baseline_{scene}.glb"},
            "depth_pngs": [f"assets/depth/{scene}_view{i}.png" for i in range(len(rt.get("views", []))) if (ROOT / "site" / "assets" / "depth" / f"{scene}_view{i}.png").exists()],
            "honest_read": note.get("read", ""),
            "flag": note.get("flag", "warnf"),
            "flag_label": note.get("flag_label", "see notes"),
            "ma_orbit": note.get("ma_orbit"),
        }
        if ex is not None and valid > 0:
            added_runs.append(compact_run(
                tag, "scene_2v518", "ok",
                f"Additional scene {scene}: 2 opposite masked views from camera azimuths, native 518 mapping -> {rt.get('input_resolution_hw')}, hybrid fp16 backbone + fp32 geometric encoders/heads; finite outputs, completed end-to-end."
                + (" GLB simplified with fast_simplification to stay within 6 MB budget." if ex.get("glb_size_budget", {}).get("applied") else ""),
            ))
            entry.update({
                "outcome": "ok",
                "glb_bytes": ex.get("glb_bytes"), "glb_mb": ex.get("glb_mb"),
                "ply_bytes": ex.get("ply_bytes"), "ply_mb": ex.get("ply_mb"),
                "mesh_vertices": ex.get("total_mesh_vertices"), "mesh_faces": ex.get("total_mesh_faces"),
                "original_full_mesh_vertices": ex.get("original_full_mesh_vertices"),
                "original_full_mesh_faces": ex.get("original_full_mesh_faces"),
                "glb_simplified": bool(ex.get("glb_size_budget", {}).get("applied")),
                "glb_size_budget": ex.get("glb_size_budget"),
                "bbox_extent": ex.get("bbox_extent"),
            })
        else:
            entry.update({"outcome": "failed" if rt.get("status") != "ok" else "no_valid_pixels"})
        scenes.append(entry)
    runs.extend(added_runs)

    results = {
        "schema": "map-anything-showcase/1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project": {
            "name": "Meta MapAnything thesis showcase",
            "site_url": "https://dimonbel.github.io/thesis-map-anything/",
            "repo_url": "https://github.com/DimonBel/thesis-map-anything",
            "project_dir": "showcase/map-anything/ (published site under site/)",
            "primary_result": "templeRing_2v518_hybrid_h32",
            "second_scene_attempted": True,
            "scenes_2v518_added": [s["scene"] for s in scenes],
        },
        "model": {
            "name": "MapAnything (Apache 2.0)",
            "hf_repo": "facebook/map-anything-apache",
            "hf_revision": "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a",
            "weights_file": "model.safetensors",
            "weights_bytes": 4914062480,
            "weights_dtype_in_hf": "F32",
            "parameters_millions_from_meta_state_dict": 1261.87,
            "code_repo": "https://github.com/facebookresearch/map-anything",
            "code_commit": "b9e220cd778b8559e8a868a553bc6890e684ae94",
            "code_version": "mapanything 1.1.4 (editable install, repo unmodified)",
            "other_model_variant": "facebook/map-anything (CC-BY-NC 4.0) not used",
            "paper": "https://arxiv.org/abs/2509.13414",
            "project_page": "https://map-anything.github.io/",
        },
        "environment": {
            "os": "Windows 10",
            "cpu": "Intel Core i3-10100 (4c/8t)",
            "ram_gb": 16,
            "gpu": "NVIDIA GeForce GTX 1650 SUPER 4 GB (sm_75)",
            "python": "3.12.10",
            "venv": "showcase/map-anything/.venv (own venv; obj3d-agents venv not modified)",
            "torch": "2.9.1+cu126",
            "torchvision": "0.24.1+cu126",
            "mapanything": "1.1.4",
            "uniception": "0.1.7",
            "huggingface_hub": "2.8.0",
            "trimesh": "5.2.5",
            "env_vars": {"XFORMERS_DISABLED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True (warns unsupported on Windows; no measurable effect)"},
            "install_note": "pip install -e repo pulled torch 2.16.0 from PyPI over 2.9.1+cu126; force-reinstalled torch==2.9.1+cu126 torchvision==0.24.1+cu126 afterwards. First direct model construction omitted torch_hub_pretrained=False and began downloading dinov2_vitg14 from Torch Hub; aborted and 3.18 GB partial removed. Final runs use only the local HF safetensors.",
        },
        "data": {
            "scene": "templeRing (Tanks and Temples)",
            "source_dir": "obj3d-agents/output/scenes/templeRing (read-only external thesis data, sibling of showcase/; override root with OBJ3D_SCENES_DIR)",
            "available_frames": 47,
            "frame_size": [640, 480],
            "masks": "dataset object masks (255 = object) applied as background=black before inference",
            "input_views_rule": "masked input frames only; no COLMAP intrinsics or poses passed; no raw photos published on the site",
            "checkpoint_raw_files_published": False,
        },
        "runs": runs,
        "scenes_2v518": scenes,
        "baselines_by_scene": baseline_meta,
        "failed_attempts": failed,
        "baseline": {
            "name": "obj3d photogrammetry pipeline (pre-existing thesis baseline)",
            "scene": "templeRing",
            "views_used": 47,
            "web_glb": "_shared/baseline/templeRing.glb (shared showcase asset, copied to site/assets/baseline_templeRing.glb)",
            "web_glb_bytes": 1952752,
            "web_glb_faces": 64979,
            "web_glb_vertices": 32551,
            "web_encoding": "vertex-colour (COLOR_0), no texture (baked from source atlas by shared showcase tooling)",
            "source_object_display_glb_bytes": 61913056,
            "source_object_display_glb_faces": 819427,
            "source_object_display_glb_vertices": 2458281,
            "pipeline_stage_stats_from_scene_stats_json": {
                "provenance": "pre-existing obj3d pipeline outputs read-only; not re-measured in the MapAnything run",
                "cameras": {"runtime_s": 102.778, "peak_rss_mb": 612.2, "peak_vram_mb": 409.0},
                "reconstruct_photogrammetry": {"runtime_s": 220.836, "peak_rss_mb": 741.6, "peak_vram_mb": 609.0},
                "export": {"runtime_s": 374.447, "peak_rss_mb": 8219.1, "peak_vram_mb": 650.0},
            },
            "comparison_type": "visual + operational only; no ground-truth alignment / Chamfer / F-score / pose error computed",
        },
        "record_hygiene": {
            "strict_json": "outputs/*/runtime.json, views_meta.json and export_stats.json are strict JSON; non-finite floats (e.g. std of single-element tensors) are null, NaN counts are kept as integer fields; run_inference.py/postprocess_from_raw.py now write strict JSON.",
            "published_logs": "evidence/logs/*.log in the site repo are path-redacted copies of outputs/logs_archive/*.log (local absolute paths replaced by <project>, <thesis>, <user>, <path>); unmodified logs remain local.",
            "published_paths": "published README/site/results use repo-relative paths only; raw predictions, raw_forward.pt, weights and masked input frames are not in the site repo.",
        },
        "site_assets": {
            "model_viewer": "model-viewer.min.js (copied unmodified from showcase/_shared, 955,556 B)",
            "glbs": {
                "primary_2v518": "assets/mapanything_templeRing_2v518.glb",
                "arc_4v392": "assets/mapanything_templeRing_4v392_arc.glb",
                "90deg_4v392": "assets/mapanything_templeRing_4v392.glb",
                "baseline": "assets/baseline_templeRing.glb",
            },
            "ply_primary": "assets/mapanything_templeRing_2v518_points.ply",
            "depth_pngs": "assets/depth/*.png",
        },
        "caveats": [
            "Reduced-budget settings only: 2 views per scene (native 518 mapping) plus two templeRing 4-view runs at 392x294. Full 47-view / all-view MapAnything runs were not attempted.",
            "Additional scenes use 2 views roughly opposite around the ring (~179-180 deg azimuth difference from camera_models.json); opposite views share little pixel overlap, so some outputs are single-side sheets or separate shells. Visual outcomes are noted per scene in scenes_2v518.",
            "All-fp16 and fp16-heads variants produced all-NaN dense outputs; only fp16 backbone + fp32 geometric encoders + fp32 heads produced finite results.",
            "Two upstream fp32-only assumptions patched in memory in scripts/run_inference.py; cloned repo untouched.",
            "templeRing 2-view 518 run: raw inference completed (33.8 s, 0 NaN); saving crashed on a PNG colorize bug after raw_forward.pt was saved; offline postprocess_from_raw.py produced npz/PNG outputs; error retained in runtime.json. New scenes ran with the fixed save path (no offline recovery needed).",
            "templeRing 4-view 90-degree spacing produced disconnected shells; 4-view ~30-degree arc produced overlapping sheets and black streak artifacts; no fusion/alignment exists.",
            "No quantitative accuracy or metric-scale validation; visual comparison only. Baselines are pre-existing thesis pipeline outputs, web-optimized separately per scene (shared copies, triposr-site copy for fine_dino_skull, or locally simplified with shared tooling where noted).",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is unsupported on Windows (warning) and offered no benefit.",
            "New scenes ran while other workers used the GPU; run-start GPU memory is not a clean idle baseline, so sampled device peak minus sampled minimum is the available delta estimate alongside torch allocated/reserved.",
            "Raw input photos, masked input frames, raw predictions and checkpoint tensors are not published on the site.",
            "runtime.json records are strict JSON (non-finite floats -> null, integer NaN counts retained).",
        ],
    }
    # Published results must not expose local absolute paths (also applies to traceback strings).
    (ROOT / "results.json").write_text(json.dumps(json_safe(results), indent=2, allow_nan=False), encoding="utf-8")
    print("wrote", ROOT / "results.json")


if __name__ == "__main__":
    main()

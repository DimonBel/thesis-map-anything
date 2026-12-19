"""Sequentially run the established hybrid-precision 2-view MapAnything recipe on remaining scenes.

Each scene: run_inference.py (2 masked views, native 518 mapping -> 518x392, fp32 heads)
then export_glb.py (GLB + colored PLY). Wait for >= --min-free GPU memory before each run;
let other workers finish; never runs scenes in parallel. Results are recorded in work/batch_results.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# 2 views roughly opposite around the ring, chosen from cameras/camera_models.json azimuths
# (see README / work/scene_view_selection.json for names and angle differences).
DEFAULT_SPECS = [
    ("ganesha", "1,21"),
    ("fine_dino_skull", "29,39"),
    ("fine_octopus", "38,45"),
    ("fine_plant", "2,13"),
    ("dinoRing", "1,24"),
    ("fine_fence", "17,45"),
    ("fine_flower", "30,40"),
    # sparse / legacy scenes (masks kept in sibling scene dirs; see scene_mask_dir)
    ("templeSparse", "2,6"),
    ("dinoSparse", "3,11"),
    ("ignatius", "18,39"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="", help="comma-separated subset of scene names (default: all DEFAULT_SPECS)")
    ap.add_argument("--min-free-mb", type=int, default=3050)
    ap.add_argument("--gpu-wait-s", type=int, default=900)
    args = ap.parse_args()
    wanted = [s for s in args.scenes.split(",") if s]
    specs = [sp for sp in DEFAULT_SPECS if not wanted or sp[0] in wanted]
    out_path = ROOT / "work" / "batch_results.json"
    records = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    for scene, indices in specs:
        tag = f"{scene}_2v518_hybrid_h32"
        log = ROOT / "work" / f"run_{tag}.log"
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] START {scene} indices={indices} tag={tag}", flush=True)
        cmd = [
            PY, "-u", str(ROOT / "scripts" / "run_inference.py"),
            "--scene", scene, "--indices", indices, "--tag", tag,
            "--res", "518", "--inputs", "masked", "--fp32-heads",
            "--wait-gpu-free-mb", str(args.min_free_mb), "--wait-gpu-timeout-s", str(args.gpu_wait_s),
        ]
        with open(log, "wb") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        rec = {"scene": scene, "tag": tag, "indices": indices, "inference_rc": rc, "log": f"work/{log.name}"}
        rt_path = ROOT / "outputs" / tag / "runtime.json"
        if rc == 0 and rt_path.exists():
            rt = json.loads(rt_path.read_text(encoding="utf-8"))
            valid = sum(int(v.get("valid_depth_pixels") or 0) for v in rt.get("views", []))
            rec.update({"status": rt.get("status"), "valid_pixels": valid, "num_views": rt.get("num_views"),
                        "inference_s": rt.get("inference_s"), "runtime_total_s": rt.get("runtime_total_s"),
                        "ram_peak_ws_mb": rt.get("ram_peak_ws_mb"), "vram_reserved_mib": rt.get("vram_torch_max_reserved_mib"),
                        "gpu_delta_min_mib": rt.get("gpu_total_used_peak_delta_over_min_mib")})
            if valid > 0:
                ex_cmd = [PY, "-u", str(ROOT / "scripts" / "export_glb.py"), "--tag", tag, "--scene", scene,
                          "--name", f"mapanything_{scene}_2v518", "--max-glb-mb", "6.0"]
                ex_rc = subprocess.run(ex_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).returncode
                rec["export_rc"] = ex_rc
                ex_path = ROOT / "outputs" / tag / "export" / "export_stats.json"
                if ex_rc == 0 and ex_path.exists():
                    ex = json.loads(ex_path.read_text(encoding="utf-8"))
                    rec.update({"glb_bytes": ex.get("glb_bytes"), "ply_bytes": ex.get("ply_bytes"),
                                "mesh_vertices": ex.get("total_mesh_vertices"), "mesh_faces": ex.get("total_mesh_faces")})
                    rec["outcome"] = "ok"
                else:
                    rec["outcome"] = "export_failed"
            else:
                rec["outcome"] = "no_valid_pixels"
        else:
            rec["outcome"] = "inference_failed"
        rec["wall_s"] = round(time.time() - t0, 1)
        records = [r for r in records if r.get("tag") != tag] + [rec]
        out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"[{time.strftime('%H:%M:%S')}] END {scene}: {rec.get('outcome')} {rec.get('wall_s')}s", flush=True)
    print("BATCH DONE", flush=True)


if __name__ == "__main__":
    main()

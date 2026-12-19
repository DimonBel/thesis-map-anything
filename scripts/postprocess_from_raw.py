"""Post-process saved raw_forward.pt from run_inference.py into per-view npz + depth PNGs.

Used to recover results without re-running GPU inference when only the saving code had a bug.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_inference import SCENES, make_masked_inputs, colorize_depth, json_safe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--scene", default="templeRing")
    ap.add_argument("--indices", required=True)
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--inputs", default="masked")
    args = ap.parse_args()

    import numpy as np
    import torch
    import cv2
    from mapanything.utils.image import load_images
    import mapanything.utils.geometry as G
    import mapanything.utils.inference as I
    from mapanything.utils.inference import postprocess_model_outputs_for_inference

    out_dir = ROOT / "outputs" / args.tag
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "depth_png").mkdir(exist_ok=True)
    (out_dir / "view_png").mkdir(exist_ok=True)

    idxs = [int(x) for x in args.indices.split(",") if x.strip() != ""]
    files_all = sorted((SCENES / args.scene / "images").glob("*.png"))
    if args.inputs == "masked":
        paths = make_masked_inputs(args.scene, idxs, ROOT / "work" / "inputs" / f"{args.scene}_masked")
    else:
        paths = [str(files_all[i]) for i in idxs]
    if args.res == 518:
        views = load_images(paths, resolution_set=518, patch_size=14, norm_type="dinov2")
    else:
        views = load_images(paths, resize_mode="longest_side", size=args.res, patch_size=14, norm_type="dinov2")

    _orig_recover = G.recover_pinhole_intrinsics_from_ray_directions

    def _recover_fp32(ray_directions, use_geometric_calculation=False):
        return _orig_recover(ray_directions.float(), use_geometric_calculation).float()

    G.recover_pinhole_intrinsics_from_ray_directions = _recover_fp32
    I.recover_pinhole_intrinsics_from_ray_directions = _recover_fp32

    raw = torch.load(out_dir / "raw_forward.pt", map_location="cpu", weights_only=False)
    preds = postprocess_model_outputs_for_inference(
        raw_outputs=raw,
        input_views=views,
        apply_mask=True,
        mask_edges=True,
        apply_confidence_mask=False,
        confidence_percentile=10,
        use_multiview_confidence=False,
    )

    views_meta = []
    for vi, (pred, path) in enumerate(zip(preds, paths)):
        stem = f"view{vi:02d}_{Path(path).stem}"
        depth_z = pred["depth_z"][0].squeeze(-1).float().cpu().numpy()
        depth_ray = pred["depth_along_ray"][0].squeeze(-1).float().cpu().numpy()
        conf = pred["conf"][0].float().cpu().numpy()
        mask = pred["mask"][0].squeeze(-1).cpu().numpy().astype(bool)
        pts3d = pred["pts3d"][0].float().cpu().numpy()
        intrinsics = pred["intrinsics"][0].float().cpu().numpy()
        pose = pred["camera_poses"][0].float().cpu().numpy()
        img = pred["img_no_norm"][0].float().cpu().numpy()
        img_u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        np.savez_compressed(
            raw_dir / f"{stem}.npz",
            depth_z=depth_z, depth_along_ray=depth_ray, conf=conf, mask=mask, pts3d=pts3d,
            intrinsics=intrinsics, camera_poses=pose, img_no_norm=img_u8,
        )
        cv2.imwrite(str(out_dir / "view_png" / f"{stem}.png"), cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR))
        colorize_depth(depth_z, mask, out_dir / "depth_png" / f"{stem}.png")
        valid = mask & np.isfinite(depth_z) & (depth_z > 0)
        views_meta.append({
            "view": vi, "stem": stem, "source_index": idxs[vi], "source_file": files_all[idxs[vi]].name,
            "masked_pixels": int(mask.sum()), "valid_depth_pixels": int(valid.sum()),
            "valid_fraction": round(float(valid.mean()), 4),
            "depth_z_valid_min": float(depth_z[valid].min()) if valid.any() else None,
            "depth_z_valid_median": float(np.median(depth_z[valid])) if valid.any() else None,
            "depth_z_valid_max": float(depth_z[valid].max()) if valid.any() else None,
            "conf_valid_mean": float(conf[valid].mean()) if valid.any() else None,
            "metric_scaling_factor": float(pred["metric_scaling_factor"].reshape(-1)[0].cpu()),
            "depth_png": f"depth_png/{stem}.png",
        })
        print(vi, stem, "valid", int(valid.sum()), "/", int(mask.size), "depth_med", views_meta[-1]["depth_z_valid_median"])

    (out_dir / "views_meta.json").write_text(json.dumps(json_safe(views_meta), indent=2, allow_nan=False), encoding="utf-8")
    rp = out_dir / "runtime.json"
    if rp.exists():
        rt = json.loads(rp.read_text(encoding="utf-8"))
        rt["views"] = views_meta
        rt["status"] = "ok"
        rt["postprocess_note"] = "postprocessed offline from raw_forward.pt with postprocess_from_raw.py (same args as inference) after fixing a PNG colorize bug in the saving code"
        rt["postprocess_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        rp.write_text(json.dumps(json_safe(rt), indent=2, allow_nan=False), encoding="utf-8")
    print("wrote", out_dir)


if __name__ == "__main__":
    main()

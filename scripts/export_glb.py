"""Export MapAnything outputs to colored PLY and vertex-colored mesh GLB for model-viewer.

Follows the export path of the upstream demo (image_mesh per view + 180 deg X rotation).
Uses numpy + trimesh; optional quadric simplification (fast-simplification + scipy KD-tree, nearest
original vertex colors) when --max-glb-mb is set and the estimated GLB would exceed the budget.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def depth_to_world(depth_z, K, pose):
    H, W = depth_z.shape
    x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xx = (x - cx) * depth_z / fx
    yy = (y - cy) * depth_z / fy
    pts_cam = np.stack([xx, yy, depth_z], axis=-1).reshape(-1, 3).astype(np.float32)
    R = pose[:3, :3].astype(np.float32)
    t = pose[:3, 3].astype(np.float32)
    return (pts_cam @ R.T + t).reshape(H, W, 3)


def image_mesh(points_hw3, colors_hw3_float, mask_hw):
    """Triangulated per-pixel mesh on valid quads (same idea as upstream mapanything.utils.hf_utils.viz.image_mesh)."""
    H, W = mask_hw.shape
    idx = np.arange(H * W, dtype=np.int32).reshape(H, W)
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1)  # (H-1, W-1, 4)
    qmask = mask_hw[:-1, :-1] & mask_hw[1:, :-1] & mask_hw[1:, 1:] & mask_hw[:-1, 1:]
    quads = quads[qmask]
    if len(quads) == 0:
        return np.zeros((0, 3), np.int32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    # split along 0-2
    faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], axis=0).astype(np.int32)
    used = np.unique(faces)
    remap = -np.ones(H * W, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    faces = remap[faces]
    verts = points_hw3.reshape(-1, 3)[used]
    cols = (np.clip(colors_hw3_float.reshape(-1, 3)[used], 0, 1) * 255).astype(np.uint8)
    return faces, verts.astype(np.float32), cols


def simplify_colored(verts, faces, cols, target_faces):
    """Quadric-decimate one view mesh and carry colors from the nearest original vertex."""
    from fast_simplification import simplify
    from scipy.spatial import cKDTree

    target_faces = max(50, min(int(target_faces), len(faces) - 1))
    v2, f2 = simplify(verts.astype(np.float32), faces.astype(np.int32), target_count=target_faces, agg=7.0)
    v2 = np.asarray(v2, dtype=np.float32)
    f2 = np.asarray(f2, dtype=np.int32)
    tree = cKDTree(verts)
    _, idx = tree.query(v2, k=1)
    return f2, v2, cols[np.asarray(idx, dtype=np.int64)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--scene", default="templeRing")
    ap.add_argument("--name", default=None, help="output basename")
    ap.add_argument("--min-component-px", type=int, default=0, help="drop 2D connected mask components smaller than this before meshing")
    ap.add_argument("--max-glb-mb", type=float, default=0.0, help="if > 0, simplify per-view meshes when the estimated GLB would exceed this size (e.g. 6.0)")
    args = ap.parse_args()

    import trimesh
    from trimesh.visual.material import PBRMaterial

    out_dir = ROOT / "outputs" / args.tag
    raw_files = sorted((out_dir / "raw").glob("*.npz"))
    assert raw_files, f"no raw npz in {out_dir}"
    exp_dir = out_dir / "export"
    exp_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"mapanything_{args.scene}_{args.tag}"

    # Build all per-view arrays first so a GLB size budget can be split proportionally.
    per_view_arrays = []
    all_pts = []
    all_cols = []
    for vi, f in enumerate(raw_files):
        d = np.load(f)
        depth_z = d["depth_z"].astype(np.float32)
        K = d["intrinsics"].astype(np.float32)
        pose = d["camera_poses"].astype(np.float32)
        img = d["img_no_norm"].astype(np.float32) / 255.0
        mask = d["mask"].astype(bool) & np.isfinite(depth_z) & (depth_z > 0)
        if args.min_component_px > 0:
            import cv2
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            keep = np.zeros(n, dtype=bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= args.min_component_px
            mask = keep[labels]
        pts = depth_to_world(depth_z, K, pose)
        faces, verts, cols = image_mesh(pts, img, mask)
        # upstream predictions_to_glb: per-frame mesh, then 180 deg rotation about X
        verts_t = (verts * np.array([1.0, -1.0, -1.0], dtype=np.float32)) if len(verts) else verts
        per_view_arrays.append({"vi": vi, "file": f.name, "valid_pixels": int(mask.sum()), "faces": faces, "verts": verts_t, "cols": cols})
        all_pts.append((pts[mask] * np.array([1.0, -1.0, -1.0], dtype=np.float32)))
        all_cols.append((np.clip(img[mask], 0, 1) * 255).astype(np.uint8))

    total_verts = sum(len(a["verts"]) for a in per_view_arrays)
    total_faces = sum(len(a["faces"]) for a in per_view_arrays)
    # GLB size model calibrated on our exports: ~28 B/vertex (pos+normal+rgba) + 12 B/triangle (uint32 indices) + ~0.15 MB overhead.
    est_bytes = total_verts * 28 + total_faces * 12 + 150_000
    simplify_info = {"applied": False, "max_glb_mb": args.max_glb_mb, "estimated_input_bytes": int(est_bytes),
                     "original_faces": int(total_faces), "original_vertices": int(total_verts)}
    if args.max_glb_mb and args.max_glb_mb > 0 and est_bytes > args.max_glb_mb * 1e6 and total_faces > 1000:
        budget_faces = int((args.max_glb_mb * 1e6 - 170_000) / 27.5)
        ratio = min(0.98, budget_faces / total_faces)
        target_total = max(1000, int(total_faces * ratio))
        remaining = target_total
        n = len(per_view_arrays)
        for i, a in enumerate(per_view_arrays):
            if i == n - 1:
                tgt = remaining
            else:
                tgt = max(50, int(round(target_total * len(a["faces"]) / total_faces)))
                remaining -= tgt
            f2, v2, c2 = simplify_colored(a["verts"], a["faces"], a["cols"], tgt)
            a["faces"], a["verts"], a["cols"] = f2, v2, c2
        simplify_info.update({"applied": True, "target_faces": int(target_total), "ratio": round(ratio, 4),
                              "final_faces": int(sum(len(a["faces"]) for a in per_view_arrays)),
                              "method": "fast_simplification.simplify (quadric, agg=7), per view; colors copied from nearest original vertex (cKDTree); smooth normals recomputed by trimesh"})

    scene = trimesh.Scene()
    per_view = []
    for a in per_view_arrays:
        vi, faces, verts_t, cols = a["vi"], a["faces"], a["verts"], a["cols"]
        mat = PBRMaterial(doubleSided=True, baseColorFactor=[255, 255, 255, 255], metallicFactor=0.0, roughnessFactor=1.0, name="matte_vertex_color")
        mesh = trimesh.Trimesh(vertices=verts_t, faces=faces, process=False)
        rgba = np.concatenate([cols, np.full((len(cols), 1), 255, dtype=np.uint8)], axis=1)
        tv = trimesh.visual.TextureVisuals(uv=None, material=mat)
        tv.vertex_attributes["color"] = rgba
        mesh.visual = tv
        _ = mesh.vertex_normals  # cache smooth normals so the GLB exporter writes NORMAL
        scene.add_geometry(mesh, node_name=f"view{vi:02d}", geom_name=f"view{vi:02d}")
        per_view.append({"view": vi, "raw_file": a["file"], "valid_pixels": a["valid_pixels"], "mesh_vertices": int(len(verts_t)), "mesh_faces": int(len(faces))})
        print(f"view {vi}: valid_px={a['valid_pixels']} verts={len(verts_t)} faces={len(faces)}")

    pts_all = np.concatenate(all_pts, axis=0)
    cols_all = np.concatenate(all_cols, axis=0)
    pc = trimesh.PointCloud(vertices=pts_all, colors=cols_all)
    ply_path = exp_dir / f"{name}_points.ply"
    pc.export(str(ply_path))

    glb_path = exp_dir / f"{name}.glb"
    scene.export(str(glb_path))
    simplify_info["final_estimated_bytes"] = int(sum(len(a["verts"]) for a in per_view_arrays) * 28 + sum(len(a["faces"]) for a in per_view_arrays) * 12 + 150_000)
    simplify_info["actual_glb_bytes"] = int(glb_path.stat().st_size)

    counts = {
        "tag": args.tag,
        "scene": args.scene,
        "views": per_view,
        "total_valid_points": int(len(pts_all)),
        "total_mesh_vertices": int(sum(v["mesh_vertices"] for v in per_view)),
        "total_mesh_faces": int(sum(v["mesh_faces"] for v in per_view)),
        "original_full_mesh_vertices": int(total_verts) if not simplify_info["applied"] else int(simplify_info["original_vertices"]),
        "original_full_mesh_faces": int(total_faces) if not simplify_info["applied"] else int(simplify_info["original_faces"]),
        "ply_bytes": int(ply_path.stat().st_size),
        "glb_bytes": int(glb_path.stat().st_size),
        "glb_mb": round(glb_path.stat().st_size / 1e6, 2),
        "ply_mb": round(ply_path.stat().st_size / 1e6, 2),
        "bbox_min": [float(x) for x in pts_all.min(axis=0)],
        "bbox_max": [float(x) for x in pts_all.max(axis=0)],
        "bbox_extent": [float(x) for x in (pts_all.max(axis=0) - pts_all.min(axis=0))],
        "orientation_convention": "upstream MapAnything predictions_to_glb: 180 deg rotation about X (x, -y, -z)",
        "min_component_px": args.min_component_px,
        "glb_size_budget": simplify_info,
        "ply": f"export/{ply_path.name}",
        "glb": f"export/{glb_path.name}",
    }
    (exp_dir / "export_stats.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in counts.items() if k not in ("views",)}, indent=2))


if __name__ == "__main__":
    main()

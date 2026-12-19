"""Export MapAnything outputs to colored PLY and vertex-colored mesh GLB for model-viewer.

Follows the export path of the upstream demo (image_mesh per view + 180 deg X rotation).
Uses numpy + trimesh only (no torch needed).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--scene", default="templeRing")
    ap.add_argument("--name", default=None, help="output basename")
    ap.add_argument("--min-component-px", type=int, default=0, help="drop 2D connected mask components smaller than this before meshing")
    args = ap.parse_args()

    import trimesh
    from trimesh.visual.material import PBRMaterial

    out_dir = ROOT / "outputs" / args.tag
    raw_files = sorted((out_dir / "raw").glob("*.npz"))
    assert raw_files, f"no raw npz in {out_dir}"
    exp_dir = out_dir / "export"
    exp_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"mapanything_{args.scene}_{args.tag}"

    scene = trimesh.Scene()
    all_pts = []
    all_cols = []
    per_view = []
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
        mat = PBRMaterial(doubleSided=True, baseColorFactor=[255, 255, 255, 255], metallicFactor=0.0, roughnessFactor=1.0, name="matte_vertex_color")
        mesh = trimesh.Trimesh(vertices=verts_t, faces=faces, process=False)
        rgba = np.concatenate([cols, np.full((len(cols), 1), 255, dtype=np.uint8)], axis=1)
        tv = trimesh.visual.TextureVisuals(uv=None, material=mat)
        tv.vertex_attributes["color"] = rgba
        mesh.visual = tv
        _ = mesh.vertex_normals  # cache smooth normals so the GLB exporter writes NORMAL
        scene.add_geometry(mesh, node_name=f"view{vi:02d}", geom_name=f"view{vi:02d}")
        all_pts.append(pts_t := (pts[mask] * np.array([1.0, -1.0, -1.0], dtype=np.float32)))
        all_cols.append((np.clip(img[mask], 0, 1) * 255).astype(np.uint8))
        per_view.append({"view": vi, "raw_file": f.name, "valid_pixels": int(mask.sum()), "mesh_vertices": int(len(verts)), "mesh_faces": int(len(faces))})
        print(f"view {vi}: valid_px={int(mask.sum())} verts={len(verts)} faces={len(faces)}")

    pts_all = np.concatenate(all_pts, axis=0)
    cols_all = np.concatenate(all_cols, axis=0)
    pc = trimesh.PointCloud(vertices=pts_all, colors=cols_all)
    ply_path = exp_dir / f"{name}_points.ply"
    pc.export(str(ply_path))

    glb_path = exp_dir / f"{name}.glb"
    scene.export(str(glb_path))

    counts = {
        "tag": args.tag,
        "scene": args.scene,
        "views": per_view,
        "total_valid_points": int(len(pts_all)),
        "total_mesh_vertices": int(sum(v["mesh_vertices"] for v in per_view)),
        "total_mesh_faces": int(sum(v["mesh_faces"] for v in per_view)),
        "ply_bytes": int(ply_path.stat().st_size),
        "glb_bytes": int(glb_path.stat().st_size),
        "glb_mb": round(glb_path.stat().st_size / 1e6, 2),
        "ply_mb": round(ply_path.stat().st_size / 1e6, 2),
        "bbox_min": [float(x) for x in pts_all.min(axis=0)],
        "bbox_max": [float(x) for x in pts_all.max(axis=0)],
        "bbox_extent": [float(x) for x in (pts_all.max(axis=0) - pts_all.min(axis=0))],
        "orientation_convention": "upstream MapAnything predictions_to_glb: 180 deg rotation about X (x, -y, -z)",
        "min_component_px": args.min_component_px,
        "ply": str(ply_path),
        "glb": str(glb_path),
    }
    (exp_dir / "export_stats.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in counts.items() if k not in ("views",)}, indent=2))


if __name__ == "__main__":
    main()

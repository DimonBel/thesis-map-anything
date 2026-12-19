"""Run Meta MapAnything (Apache 2.0 checkpoint) on thesis scene frames.

Low-memory path for GTX 1650 SUPER (4 GB): build model on the meta device, load the
F32 safetensors checkpoint directly as fp16, and move only the fp16 weights to CUDA.
Run with --help for options. All outputs stay under showcase/map-anything/.
"""
import argparse
import gc
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
# Thesis data root (read-only external input). Default resolves to the sibling
# obj3d-agents/output/scenes next to the showcase directory; override with OBJ3D_SCENES_DIR.
SCENES = Path(os.environ.get("OBJ3D_SCENES_DIR", ROOT.parents[1] / "obj3d-agents" / "output" / "scenes"))
os.environ.setdefault("XFORMERS_DISABLED", "1")


def json_safe(obj):
    """Recursively replace non-finite floats with None so runtime records are strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def nvidia_free_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        used, free = [int(x.strip()) for x in out.split(",")]
        return used, free
    except Exception:
        return None, None


class GpuMonitor(threading.Thread):
    """Sample total GPU memory (nvidia-smi) and own process RAM peak."""

    def __init__(self, pid, interval=0.2):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.stop_event = threading.Event()
        self.baseline_used = None
        self.samples = []
        self.peak_ram_mb = 0.0

    def run(self):
        import psutil

        proc = psutil.Process(self.pid)
        while not self.stop_event.is_set():
            try:
                mem = proc.memory_info()
                rss = getattr(mem, "rss", 0) / 1e6
                ws = getattr(mem, "wset", mem.rss) / 1e6
                self.peak_ram_mb = max(self.peak_ram_mb, ws)
            except Exception:
                pass
            used, free = nvidia_free_mb()
            if used is not None:
                if self.baseline_used is None:
                    self.baseline_used = used
                self.samples.append((time.time(), used, free))
            time.sleep(self.interval)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=5)


IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def scene_mask_dir(scene):
    """Masks live under scenes/<scene>/masks for most scenes; three sparse/legacy scenes keep them elsewhere."""
    special = {
        "templeSparse": SCENES / "templeSparseRing" / "masks",
        "dinoSparse": SCENES / "dinoSparseRing" / "masks",
        "ignatius": SCENES.parent / "iter2_coverage" / "masks",
    }
    return special.get(scene, SCENES / scene / "masks")


def list_scene_images(scene):
    """Sorted input frames of a scene (PNG and JPEG both occur across thesis scenes)."""
    src_img = SCENES / scene / "images"
    return sorted(p for p in src_img.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def make_masked_inputs(scene, indices, dst):
    from PIL import Image
    import numpy as np

    src_mask = scene_mask_dir(scene)
    files = list_scene_images(scene)
    dst.mkdir(parents=True, exist_ok=True)
    out = []
    for i in indices:
        f = files[i]
        img = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32)
        # masks are PNG keyed by the frame stem (images may be .jpg or .png)
        mpath = src_mask / (f.stem + ".png")
        if not mpath.exists():
            mpath = src_mask / f.name
        if mpath.exists():
            m = np.asarray(Image.open(mpath).convert("L"), dtype=np.float32) / 255.0
            if m.shape != img.shape[:2]:
                raise ValueError(f"mask shape mismatch for {f.name}")
            img = img * m[..., None]
        else:
            raise FileNotFoundError(f"mask not found for {f.name} in {src_mask}")
        of = dst / f"{i:02d}_{f.stem}.png"
        Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(of)
        out.append(str(of))
    return out


def colorize_depth(depth, mask, out_png):
    import cv2
    import numpy as np

    d = np.asarray(depth, dtype=np.float32)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(d) & (d > 0)
    vis = np.zeros(d.shape + (3,), dtype=np.uint8)
    if valid.any():
        lo, hi = np.percentile(d[valid], [2, 98])
        if hi <= lo:
            hi = lo + 1e-6
        norm = np.clip((d - lo) / (hi - lo), 0, 1)
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        vis[valid] = color[valid]
    cv2.imwrite(str(out_png), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="templeRing")
    ap.add_argument("--indices", default="0,12")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--res", type=int, default=518, help="longest side target (multiple of 14); 518 = native fixed mapping")
    ap.add_argument("--dtype", default="fp16", choices=["fp16"])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--inputs", default="masked", choices=["masked", "raw"])
    ap.add_argument("--amp-dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--apply-confidence-mask", action="store_true")
    ap.add_argument("--fp32-heads", action="store_true", help="keep downstream dense/pose/scale heads in fp32 (geometric encoders are always fp32)")
    ap.add_argument("--wait-gpu-free-mb", type=int, default=2900)
    ap.add_argument("--wait-gpu-timeout-s", type=int, default=420)
    args = ap.parse_args()

    out_dir = ROOT / "outputs" / args.tag
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    log_f = open(log_path, "a", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    t_start = time.time()
    result = {
        "tag": args.tag,
        "scene": args.scene,
        "indices": [int(x) for x in args.indices.split(",") if x.strip() != ""],
        "args": vars(args),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
        "errors": [],
    }

    import psutil

    mon = GpuMonitor(os.getpid())
    ram = psutil.Process(os.getpid())
    peak = {"ws_mb": 0.0}

    def update_peak():
        try:
            peak["ws_mb"] = max(peak["ws_mb"], getattr(ram.memory_info(), "wset", 0) / 1e6)
        except Exception:
            pass

    used0, free0 = nvidia_free_mb()
    mon.baseline_used = used0
    mon.start()
    log(f"[{time.strftime('%H:%M:%S')}] GPU before: used={used0} MiB free={free0} MiB; RAM total={psutil.virtual_memory().total/1e9:.1f} GB avail={psutil.virtual_memory().available/1e9:.1f} GB")

    try:
        import numpy as np
        import torch

        log("torch", torch.__version__, "cuda", torch.cuda.is_available(), "cap", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
        log("Loading mapanything...")
        from mapanything.models import MapAnything
        from mapanything.utils.image import load_images
        from safetensors import safe_open

        # --- fp16 compatibility patches (upstream code assumes fp32 weights) ---
        # 1) torch.eye(4) defaults to fp32 and is mixed with fp16 tensors in an einsum.
        # 2) torch.linalg.solve does not support fp16 on CUDA; run intrinsics recovery in fp32.
        import mapanything.utils.geometry as _G
        import mapanything.utils.inference as _I
        import mapanything.models.mapanything.model as _M

        def _convert_fp16(ray_directions, depth_along_ray, pose_trans, pose_quats):
            dtype = ray_directions.dtype
            device = ray_directions.device
            if ray_directions.dim() == 3:
                ray_directions = ray_directions.unsqueeze(0)
                depth_along_ray = depth_along_ray.unsqueeze(0)
                pose_trans = pose_trans.unsqueeze(0)
                pose_quats = pose_quats.unsqueeze(0)
                squeeze = True
            else:
                squeeze = False
            bs = depth_along_ray.shape[0]
            pose_quats = pose_quats / torch.norm(pose_quats, dim=-1, keepdim=True)
            rot_mat = _G.quaternion_to_rotation_matrix(pose_quats)
            pose_mat = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).repeat(bs, 1, 1)
            pose_mat[:, :3, :3] = rot_mat.to(dtype)
            pose_mat[:, :3, 3] = pose_trans.to(dtype)
            pts_local = depth_along_ray * ray_directions
            pts_homo = torch.cat([pts_local, torch.ones_like(pts_local[..., :1])], dim=-1)
            pts_world = torch.einsum("bik,bhwk->bhwi", pose_mat, pts_homo)[..., :3]
            return pts_world.squeeze(0) if squeeze else pts_world

        _G.convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap = _convert_fp16
        _M.convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap = _convert_fp16

        _orig_recover = _G.recover_pinhole_intrinsics_from_ray_directions

        def _recover_fp32(ray_directions, use_geometric_calculation=False):
            try:
                return _orig_recover(ray_directions.float(), use_geometric_calculation).float()
            except Exception as exc:
                log(f"  WARN intrinsics regression failed ({type(exc).__name__}: {exc}); using geometric calculation")
                return _orig_recover(ray_directions.float(), True).float()

        _G.recover_pinhole_intrinsics_from_ray_directions = _recover_fp32
        _I.recover_pinhole_intrinsics_from_ray_directions = _recover_fp32

        _orig_postprocess = _M.postprocess_model_outputs_for_inference

        def _debug_postprocess(raw_outputs, input_views, **kw):
            stats = []
            for i, raw in enumerate(raw_outputs):
                entry = {}
                for k, v in raw.items():
                    if torch.is_tensor(v) and v.is_floating_point():
                        vf = v.float()
                        entry[k] = {
                            "shape": list(v.shape),
                            "dtype": str(v.dtype),
                            "nan": int(torch.isnan(vf).sum()),
                            "inf": int(torch.isinf(vf).sum()),
                            "absmax": float(vf.abs().max()) if vf.numel() else 0.0,
                            "mean": float(vf.mean()) if vf.numel() else 0.0,
                            "std": float(vf.std()) if vf.numel() else 0.0,
                        }
                stats.append(entry)
                log(f"raw output view {i} stats: " + json.dumps(entry))
            try:
                torch.save([{k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in r.items()} for r in raw_outputs], out_dir / "raw_forward.pt")
            except Exception as e:
                log("could not save raw_forward.pt:", e)
            result["raw_output_stats"] = stats
            return _orig_postprocess(raw_outputs, input_views, **kw)

        _M.postprocess_model_outputs_for_inference = _debug_postprocess
        log("patched fp16-incompatible pointmap conversion + intrinsics recovery (in-memory only)")
        # ---------------------------------------------------------------------

        # Inputs
        files_all = list_scene_images(args.scene)
        idxs = result["indices"]
        if args.inputs == "masked":
            in_dir = ROOT / "work" / "inputs" / f"{args.scene}_masked"
            paths = make_masked_inputs(args.scene, idxs, in_dir)
        else:
            paths = [str(files_all[i]) for i in idxs]
        log("input files:", [Path(p).name for p in paths])

        # Load images at chosen resolution
        t_load = time.time()
        if args.res == 518:
            views = load_images(paths, resolution_set=518, patch_size=14, norm_type="dinov2")
        else:
            views = load_images(paths, resize_mode="longest_side", size=args.res, patch_size=14, norm_type="dinov2")
        h, w = views[0]["img"].shape[-2:]
        log(f"loaded {len(views)} views as {w}x{h} in {time.time()-t_load:.1f}s")
        result["input_resolution_hw"] = [int(h), int(w)]
        result["num_views"] = len(views)
        result["input_files"] = [Path(p).name for p in paths]

        # Build model on meta device (no RAM for random init)
        cfg = json.load(open(WEIGHTS / "config.json", encoding="utf-8"))
        cfg["encoder_config"]["torch_hub_pretrained"] = False
        t0 = time.time()
        with torch.device("meta"):
            model = MapAnything(**cfg)
        log(f"meta-init model in {time.time()-t0:.1f}s")

        # Read safetensors metadata mapping (aliases dpt_feature_head -> dense_head.0)
        with safe_open(str(WEIGHTS / "model.safetensors"), framework="pt", device="cpu") as f:
            ck_keys = list(f.keys())
            meta = f.metadata() or {}
            sd = {}
            t0 = time.time()
            FP32_GEOM = {"ray_dirs_encoder", "depth_encoder", "cam_rot_encoder", "cam_trans_encoder", "cam_trans_scale_encoder", "depth_scale_encoder", "fusion_norm_layer"}
            FP32_HEADS = {"dense_head", "pose_head", "scale_head", "dpt_feature_head", "dpt_regressor_head"}
            n_fp32 = 0
            for i, k in enumerate(ck_keys):
                t = f.get_tensor(k)
                top = k.split(".")[0]
                use_fp32 = (top in FP32_GEOM) or (args.fp32_heads and top in FP32_HEADS)
                sd[k] = t if use_fp32 else t.to(torch.float16)
                n_fp32 += int(use_fp32)
                if i % 150 == 0:
                    update_peak()
                    log(f"  loaded weight {i+1}/{len(ck_keys)}: {k} {tuple(t.shape)} -> {'fp32' if use_fp32 else 'fp16'}; ws={ram.memory_info().wset/1e6:.0f} MB")
            missing = [k for k in model.state_dict() if k not in sd]
            alias = {}
            for k in missing:
                if k in meta and meta[k] in sd:
                    sd[k] = sd[meta[k]]
                    alias[k] = meta[k]
                else:
                    log("  unmapped missing key:", k)
            log(f"weights loaded in {time.time()-t0:.1f}s (fp32 keys={n_fp32}, fp16 keys={len(ck_keys)-n_fp32}); ckpt keys={len(ck_keys)} aliases={len(alias)} unmapped={len(missing)-len(alias)}; ws={ram.memory_info().wset/1e6:.0f} MB")
            result["checkpoint_keys"] = len(ck_keys)
            result["fp32_keys"] = n_fp32
            result["fp16_keys"] = len(ck_keys) - n_fp32
            result["fp32_heads"] = bool(args.fp32_heads)
            result["alias_keys"] = len(alias)
            result["unmapped_missing_keys"] = [k for k in missing if k not in alias]
            model.load_state_dict(sd, strict=True, assign=True)
            del sd
            gc.collect()
            update_peak()
            log(f"state_dict assigned; ws={ram.memory_info().wset/1e6:.0f} MB peak_ws={peak['ws_mb']:.0f} MB")
        model = model.eval()
        result["model_load_s"] = round(time.time() - t_start, 1)

        if args.device == "cuda":
            # wait for other workers' GPU memory if needed
            t_wait = time.time()
            while True:
                used, free = nvidia_free_mb()
                log(f"GPU before move: used={used} MiB free={free} MiB")
                if free is not None and free >= args.wait_gpu_free_mb:
                    break
                if time.time() - t_wait > args.wait_gpu_timeout_s:
                    log(f"WARNING: only {free} MiB free after {args.wait_gpu_timeout_s}s wait; trying anyway")
                    break
                time.sleep(5)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            model = model.to("cuda")
            torch.cuda.synchronize()
            log(f"moved model to CUDA in {time.time()-t0:.1f}s; torch allocated={torch.cuda.memory_allocated()/2**20:.0f} MiB reserved={torch.cuda.memory_reserved()/2**20:.0f} MiB")
            result["vram_weights_torch_mib"] = round(torch.cuda.memory_allocated() / 2**20, 1)

        # Hybrid-precision routing: MapAnything disables autocast around (a) the geometric-input
        # encoders and (b) the prediction heads, because both were written for fp32. We keep
        # those modules fp32 (see loading above), run DINOv2 + info-sharing under autocast with
        # fp16 weights, and cast features at the two module boundaries (in memory only).
        _backbone_dtype = torch.float16
        _head_dtype = torch.float32 if args.fp32_heads else torch.float16

        def _cast_t(x, dt):
            if torch.is_tensor(x) and x.is_floating_point():
                return x.to(dt)
            if isinstance(x, (list, tuple)):
                return type(x)(_cast_t(v, dt) for v in x)
            return x

        _orig_encode_n = _M.MapAnything._encode_n_views

        def _encode_n_half(self, views):
            feats, regs = _orig_encode_n(self, views)
            return _cast_t(feats, _backbone_dtype), (_cast_t(regs, _backbone_dtype) if regs is not None else None)

        _orig_fuse_geom = _M.MapAnything._encode_and_fuse_optional_geometric_inputs

        def _fuse_geom_fp32(self, views, feats):
            out = _orig_fuse_geom(self, views, _cast_t(feats, torch.float32))
            return _cast_t(out, _backbone_dtype)

        _orig_downstream = _M.MapAnything.downstream_head

        def _downstream_cast(self, dense_head_inputs, scale_head_inputs, img_shape, memory_efficient_inference=False, minibatch_size=None):
            return _orig_downstream(
                self,
                _cast_t(dense_head_inputs, _head_dtype),
                _cast_t(scale_head_inputs, _head_dtype),
                img_shape,
                memory_efficient_inference=memory_efficient_inference,
                minibatch_size=minibatch_size,
            )

        _M.MapAnything._encode_n_views = _encode_n_half
        _M.MapAnything._encode_and_fuse_optional_geometric_inputs = _fuse_geom_fp32
        _M.MapAnything.downstream_head = _downstream_cast
        log(f"hybrid precision routing: backbone={_backbone_dtype} (autocast), geom encoders=fp32, heads={_head_dtype}")

        update_peak()
        result["ram_before_infer_ws_mb"] = round(ram.memory_info().wset / 1e6, 1)

        # Inference
        log("Starting model.infer ...")
        t0 = time.time()
        infer_t0 = time.time()
        preds = model.infer(
            views,
            memory_efficient_inference=True,
            minibatch_size=1,
            use_amp=True,
            amp_dtype=args.amp_dtype,
            apply_mask=True,
            mask_edges=True,
            apply_confidence_mask=args.apply_confidence_mask,
            confidence_percentile=10,
        )
        if args.device == "cuda":
            torch.cuda.synchronize()
        infer_s = time.time() - t0
        log(f"infer done in {infer_s:.1f}s")
        result["inference_s"] = round(infer_s, 1)
        if args.device == "cuda":
            result["vram_torch_max_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            result["vram_torch_max_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
            log(f"torch VRAM peak: allocated={result['vram_torch_max_allocated_mib']} MiB reserved={result['vram_torch_max_reserved_mib']} MiB")
        update_peak()

        # Save raw predictions
        (out_dir / "depth_png").mkdir(exist_ok=True)
        (out_dir / "view_png").mkdir(exist_ok=True)
        views_meta = []
        import cv2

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
                depth_z=depth_z,
                depth_along_ray=depth_ray,
                conf=conf,
                mask=mask,
                pts3d=pts3d,
                intrinsics=intrinsics,
                camera_poses=pose,
                img_no_norm=img_u8,
            )
            cv2.imwrite(str(out_dir / "view_png" / f"{stem}.png"), cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR))
            colorize_depth(depth_z, mask, out_dir / "depth_png" / f"{stem}.png")
            valid = mask & np.isfinite(depth_z) & (depth_z > 0)
            views_meta.append(
                {
                    "view": vi,
                    "stem": stem,
                    "source_index": idxs[vi],
                    "source_file": files_all[idxs[vi]].name,
                    "masked_pixels": int(mask.sum()),
                    "valid_depth_pixels": int(valid.sum()),
                    "depth_z_valid_min": float(depth_z[valid].min()) if valid.any() else None,
                    "depth_z_valid_median": float(np.median(depth_z[valid])) if valid.any() else None,
                    "depth_z_valid_max": float(depth_z[valid].max()) if valid.any() else None,
                    "conf_valid_mean": float(conf[valid].mean()) if valid.any() else None,
                    "metric_scaling_factor": float(pred["metric_scaling_factor"].reshape(-1)[0].cpu()),
                }
            )
            log(f"view {vi} {stem}: valid={int(valid.sum())}/{mask.size} depth_med={np.median(depth_z[valid]) if valid.any() else None:.4f}" if valid.any() else f"view {vi}: NO VALID PIXELS")
        result["views"] = views_meta
        result["status"] = "ok"

    except Exception as e:
        result["status"] = "error"
        result["errors"].append({"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()})
        log("ERROR:", type(e).__name__, str(e))
        log(traceback.format_exc())
    finally:
        time.sleep(0.3)
        mon.stop()
        update_peak()
        result["runtime_total_s"] = round(time.time() - t_start, 1)
        result["ram_peak_ws_mb"] = round(peak["ws_mb"], 1)
        result["ram_start_avail_gb"] = None
        used_after, free_after = nvidia_free_mb()
        if mon.samples:
            result["gpu_total_used_peak_mib_sampled"] = int(max(s[1] for s in mon.samples))
            result["gpu_used_baseline_mib"] = int(mon.baseline_used) if mon.baseline_used is not None else None
            if mon.baseline_used is not None:
                result["gpu_total_used_peak_delta_over_baseline_mib"] = int(max(s[1] for s in mon.samples) - mon.baseline_used)
            # delta over minimum used during our run (baseline may include other workers' memory that frees up)
            result["gpu_used_min_mib_sampled"] = int(min(s[1] for s in mon.samples))
            result["gpu_total_used_peak_delta_over_min_mib"] = int(max(s[1] for s in mon.samples) - min(s[1] for s in mon.samples))
            result["gpu_samples"] = len(mon.samples)
        result["gpu_used_after_mib"] = used_after
        result["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(out_dir / "runtime.json", "w", encoding="utf-8") as f:
            json.dump(json_safe(result), f, indent=2, allow_nan=False)
        log(f"DONE status={result['status']} total={result['runtime_total_s']}s ram_peak_ws={result['ram_peak_ws_mb']} MB gpu_peak_total={result.get('gpu_total_used_peak_mib_sampled')} MiB")
        log_f.close()
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())

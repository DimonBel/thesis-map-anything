"""Generate the per-scene comparison cards in site/index.html from results.json.

Replaces the block between <!-- SCENES_BEGIN --> and <!-- SCENES_END -->.
No external dependencies; run with py -3.12 scripts/build_site.py.
"""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site" / "index.html"
RESULTS = ROOT / "results.json"


def esc(s):
    return html.escape(str(s), quote=True)


def mb(n):
    return f"{n / 1e6:.2f}"


def card(s):
    scene = s["scene"]
    tag_label = esc(scene)
    if s.get("outcome") != "ok":
        return (f'<article class="scene-card" id="scene-{esc(scene)}"><div class="scene-head"><h3><code>{tag_label}</code></h3>'
                f'<span class="scene-meta">outcome: {esc(s.get("outcome"))}</span></div>'
                f'<p class="scene-note"><span class="flag badf">failed / no output</span>{esc(s.get("honest_read") or "No usable MapAnything GLB was produced for this scene.")}</p></article>')
    h, w = s["input_resolution_hw"]
    b = s.get("baseline") or {}
    views = b.get("views_used")
    base_mb = mb(b.get("web_bytes", 0))
    base_faces = b.get("web_faces", 0)
    base_enc = b.get("encoding", "")
    az = s.get("selected_azimuth_diff_deg")
    idxs = s.get("selected_indices") or []
    sel_txt = " &amp; ".join(str(i) for i in idxs)
    ma_badge = f"MapAnything · Apache 2.0 · 2 views @ {w}×{h}"
    bl_badge = f"Baseline · {views} views · {base_mb} MB"
    pv = s.get("per_view") or []
    per_view_txt = " + ".join(f"{v.get('valid_depth_pixels', 0):,}" for v in pv)
    simp = s.get("glb_simplified")
    simp_txt = ""
    if simp:
        simp_txt = f' <small>quadric-simplified from {s.get("original_full_mesh_faces"):,} tris ({s.get("glb_size_budget", {}).get("ratio", 0) * 100:.0f}%) to fit ≤6 MB</small>'
    ram = s.get("ram_peak_ws_mb")
    vram_res = s.get("vram_torch_max_reserved_mib")
    vram_alloc = s.get("vram_torch_max_allocated_mib")
    delta_min = s.get("gpu_total_used_peak_delta_over_min_mib")
    peak_total = s.get("gpu_total_used_peak_mib_sampled")
    gpu_min = s.get("gpu_used_min_mib_sampled")
    gpu_base = s.get("gpu_used_baseline_mib")
    gpu_note = ""
    if gpu_base is not None and gpu_min is not None and gpu_base > gpu_min + 250:
        gpu_note = f"run-start {gpu_base:,} MiB included another worker; sampled min {gpu_min:,} MiB"
    else:
        gpu_note = f"run-start {gpu_base:,} MiB; sampled min {gpu_min:,} MiB"
    flag = s.get("flag", "warnf")
    flag_label = esc(s.get("flag_label", "see notes"))
    read = esc(s.get("honest_read", ""))
    if not read:
        read = "See raw depth maps and the GLB for the actual coverage; no accuracy metric was computed."
    files = s.get("selected_files") or []
    files_txt = " · ".join(esc(f) for f in files)
    glb_url = f"./assets/mapanything_{scene}_2v518.glb"
    base_url = f"./assets/baseline_{scene}.glb"
    base_encoding_txt = esc(base_enc)
    ma_orbit_attr = f' camera-orbit="{esc(s["ma_orbit"])}"' if s.get("ma_orbit") else ""
    base_orbit_attr = f' camera-orbit="{esc(b["base_orbit"])}"' if b.get("base_orbit") else ""
    dl_links = [f'<a href="{glb_url}" download>⬇ MapAnything GLB · {s["glb_mb"]:.2f} MB</a>']
    if b.get("asset"):
        dl_links.append(f'<a href="./assets/{esc(b["asset"])}" download>⬇ Baseline GLB · {base_mb} MB</a>')
    for i, dp in enumerate(s.get("depth_pngs") or []):
        dl_links.append(f'<a href="./{esc(dp)}" target="_blank">Depth view {i}</a>')
    dl_html = " ".join(dl_links)
    return f'''  <article class="scene-card" id="scene-{esc(scene)}">
    <div class="scene-head">
      <h3><code>{tag_label}</code> <span class="tag ma">MapAnything 2 views</span> vs <span class="tag bl">Baseline {views} views</span></h3>
      <span class="scene-meta">selected frames: {esc(files[0]) if len(files) > 0 else ""} &amp; {esc(files[1]) if len(files) > 1 else ""} · indices {sel_txt} · azimuth gap {az}°</span>
    </div>
    <div class="scene-pair">
      <div class="scene-view">
        <div class="viewer-wrap">
          <span class="badge good">{esc(ma_badge)}</span>
          <model-viewer src="{glb_url}"{ma_orbit_attr} camera-controls touch-action="pan-y" interaction-prompt="none" shadow-intensity="0" exposure="1.05" alt="MapAnything 2-view reconstruction of {esc(scene)}"></model-viewer>
          <div class="viewer-hint">drag to orbit</div>
        </div>
        <div class="vcap"><span><b>MapAnything · 2 masked views · image-only</b> · W×H {w}×{h}</span><span>{s["glb_mb"]:.2f} MB GLB · {s["mesh_faces"]:,} tris · {s["mesh_vertices"]:,} verts</span></div>
      </div>
      <div class="scene-view">
        <div class="viewer-wrap">
          <span class="badge cyan">{esc(bl_badge)}</span>
          <model-viewer src="{base_url}"{base_orbit_attr} camera-controls touch-action="pan-y" interaction-prompt="none" shadow-intensity="0" exposure="1.05" alt="Baseline photogrammetry reconstruction of {esc(scene)} from {views} views"></model-viewer>
          <div class="viewer-hint">drag to orbit</div>
        </div>
        <div class="vcap"><span><b>Baseline · {views} views photogrammetry</b> · web-optimized copy</span><span>{base_mb} MB GLB · {base_faces:,} tris · {base_encoding_txt}</span></div>
      </div>
    </div>
    <div class="scene-facts">
      <div class="fact"><div class="k">Valid pixels (2 views)</div><div class="v">{s["valid_pixels"]:,}</div><div class="note" style="font-size:12px;color:var(--muted)">{per_view_txt} · {s["valid_pixels"] / (2 * h * w) * 100:.1f}% of 2×{h*w:,} pixels</div></div>
      <div class="fact"><div class="k">MapAnything mesh</div><div class="v">{s["mesh_faces"]:,} <small>tris</small> · {s["mesh_vertices"]:,} <small>verts</small>{simp_txt}</div></div>
      <div class="fact"><div class="k">Inference / total run</div><div class="v">{s["inference_s"]} s <small>/ {s["runtime_total_s"]} s</small></div><div class="note" style="font-size:12px;color:var(--muted)">model load {s["model_load_s"]} s (contended run)</div></div>
      <div class="fact"><div class="k">Peak RAM / VRAM</div><div class="v">{ram:,.0f} MB <small>RAM · {vram_res:,.0f} MiB reserved</small></div><div class="note" style="font-size:12px;color:var(--muted)">{vram_alloc:,.0f} MiB torch allocated; device peak {peak_total:,} MiB = +{delta_min:,} MiB over sampled min ({gpu_note})</div></div>
    </div>
    <p class="scene-note"><span class="flag {flag}">{flag_label}</span><b>Read:</b> {read}</p>
    <div class="dl">{dl_html}</div>
  </article>'''


def main():
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    scenes = results.get("scenes_2v518") or []
    cards = "\n".join(card(s) for s in scenes) if scenes else '<p class="note">No additional scene results recorded yet.</p>'
    text = SITE.read_text(encoding="utf-8")
    a = "<!-- SCENES_BEGIN -->"
    b = "<!-- SCENES_END -->"
    i, j = text.index(a), text.index(b)
    new = text[: i + len(a)] + "\n" + cards + "\n  " + text[j:]
    SITE.write_text(new, encoding="utf-8")
    print(f"wrote {SITE} with {len(scenes)} scene cards")


if __name__ == "__main__":
    main()

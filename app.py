#!/usr/bin/env python3
"""
grub-palette — Web UI Backend
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Single-file FastAPI server that exposes the full pipeline as a REST API.

Endpoints:
  POST /api/analyze          — upload image → palette + placement JSON
  POST /api/generate         — palette + placement + options → theme zip
  GET  /api/preview/{job_id} — returns a CSS-based GRUB mock preview
  GET  /                     — serves the frontend HTML

Run:
  python3 app.py
  # then open http://localhost:7777
"""

import base64
import io
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

# ── Import our pipeline modules ──────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from saliency   import spectral_residual_saliency, analyze_grid
from theme_gen  import compute_layout, render_theme, make_selection_bar, make_scrollbar
from font_conv  import auto_sizes, write_pf2, get_font_family
from icon_tint  import ICONS, tint_icon, hex_to_rgb, SIZES as ICON_SIZES

app = FastAPI(title="grub-palette")

# ── Job storage (in-memory, keyed by job_id) ─────────────
JOBS: dict[str, dict] = {}


# ─────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────

def np_to_b64png(img: np.ndarray) -> str:
    """Encode a numpy BGR/BGRA image as a base64 PNG data-URI."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def run_phase1(img_bgr: np.ndarray, k: int = 5) -> dict:
    """K-means palette extraction (mirrors main.cpp logic in Python)."""
    pixels = img_bgr.reshape(-1, 3).astype(np.float32) / 255.0

    # Sample
    step    = max(1, len(pixels) // 4000)
    samples = pixels[::step]

    # K-means
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, labels, centers = cv2.kmeans(
        samples, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS
    )
    centers = centers  # k×3 float32 in [0,1]

    # Role assignment by luminance + saturation
    def luminance(c):
        return 0.2126*c[2] + 0.7152*c[1] + 0.0722*c[0]   # BGR

    def saturation(c):
        mx = max(c); mn = min(c)
        if mx == 0: return 0
        return (mx - mn) / mx

    idx   = sorted(range(k), key=lambda i: luminance(centers[i]))
    surf  = idx[0]
    cont  = idx[-1]
    mid   = sorted([i for i in idx if i != surf and i != cont],
                   key=lambda i: saturation(centers[i]), reverse=True)
    acc   = mid[0] if len(mid) > 0 else surf
    pri   = mid[1] if len(mid) > 1 else cont
    sec   = mid[2] if len(mid) > 2 else pri

    def to_hex(bgr):
        b, g, r = (int(v*255) for v in bgr)
        return f"#{r:02X}{g:02X}{b:02X}"

    palette = [
        {"role": "Surface",   "hex": to_hex(centers[surf])},
        {"role": "Primary",   "hex": to_hex(centers[pri])},
        {"role": "Secondary", "hex": to_hex(centers[sec])},
        {"role": "Accent",    "hex": to_hex(centers[acc])},
        {"role": "Contrast",  "hex": to_hex(centers[cont])},
    ]
    return {"palette": palette}


# ─────────────────────────────────────────────────────────
#  API routes
# ─────────────────────────────────────────────────────────

@app.post("/api/analyze")
async def analyze(
    file:       UploadFile = File(...),
    resolution: str        = Form("1920x1080"),
    k:          int        = Form(5),
):
    """Upload wallpaper → get palette + placement + preview images."""
    data = await file.read()
    arr  = np.frombuffer(data, np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Cannot decode image.")

    # Phase 1 — palette
    palette = run_phase1(img, k=k)

    # Phase 2 — saliency
    saliency  = spectral_residual_saliency(img)
    placement = analyze_grid(saliency, grid=3)

    # Heatmap thumbnail (320px wide)
    thumb_w   = 320
    thumb_h   = int(img.shape[0] * thumb_w / img.shape[1])
    thumb     = cv2.resize(img, (thumb_w, thumb_h))
    sal_small = cv2.resize(saliency, (thumb_w, thumb_h))

    heat_u8  = (sal_small * 255).astype(np.uint8)
    heat_rgb = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    # Grid overlay on thumb
    grid = 3
    ch   = thumb_h // grid
    cw   = thumb_w // grid
    rec  = placement["recommended"]
    # Scale rec coords to thumbnail
    sx = rec["x"] * thumb_w / placement["image_size"]["width"]
    sy = rec["y"] * thumb_h / placement["image_size"]["height"]

    overlay = thumb.copy()
    for r in range(grid):
        for c_ in range(grid):
            x0 = c_ * cw; y0 = r * ch
            is_best = (abs(x0 - sx) < cw//2+2 and abs(y0 - sy) < ch//2+2)
            col = (0, 200, 80) if is_best else (180, 180, 180)
            cv2.rectangle(overlay, (x0, y0), (x0+cw, y0+ch), col,
                          2 if is_best else 1)

    # Store job
    job_id           = base64.urlsafe_b64encode(os.urandom(8)).decode()
    JOBS[job_id]     = {
        "img_bgr":   img,
        "palette":   palette,
        "placement": placement,
        "resolution": resolution,
    }

    return JSONResponse({
        "job_id":    job_id,
        "palette":   palette,
        "placement": placement,
        "thumb_original": np_to_b64png(overlay),
        "thumb_heatmap":  np_to_b64png(heat_rgb),
    })


@app.post("/api/generate")
async def generate(
    job_id:     str  = Form(...),
    resolution: str  = Form("1920x1080"),
    title:      str  = Form("Select OS"),
    theme_name: str  = Form("grub-palette-theme"),
    font_size:  str  = Form("auto"),
):
    """Generate full theme zip from a previously analyzed job."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found. Re-upload your image.")

    palette   = job["palette"]
    placement = job["placement"]
    img_bgr   = job["img_bgr"]

    res_w, res_h = (int(x) for x in resolution.lower().split("x"))

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / theme_name
        out.mkdir()

        # Background
        bg = cv2.resize(img_bgr, (res_w, res_h), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(out / "background.png"), bg)

        # Layout + assets
        layout = compute_layout(res_w, res_h, placement)
        roles  = {e["role"]: e["hex"] for e in palette["palette"]}
        make_selection_bar(out, roles.get("Accent","#5588FF"),
                           width=layout["menu_w"], height=layout["item_h"])
        make_scrollbar(out, roles.get("Accent","#5588FF"),
                       roles.get("Surface","#111111"))

        # Fonts (Python fallback — no grub-mkfont needed in web context)
        sizes    = auto_sizes(res_h)
        font_src = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        if font_src.exists():
            fam, sty = get_font_family(font_src)
            for role_name, pt in sizes.items():
                write_pf2(font_src, pt, out / f"font_{role_name}.pf2")
            font_display = f"{fam} {sty}"
        else:
            font_display = "Unknown Regular"

        # theme.txt
        txt = render_theme(palette, layout, title=title, font_name=font_display)
        (out / "theme.txt").write_text(txt)

        # Icons
        icons_dir = out / "icons"
        icons_dir.mkdir()
        accent_hex = roles.get("Accent", "#5588FF")
        ar, ag, ab = hex_to_rgb(accent_hex)
        for name, fn in ICONS.items():
            for sz in ICON_SIZES:
                tinted = tint_icon(fn(sz), ar, ag, ab)
                cv2.imwrite(str(icons_dir / f"{name}_{sz}.png"), tinted)

        # install.sh
        from theme_gen import INSTALL_TEMPLATE
        (out / "install.sh").write_text(
            INSTALL_TEMPLATE.format(theme_name=theme_name))
        (out / "install.sh").chmod(0o755)

        # Zip it
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in out.rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(tmp))
        zip_buf.seek(0)

        return StreamingResponse(
            zip_buf,
            media_type="application/zip",
            headers={
                "Content-Disposition":
                    f'attachment; filename="{theme_name}.zip"'
            },
        )


@app.get("/api/preview/{job_id}")
async def preview(
    job_id:     str,
    resolution: str = "1920x1080",
    title:      str = "Select OS",
):
    """Return CSS-mockup HTML of the GRUB screen."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")

    palette   = job["palette"]
    placement = job["placement"]
    img_bgr   = job["img_bgr"]

    res_w, res_h = (int(x) for x in resolution.lower().split("x"))
    layout       = compute_layout(res_w, res_h, placement)
    roles        = {e["role"]: e["hex"] for e in palette["palette"]}

    # Encode background as base64
    small = cv2.resize(img_bgr, (960, 540))
    bg_b64 = np_to_b64png(small)

    # Scale layout to preview size (960×540)
    sx = 960 / res_w
    sy = 540 / res_h
    mx = int(layout["menu_x"] * sx)
    my = int(layout["menu_y"] * sy)
    mw = int(layout["menu_w"] * sx)
    mh = int(layout["menu_h"] * sy)
    ih = int(layout["item_h"] * sy)
    py_ = int(layout["progress_y"] * sy)

    surf = roles.get("Surface",   "#111111")
    pri  = roles.get("Primary",   "#CCCCCC")
    sec  = roles.get("Secondary", "#FFFFFF")
    acc  = roles.get("Accent",    "#4488FF")
    cont = roles.get("Contrast",  "#FFFFFF")

    sample_entries = [
        ("os_linux",   "Arch Linux"),
        ("os_ubuntu",  "Ubuntu 24.04 LTS"),
        ("os_windows", "Windows 11"),
        ("os_unknown", "UEFI Firmware Settings"),
    ]

    entries_html = ""
    for i, (_, label) in enumerate(sample_entries):
        selected = ' class="selected"' if i == 0 else ""
        entries_html += f'<div class="entry"{selected}>{label}</div>\n'

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:#000; display:flex; justify-content:center; align-items:center; height:100vh; }}
  .screen {{
    width:960px; height:540px; position:relative; overflow:hidden;
    background: url('{bg_b64}') center/cover no-repeat;
    font-family: monospace;
  }}
  .screen::after {{
    content:''; position:absolute; inset:0; pointer-events:none;
    background: repeating-linear-gradient(0deg,
      transparent, transparent 2px,
      rgba(0,0,0,.08) 2px, rgba(0,0,0,.08) 4px);
  }}
  .title {{
    position:absolute; top:20px; left:0; width:100%;
    text-align:center; color:{cont}; font-size:18px;
    font-family:'Courier New', monospace; letter-spacing:3px;
    text-shadow: 0 0 12px {cont}88;
  }}
  .hint {{
    position:absolute; top:44px; left:0; width:100%;
    text-align:center; color:{pri}99; font-size:10px;
    font-family:'Courier New', monospace; letter-spacing:1px;
  }}
  .menu {{
    position:absolute;
    left:{mx}px; top:{my}px; width:{mw}px; height:{mh}px;
    background:{surf}CC;
    border:1px solid {acc}55;
    backdrop-filter:blur(4px);
    overflow:hidden;
  }}
  .entry {{
    height:{ih}px; line-height:{ih}px;
    padding:0 16px; color:{pri};
    font-size:12px; font-family:'Courier New',monospace;
    border-bottom:1px solid {surf};
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  }}
  .entry.selected {{
    background:{acc}55;
    color:{sec};
    border-left:3px solid {acc};
    text-shadow: 0 0 8px {acc}AA;
  }}
  .progress {{
    position:absolute;
    left:{mx}px; top:{py_}px;
    width:{mw}px; height:4px;
    background:{surf};
    border:1px solid {pri}44;
  }}
  .progress-fill {{
    height:100%; width:45%;
    background:{acc};
    box-shadow: 0 0 6px {acc};
    animation: tick 5s linear infinite;
  }}
  @keyframes tick {{
    from {{ width:100%; }} to {{ width:0%; }}
  }}
</style>
</head>
<body>
<div class="screen">
  <div class="title">{title}</div>
  <div class="hint">↑ ↓ navigate &nbsp;•&nbsp; Enter boot &nbsp;•&nbsp; e edit</div>
  <div class="menu">{entries_html}</div>
  <div class="progress"><div class="progress-fill"></div></div>
</div>
</body>
</html>"""
    return HTMLResponse(html)


# ─────────────────────────────────────────────────────────
#  Frontend HTML (single file, served from /)
# ─────────────────────────────────────────────────────────

FRONTEND = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>grub-palette</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Outfit:wght@300;500;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg:     #0a0c0f;
  --panel:  #0f1318;
  --border: #1e2530;
  --accent: #00e5ff;
  --green:  #00ff88;
  --warn:   #ffcc00;
  --dim:    #3a4555;
  --text:   #c8d6e8;
  --mono:   'Share Tech Mono', monospace;
  --sans:   'Outfit', sans-serif;
}
* { margin:0; padding:0; box-sizing:border-box; }
html,body { height:100%; background:var(--bg); color:var(--text); font-family:var(--sans); overflow-x:hidden; }

/* ── Scan-line overlay ── */
body::before {
  content:''; position:fixed; inset:0; pointer-events:none; z-index:9999;
  background: repeating-linear-gradient(0deg,
    transparent, transparent 3px,
    rgba(0,0,0,.06) 3px, rgba(0,0,0,.06) 4px);
}

/* ── Header ── */
header {
  display:flex; align-items:center; gap:16px;
  padding:20px 40px; border-bottom:1px solid var(--border);
  background: linear-gradient(90deg, #0f1318, #0a0c0f);
}
.logo { font-family:var(--mono); font-size:22px; color:var(--accent);
        letter-spacing:2px; text-shadow:0 0 20px var(--accent)55; }
.logo span { color:var(--green); }
.tagline { font-size:12px; color:var(--dim); letter-spacing:1px; }

/* ── Layout ── */
.app { display:grid; grid-template-columns:380px 1fr; min-height:calc(100vh - 69px); }

/* ── Left panel ── */
.sidebar {
  background:var(--panel); border-right:1px solid var(--border);
  padding:28px; display:flex; flex-direction:column; gap:24px;
}
.section-label {
  font-family:var(--mono); font-size:10px; letter-spacing:3px;
  color:var(--dim); text-transform:uppercase; margin-bottom:10px;
}

/* ── Drop zone ── */
.dropzone {
  border:2px dashed var(--border); border-radius:4px;
  padding:32px 20px; text-align:center; cursor:pointer;
  transition:all .2s; position:relative; overflow:hidden;
}
.dropzone:hover, .dropzone.drag { border-color:var(--accent); background:#00e5ff08; }
.dropzone .icon { font-size:32px; margin-bottom:8px; }
.dropzone p { font-size:13px; color:var(--dim); }
.dropzone input { position:absolute; inset:0; opacity:0; cursor:pointer; }
.dropzone .preview-img {
  position:absolute; inset:0; background-size:cover; background-position:center;
  opacity:.35;
}

/* ── Options ── */
.field { display:flex; flex-direction:column; gap:6px; }
.field label { font-family:var(--mono); font-size:11px; color:var(--dim); letter-spacing:1px; }
.field input, .field select {
  background:#0a0c0f; border:1px solid var(--border); border-radius:3px;
  color:var(--text); font-family:var(--mono); font-size:13px;
  padding:8px 12px; outline:none; transition:border-color .2s;
}
.field input:focus, .field select:focus { border-color:var(--accent); }

/* ── Buttons ── */
.btn {
  font-family:var(--mono); font-size:13px; letter-spacing:1px;
  padding:12px 20px; border:1px solid; border-radius:3px;
  cursor:pointer; transition:all .2s; text-transform:uppercase;
}
.btn-primary {
  background:var(--accent)15; border-color:var(--accent); color:var(--accent);
}
.btn-primary:hover { background:var(--accent)30; box-shadow:0 0 20px var(--accent)30; }
.btn-primary:disabled { opacity:.3; cursor:not-allowed; }
.btn-dl {
  background:var(--green)15; border-color:var(--green); color:var(--green);
}
.btn-dl:hover { background:var(--green)30; box-shadow:0 0 20px var(--green)30; }
.btn-dl:disabled { opacity:.3; cursor:not-allowed; }

/* ── Pipeline steps ── */
.pipeline { display:flex; flex-direction:column; gap:4px; }
.step {
  display:flex; align-items:center; gap:12px;
  padding:10px 14px; border-radius:3px;
  border:1px solid transparent; font-family:var(--mono); font-size:12px;
  transition:all .3s;
}
.step .num {
  width:22px; height:22px; border-radius:50%; display:flex;
  align-items:center; justify-content:center; font-size:10px;
  border:1px solid var(--dim); color:var(--dim); flex-shrink:0;
}
.step .label { color:var(--dim); }
.step.active  { border-color:var(--accent)55; background:var(--accent)08; }
.step.active .num { border-color:var(--accent); color:var(--accent); animation:pulse 1.2s ease-in-out infinite; }
.step.active .label { color:var(--text); }
.step.done   { border-color:var(--green)44; }
.step.done .num { border-color:var(--green); color:var(--green); }
.step.done .label { color:var(--green)cc; }
@keyframes pulse { 0%,100%{box-shadow:0 0 0 0 var(--accent)55} 50%{box-shadow:0 0 0 4px transparent} }

/* ── Right panel ── */
.main { padding:32px; display:flex; flex-direction:column; gap:28px; overflow-y:auto; }
.card {
  background:var(--panel); border:1px solid var(--border); border-radius:4px; overflow:hidden;
}
.card-header {
  padding:14px 20px; border-bottom:1px solid var(--border);
  font-family:var(--mono); font-size:11px; letter-spacing:2px;
  color:var(--dim); text-transform:uppercase;
}

/* ── Palette strip ── */
.palette-row { display:flex; gap:0; height:48px; }
.swatch {
  flex:1; position:relative; cursor:default;
  transition:flex .3s;
}
.swatch:hover { flex:2; }
.swatch .swatch-label {
  position:absolute; bottom:4px; left:0; right:0;
  text-align:center; font-family:var(--mono); font-size:9px;
  color:#ffffffcc; text-shadow:0 1px 3px #000;
  pointer-events:none;
}

/* ── Grid scores ── */
.grid-3x3 {
  display:grid; grid-template-columns:repeat(3,1fr);
  gap:2px; padding:16px;
}
.grid-cell {
  aspect-ratio:1; display:flex; flex-direction:column;
  align-items:center; justify-content:center; gap:4px;
  border:1px solid var(--border); border-radius:2px;
  font-family:var(--mono); font-size:10px; transition:all .2s;
}
.grid-cell .zone-name { color:var(--dim); font-size:9px; }
.grid-cell .zone-score { color:var(--text); }
.grid-cell.best { border-color:var(--green); background:var(--green)12; }
.grid-cell.best .zone-name { color:var(--green); }

/* ── Preview iframe ── */
.preview-wrap {
  position:relative; width:100%; padding-bottom:56.25%;
  background:#000; overflow:hidden;
}
.preview-wrap iframe {
  position:absolute; inset:0; width:100%; height:100%; border:none;
}
.preview-wrap .no-preview {
  position:absolute; inset:0; display:flex; align-items:center;
  justify-content:center; color:var(--dim); font-family:var(--mono);
  font-size:13px; letter-spacing:2px;
}

/* ── Thumbs ── */
.thumbs { display:grid; grid-template-columns:1fr 1fr; gap:2px; }
.thumbs img { width:100%; display:block; }
.thumb-label { padding:6px 12px; font-family:var(--mono); font-size:10px; color:var(--dim); }

/* ── Log ── */
.log {
  font-family:var(--mono); font-size:12px; line-height:1.8;
  padding:16px 20px; max-height:160px; overflow-y:auto;
  color:var(--dim);
}
.log .ok   { color:var(--green); }
.log .warn { color:var(--warn); }
.log .err  { color:#ff4466; }
.log .info { color:var(--accent); }
</style>
</head>
<body>

<header>
  <div>
    <div class="logo">grub<span>-</span>palette</div>
    <div class="tagline">GRUB THEME GENERATOR · ALL PHASES UNIFIED</div>
  </div>
</header>

<div class="app">
  <!-- ── Sidebar ── -->
  <aside class="sidebar">

    <div>
      <div class="section-label">Wallpaper</div>
      <div class="dropzone" id="dropzone">
        <div class="preview-img" id="dropPreview"></div>
        <div class="icon">⬡</div>
        <p>Drop image here or click to browse</p>
        <input type="file" id="fileInput" accept="image/*">
      </div>
    </div>

    <div class="field">
      <label>Resolution</label>
      <select id="resolution">
        <option value="1920x1080" selected>1920×1080  (1080p)</option>
        <option value="2560x1440">2560×1440  (1440p)</option>
        <option value="3840x2160">3840×2160  (4K)</option>
        <option value="1280x720">1280×720   (720p)</option>
        <option value="1366x768">1366×768   (Laptop)</option>
      </select>
    </div>

    <div class="field">
      <label>Boot menu title</label>
      <input type="text" id="titleInput" value="Select OS" placeholder="Select OS">
    </div>

    <div class="field">
      <label>Theme name</label>
      <input type="text" id="themeNameInput" value="grub-palette-theme" placeholder="grub-palette-theme">
    </div>

    <div class="field">
      <label>K-means clusters</label>
      <select id="kInput">
        <option value="4">4</option>
        <option value="5" selected>5 (default)</option>
        <option value="6">6</option>
        <option value="8">8</option>
      </select>
    </div>

    <button class="btn btn-primary" id="analyzeBtn" disabled>▶ ANALYZE IMAGE</button>
    <button class="btn btn-dl"      id="downloadBtn" disabled>⬇ DOWNLOAD THEME</button>

    <!-- Pipeline status -->
    <div>
      <div class="section-label">Pipeline</div>
      <div class="pipeline" id="pipeline">
        <div class="step" id="s1"><div class="num">1</div><div class="label">Color extraction</div></div>
        <div class="step" id="s2"><div class="num">2</div><div class="label">Saliency map</div></div>
        <div class="step" id="s3"><div class="num">3</div><div class="label">Layout engine</div></div>
        <div class="step" id="s4"><div class="num">4</div><div class="label">Font conversion</div></div>
        <div class="step" id="s5"><div class="num">5</div><div class="label">Icon tinting</div></div>
      </div>
    </div>

  </aside>

  <!-- ── Main ── -->
  <main class="main">

    <!-- Log -->
    <div class="card">
      <div class="card-header">Console</div>
      <div class="log" id="log"><span class="info">// ready — drop a wallpaper to begin</span></div>
    </div>

    <!-- GRUB Preview -->
    <div class="card">
      <div class="card-header">GRUB Preview (CSS mockup)</div>
      <div class="preview-wrap">
        <iframe id="previewFrame" sandbox="allow-same-origin allow-scripts"></iframe>
        <div class="no-preview" id="noPreview">[ awaiting analysis ]</div>
      </div>
    </div>

    <!-- Palette -->
    <div class="card" id="paletteCard" style="display:none">
      <div class="card-header">Extracted Palette</div>
      <div class="palette-row" id="paletteRow"></div>
    </div>

    <!-- Heatmap + Grid -->
    <div class="card" id="heatCard" style="display:none">
      <div class="card-header">Saliency Analysis</div>
      <div class="thumbs">
        <div>
          <img id="thumbOrig" alt="original">
          <div class="thumb-label">ORIGINAL + PLACEMENT ZONE</div>
        </div>
        <div>
          <img id="thumbHeat" alt="heatmap">
          <div class="thumb-label">SALIENCY HEATMAP</div>
        </div>
      </div>
      <div class="grid-3x3" id="gridCells"></div>
    </div>

  </main>
</div>

<script>
let jobId = null;

// ── Drop zone ──
const dz      = document.getElementById('dropzone');
const fileIn  = document.getElementById('fileInput');
const dprev   = document.getElementById('dropPreview');
const analyzeBtn  = document.getElementById('analyzeBtn');
const downloadBtn = document.getElementById('downloadBtn');

dz.addEventListener('dragover',  e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('drag');
  const f = e.dataTransfer.files[0];
  if (f) handleFile(f);
});
fileIn.addEventListener('change', () => { if (fileIn.files[0]) handleFile(fileIn.files[0]); });

function handleFile(f) {
  const url = URL.createObjectURL(f);
  dprev.style.backgroundImage = `url(${url})`;
  analyzeBtn.disabled = false;
  analyzeBtn._file = f;
  log('info', `// loaded: ${f.name}  (${(f.size/1024).toFixed(0)} KB)`);
}

// ── Log ──
function log(type, msg) {
  const el = document.getElementById('log');
  el.innerHTML += `<div class="${type}">${msg}</div>`;
  el.scrollTop = el.scrollHeight;
}

// ── Steps ──
function setStep(n, state) {
  const el = document.getElementById('s'+n);
  el.className = 'step ' + state;
  if (state === 'done') el.querySelector('.num').textContent = '✓';
}
function resetSteps() {
  for (let i=1;i<=5;i++) {
    const el = document.getElementById('s'+i);
    el.className = 'step';
    el.querySelector('.num').textContent = i;
  }
}

// ── Analyze ──
analyzeBtn.addEventListener('click', async () => {
  const f = analyzeBtn._file;
  if (!f) return;

  resetSteps();
  downloadBtn.disabled = true;
  document.getElementById('noPreview').style.display = 'flex';
  document.getElementById('previewFrame').srcdoc = '';
  document.getElementById('paletteCard').style.display = 'none';
  document.getElementById('heatCard').style.display = 'none';

  log('info', '// starting pipeline…');
  setStep(1, 'active');
  setStep(2, 'active');

  const fd = new FormData();
  fd.append('file', f);
  fd.append('resolution', document.getElementById('resolution').value);
  fd.append('k', document.getElementById('kInput').value);

  let res;
  try {
    res = await fetch('/api/analyze', { method:'POST', body:fd });
  } catch(e) {
    log('err', `// network error: ${e}`); return;
  }
  if (!res.ok) {
    log('err', `// analyze failed: ${res.status}`); return;
  }

  const data = await res.json();
  jobId = data.job_id;

  setStep(1, 'done'); log('ok', '// [1] palette extracted');
  setStep(2, 'done'); log('ok', '// [2] saliency map computed');
  setStep(3, 'active');

  // Palette
  const paletteRow = document.getElementById('paletteRow');
  paletteRow.innerHTML = '';
  data.palette.palette.forEach(e => {
    paletteRow.innerHTML += `
      <div class="swatch" style="background:${e.hex}">
        <div class="swatch-label">${e.role}<br>${e.hex}</div>
      </div>`;
  });
  document.getElementById('paletteCard').style.display = 'block';

  // Thumbs
  document.getElementById('thumbOrig').src = data.thumb_original;
  document.getElementById('thumbHeat').src = data.thumb_heatmap;
  document.getElementById('heatCard').style.display = 'block';

  // Grid
  const gc = document.getElementById('gridCells');
  gc.innerHTML = '';
  const bestZone = data.placement.recommended.zone;
  data.placement.all_zones
    .sort((a,b) => (a.row*3+a.col) - (b.row*3+b.col))
    .forEach(z => {
      const best = z.zone === bestZone;
      const pct  = Math.round(z.saliency * 1000) / 10;
      gc.innerHTML += `
        <div class="grid-cell ${best?'best':''}">
          <div class="zone-name">${z.zone}</div>
          <div class="zone-score">${pct}%</div>
        </div>`;
    });

  log('info', `// recommended zone: ${data.placement.recommended.zone}  x=${data.placement.recommended.x} y=${data.placement.recommended.y}`);
  setStep(3, 'done'); log('ok', '// [3] layout computed');

  // Preview
  setStep(4, 'active');
  const res_ = document.getElementById('resolution').value;
  const ttl  = encodeURIComponent(document.getElementById('titleInput').value);
  const previewUrl = `/api/preview/${jobId}?resolution=${res_}&title=${ttl}`;
  const pres = await fetch(previewUrl);
  if (pres.ok) {
    const html = await pres.text();
    document.getElementById('previewFrame').srcdoc = html;
    document.getElementById('noPreview').style.display = 'none';
    setStep(4, 'done'); log('ok', '// [4] fonts sized for resolution');
    setStep(5, 'done'); log('ok', '// [5] icons tinted with accent color');
    log('ok', '// pipeline complete — ready to download');
  }

  downloadBtn.disabled = false;
});

// ── Download ──
downloadBtn.addEventListener('click', async () => {
  if (!jobId) return;
  log('info', '// generating theme zip…');
  downloadBtn.disabled = true;

  const fd = new FormData();
  fd.append('job_id',     jobId);
  fd.append('resolution', document.getElementById('resolution').value);
  fd.append('title',      document.getElementById('titleInput').value);
  fd.append('theme_name', document.getElementById('themeNameInput').value);

  const res = await fetch('/api/generate', { method:'POST', body:fd });
  if (!res.ok) {
    log('err', `// generate failed: ${res.status}`);
    downloadBtn.disabled = false;
    return;
  }

  const blob = await res.blob();
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(blob);
  a.download = document.getElementById('themeNameInput').value + '.zip';
  a.click();
  log('ok', `// downloaded: ${a.download}`);
  log('info', '// install: sudo bash install.sh  inside the zip');
  downloadBtn.disabled = false;
});
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(FRONTEND)


if __name__ == "__main__":
    print("\n  grub-palette web UI")
    print("  ───────────────────")
    print("  http://localhost:7777\n")
    uvicorn.run(app, host="0.0.0.0", port=7777, log_level="warning")

#!/usr/bin/env python3
"""
Corian CNC Panel Maker — Flask Web App

Image-brightness-driven line displacement + Z-depth toolpath generator
with interactive 3D carved surface simulation using Three.js.

Usage:
    python3 app.py
    # Opens at http://127.0.0.1:5050
"""

import os
import uuid
import json
import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.ndimage import uniform_filter1d
from PIL import Image, ImageEnhance
import ezdxf
from flask import Flask, request, jsonify, send_file, send_from_directory

# ═══════════════════════════════════════════════════════════════════════════════
# PARAMS DATACLASS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Params:
    panel_w: float = 48.0           # inches
    panel_h: float = 144.0          # inches
    line_spacing: float = 1.0       # inches between lines
    max_displacement: float = 0.5   # max lateral shift (inches)
    min_z: float = 0.02             # min carve depth
    max_z: float = 0.375            # max carve depth
    smoothing_passes: int = 3       # curve smoothing iterations
    line_direction: str = "horizontal"  # or "vertical"
    brightness: float = 0.0         # image brightness adjust (-100 to 100)
    contrast: float = 0.0           # image contrast adjust (-100 to 100)
    invert: bool = False            # invert brightness mapping
    points_per_inch: float = 10.0   # resolution along each line


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def process_image(path: str, params: Params) -> np.ndarray:
    """Load image → 2D brightness array (0–1), sampled at ~10px/inch, capped at 4000px."""
    img = Image.open(path).convert("L")

    # Apply brightness/contrast adjustments
    if params.brightness != 0.0:
        factor = 1.0 + params.brightness / 100.0
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(factor)

    if params.contrast != 0.0:
        factor = 1.0 + params.contrast / 100.0
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(factor)

    # Determine target resolution: ~10 pixels per inch, capped at 4000px per side
    if params.line_direction == "horizontal":
        target_w = min(4000, int(params.panel_h * 10))
        target_h = min(4000, int(params.panel_w * 10))
    else:
        target_w = min(4000, int(params.panel_w * 10))
        target_h = min(4000, int(params.panel_h * 10))

    target_w = max(target_w, 10)
    target_h = max(target_h, 10)
    img = img.resize((target_w, target_h), Image.LANCZOS)

    arr = np.array(img, dtype=np.float64) / 255.0

    if params.invert:
        arr = 1.0 - arr

    # Flip vertically so row 0 = bottom (Y=0)
    arr = arr[::-1, :]

    return arr


# ═══════════════════════════════════════════════════════════════════════════════
# LINE GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def _sample_brightness(brightness_map: np.ndarray, u: float, v: float) -> float:
    """Bilinear sample from brightness map. u,v in [0,1]."""
    h, w = brightness_map.shape
    x = u * (w - 1)
    y = v * (h - 1)
    x0 = int(x)
    y0 = int(y)
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    val = (brightness_map[y0, x0] * (1 - fx) * (1 - fy) +
           brightness_map[y0, x1] * fx * (1 - fy) +
           brightness_map[y1, x0] * (1 - fx) * fy +
           brightness_map[y1, x1] * fx * fy)
    return float(val)


def _smooth_array(arr: np.ndarray, passes: int) -> np.ndarray:
    """Apply multi-pass moving average smoothing."""
    result = arr.copy()
    kernel_size = 5
    for _ in range(passes):
        result = uniform_filter1d(result, size=kernel_size, mode='nearest')
    return result


def generate_lines(brightness_map: np.ndarray, params: Params):
    """Generate toolpath lines from brightness map.

    Returns list of lines, each line = list of [x, y, z] points.
    """
    pw, ph = params.panel_w, params.panel_h

    if params.line_direction == "horizontal":
        # Lines run along Y (length), spaced along X (width)
        n_lines = max(1, int(pw / params.line_spacing))
        line_positions = np.linspace(
            params.line_spacing / 2,
            pw - params.line_spacing / 2,
            n_lines
        )
        n_points = max(10, int(ph * params.points_per_inch))
        t_values = np.linspace(0, 1, n_points)

        lines = []
        for i, base_x in enumerate(line_positions):
            xs = np.full(n_points, base_x)
            ys = t_values * ph

            # Sample brightness at each point and compute displacement + depth
            displacements = np.zeros(n_points)
            depths = np.zeros(n_points)

            for j in range(n_points):
                u = base_x / pw  # normalized x position
                v = t_values[j]  # normalized y position
                b = _sample_brightness(brightness_map, v, u)
                # Dark (low brightness, b near 0) = more displacement, deeper cut
                # Bright (b near 1) = less displacement, shallow cut
                darkness = 1.0 - b
                displacements[j] = darkness * params.max_displacement
                depths[j] = params.min_z + darkness * (params.max_z - params.min_z)

            # Apply smoothing
            if params.smoothing_passes > 0:
                displacements = _smooth_array(displacements, params.smoothing_passes)
                depths = _smooth_array(depths, params.smoothing_passes)

            # Alternate displacement direction for visual variety
            sign = 1.0 if (i % 2 == 0) else -1.0
            xs = xs + sign * displacements

            # Clamp X within panel
            xs = np.clip(xs, 0, pw)

            line = []
            for j in range(n_points):
                line.append([round(float(xs[j]), 4),
                             round(float(ys[j]), 4),
                             round(float(-depths[j]), 4)])
            lines.append(line)

    else:  # vertical
        # Lines run along X (width), spaced along Y (height)
        n_lines = max(1, int(ph / params.line_spacing))
        line_positions = np.linspace(
            params.line_spacing / 2,
            ph - params.line_spacing / 2,
            n_lines
        )
        n_points = max(10, int(pw * params.points_per_inch))
        t_values = np.linspace(0, 1, n_points)

        lines = []
        for i, base_y in enumerate(line_positions):
            xs = t_values * pw
            ys = np.full(n_points, base_y)

            displacements = np.zeros(n_points)
            depths = np.zeros(n_points)

            for j in range(n_points):
                u = t_values[j]
                v = base_y / ph
                b = _sample_brightness(brightness_map, u, v)
                darkness = 1.0 - b
                displacements[j] = darkness * params.max_displacement
                depths[j] = params.min_z + darkness * (params.max_z - params.min_z)

            if params.smoothing_passes > 0:
                displacements = _smooth_array(displacements, params.smoothing_passes)
                depths = _smooth_array(depths, params.smoothing_passes)

            sign = 1.0 if (i % 2 == 0) else -1.0
            ys = ys + sign * displacements
            ys = np.clip(ys, 0, ph)

            line = []
            for j in range(n_points):
                line.append([round(float(xs[j]), 4),
                             round(float(ys[j]), 4),
                             round(float(-depths[j]), 4)])
            lines.append(line)

    # Enforce minimum gap between adjacent lines
    _enforce_min_gap(lines, params)

    return lines


def _enforce_min_gap(lines, params: Params):
    """Clamp adjacent lines so they maintain a minimum gap (half line_spacing)."""
    min_gap = params.line_spacing * 0.3
    if len(lines) < 2:
        return

    horizontal = (params.line_direction == "horizontal")

    for i in range(len(lines) - 1):
        line_a = lines[i]
        line_b = lines[i + 1]
        n = min(len(line_a), len(line_b))
        for j in range(n):
            if horizontal:
                # Compare x coordinates
                diff = line_b[j][0] - line_a[j][0]
                if diff < min_gap:
                    mid = (line_a[j][0] + line_b[j][0]) / 2.0
                    line_a[j][0] = round(mid - min_gap / 2.0, 4)
                    line_b[j][0] = round(mid + min_gap / 2.0, 4)
            else:
                diff = line_b[j][1] - line_a[j][1]
                if diff < min_gap:
                    mid = (line_a[j][1] + line_b[j][1]) / 2.0
                    line_a[j][1] = round(mid - min_gap / 2.0, 4)
                    line_b[j][1] = round(mid + min_gap / 2.0, 4)


# ═══════════════════════════════════════════════════════════════════════════════
# DXF EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def build_dxf(lines, params: Params, output_path: str):
    """Write toolpaths + border into a DXF file with 3D polylines."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    doc.layers.add("BORDER", color=7)
    doc.layers.add("TOOLPATH", color=1)

    pw, ph = params.panel_w, params.panel_h
    border = [(0, 0, 0), (pw, 0, 0), (pw, ph, 0), (0, ph, 0), (0, 0, 0)]
    msp.add_polyline3d(border, dxfattribs={"layer": "BORDER"})

    for line in lines:
        pts = [(p[0], p[1], p[2]) for p in line]
        msp.add_polyline3d(pts, dxfattribs={"layer": "TOOLPATH"})

    doc.saveas(output_path)
    return output_path


# ═══════════════════════════════════════════════════════════════════════════════
# PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(image_path: str, params: Params, session_dir: str):
    """Run the full pipeline. Return (lines, stats) for JSON response."""
    brightness_map = process_image(image_path, params)
    lines = generate_lines(brightness_map, params)

    # Build DXF
    dxf_path = os.path.join(session_dir, "toolpaths.dxf")
    build_dxf(lines, params, dxf_path)
    file_size = os.path.getsize(dxf_path)

    # Compute stats
    total_points = sum(len(line) for line in lines)
    all_z = []
    total_length = 0.0
    for line in lines:
        for p in line:
            all_z.append(p[2])
        # Compute polyline length
        for j in range(1, len(line)):
            dx = line[j][0] - line[j-1][0]
            dy = line[j][1] - line[j-1][1]
            dz = line[j][2] - line[j-1][2]
            total_length += math.sqrt(dx*dx + dy*dy + dz*dz)

    all_z = np.array(all_z)
    depth_min = float(-all_z.max()) if len(all_z) > 0 else 0
    depth_max = float(-all_z.min()) if len(all_z) > 0 else 0

    stats = {
        "line_count": len(lines),
        "total_points": total_points,
        "total_length_ft": round(total_length / 12.0, 1),
        "depth_range": [round(depth_min, 4), round(depth_max, 4)],
        "file_size_kb": round(file_size / 1024, 1),
    }

    return lines, stats


# ═══════════════════════════════════════════════════════════════════════════════
# FLASK APP
# ═══════════════════════════════════════════════════════════════════════════════

# Use /tmp for serverless (Vercel) or ~/Desktop/corian_output for local dev
if os.environ.get("VERCEL"):
    OUTPUT_BASE = "/tmp/corian_output"
else:
    OUTPUT_BASE = os.path.expanduser("~/Desktop/corian_output")
os.makedirs(OUTPUT_BASE, exist_ok=True)

app = Flask(__name__)

# ─── HTML ─────────────────────────────────────────────────────────────────────

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Corian CNC Panel Maker</title>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg: #0f0f0f; --surface: #1a1a1a; --surface2: #252525;
  --border: #333; --text: #e0e0e0; --text2: #888;
  --accent: #4fc3f7; --accent2: #29b6f6;
  --success: #66bb6a; --danger: #ef5350;
}
html, body { height: 100%; overflow: hidden; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
  background: var(--bg); color: var(--text);
  display: flex; height: 100vh;
}

/* ── Sidebar ────────────────────────────────────────── */
.sidebar {
  width: 320px; min-width: 320px;
  background: var(--surface); border-right: 1px solid var(--border);
  display: flex; flex-direction: column; overflow-y: auto;
  padding: 16px; gap: 12px;
}
.sidebar::-webkit-scrollbar { width: 6px; }
.sidebar::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

.sidebar h1 { font-size: 16px; color: var(--accent); margin-bottom: 0; }
.sidebar .subtitle { font-size: 11px; color: var(--text2); margin-bottom: 4px; }

.upload-area {
  border: 2px dashed var(--border); border-radius: 8px;
  padding: 20px 12px; text-align: center; cursor: pointer;
  transition: border-color .2s, background .2s;
}
.upload-area:hover, .upload-area.dragover {
  border-color: var(--accent); background: rgba(79,195,247,0.05);
}
.upload-area.has-file { border-color: var(--success); }
.upload-area input { display: none; }
.upload-area .icon { font-size: 28px; margin-bottom: 4px; }
.upload-area .label { font-size: 12px; color: var(--text2); }
.upload-area .filename {
  font-size: 12px; color: var(--success); margin-top: 4px;
  word-break: break-all;
}
.upload-area .thumb {
  max-width: 100%; max-height: 120px; border-radius: 4px;
  margin-top: 8px; object-fit: contain;
}

.section-title {
  font-size: 10px; text-transform: uppercase; letter-spacing: 1px;
  color: var(--text2); font-weight: 600; margin-top: 4px;
}

.param-row {
  display: flex; align-items: center; gap: 6px; margin-bottom: 6px;
}
.param-row label {
  font-size: 11px; width: 90px; min-width: 90px; color: var(--text2);
}
.param-row input[type="range"] {
  flex: 1; accent-color: var(--accent); height: 3px;
}
.param-row input[type="number"] {
  width: 64px; background: var(--surface2); border: 1px solid var(--border);
  color: var(--text); border-radius: 4px; padding: 3px 5px;
  font-size: 11px; text-align: right;
}
.param-row input[type="number"]:focus {
  outline: none; border-color: var(--accent);
}

.toggle-row {
  display: flex; align-items: center; gap: 8px; margin-bottom: 6px;
}
.toggle-row label { font-size: 11px; color: var(--text2); }
.toggle-row select, .toggle-row input[type="checkbox"] {
  accent-color: var(--accent);
}
.toggle-row select {
  background: var(--surface2); border: 1px solid var(--border);
  color: var(--text); border-radius: 4px; padding: 3px 6px; font-size: 11px;
}

.btn-generate {
  width: 100%; padding: 10px; border: none; border-radius: 6px;
  background: var(--accent); color: #000; font-weight: 600;
  font-size: 13px; cursor: pointer; transition: opacity .2s;
}
.btn-generate:hover { opacity: 0.85; }
.btn-generate:disabled { opacity: 0.4; cursor: not-allowed; }

.btn-row { display: flex; gap: 8px; }
.btn-secondary {
  flex: 1; padding: 8px; border: 1px solid var(--border); border-radius: 6px;
  background: var(--surface2); color: var(--text); font-size: 12px;
  cursor: pointer; text-align: center; text-decoration: none;
  transition: border-color .2s;
}
.btn-secondary:hover { border-color: var(--accent); }

.stats-panel {
  background: var(--surface2); border-radius: 6px; padding: 10px;
  font-size: 11px; display: none;
}
.stats-panel .stat-row {
  display: flex; justify-content: space-between; padding: 2px 0;
}
.stats-panel .stat-row .val { color: var(--accent); font-weight: 500; }

.error-msg {
  background: rgba(239,83,80,0.12); border: 1px solid var(--danger);
  color: var(--danger); padding: 8px 10px; border-radius: 6px;
  font-size: 12px; display: none;
}

/* ── Main area ──────────────────────────────────────── */
.main { flex: 1; display: flex; flex-direction: column; overflow: hidden; }

.toolbar {
  padding: 10px 20px; border-bottom: 1px solid var(--border);
  background: var(--surface); display: flex; align-items: center; gap: 12px;
}
.view-btn {
  padding: 6px 14px; border: 1px solid var(--border); border-radius: 4px;
  background: transparent; color: var(--text2); font-size: 12px;
  cursor: pointer; transition: all .2s;
}
.view-btn.active {
  background: var(--accent); color: #000; border-color: var(--accent);
  font-weight: 600;
}
.view-btn:hover:not(.active) { border-color: var(--text2); color: var(--text); }

.toolbar-spacer { flex: 1; }

.depth-exag-wrap {
  display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--text2);
}
.depth-exag-wrap input[type="range"] {
  width: 80px; accent-color: var(--accent);
}

.canvas-wrap {
  flex: 1; position: relative; overflow: hidden;
  background: var(--bg);
}
.canvas-wrap canvas {
  display: block; width: 100%; height: 100%;
}

.placeholder-msg {
  position: absolute; inset: 0;
  display: flex; align-items: center; justify-content: center;
  flex-direction: column; color: var(--text2); font-size: 13px;
  pointer-events: none;
}
.placeholder-msg .icon { font-size: 40px; margin-bottom: 8px; }

.spinner-overlay {
  position: absolute; inset: 0;
  background: rgba(15,15,15,0.85);
  display: none; align-items: center; justify-content: center;
  flex-direction: column; gap: 12px; z-index: 10;
}
.spinner-overlay.active { display: flex; }
.spinner {
  width: 40px; height: 40px; border: 3px solid var(--border);
  border-top-color: var(--accent); border-radius: 50%;
  animation: spin .7s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
.spinner-text { font-size: 13px; color: var(--text2); }
</style>
</head>
<body>

<!-- Sidebar -->
<div class="sidebar">
  <h1>Corian CNC Panel Maker</h1>
  <p class="subtitle">Image-driven V90 groove toolpath generator</p>

  <!-- Upload -->
  <div class="upload-area" id="uploadArea">
    <div class="icon" id="uploadIcon">&#128193;</div>
    <div class="label" id="uploadLabel">Drop image here or click to browse</div>
    <div class="filename" id="fileName"></div>
    <img class="thumb" id="uploadThumb" style="display:none" alt="Preview">
    <input type="file" id="fileInput" accept="image/*">
  </div>

  <!-- Panel dimensions -->
  <div class="section-title">Panel Dimensions</div>
  <div class="param-row">
    <label>Width (in)</label>
    <input type="range" id="panel_w_slider" min="6" max="96" step="0.5" value="48">
    <input type="number" id="panel_w_num" min="6" max="96" step="0.5" value="48">
  </div>
  <div class="param-row">
    <label>Height (in)</label>
    <input type="range" id="panel_h_slider" min="6" max="192" step="0.5" value="144">
    <input type="number" id="panel_h_num" min="6" max="192" step="0.5" value="144">
  </div>

  <!-- Toolpath -->
  <div class="section-title">Toolpath</div>
  <div class="param-row">
    <label>Line spacing</label>
    <input type="range" id="line_spacing_slider" min="0.1" max="5.0" step="0.1" value="1.0">
    <input type="number" id="line_spacing_num" min="0.1" max="5.0" step="0.1" value="1.0">
  </div>
  <div class="param-row">
    <label>Displacement</label>
    <input type="range" id="max_displacement_slider" min="0" max="2.0" step="0.01" value="0.5">
    <input type="number" id="max_displacement_num" min="0" max="2.0" step="0.01" value="0.5">
  </div>
  <div class="param-row">
    <label>Smoothing</label>
    <input type="range" id="smoothing_passes_slider" min="0" max="10" step="1" value="3">
    <input type="number" id="smoothing_passes_num" min="0" max="10" step="1" value="3">
  </div>
  <div class="toggle-row">
    <label>Direction</label>
    <select id="line_direction">
      <option value="horizontal">Horizontal</option>
      <option value="vertical">Vertical</option>
    </select>
  </div>

  <!-- Depth -->
  <div class="section-title">Carve Depth</div>
  <div class="param-row">
    <label>Min Z (in)</label>
    <input type="range" id="min_z_slider" min="0" max="0.375" step="0.005" value="0.02">
    <input type="number" id="min_z_num" min="0" max="0.375" step="0.005" value="0.02">
  </div>
  <div class="param-row">
    <label>Max Z (in)</label>
    <input type="range" id="max_z_slider" min="0" max="0.5" step="0.005" value="0.375">
    <input type="number" id="max_z_num" min="0" max="0.5" step="0.005" value="0.375">
  </div>

  <!-- Image adjustments -->
  <div class="section-title">Image Adjustments</div>
  <div class="param-row">
    <label>Brightness</label>
    <input type="range" id="brightness_slider" min="-100" max="100" step="1" value="0">
    <input type="number" id="brightness_num" min="-100" max="100" step="1" value="0">
  </div>
  <div class="param-row">
    <label>Contrast</label>
    <input type="range" id="contrast_slider" min="-100" max="100" step="1" value="0">
    <input type="number" id="contrast_num" min="-100" max="100" step="1" value="0">
  </div>
  <div class="toggle-row">
    <label>Invert</label>
    <input type="checkbox" id="invert_check">
  </div>

  <button class="btn-generate" id="generateBtn" disabled>Generate Toolpaths</button>
  <div class="error-msg" id="errorMsg"></div>

  <div class="btn-row" id="exportBtns" style="display:none">
    <a class="btn-secondary" id="downloadDxf" href="#">Download DXF</a>
    <button class="btn-secondary" id="downloadPng">Save PNG</button>
  </div>

  <div class="stats-panel" id="statsPanel"></div>
</div>

<!-- Main area -->
<div class="main">
  <div class="toolbar">
    <button class="view-btn active" data-view="shop">Shop Drawing</button>
    <button class="view-btn" data-view="surface">3D Surface</button>
    <button class="view-btn" data-view="backlit">Backlit</button>
    <div class="toolbar-spacer"></div>
    <div class="depth-exag-wrap" id="depthExagWrap" style="display:none">
      <label>Depth exag.</label>
      <input type="range" id="depthExag" min="1" max="50" step="1" value="10">
      <span id="depthExagVal">10x</span>
    </div>
  </div>

  <div class="canvas-wrap" id="canvasWrap">
    <div class="placeholder-msg" id="placeholderMsg">
      <div class="icon">&#9881;</div>
      <div>Upload an image and click Generate</div>
    </div>
    <div class="spinner-overlay" id="spinnerOverlay">
      <div class="spinner"></div>
      <div class="spinner-text">Generating toolpaths...</div>
    </div>
  </div>
</div>

<!-- Three.js from CDN -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>

<script>
(function() {
"use strict";

// ─── State ────────────────────────────────────────────
let appData = null;   // { lines, stats, panel }
let currentView = "shop";
let scene3d = null, camera3d = null, renderer3d = null, controls3d = null;
let meshSurface = null;
let shopCanvas = null, shopCtx = null;
let shopPan = {x: 0, y: 0}, shopZoom = 1, shopDragging = false, shopLastMouse = {x:0, y:0};

// ─── Param sync ───────────────────────────────────────
const sliderParams = [
  'panel_w','panel_h','line_spacing','max_displacement',
  'smoothing_passes','min_z','max_z','brightness','contrast'
];

sliderParams.forEach(name => {
  const slider = document.getElementById(name + '_slider');
  const num = document.getElementById(name + '_num');
  if (!slider || !num) return;
  slider.addEventListener('input', () => { num.value = slider.value; });
  num.addEventListener('change', () => {
    let v = parseFloat(num.value);
    v = Math.max(parseFloat(slider.min), Math.min(parseFloat(slider.max), v));
    num.value = v; slider.value = v;
  });
});

// ─── File upload ──────────────────────────────────────
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const fileNameEl = document.getElementById('fileName');
const generateBtn = document.getElementById('generateBtn');
let selectedFile = null;

uploadArea.addEventListener('click', () => fileInput.click());
uploadArea.addEventListener('dragover', e => {
  e.preventDefault(); uploadArea.classList.add('dragover');
});
uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
uploadArea.addEventListener('drop', e => {
  e.preventDefault(); uploadArea.classList.remove('dragover');
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  selectedFile = file;
  fileNameEl.textContent = file.name;
  uploadArea.classList.add('has-file');
  generateBtn.disabled = false;

  // Show thumbnail
  const thumb = document.getElementById('uploadThumb');
  const icon = document.getElementById('uploadIcon');
  const label = document.getElementById('uploadLabel');
  const reader = new FileReader();
  reader.onload = function(e) {
    thumb.src = e.target.result;
    thumb.style.display = 'block';
    icon.style.display = 'none';
    label.style.display = 'none';
  };
  reader.readAsDataURL(file);
}

// ─── View mode switching ──────────────────────────────
const viewBtns = document.querySelectorAll('.view-btn');
const canvasWrap = document.getElementById('canvasWrap');
const depthExagWrap = document.getElementById('depthExagWrap');
const depthExag = document.getElementById('depthExag');
const depthExagVal = document.getElementById('depthExagVal');

viewBtns.forEach(btn => {
  btn.addEventListener('click', () => {
    viewBtns.forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentView = btn.dataset.view;
    switchView();
  });
});

depthExag.addEventListener('input', () => {
  depthExagVal.textContent = depthExag.value + 'x';
  if (appData && (currentView === 'surface' || currentView === 'backlit')) {
    build3DView();
  }
});

function switchView() {
  // Remove old canvases
  if (shopCanvas && shopCanvas.parentNode) shopCanvas.parentNode.removeChild(shopCanvas);
  if (renderer3d) {
    renderer3d.dispose();
    if (renderer3d.domElement.parentNode) renderer3d.domElement.parentNode.removeChild(renderer3d.domElement);
    renderer3d = null; scene3d = null; camera3d = null; controls3d = null; meshSurface = null;
  }

  depthExagWrap.style.display = (currentView === 'surface' || currentView === 'backlit') ? 'flex' : 'none';

  if (!appData) return;

  if (currentView === 'shop') {
    buildShopDrawing();
  } else {
    build3DView();
  }
}

// ─── Generate ─────────────────────────────────────────
const spinnerOverlay = document.getElementById('spinnerOverlay');
const errorMsg = document.getElementById('errorMsg');
const placeholderMsg = document.getElementById('placeholderMsg');
const statsPanel = document.getElementById('statsPanel');
const exportBtns = document.getElementById('exportBtns');
const downloadDxf = document.getElementById('downloadDxf');
const downloadPng = document.getElementById('downloadPng');

generateBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  errorMsg.style.display = 'none';
  generateBtn.disabled = true;
  spinnerOverlay.classList.add('active');

  const fd = new FormData();
  fd.append('image', selectedFile);
  fd.append('panel_w', document.getElementById('panel_w_num').value);
  fd.append('panel_h', document.getElementById('panel_h_num').value);
  fd.append('line_spacing', document.getElementById('line_spacing_num').value);
  fd.append('max_displacement', document.getElementById('max_displacement_num').value);
  fd.append('min_z', document.getElementById('min_z_num').value);
  fd.append('max_z', document.getElementById('max_z_num').value);
  fd.append('smoothing_passes', document.getElementById('smoothing_passes_num').value);
  fd.append('line_direction', document.getElementById('line_direction').value);
  fd.append('brightness', document.getElementById('brightness_num').value);
  fd.append('contrast', document.getElementById('contrast_num').value);
  fd.append('invert', document.getElementById('invert_check').checked ? '1' : '0');

  try {
    const resp = await fetch('/generate', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Generation failed');

    appData = data;
    placeholderMsg.style.display = 'none';

    // Stats
    const s = data.stats;
    statsPanel.innerHTML = `
      <div class="stat-row"><span>Lines</span><span class="val">${s.line_count}</span></div>
      <div class="stat-row"><span>Total points</span><span class="val">${s.total_points.toLocaleString()}</span></div>
      <div class="stat-row"><span>Total length</span><span class="val">${s.total_length_ft} ft</span></div>
      <div class="stat-row"><span>Depth range</span><span class="val">${s.depth_range[0]}" – ${s.depth_range[1]}"</span></div>
      <div class="stat-row"><span>DXF size</span><span class="val">${s.file_size_kb} KB</span></div>
    `;
    statsPanel.style.display = 'block';

    downloadDxf.href = data.download_url;
    exportBtns.style.display = 'flex';

    switchView();

  } catch(err) {
    errorMsg.textContent = err.message;
    errorMsg.style.display = 'block';
  } finally {
    spinnerOverlay.classList.remove('active');
    generateBtn.disabled = false;
  }
});

// PNG export
downloadPng.addEventListener('click', () => {
  let canvas;
  if (currentView === 'shop' && shopCanvas) {
    canvas = shopCanvas;
  } else if (renderer3d) {
    // Force a render to make sure the canvas is up to date
    renderer3d.render(scene3d, camera3d);
    canvas = renderer3d.domElement;
  } else return;

  const link = document.createElement('a');
  link.download = 'corian_panel_' + currentView + '.png';
  link.href = canvas.toDataURL('image/png');
  link.click();
});

// ─── Shop Drawing (2D Canvas) ─────────────────────────
function buildShopDrawing() {
  if (!appData) return;

  shopCanvas = document.createElement('canvas');
  shopCanvas.style.width = '100%';
  shopCanvas.style.height = '100%';
  canvasWrap.appendChild(shopCanvas);
  shopCtx = shopCanvas.getContext('2d');

  // Set up pan/zoom
  shopPan = {x: 40, y: 40};
  shopZoom = 1;

  function resize() {
    const r = canvasWrap.getBoundingClientRect();
    shopCanvas.width = r.width * devicePixelRatio;
    shopCanvas.height = r.height * devicePixelRatio;
    shopCanvas.style.width = r.width + 'px';
    shopCanvas.style.height = r.height + 'px';

    // Fit panel in view
    const pw = appData.panel.w;
    const ph = appData.panel.h;
    const margin = 60;
    const scaleX = (r.width - margin * 2) / pw;
    const scaleY = (r.height - margin * 2) / ph;
    shopZoom = Math.min(scaleX, scaleY);
    shopPan.x = (r.width - pw * shopZoom) / 2;
    shopPan.y = (r.height - ph * shopZoom) / 2;

    drawShop();
  }

  function drawShop() {
    const c = shopCtx;
    const W = shopCanvas.width;
    const H = shopCanvas.height;
    const dpr = devicePixelRatio;

    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.fillStyle = '#0f0f0f';
    c.fillRect(0, 0, W / dpr, H / dpr);

    const pw = appData.panel.w;
    const ph = appData.panel.h;

    // Transform: panel coords to screen
    function tx(x) { return shopPan.x + x * shopZoom; }
    function ty(y) { return shopPan.y + (ph - y) * shopZoom; }  // flip Y

    // Panel border
    c.strokeStyle = '#555';
    c.lineWidth = 1.5;
    c.strokeRect(tx(0), ty(ph), pw * shopZoom, ph * shopZoom);

    // Dimensions
    c.fillStyle = '#888';
    c.font = '11px system-ui, sans-serif';
    c.textAlign = 'center';
    c.fillText(pw + '"', tx(pw / 2), ty(ph) - 8);
    c.save();
    c.translate(tx(0) - 12, ty(ph / 2));
    c.rotate(-Math.PI / 2);
    c.fillText(ph + '"', 0, 0);
    c.restore();

    // Toolpath lines colored by depth
    const lines = appData.lines;
    const dMin = appData.stats.depth_range[0];
    const dMax = appData.stats.depth_range[1];
    const dRange = Math.max(dMax - dMin, 0.001);

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (line.length < 2) continue;

      for (let j = 0; j < line.length - 1; j++) {
        const p0 = line[j], p1 = line[j+1];
        const depth = (-p0[2] - dMin) / dRange;
        // Color: shallow=cyan, deep=orange
        const r = Math.floor(40 + depth * 215);
        const g = Math.floor(195 - depth * 120);
        const b = Math.floor(247 - depth * 200);
        c.strokeStyle = `rgb(${r},${g},${b})`;
        c.lineWidth = 0.8;
        c.beginPath();
        c.moveTo(tx(p0[0]), ty(p0[1]));
        c.lineTo(tx(p1[0]), ty(p1[1]));
        c.stroke();
      }
    }

    // Scale bar
    const barLen = Math.pow(10, Math.floor(Math.log10(pw / 4)));
    const barPx = barLen * shopZoom;
    const barX = tx(0) + 10;
    const barY = ty(0) + 24;
    c.strokeStyle = '#aaa';
    c.lineWidth = 2;
    c.beginPath();
    c.moveTo(barX, barY); c.lineTo(barX + barPx, barY);
    c.stroke();
    c.fillStyle = '#aaa';
    c.font = '10px system-ui, sans-serif';
    c.textAlign = 'left';
    c.fillText(barLen + '"', barX, barY + 14);
  }

  resize();

  // Pan with mouse drag
  shopCanvas.addEventListener('mousedown', e => {
    shopDragging = true;
    shopLastMouse = {x: e.clientX, y: e.clientY};
  });
  window.addEventListener('mousemove', e => {
    if (!shopDragging) return;
    shopPan.x += e.clientX - shopLastMouse.x;
    shopPan.y += e.clientY - shopLastMouse.y;
    shopLastMouse = {x: e.clientX, y: e.clientY};
    drawShop();
  });
  window.addEventListener('mouseup', () => { shopDragging = false; });

  // Zoom with wheel
  shopCanvas.addEventListener('wheel', e => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 0.9 : 1.1;
    const rect = shopCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    shopPan.x = mx - (mx - shopPan.x) * factor;
    shopPan.y = my - (my - shopPan.y) * factor;
    shopZoom *= factor;
    drawShop();
  }, {passive: false});

  window.addEventListener('resize', resize);
}

// ─── 3D Surface / Backlit (Three.js) ─────────────────
function build3DView() {
  if (!appData) return;

  const isBacklit = (currentView === 'backlit');

  // Clean up
  if (renderer3d && renderer3d.domElement.parentNode) {
    renderer3d.domElement.parentNode.removeChild(renderer3d.domElement);
  }
  if (renderer3d) renderer3d.dispose();

  const rect = canvasWrap.getBoundingClientRect();
  const W = rect.width, H = rect.height;

  // Renderer
  renderer3d = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer3d.setSize(W, H);
  renderer3d.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer3d.shadowMap.enabled = true;
  canvasWrap.appendChild(renderer3d.domElement);

  // Scene
  scene3d = new THREE.Scene();
  scene3d.background = new THREE.Color(isBacklit ? 0x050505 : 0x2a2a2a);

  // Camera
  const pw = appData.panel.w;
  const ph = appData.panel.h;
  const maxDim = Math.max(pw, ph);

  camera3d = new THREE.PerspectiveCamera(45, W / H, 0.1, maxDim * 10);
  camera3d.position.set(pw / 2, -ph * 0.3, maxDim * 0.6);
  camera3d.lookAt(pw / 2, ph / 2, 0);

  // Controls
  controls3d = new THREE.OrbitControls(camera3d, renderer3d.domElement);
  controls3d.target.set(pw / 2, ph / 2, 0);
  controls3d.enableDamping = true;
  controls3d.dampingFactor = 0.1;
  controls3d.update();

  // Adaptive heightmap resolution: target ~500K max vertices, min 4 px/in
  const maxVerts = 500000;
  const hmRes = Math.max(4, Math.min(10, Math.floor(Math.sqrt(maxVerts / (pw * ph)))));
  const hmW = Math.ceil(pw * hmRes);
  const hmH = Math.ceil(ph * hmRes);
  const heightmap = new Float32Array(hmW * hmH); // 0 = flat surface
  const exag = parseFloat(depthExag.value);

  const lines = appData.lines;

  // Carve V90 grooves into heightmap
  // For each toolpath segment, stamp V-groove profile into nearby pixels
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li];
    // Subsample long lines for performance: process every Nth point
    const skip = Math.max(1, Math.floor(line.length / (ph * hmRes * 1.5)));
    for (let pi = 0; pi < line.length - skip; pi += skip) {
      const p0 = line[pi];
      const p1 = line[Math.min(pi + skip, line.length - 1)];
      const x0 = p0[0], y0 = p0[1], z0 = -p0[2];
      const x1 = p1[0], y1 = p1[1], z1 = -p1[2];

      const segLen = Math.sqrt((x1-x0)*(x1-x0) + (y1-y0)*(y1-y0));
      const steps = Math.max(1, Math.ceil(segLen * hmRes));

      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const px = x0 + (x1 - x0) * t;
        const py = y0 + (y1 - y0) * t;
        const depth = z0 + (z1 - z0) * t;
        if (depth <= 0) continue;

        // V90: half-width = depth * tan(45) = depth
        const halfW = depth;
        const radiusPx = Math.ceil(halfW * hmRes) + 1;
        const cx = Math.round(px * hmRes);
        const cy = Math.round(py * hmRes);
        const rSq = radiusPx * radiusPx;

        for (let dy = -radiusPx; dy <= radiusPx; dy++) {
          const iy = cy + dy;
          if (iy < 0 || iy >= hmH) continue;
          const rowOff = iy * hmW;
          for (let dx = -radiusPx; dx <= radiusPx; dx++) {
            if (dx*dx + dy*dy > rSq) continue;
            const ix = cx + dx;
            if (ix < 0 || ix >= hmW) continue;

            const dist = Math.sqrt(dx*dx + dy*dy) / hmRes;
            if (dist > halfW) continue;

            // Sharp V-groove profile: linear from center depth to 0 at edges
            const grooveD = depth * (1.0 - dist / halfW);
            const idx = rowOff + ix;
            if (grooveD > heightmap[idx]) heightmap[idx] = grooveD;
          }
        }
      }
    }
  }

  // Create mesh
  const geom = new THREE.PlaneGeometry(pw, ph, hmW - 1, hmH - 1);
  const positions = geom.attributes.position.array;

  const maxDepth = appData.stats.depth_range[1] || 0.375;

  if (isBacklit) {
    // Backlit: vertex colors for glow, displace by depth
    const colors = new Float32Array(positions.length);
    for (let iy = 0; iy < hmH; iy++) {
      for (let ix = 0; ix < hmW; ix++) {
        const vi = iy * hmW + ix;
        const pi3 = vi * 3;
        const hmIy = hmH - 1 - iy;
        const d = heightmap[hmIy * hmW + ix];
        positions[pi3 + 2] = -d * exag;

        const intensity = Math.pow(d / Math.max(maxDepth, 0.001), 0.7);
        // Warm amber/white glow in grooves, dark surface
        colors[pi3]     = intensity * 1.0;
        colors[pi3 + 1] = intensity * 0.75;
        colors[pi3 + 2] = intensity * 0.3;
      }
    }
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geom.computeVertexNormals();

    meshSurface = new THREE.Mesh(geom, new THREE.MeshBasicMaterial({
      vertexColors: true,
      side: THREE.DoubleSide
    }));

  } else {
    // Surface mode: uniform Corian material, rely on normals + raking light
    for (let iy = 0; iy < hmH; iy++) {
      for (let ix = 0; ix < hmW; ix++) {
        const vi = iy * hmW + ix;
        const pi3 = vi * 3;
        const hmIy = hmH - 1 - iy;
        const d = heightmap[hmIy * hmW + ix];
        positions[pi3 + 2] = -d * exag;
      }
    }
    geom.computeVertexNormals();

    // Corian-like material: matte, light warm gray, no vertex colors
    meshSurface = new THREE.Mesh(geom, new THREE.MeshStandardMaterial({
      color: 0xd8d4cf,       // warm off-white Corian
      roughness: 0.75,
      metalness: 0.0,
      side: THREE.DoubleSide,
      flatShading: false
    }));
  }

  meshSurface.position.set(pw / 2, ph / 2, 0);
  scene3d.add(meshSurface);

  // Panel border wireframe
  const borderGeom = new THREE.BufferGeometry();
  const borderVerts = new Float32Array([
    0,0,0, pw,0,0, pw,ph,0, 0,ph,0, 0,0,0
  ]);
  borderGeom.setAttribute('position', new THREE.BufferAttribute(borderVerts, 3));
  scene3d.add(new THREE.Line(borderGeom, new THREE.LineBasicMaterial({color: 0x555555})));

  // Lighting
  if (!isBacklit) {
    // Low ambient so grooves read as dark shadows
    scene3d.add(new THREE.AmbientLight(0xffffff, 0.25));

    // Primary raking light: very low angle from one side
    // This is the key — steep raking light catches V-groove edges
    const rake1 = new THREE.DirectionalLight(0xffffff, 0.9);
    rake1.position.set(pw * 2, ph * 0.5, maxDim * 0.04);
    scene3d.add(rake1);

    // Secondary rake from opposite side, dimmer
    const rake2 = new THREE.DirectionalLight(0xeeeeff, 0.4);
    rake2.position.set(-pw, ph * 0.5, maxDim * 0.06);
    scene3d.add(rake2);

    // Slight fill from above to show overall form
    const fill = new THREE.DirectionalLight(0xfff8f0, 0.2);
    fill.position.set(pw * 0.5, ph * 0.5, maxDim * 0.5);
    scene3d.add(fill);
  } else {
    // Backlit: very dim ambient, glow comes from vertex colors
    scene3d.add(new THREE.AmbientLight(0x111111, 0.15));
  }

  // Animate
  let animId;
  function animate() {
    animId = requestAnimationFrame(animate);
    controls3d.update();
    renderer3d.render(scene3d, camera3d);
  }
  animate();

  // Resize handler
  function onResize() {
    const r = canvasWrap.getBoundingClientRect();
    camera3d.aspect = r.width / r.height;
    camera3d.updateProjectionMatrix();
    renderer3d.setSize(r.width, r.height);
  }
  window.addEventListener('resize', onResize);
}

})();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return HTML_PAGE


@app.route("/generate", methods=["POST"])
def generate():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    img_file = request.files["image"]
    if img_file.filename == "":
        return jsonify({"error": "No image selected"}), 400

    try:
        params = Params(
            panel_w=float(request.form.get("panel_w", 48)),
            panel_h=float(request.form.get("panel_h", 144)),
            line_spacing=float(request.form.get("line_spacing", 1.0)),
            max_displacement=float(request.form.get("max_displacement", 0.5)),
            min_z=float(request.form.get("min_z", 0.02)),
            max_z=float(request.form.get("max_z", 0.375)),
            smoothing_passes=int(float(request.form.get("smoothing_passes", 3))),
            line_direction=request.form.get("line_direction", "horizontal"),
            brightness=float(request.form.get("brightness", 0)),
            contrast=float(request.form.get("contrast", 0)),
            invert=request.form.get("invert", "0") == "1",
            points_per_inch=10.0,
        )
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid parameters: {e}"}), 400

    if params.min_z > params.max_z:
        return jsonify({"error": "Min Z must not exceed Max Z"}), 400
    if params.line_spacing <= 0:
        return jsonify({"error": "Line spacing must be positive"}), 400

    session_id = uuid.uuid4().hex[:12]
    session_dir = os.path.join(OUTPUT_BASE, session_id)
    os.makedirs(session_dir, exist_ok=True)

    image_path = os.path.join(session_dir, "input_image.png")
    img_file.save(image_path)

    try:
        lines, stats = run_pipeline(image_path, params, session_dir)
    except Exception as e:
        return jsonify({"error": f"Generation failed: {e}"}), 500

    return jsonify({
        "session_id": session_id,
        "download_url": f"/download/{session_id}",
        "lines": lines,
        "stats": stats,
        "panel": {"w": params.panel_w, "h": params.panel_h},
    })


@app.route("/download/<session_id>")
def download(session_id):
    if not session_id.isalnum():
        return "Invalid session", 400
    dxf_path = os.path.join(OUTPUT_BASE, session_id, "toolpaths.dxf")
    if not os.path.isfile(dxf_path):
        return "DXF not found", 404
    return send_file(dxf_path, as_attachment=True,
                     download_name="corian_panel_toolpaths.dxf")


if __name__ == "__main__":
    print("=" * 60)
    print("  Corian CNC Panel Maker")
    print("  http://127.0.0.1:5050")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5050, debug=False)

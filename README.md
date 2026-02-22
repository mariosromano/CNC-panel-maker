# CNC Panel Maker

Image-driven V90 groove toolpath generator for CNC-carved Corian panels. Upload a grayscale image, and the app generates parallel toolpath lines that are **laterally displaced** and **depth-modulated** by image brightness, then simulates the carved surface in 3D.

Built with Flask (Python) + Three.js.

## How It Works

1. Upload a grayscale image
2. Parallel lines are placed across the panel at configurable spacing
3. At each point along each line, the image brightness drives:
   - **Lateral displacement** — dark areas push lines sideways, encoding the image in the line pattern
   - **Z-depth** — dark areas cut deeper with the V-bit
4. Multi-pass smoothing cleans the curves; minimum gap enforcement prevents collisions
5. A DXF file with 3D polylines is generated for CNC output

## Three View Modes

| Mode | Description |
|------|-------------|
| **Shop Drawing** | 2D top-down CAD view with dimensions, toolpath lines colored by depth, pan/zoom |
| **3D Surface** | Three.js mesh with V90 groove heightmap, raking directional lights, orbit controls |
| **Backlit** | Dark scene where grooves glow with warm amber light (simulates backlit translucent Corian) |

## How This Differs from the First Panel Maker

The original `corian_cnc_generator.py` used a fundamentally different approach:

| | First Version | This Version |
|---|---|---|
| **Line shape** | Random sine-wave "flame" patterns with configurable amplitude/frequency | Image-brightness-driven displacement — lines follow the image content |
| **Depth source** | Image brightness sampled along pre-shaped sine curves | Image brightness directly drives both lateral displacement AND Z-depth at every point |
| **Preview** | Matplotlib 2D static PNG (server-rendered, 3-panel layout) | Three.js interactive 3D carved surface simulation (client-rendered) |
| **3D visualization** | None | Full V90 groove heightmap mesh with raking lights, orbit controls, backlit mode |
| **Parameters** | num_lines, points_per_line, amp_min/max, freq_min/max | line_spacing, max_displacement, smoothing_passes, direction, brightness/contrast/invert |
| **Line placement** | Fixed count, evenly spaced, sine-wave offset | Spacing-based count, image-driven displacement with gap enforcement |
| **Image processing** | Direct depth map lookup | Brightness/contrast adjustment, invert toggle, adaptive resolution capping |
| **Data flow** | Server generates PNG preview → client displays image | Server returns JSON line data → client renders all views from that data |
| **Export** | DXF only | DXF + PNG screenshot of any view |

Both versions are Python/Flask single-file apps that output DXF files with 3D polylines for CNC routing with a 90-degree V-bit.

## Local Development

```bash
pip install flask numpy scipy Pillow ezdxf
python app.py
# Open http://127.0.0.1:5050
```

## Deploy to Vercel

```bash
vercel
```

The app uses Vercel's Python runtime via `api/index.py`.

## Dependencies

- **Backend**: Flask, NumPy, SciPy, Pillow, ezdxf
- **Frontend**: Three.js r128 (CDN), Canvas 2D API

## Parameters

| Control | Range | Default | Effect |
|---------|-------|---------|--------|
| Line Spacing | 0.1–5.0" | 1.0" | Distance between parallel lines |
| Max Displacement | 0–2.0" | 0.5" | How far lines shift laterally in dark areas |
| Min Z Depth | 0–0.375" | 0.02" | Shallowest V-groove cut |
| Max Z Depth | 0–0.5" | 0.375" | Deepest V-groove cut |
| Smoothing | 0–10 passes | 3 | Moving-average smoothing iterations |
| Direction | H / V | Horizontal | Line orientation |
| Brightness | -100 to 100 | 0 | Image brightness adjustment |
| Contrast | -100 to 100 | 0 | Image contrast adjustment |
| Invert | on/off | off | Flip brightness mapping |

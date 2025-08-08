Diffusion-Limited Aggregation (DLA)

This repository contains a self-contained Python script that generates a DLA fractal and writes it to a PPM image file (no external libraries required).

Quick start
- Run (CPU image): python3 dla.py
- Output: out_dla.ppm in the current directory
- Run (OpenGL viewer): see "OpenGL real-time viewer" below

Viewing or converting the image
- Many viewers can open PPM directly.
- To convert to PNG with ImageMagick: convert out_dla.ppm out_dla.png
- With Pillow (if installed):
  python3 - <<'PY'
  from PIL import Image
  Image.open('out_dla.ppm').save('out_dla.png')
  PY

Parameters (tweak for different aesthetics)
- Canvas size: -W WIDTH -H HEIGHT (defaults 600x600)
- Particle count (including seed): -n N (default 5000)
- Neighborhood: --neighborhood 4 (orthogonal, spindly) or 8 (diagonal allowed, denser)
- Spawn margin: --spawn-margin M (start walkers this many pixels beyond current cluster)
- Kill margin: --kill-margin K (respawn walker if it wanders too far)
- Walk limit: --walk-limit S (steps before respawn)
- Seed: --seed INT for reproducibility
- Output file: -o FILE (default out_dla.ppm)

Performance tips
- More particles and larger canvases take longer. Start with defaults, then increase -n.
- 4-neighborhood yields more branching; 8-neighborhood tends to fill faster.
- You can reduce --walk-limit for faster but slightly less accurate growth.

Examples
- Classic spindly structure:
  python3 dla.py -W 700 -H 700 -n 8000 --neighborhood 4 -o dla_spindly.ppm
- Denser aggregate:
  python3 dla.py -W 700 -H 700 -n 8000 --neighborhood 8 -o dla_dense.ppm

OpenGL real-time viewer
- Ensure uv is installed (you have it)
- Create venv and install deps:
  uv venv .venv
  uv pip install --python .venv/bin/python numpy glfw PyOpenGL
- Activate: source .venv/bin/activate
- Run: python3 ogl_dla.py
- Controls:
  Space pause/resume | R reset | [/] adjust sticks per frame | P save PPM | F filter | B blur | C contours | N/M freq | ,/. width | Esc/Q quit

CUDA-accelerated viewer (NVIDIA)
- Install GPU package in venv (already done):
  uv pip install --python .venv/bin/python cupy-cuda12x
- Run: .venv/bin/python ogl_dla_cuda.py
- Notes: This version runs walkers on the GPU and renders on the CPU/GPU via OpenGL. It uses white coloring for speed.

License
- MIT

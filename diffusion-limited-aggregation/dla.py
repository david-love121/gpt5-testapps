#!/usr/bin/env python3
"""
Diffusion-Limited Aggregation (DLA)

A self-contained implementation that generates a fractal using DLA and writes
an image to a PPM file (portable pixmap). No external dependencies required.

Usage:
  python3 dla.py                # generates out_dla.ppm in the current directory
  python3 dla.py --help         # show options

Notes:
- PPM can be viewed by many image viewers. You can convert it to PNG, e.g.:
    convert out_dla.ppm out_dla.png
  (ImageMagick's 'convert' tool), or with Pillow if installed.

- Parameters below are tuned for a decent result in a reasonable time. Increase
  num_particles for denser structures or change the canvas size.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Params:
    width: int = 600
    height: int = 600
    num_particles: int = 5000
    # A particle starts on a ring of radius current_cluster_radius + spawn_margin
    spawn_margin: int = 8
    # If a walker goes beyond this margin past the spawn radius, respawn it
    kill_margin: int = 24
    # Maximum steps before respawn to prevent infinite wandering
    walk_limit: int = 20000
    # Neighborhood: 4-neighborhood (von Neumann). Use 8 to allow diagonals.
    neighborhood: int = 4  # or 8
    # Seed for reproducibility (None for random)
    seed: int | None = None
    # Output filename
    output: str = "out_dla.ppm"
    # Whether to print progress every N stuck particles
    progress_every: int = 500


def clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else hi if v > hi else v


def color_map(t: float) -> Tuple[int, int, int]:
    """Simple blue->cyan->white gradient for 0<=t<=1."""
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    # Segment 1: blue (0,0,80) to cyan (0,200,255)
    if t < 0.6:
        u = t / 0.6
        r = 0
        g = int(0 + u * (200 - 0))
        b = int(80 + u * (255 - 80))
        return (r, g, b)
    # Segment 2: cyan to white
    u = (t - 0.6) / 0.4
    r = int(0 + u * (255 - 0))
    g = int(200 + u * (255 - 200))
    b = 255
    return (r, g, b)


def neighbors(x: int, y: int, mode: int) -> List[Tuple[int, int]]:
    if mode == 8:
        return [
            (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1),
            (x + 1, y + 1), (x + 1, y - 1), (x - 1, y + 1), (x - 1, y - 1),
        ]
    # default 4-neighborhood
    return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]


def generate_dla(p: Params) -> Tuple[List[List[int]], List[Tuple[int, int]]]:
    W, H = p.width, p.height
    cx, cy = W // 2, H // 2

    # Grid stores sticking order index (>0) or 0 if empty
    grid: List[List[int]] = [[0 for _ in range(W)] for _ in range(H)]

    # Seed at center
    grid[cy][cx] = 1

    # Track cluster radius from center for spawning ring
    cluster_radius2 = 1  # squared radius

    # Order of sticking for coloring
    order_positions: List[Tuple[int, int]] = [(cx, cy)]

    rng = random.Random(p.seed)

    # Helper to test if touching cluster
    def touching(x: int, y: int) -> bool:
        for nx, ny in neighbors(x, y, p.neighborhood):
            if 0 <= nx < W and 0 <= ny < H and grid[ny][nx] != 0:
                return True
        return False

    # Precompute moves for speed
    moves4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    # Functions to get start and kill radii
    def current_spawn_radius() -> float:
        return math.sqrt(cluster_radius2) + p.spawn_margin

    def kill_radius() -> float:
        return math.sqrt(cluster_radius2) + p.spawn_margin + p.kill_margin

    # Main loop: add particles until num_particles reached (including seed)
    target = p.num_particles
    while len(order_positions) < target:
        # Spawn on ring at random angle
        r_spawn = current_spawn_radius()
        angle = rng.random() * 2 * math.pi
        x = int(cx + r_spawn * math.cos(angle))
        y = int(cy + r_spawn * math.sin(angle))
        # Clamp inside bounds; if out, just re-roll inside edges
        x = clamp(x, 1, W - 2)
        y = clamp(y, 1, H - 2)

        steps = 0
        r_kill2 = kill_radius() ** 2

        while True:
            steps += 1
            # Random walk step in 4 directions
            dx, dy = moves4[rng.randrange(4)]
            x += dx
            y += dy

            # Bounce inside edges to avoid getting stuck on borders
            if x <= 0 or x >= W - 1:
                x = clamp(x, 1, W - 2)
            if y <= 0 or y >= H - 1:
                y = clamp(y, 1, H - 2)

            # Stick if touching
            if touching(x, y):
                idx = len(order_positions) + 1
                grid[y][x] = idx
                order_positions.append((x, y))

                # Update cluster radius
                dx0 = x - cx
                dy0 = y - cy
                d2 = dx0 * dx0 + dy0 * dy0
                if d2 > cluster_radius2:
                    cluster_radius2 = d2
                break

            # Respawn conditions
            if steps >= p.walk_limit:
                break
            dx0 = x - cx
            dy0 = y - cy
            if (dx0 * dx0 + dy0 * dy0) > r_kill2:
                break
        # next walker

        if p.progress_every and (len(order_positions) % p.progress_every == 0):
            print(f"Stuck: {len(order_positions)}/{target}")

    return grid, order_positions


def write_ppm(filename: str, grid: List[List[int]], max_idx: int) -> None:
    H = len(grid)
    W = len(grid[0]) if H else 0

    with open(filename, "wb") as f:
        header = f"P6\n{W} {H}\n255\n".encode("ascii")
        f.write(header)
        # Flatten row-major
        for y in range(H):
            row_bytes = bytearray()
            for x in range(W):
                idx = grid[y][x]
                if idx == 0:
                    row_bytes += bytes((0, 0, 0))  # black background
                else:
                    t = (idx - 1) / max(1, (max_idx - 1))
                    r, g, b = color_map(t)
                    row_bytes += bytes((r, g, b))
            f.write(row_bytes)


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Generate a Diffusion-Limited Aggregation (DLA) fractal.")
    ap.add_argument("-W", "--width", type=int, default=Params.width)
    ap.add_argument("-H", "--height", type=int, default=Params.height)
    ap.add_argument("-n", "--num-particles", type=int, default=Params.num_particles,
                    help="Total particles including the seed")
    ap.add_argument("--spawn-margin", type=int, default=Params.spawn_margin)
    ap.add_argument("--kill-margin", type=int, default=Params.kill_margin)
    ap.add_argument("--walk-limit", type=int, default=Params.walk_limit)
    ap.add_argument("--neighborhood", type=int, choices=(4, 8), default=Params.neighborhood)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("-o", "--output", default=Params.output)
    ap.add_argument("--progress-every", type=int, default=Params.progress_every)

    args = ap.parse_args(argv)
    p = Params(
        width=args.width,
        height=args.height,
        num_particles=args.num_particles,
        spawn_margin=args.spawn_margin,
        kill_margin=args.kill_margin,
        walk_limit=args.walk_limit,
        neighborhood=args.neighborhood,
        seed=args.seed,
        output=args.output,
        progress_every=args.progress_every,
    )

    print(f"Generating DLA {p.width}x{p.height} with {p.num_particles} particles...")
    grid, order_positions = generate_dla(p)
    print("Writing:", p.output)
    write_ppm(p.output, grid, max_idx=len(order_positions))
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

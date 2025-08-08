#!/usr/bin/env python3
"""
OpenGL real-time viewer for Diffusion-Limited Aggregation (DLA).

Requirements (installed via uv venv): numpy, glfw, PyOpenGL

Run:
  # activate env first (if needed)
  # source .venv/bin/activate
  python3 ogl_dla.py

Controls:
  Space  - pause/resume growth
  R      - reset simulation
  [ / ]  - decrease/increase particles to stick per frame
  P      - save current frame to PPM (out_dla_gl.ppm)
  Esc/Q  - quit

Notes:
- The simulation updates a texture each frame for speed and shows the cluster
  as it grows. Parameters are chosen for a balance of speed and aesthetics.
"""
from __future__ import annotations

import math
import random
import time
import threading
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import glfw  # type: ignore
from OpenGL import GL  # type: ignore


@dataclass
class Params:
    width: int = 800
    height: int = 800
    num_particles: int = 20000  # target particles including seed
    spawn_margin: int = 8
    kill_margin: int = 24
    walk_limit: int = 20000
    neighborhood: int = 4
    seed: int | None = None
    particles_per_frame: int = 200  # how many new sticks to attempt per frame


class DLA:
    def __init__(self, p: Params):
        self.p = p
        self.W, self.H = p.width, p.height
        self.cx, self.cy = self.W // 2, self.H // 2
        self.rng = random.Random(p.seed)
        self.grid = np.zeros((self.H, self.W), dtype=np.int32)
        self.grid[self.cy, self.cx] = 1
        self.order_count = 1  # last used index
        self.cluster_radius2 = 1
        self.moves4 = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int32)
        self.moves8 = np.array([
            [1, 0], [-1, 0], [0, 1], [0, -1],
            [1, 1], [1, -1], [-1, 1], [-1, -1]
        ], dtype=np.int32)
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self.grid.fill(0)
            self.grid[self.cy, self.cx] = 1
            self.order_count = 1
            self.cluster_radius2 = 1

    def _spawn_point(self) -> Tuple[int, int]:
        r_spawn = math.sqrt(self.cluster_radius2) + self.p.spawn_margin
        angle = self.rng.random() * 2 * math.pi
        x = int(self.cx + r_spawn * math.cos(angle))
        y = int(self.cy + r_spawn * math.sin(angle))
        x = max(1, min(self.W - 2, x))
        y = max(1, min(self.H - 2, y))
        return x, y

    def _kill_radius2(self) -> float:
        r = math.sqrt(self.cluster_radius2) + self.p.spawn_margin + self.p.kill_margin
        return r * r

    def _touching(self, x: int, y: int) -> bool:
        if self.p.neighborhood == 8:
            mv = self.moves8
        else:
            mv = self.moves4
        # no lock here; caller manages locking during updates
        for dx, dy in mv:
            nx, ny = x + int(dx), y + int(dy)
            if 0 <= nx < self.W and 0 <= ny < self.H and self.grid[ny, nx] != 0:
                return True
        return False

    def step_stick_many(self, target_new: int) -> int:
        """Attempt to stick up to target_new particles. Returns stuck count."""
        stuck = 0
        kill_r2 = self._kill_radius2()
        while stuck < target_new and self.order_count < self.p.num_particles:
            x, y = self._spawn_point()
            steps = 0
            while True:
                steps += 1
                # random 4-neighborhood step
                dx, dy = self.moves4[self.rng.randrange(4)]
                x += int(dx)
                y += int(dy)
                if x <= 0 or x >= self.W - 1:
                    x = 1 if x <= 0 else self.W - 2
                if y <= 0 or y >= self.H - 1:
                    y = 1 if y <= 0 else self.H - 2
                with self._lock:
                    touching = self._touching(x, y)
                if touching:
                    with self._lock:
                        self.order_count += 1
                        self.grid[y, x] = self.order_count
                        dx0, dy0 = x - self.cx, y - self.cy
                        d2 = dx0 * dx0 + dy0 * dy0
                        if d2 > self.cluster_radius2:
                            self.cluster_radius2 = d2
                    stuck += 1
                    break
                if steps >= self.p.walk_limit:
                    break
                dx0, dy0 = x - self.cx, y - self.cy
                if (dx0 * dx0 + dy0 * dy0) > kill_r2:
                    break
        return stuck

    def to_rgb(self) -> np.ndarray:
        # Create a snapshot without holding the lock too long
        with self._lock:
            max_idx = max(1, int(self.order_count))
            grid_copy = self.grid.copy()
        # Map indices to colors (same palette as CPU version)
        t = (grid_copy.astype(np.float32) - 1) / max(1, (max_idx - 1))
        t = np.clip(t, 0.0, 1.0)
        # Blue->cyan->white gradient
        rgb = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        mask1 = t < 0.6
        u1 = np.zeros_like(t)
        u1[mask1] = t[mask1] / 0.6
        # segment 1
        rgb[..., 0][mask1] = 0
        rgb[..., 1][mask1] = (u1[mask1] * (200 - 0)).astype(np.uint8)
        rgb[..., 2][mask1] = (80 + u1[mask1] * (255 - 80)).astype(np.uint8)
        # segment 2
        mask2 = ~mask1
        u2 = np.zeros_like(t)
        u2[mask2] = (t[mask2] - 0.6) / 0.4
        rgb[..., 0][mask2] = (u2[mask2] * 255).astype(np.uint8)
        rgb[..., 1][mask2] = (200 + u2[mask2] * (255 - 200)).astype(np.uint8)
        rgb[..., 2][mask2] = 255
        # background stays black where grid==0
        return rgb


VERT_SRC = """
#version 330 core
layout (location = 0) in vec2 in_pos;
layout (location = 1) in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

FRAG_SRC = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D tex0;
void main() {
    fragColor = texture(tex0, v_uv);
}
"""


def compile_shader(src: str, shader_type: int) -> int:
    sid = GL.glCreateShader(shader_type)
    GL.glShaderSource(sid, src)
    GL.glCompileShader(sid)
    status = GL.glGetShaderiv(sid, GL.GL_COMPILE_STATUS)
    if not status:
        log = GL.glGetShaderInfoLog(sid).decode()
        raise RuntimeError(f"Shader compile failed: {log}")
    return sid


def create_program(vs_src: str, fs_src: str) -> int:
    vs = compile_shader(vs_src, GL.GL_VERTEX_SHADER)
    fs = compile_shader(fs_src, GL.GL_FRAGMENT_SHADER)
    prog = GL.glCreateProgram()
    GL.glAttachShader(prog, vs)
    GL.glAttachShader(prog, fs)
    GL.glLinkProgram(prog)
    status = GL.glGetProgramiv(prog, GL.GL_LINK_STATUS)
    GL.glDeleteShader(vs)
    GL.glDeleteShader(fs)
    if not status:
        log = GL.glGetProgramInfoLog(prog).decode()
        raise RuntimeError(f"Program link failed: {log}")
    return prog


def create_fullscreen_quad() -> tuple[int, int]:
    # positions (NDC) and UVs
    verts = np.array([
        # x, y,   u, v
        -1.0, -1.0, 0.0, 0.0,
         1.0, -1.0, 1.0, 0.0,
         1.0,  1.0, 1.0, 1.0,
        -1.0,  1.0, 0.0, 1.0,
    ], dtype=np.float32)
    idx = np.array([0, 1, 2, 2, 3, 0], dtype=np.uint32)

    vao = GL.glGenVertexArrays(1)
    GL.glBindVertexArray(vao)

    vbo = GL.glGenBuffers(1)
    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
    GL.glBufferData(GL.GL_ARRAY_BUFFER, verts.nbytes, verts, GL.GL_STATIC_DRAW)

    ebo = GL.glGenBuffers(1)
    GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, ebo)
    GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STATIC_DRAW)

    stride = 4 * 4
    GL.glEnableVertexAttribArray(0)
    GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(0))
    GL.glEnableVertexAttribArray(1)
    GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(8))

    GL.glBindVertexArray(0)
    return vao, ebo


def create_texture(w: int, h: int) -> int:
    tex = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
    empty = np.zeros((h, w, 3), dtype=np.uint8)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, w, h, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, empty)
    return tex


def save_ppm(filename: str, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    with open(filename, 'wb') as f:
        f.write(f"P6\n{w} {h}\n255\n".encode('ascii'))
        f.write(rgb.tobytes())


class DLAWorker(threading.Thread):
    def __init__(self, dla: DLA, sticks_per_iter: int):
        super().__init__(daemon=True)
        self.dla = dla
        self.sticks_per_iter = sticks_per_iter
        self._pause_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._pause_evt.clear()  # running by default

    def set_sticks(self, n: int):
        self.sticks_per_iter = n

    def pause(self, v: bool):
        if v:
            self._pause_evt.set()
        else:
            self._pause_evt.clear()

    def stop(self):
        self._stop_evt.set()

    def run(self):
        while not self._stop_evt.is_set():
            if self._pause_evt.is_set() or self.dla.order_count >= self.dla.p.num_particles:
                time.sleep(0.005)
                continue
            # Do a chunk of work
            self.dla.step_stick_many(self.sticks_per_iter)
            # Yield briefly to keep UI responsive
            time.sleep(0.0)


def main() -> None:
    p = Params()

    if not glfw.init():
        raise SystemExit("Failed to initialize GLFW")
    try:
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.RESIZABLE, False)
        win = glfw.create_window(p.width, p.height, "DLA - OpenGL", None, None)
        if not win:
            raise SystemExit("Failed to create GLFW window")
        glfw.make_context_current(win)
        glfw.swap_interval(0)  # vsync off for speed

        prog = create_program(VERT_SRC, FRAG_SRC)
        vao, _ = create_fullscreen_quad()
        tex = create_texture(p.width, p.height)

        dla = DLA(p)
        paused = False
        sticks_per_frame = p.particles_per_frame
        worker = DLAWorker(dla, sticks_per_frame)
        worker.start()
        last_title_update = 0.0
        frames = 0
        t0 = time.time()

        def on_key(win, key, sc, action, mods):
            nonlocal paused, sticks_per_frame
            if action == glfw.PRESS:
                if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
                    glfw.set_window_should_close(win, True)
                elif key == glfw.KEY_SPACE:
                    paused = not paused
                    worker.pause(paused)
                elif key == glfw.KEY_R:
                    dla.reset()
                elif key == glfw.KEY_LEFT_BRACKET:
                    sticks_per_frame = max(1, sticks_per_frame // 2)
                    worker.set_sticks(sticks_per_frame)
                elif key == glfw.KEY_RIGHT_BRACKET:
                    sticks_per_frame = min(10000, sticks_per_frame * 2)
                    worker.set_sticks(sticks_per_frame)
                elif key == glfw.KEY_P:
                    rgb = dla.to_rgb()
                    save_ppm('out_dla_gl.ppm', rgb)
                    print('Saved out_dla_gl.ppm')

        glfw.set_key_callback(win, on_key)

        while not glfw.window_should_close(win):
            # Simulation runs in background thread; just render snapshots here

            # Update texture from current grid
            rgb = dla.to_rgb()
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, p.width, p.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, rgb)

            # Draw quad
            GL.glViewport(0, 0, p.width, p.height)
            GL.glClearColor(0.0, 0.0, 0.0, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            GL.glUseProgram(prog)
            GL.glBindVertexArray(vao)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glDrawElements(GL.GL_TRIANGLES, 6, GL.GL_UNSIGNED_INT, None)

            glfw.swap_buffers(win)
            glfw.poll_events()

            frames += 1
            now = time.time()
            if now - last_title_update > 0.5:
                dt = now - t0
                fps = frames / dt if dt > 0 else 0.0
                glfw.set_window_title(win, f"DLA - {dla.order_count}/{p.num_particles} sticks | {fps:.0f} FPS | [{sticks_per_frame}/frame] (Space pause, R reset, P save)")
                last_title_update = now
        # cleanup
        glfw.destroy_window(win)
        worker.stop()
        worker.join(timeout=1.0)
    finally:
        glfw.terminate()


if __name__ == '__main__':
    main()

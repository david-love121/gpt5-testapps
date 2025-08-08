#!/usr/bin/env python3
"""
CUDA-accelerated DLA viewer (OpenGL + CuPy)

Requirements in venv: numpy, glfw, PyOpenGL, cupy-cuda12x

Run:
  .venv/bin/python ogl_dla_cuda.py

Notes:
- This implementation runs many random walkers in parallel on the GPU and
  updates the aggregate using a morphological frontier test. For simplicity and
  speed, we color the cluster in a single color (white). You can extend this to
  track order indices with custom CUDA kernels if you want a gradient.
- Controls are identical to ogl_dla.py
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import cupy as cp
from cupyx.scipy.ndimage import binary_dilation
import glfw  # type: ignore
from OpenGL import GL  # type: ignore


@dataclass
class Params:
    width: int = 1024
    height: int = 1024
    num_particles: int = 100_000  # approximate target; GPU grows in batches
    spawn_margin: int = 8
    kill_margin: int = 32
    walkers: int = 200_000  # number of concurrent walkers on GPU
    steps_per_iter: int = 8  # random-walk steps per iteration per walker
    randomize: bool = True  # randomize parameters and seed each run


class DLACuda:
    def __init__(self, p: Params, rng_seed: int | None = None):
        self.p = p
        self.W, self.H = p.width, p.height
        self.cx, self.cy = self.W // 2, self.H // 2
        # Grid on device: 1 where occupied
        self.grid = cp.zeros((self.H, self.W), dtype=cp.bool_)
        # Color buffer on device (RGB)
        self.color_grid = cp.zeros((self.H, self.W, 3), dtype=cp.uint8)
        self.order_count = 0
        # Walker positions and colors
        self.x = cp.empty((p.walkers,), dtype=cp.int32)
        self.y = cp.empty((p.walkers,), dtype=cp.int32)
        self.walker_colors = cp.empty((p.walkers, 3), dtype=cp.uint8)
        self._rng = cp.random.RandomState(rng_seed) if rng_seed is not None else cp.random.RandomState()
        # Color banding parameters
        self._bands = int(self._rng.randint(4, 9).get())  # 4..8 rings
        self._sat = 0.85
        self._hue_jitter = 0.06
        # Initialize with a sparse colored ring to avoid a bulky core
        self._seed_ring()
        self._spawn_all()
        # texture-space gaussian blur sigma (in pixels). 0 disables blur.
        self.blur_sigma = 0.0

    def reset(self, reseed_rng: bool = True, randomize_params: bool = True) -> None:
        """Reset the simulation state without recreating GL objects.
        - reseed_rng: if True, set a fresh RNG seed based on time_ns
        - randomize_params: if True and self.p.randomize is True, tweak margins/steps
        """
        if reseed_rng:
            import time as _t
            seed = int(_t.time_ns() & 0xFFFFFFFF)
            self._rng = cp.random.RandomState(seed)
        if randomize_params and self.p.randomize:
            # Keep walker count stable to avoid realloc; vary margins/steps moderately
            import numpy as _np
            # Spawn/kill margins within reasonable bounds
            self.p.spawn_margin = int(_np.random.randint(6, 18))
            self.p.kill_margin = int(_np.random.randint(24, 64))
            self.p.steps_per_iter = int(_np.random.randint(4, 13))
        # Clear grids
        self.grid.fill(False)
        self.color_grid.fill(0)
        self.order_count = 0
        # Re-seed ring and respawn walkers and colors
        self._seed_ring()
        self._spawn_all()

    def _spawn_all(self):
        r = cp.sqrt(self._cluster_radius2()) + self.p.spawn_margin
        angles = self._rng.random_sample(self.p.walkers, dtype=cp.float32) * (2 * cp.pi)
        xs = (self.cx + r * cp.cos(angles)).astype(cp.int32)
        ys = (self.cy + r * cp.sin(angles)).astype(cp.int32)
        self.x = cp.clip(xs, 1, self.W - 2)
        self.y = cp.clip(ys, 1, self.H - 2)
        # randomize walker colors (vibrant hues)
        self.walker_colors = (self._rng.randint(64, 256, size=(self.p.walkers, 3), dtype=cp.uint8))

    def _cluster_radius2(self) -> float:
        # Estimate radius by finding farthest true
        yy, xx = cp.nonzero(self.grid)
        if yy.size == 0:
            return 1.0
        dx = xx - self.cx
        dy = yy - self.cy
        d2 = cp.max(dx * dx + dy * dy)
        return float(d2)
    def _seed_ring(self) -> None:
        # Randomize a sparse set of seeds on a ring around the center
        # Choose radius as a fraction of min dimension to avoid a bulky core
        min_dim = min(self.W, self.H)
        # radius fraction in [0.06, 0.14)
        r_frac = float(self._rng.random_sample((), dtype=cp.float32).get()) * (0.14 - 0.06) + 0.06
        r0 = int(r_frac * min_dim)
        r0 = max(3, min(r0, min_dim // 3))

        # number of initial seeds: 24..72
        n_seeds = int(self._rng.randint(24, 72).get())
        base_angles = cp.linspace(0, 2 * cp.pi, n_seeds, endpoint=False, dtype=cp.float32)
        # add small jitter per angle
        jitter = (self._rng.random_sample(n_seeds, dtype=cp.float32) - 0.5) * (2 * (cp.pi / n_seeds))
        angles = base_angles + jitter
        xs = (self.cx + r0 * cp.cos(angles)).astype(cp.int32)
        ys = (self.cy + r0 * cp.sin(angles)).astype(cp.int32)
        xs = cp.clip(xs, 1, self.W - 2)
        ys = cp.clip(ys, 1, self.H - 2)

        # Radial banded colors with lighter outer gradient
        r_max = max(1.0, float(r0))
        dx = xs.astype(cp.float32) - float(self.cx)
        dy = ys.astype(cp.float32) - float(self.cy)
        rr = cp.sqrt(dx * dx + dy * dy)
        t = cp.clip(rr / r_max, 0.0, 1.0)
        hue = (t * self._bands + self._rng.random_sample(n_seeds, dtype=cp.float32) * self._hue_jitter) % 1.0
        sat = cp.full_like(hue, self._sat)
        val = 0.55 + 0.45 * t
        colors = self._hsv_to_rgb(hue, sat, val)

        # Write into grids (avoid duplicates by using advanced indexing directly)
        self.grid[ys, xs] = True
        self.color_grid[ys, xs] = colors
        # update order count approximately
        self.order_count = int(cp.count_nonzero(self.grid).get())

    def _kill_radius2(self) -> float:
        import math as pym
        return (pym.sqrt(self._cluster_radius2()) + self.p.spawn_margin + self.p.kill_margin) ** 2

    def step(self, iterations: int = 1) -> int:
        stuck_total = 0
        s = self.p.steps_per_iter
        kill_r2 = self._kill_radius2()
        for _ in range(iterations):
            # Advance walkers with random 4-neighborhood steps
            dirs = self._rng.randint(0, 4, size=self.x.shape, dtype=cp.int32)
            # Perform s steps per iteration to amortize overhead
            for _ in range(s):
                dx = (dirs == 0).astype(cp.int32) - (dirs == 1).astype(cp.int32)
                dy = (dirs == 2).astype(cp.int32) - (dirs == 3).astype(cp.int32)
                self.x += dx
                self.y += dy
                # Bounce/clamp at borders
                self.x = cp.clip(self.x, 1, self.W - 2)
                self.y = cp.clip(self.y, 1, self.H - 2)
                dirs = self._rng.randint(0, 4, size=self.x.shape, dtype=cp.int32)

            # Determine which walkers are touching by sampling 4-neighborhood directly
            # Positions are clamped to [1..W-2]/[1..H-2], so neighbors are valid
            mask_touch = (self.grid[self.y, self.x + 1] |
                          self.grid[self.y, self.x - 1] |
                          self.grid[self.y + 1, self.x] |
                          self.grid[self.y - 1, self.x])
            if mask_touch.any():
                # Stick those walkers: mark on grid and color by radial bands with jitter
                yt = self.y[mask_touch]
                xt = self.x[mask_touch]
                self.grid[yt, xt] = True
                # Compute radial hue band and brightness gradient (GPU-side)
                dx = xt.astype(cp.float32) - float(self.cx)
                dy = yt.astype(cp.float32) - float(self.cy)
                rr = cp.sqrt(dx * dx + dy * dy)
                r_max = max(1.0, math.sqrt(max(self._cluster_radius2(), 1.0)))
                t = cp.clip(rr / r_max, 0.0, 1.0)
                hue = (t * self._bands + self._rng.random_sample(yt.shape, dtype=cp.float32) * self._hue_jitter) % 1.0
                sat = cp.full_like(hue, self._sat)
                val = 0.55 + 0.45 * t
                cols = self._hsv_to_rgb(hue, sat, val)
                self.color_grid[yt, xt] = cols
                stuck_total += int(yt.size)

            # Kill far walkers and respawn both killed and stuck ones
            dx0 = self.x - self.cx
            dy0 = self.y - self.cy
            far = (dx0 * dx0 + dy0 * dy0) > kill_r2
            need_respawn = mask_touch | far
            if need_respawn.any():
                r = cp.sqrt(self._cluster_radius2()) + self.p.spawn_margin
                angles_all = self._rng.random_sample(self.x.shape, dtype=cp.float32) * (2 * cp.pi)
                xs_all = (self.cx + r * cp.cos(angles_all)).astype(cp.int32)
                ys_all = (self.cy + r * cp.sin(angles_all)).astype(cp.int32)
                self.x[need_respawn] = cp.clip(xs_all[need_respawn], 1, self.W - 2)
                self.y[need_respawn] = cp.clip(ys_all[need_respawn], 1, self.H - 2)
                # give respawned walkers fresh random colors
                rand_colors = self._rng.randint(64, 256, size=self.walker_colors.shape, dtype=cp.uint8)
                self.walker_colors[need_respawn] = rand_colors[need_respawn]
        return stuck_total

    def _hsv_to_rgb(self, h: cp.ndarray, s: cp.ndarray, v: cp.ndarray) -> cp.ndarray:
        # h,s,v in [0,1], returns uint8 RGB Nx3
        h6 = (h * 6.0) % 6.0
        i = cp.floor(h6).astype(cp.int32)
        f = h6 - i.astype(cp.float32)
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))
        # Initialize
        r = cp.zeros_like(h6)
        g = cp.zeros_like(h6)
        b = cp.zeros_like(h6)
        # Masks for sectors 0..5
        m0 = i == 0
        m1 = i == 1
        m2 = i == 2
        m3 = i == 3
        m4 = i == 4
        m5 = ~(m0 | m1 | m2 | m3 | m4)
        r[m0], g[m0], b[m0] = v[m0], t[m0], p[m0]
        r[m1], g[m1], b[m1] = q[m1], v[m1], p[m1]
        r[m2], g[m2], b[m2] = p[m2], v[m2], t[m2]
        r[m3], g[m3], b[m3] = p[m3], q[m3], v[m3]
        r[m4], g[m4], b[m4] = t[m4], p[m4], v[m4]
        r[m5], g[m5], b[m5] = v[m5], p[m5], q[m5]
        rgb = cp.stack([r, g, b], axis=1)
        rgb = cp.clip((rgb * 255.0).astype(cp.uint16), 0, 255).astype(cp.uint8)
        return rgb
    def to_rgb(self) -> np.ndarray:
        # Optionally apply gaussian blur on device before copying to host
        if getattr(self, 'blur_sigma', 0.0) and self.blur_sigma > 0.0:
            img = self.color_grid.astype(cp.float32) / 255.0
            # apply separable gaussian per channel
            from cupyx.scipy.ndimage import gaussian_filter
            img_r = gaussian_filter(img[..., 0], sigma=self.blur_sigma, mode='nearest')
            img_g = gaussian_filter(img[..., 1], sigma=self.blur_sigma, mode='nearest')
            img_b = gaussian_filter(img[..., 2], sigma=self.blur_sigma, mode='nearest')
            img_blur = cp.stack([img_r, img_g, img_b], axis=2)
            img_blur = cp.clip(img_blur, 0.0, 1.0)
            return (img_blur * 255.0).astype(cp.uint8).get()
        # Copy device color buffer to host; background is black
        return self.color_grid.get()
        return self.color_grid.get()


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
uniform vec2 u_texel;     // 1/width, 1/height
uniform int u_blur;       // 0=off, 1..3=stronger blur
uniform int u_contour_mode;   // 0=off,1=radial,2=intensity
uniform float u_contour_freq; // lines per unit (radial uses cycles across radius)
uniform float u_contour_width;// 0..0.2 typical

vec4 sampleTex(vec2 uv) { return texture(tex0, uv); }

vec4 blur3(vec2 uv) {
    if (u_blur <= 0) return sampleTex(uv);
    float r = float(u_blur);
    vec2 t = u_texel * r;
    vec4 c00 = sampleTex(uv + vec2(-t.x, -t.y));
    vec4 c10 = sampleTex(uv + vec2( 0.0, -t.y));
    vec4 c20 = sampleTex(uv + vec2( t.x, -t.y));
    vec4 c01 = sampleTex(uv + vec2(-t.x,  0.0));
    vec4 c11 = sampleTex(uv);
    vec4 c21 = sampleTex(uv + vec2( t.x,  0.0));
    vec4 c02 = sampleTex(uv + vec2(-t.x,  t.y));
    vec4 c12 = sampleTex(uv + vec2( 0.0,  t.y));
    vec4 c22 = sampleTex(uv + vec2( t.x,  t.y));
    return (c00 + 2.0*c10 + c20 + 2.0*c01 + 4.0*c11 + 2.0*c21 + c02 + 2.0*c12 + c22) / 16.0;
}

void main() {
    vec4 col = blur3(v_uv);

    if (u_contour_mode > 0) {
        // Compute a contour mask in [0,1], 1 at line, 0 elsewhere
        float lines = 0.0;
        if (u_contour_mode == 1) {
            // radial: distance from center in UV space
            vec2 d = v_uv - vec2(0.5);
            float r = length(d);
            float v = sin(r * u_contour_freq * 6.2831853);
            lines = 1.0 - smoothstep(1.0 - u_contour_width, 1.0, abs(v));
        } else if (u_contour_mode == 2) {
            // intensity-based: luminance of blurred color
            float lum = dot(col.rgb, vec3(0.299, 0.587, 0.114));
            float v = sin(lum * u_contour_freq * 6.2831853);
            lines = 1.0 - smoothstep(1.0 - u_contour_width, 1.0, abs(v));
        }
        // Darken color where lines present
        float strength = 0.85; // how dark the isolines are
        col.rgb = mix(col.rgb, col.rgb * (1.0 - strength), lines);
    }

    fragColor = col;
}
"""


def compile_shader(src, shader_type):
    sid = GL.glCreateShader(shader_type)
    GL.glShaderSource(sid, src)
    GL.glCompileShader(sid)
    if not GL.glGetShaderiv(sid, GL.GL_COMPILE_STATUS):
        raise RuntimeError(GL.glGetShaderInfoLog(sid).decode())
    return sid


def create_program(vs_src, fs_src):
    vs = compile_shader(vs_src, GL.GL_VERTEX_SHADER)
    fs = compile_shader(fs_src, GL.GL_FRAGMENT_SHADER)
    prog = GL.glCreateProgram()
    GL.glAttachShader(prog, vs)
    GL.glAttachShader(prog, fs)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(prog).decode())
    GL.glDeleteShader(vs)
    GL.glDeleteShader(fs)
    return prog


def create_fullscreen_quad():
    import numpy as _np
    verts = _np.array([
        -1.0, -1.0, 0.0, 0.0,
         1.0, -1.0, 1.0, 0.0,
         1.0,  1.0, 1.0, 1.0,
        -1.0,  1.0, 0.0, 1.0,
    ], dtype=_np.float32)
    idx = _np.array([0, 1, 2, 2, 3, 0], dtype=_np.uint32)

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
    return vao


def create_texture(w, h):
    tex = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
    empty = np.zeros((h, w, 3), dtype=np.uint8)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, w, h, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, empty)
    return tex


def main():
    p = Params()
    # Randomize starting parameters to vary dynamics
    if p.randomize:
        import time as _t
        import numpy as _np
        rng = _np.random.default_rng(int(_t.time_ns() & 0xFFFFFFFF))
        p.walkers = int(rng.integers(120_000, 400_000))
        p.steps_per_iter = int(rng.integers(4, 13))
        p.spawn_margin = int(rng.integers(6, 18))
        p.kill_margin = int(rng.integers(24, 64))

    if not glfw.init():
        raise SystemExit("Failed to initialize GLFW")
    try:
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.RESIZABLE, True)
        win = glfw.create_window(p.width, p.height, "DLA CUDA - OpenGL", None, None)
        if not win:
            raise SystemExit("Failed to create GLFW window")
        glfw.make_context_current(win)
        glfw.swap_interval(0)
        # Ensure tight row packing for RGB uploads (avoid shearing/tiling on odd widths)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)

        prog = create_program(VERT_SRC, FRAG_SRC)
        vao = create_fullscreen_quad()
        tex = create_texture(p.width, p.height)
        tex_filter_linear = True  # start with smooth look
        # uniform locations
        u_texel_loc = GL.glGetUniformLocation(prog, "u_texel")
        u_blur_loc = GL.glGetUniformLocation(prog, "u_blur")
        u_contour_mode_loc = GL.glGetUniformLocation(prog, "u_contour_mode")
        u_contour_freq_loc = GL.glGetUniformLocation(prog, "u_contour_freq")
        u_contour_width_loc = GL.glGetUniformLocation(prog, "u_contour_width")
        # set sampler to 0 and initial uniforms
        GL.glUseProgram(prog)
        GL.glUniform1i(GL.glGetUniformLocation(prog, "tex0"), 0)
        GL.glUniform2f(u_texel_loc, 1.0/float(p.width), 1.0/float(p.height))
        blur_level = 0  # disable shader blur; we use texture-space blur instead
        GL.glUniform1i(u_blur_loc, blur_level)
        contour_mode = 0
        contour_freq = 40.0
        contour_width = 0.06
        GL.glUniform1i(u_contour_mode_loc, contour_mode)
        GL.glUniform1f(u_contour_freq_loc, contour_freq)
        GL.glUniform1f(u_contour_width_loc, contour_width)

        # Seed GPU RNG deterministically per run
        import time as _t
        rng_seed = int((_t.time_ns() & 0xFFFFFFFF))
        dla = DLACuda(p, rng_seed=rng_seed)
        paused = False
        steps_per_frame = 1
        last_title_update = 0.0
        frames = 0
        t0 = time.time()
        resize_pending = False
        pending_w, pending_h = p.width, p.height

        def on_key(win, key, sc, action, mods):
            nonlocal paused, steps_per_frame, tex_filter_linear, tex, blur_level, contour_mode, contour_freq, contour_width
            if action == glfw.PRESS:
                if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
                    glfw.set_window_should_close(win, True)
                elif key == glfw.KEY_SPACE:
                    paused = not paused
                elif key == glfw.KEY_R:
                    # Reset with new RNG and optionally new params
                    dla.reset(reseed_rng=True, randomize_params=True)
                elif key == glfw.KEY_LEFT_BRACKET:
                    steps_per_frame = max(1, steps_per_frame // 2)
                elif key == glfw.KEY_RIGHT_BRACKET:
                    steps_per_frame = min(64, steps_per_frame * 2)
                elif key == glfw.KEY_F:
                    # Toggle texture filtering between nearest and linear
                    tex_filter_linear = not tex_filter_linear
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
                    filt = GL.GL_LINEAR if tex_filter_linear else GL.GL_NEAREST
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, filt)
                    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filt)
                elif key == glfw.KEY_B:
                    # Adjust gaussian texture blur sigma. Shift+B to decrease.
                    if ((mods & glfw.MOD_SHIFT) != 0):
                        dla.blur_sigma = max(0.0, dla.blur_sigma - 0.5)
                    else:
                        dla.blur_sigma = min(10.0, dla.blur_sigma + 0.5)
                elif key == glfw.KEY_C:
                    # Cycle contour mode 0(off)->1(radial)->2(intensity)
                    contour_mode = (contour_mode + 1) % 3
                    GL.glUseProgram(prog)
                    GL.glUniform1i(u_contour_mode_loc, contour_mode)
                elif key == glfw.KEY_N:
                    contour_freq = max(1.0, contour_freq - 2.0)
                    GL.glUseProgram(prog)
                    GL.glUniform1f(u_contour_freq_loc, contour_freq)
                elif key == glfw.KEY_M:
                    contour_freq = min(200.0, contour_freq + 2.0)
                    GL.glUseProgram(prog)
                    GL.glUniform1f(u_contour_freq_loc, contour_freq)
                elif key == glfw.KEY_COMMA:
                    contour_width = max(0.0, contour_width - 0.005)
                    GL.glUseProgram(prog)
                    GL.glUniform1f(u_contour_width_loc, contour_width)
                elif key == glfw.KEY_PERIOD:
                    contour_width = min(0.2, contour_width + 0.005)
                    GL.glUseProgram(prog)
                    GL.glUniform1f(u_contour_width_loc, contour_width)

        glfw.set_key_callback(win, on_key)

        def on_fb_resize(win, w, h):
            nonlocal resize_pending, pending_w, pending_h
            # Avoid zero sizes
            pending_w = max(64, int(w))
            pending_h = max(64, int(h))
            resize_pending = True

        glfw.set_framebuffer_size_callback(win, on_fb_resize)

        while not glfw.window_should_close(win):
            # Handle dynamic resize by rebuilding sim and texture to match framebuffer
            if resize_pending:
                resize_pending = False
                # Update params and recreate sim and texture
                p.width, p.height = pending_w, pending_h
                # Recreate texture
                try:
                    GL.glDeleteTextures([tex])
                except Exception:
                    pass
                tex = create_texture(p.width, p.height)
                # Keep current filtering state
                GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
                filt = GL.GL_LINEAR if tex_filter_linear else GL.GL_NEAREST
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, filt)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filt)
                # Update shader texel size for blur sampling
                GL.glUseProgram(prog)
                GL.glUniform2f(u_texel_loc, 1.0/float(p.width), 1.0/float(p.height))
                # Recreate simulation (new RNG seed for variety)
                rng_seed = int((_t.time_ns() & 0xFFFFFFFF))
                dla = DLACuda(p, rng_seed=rng_seed)

            if not paused:
                stuck = dla.step(steps_per_frame)
                if stuck:
                    dla.order_count += stuck

            rgb = dla.to_rgb()
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, p.width, p.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, rgb)

            fb_w, fb_h = glfw.get_framebuffer_size(win)
            GL.glViewport(0, 0, int(fb_w), int(fb_h))
            GL.glClearColor(0.0, 0.0, 0.0, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            GL.glUseProgram(prog)
            # ensure blur uniform is set (in case other GL calls changed program)
            GL.glUniform1i(u_blur_loc, blur_level)
            GL.glBindVertexArray(vao)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glDrawArrays(GL.GL_TRIANGLE_FAN, 0, 4)

            glfw.swap_buffers(win)
            glfw.poll_events()

            frames += 1
            now = time.time()
            if now - last_title_update > 0.5:
                dt = now - t0
                fps = frames / dt if dt > 0 else 0.0
                glfw.set_window_title(win, f"DLA CUDA - ~{dla.order_count}/{p.num_particles} | {fps:.0f} FPS | steps {steps_per_frame} | blur σ={dla.blur_sigma:.1f}")
                last_title_update = now
    finally:
        glfw.terminate()


if __name__ == '__main__':
    main()

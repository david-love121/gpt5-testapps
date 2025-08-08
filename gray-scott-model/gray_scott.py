#!/usr/bin/env python3

# Gray-Scott Reaction-Diffusion simulation with live controls
# - Uses a 5-point Laplacian (finite difference)
# - Interactive sliders for feed rate (F) and kill rate (k)
# - Start/Pause and Reset controls
# - Adjustable diffusion coefficients and time step
#
# Usage:
#   ./gray_scott.py           # if executable
#   or
#   /home/david/repos/gpt-5-tests/gray-scott-model/.venv/bin/python gray_scott.py

import sys
import numpy as np
from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg


class GrayScottSim(QtWidgets.QWidget):
    def __init__(self, N=256, Du=0.16, Dv=0.08, F=0.035, k=0.065, dt=1.0, steps_per_frame=1, seed_size=20):
        super().__init__()

        # State
        self.N = N
        self.Du = Du
        self.Dv = Dv
        self.F = F
        self.k = k
        self.dt = dt
        self.steps_per_frame = steps_per_frame
        self.seed_size = seed_size
        self.is_running = True

        # Initialize fields
        self.U = np.ones((N, N), dtype=np.float32)
        self.V = np.zeros((N, N), dtype=np.float32)
        self._seed()

        # UI
        self._build_ui()

        # Timer for updates
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._on_timer)
        self.timer.start(0)  # run as fast as possible but yield to UI

    def _build_ui(self):
        self.setWindowTitle("Gray-Scott Reaction-Diffusion (PyQtGraph)")

        layout = QtWidgets.QHBoxLayout(self)

        # Plot area
        self.view = pg.GraphicsLayoutWidget()
        self.plot = self.view.addPlot()
        self.plot.setAspectLocked(True)
        self.img_item = pg.ImageItem()
        self.plot.addItem(self.img_item)
        self.plot.hideAxis('bottom')
        self.plot.hideAxis('left')

        # Color map
        cmap = pg.colormap.get('viridis')
        self.img_item.setLookupTable(cmap.getLookupTable())
        self.img_item.setLevels((0.0, 1.0))

        # Controls
        controls = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(controls)

        # Feed rate F
        self.slider_F = QtWidgets.QDoubleSpinBox()
        self.slider_F.setRange(0.0, 0.1)
        self.slider_F.setSingleStep(0.001)
        self.slider_F.setDecimals(4)
        self.slider_F.setValue(self.F)
        self.slider_F.valueChanged.connect(self._on_F_changed)
        form.addRow("F (feed)", self.slider_F)

        # Kill rate k
        self.slider_k = QtWidgets.QDoubleSpinBox()
        self.slider_k.setRange(0.0, 0.1)
        self.slider_k.setSingleStep(0.001)
        self.slider_k.setDecimals(4)
        self.slider_k.setValue(self.k)
        self.slider_k.valueChanged.connect(self._on_k_changed)
        form.addRow("k (kill)", self.slider_k)

        # Du, Dv
        self.spin_Du = QtWidgets.QDoubleSpinBox()
        self.spin_Du.setRange(0.0, 1.0)
        self.spin_Du.setSingleStep(0.01)
        self.spin_Du.setDecimals(4)
        self.spin_Du.setValue(self.Du)
        self.spin_Du.valueChanged.connect(lambda v: setattr(self, 'Du', float(v)))
        form.addRow("Du", self.spin_Du)

        self.spin_Dv = QtWidgets.QDoubleSpinBox()
        self.spin_Dv.setRange(0.0, 1.0)
        self.spin_Dv.setSingleStep(0.01)
        self.spin_Dv.setDecimals(4)
        self.spin_Dv.setValue(self.Dv)
        self.spin_Dv.valueChanged.connect(lambda v: setattr(self, 'Dv', float(v)))
        form.addRow("Dv", self.spin_Dv)

        # dt
        self.spin_dt = QtWidgets.QDoubleSpinBox()
        self.spin_dt.setRange(0.0, 5.0)
        self.spin_dt.setSingleStep(0.05)
        self.spin_dt.setDecimals(3)
        self.spin_dt.setValue(self.dt)
        self.spin_dt.valueChanged.connect(lambda v: setattr(self, 'dt', float(v)))
        form.addRow("dt", self.spin_dt)

        # Steps per frame
        self.spin_spf = QtWidgets.QSpinBox()
        self.spin_spf.setRange(1, 50)
        self.spin_spf.setValue(self.steps_per_frame)
        self.spin_spf.valueChanged.connect(lambda v: setattr(self, 'steps_per_frame', int(v)))
        form.addRow("Steps/frame", self.spin_spf)

        # Seed size
        self.spin_seed = QtWidgets.QSpinBox()
        self.spin_seed.setRange(2, self.N // 2)
        self.spin_seed.setValue(self.seed_size)
        self.spin_seed.valueChanged.connect(lambda v: setattr(self, 'seed_size', int(v)))
        form.addRow("Seed size", self.spin_seed)

        # Buttons
        self.btn_toggle = QtWidgets.QPushButton("Pause")
        self.btn_toggle.clicked.connect(self._toggle_running)
        form.addRow(self.btn_toggle)

        self.btn_reset = QtWidgets.QPushButton("Reset & Reseed")
        self.btn_reset.clicked.connect(self._reset)
        form.addRow(self.btn_reset)

        layout.addWidget(self.view, stretch=1)
        layout.addWidget(controls)

        # Initial render
        self._update_image()

    def _on_F_changed(self, v):
        self.F = float(v)

    def _on_k_changed(self, v):
        self.k = float(v)

    def _toggle_running(self):
        self.is_running = not self.is_running
        self.btn_toggle.setText("Pause" if self.is_running else "Start")

    def _reset(self):
        self.U.fill(1.0)
        self.V.fill(0.0)
        self._seed()

    def _seed(self):
        # Seed a square in the center with higher V and lower U
        s = self.seed_size
        c = self.N // 2
        r0, r1 = c - s // 2, c + s // 2
        self.U[r0:r1, r0:r1] = 0.50
        self.V[r0:r1, r0:r1] = 0.25
        # Plus some random noise to break symmetry
        self.U += (np.random.rand(self.N, self.N).astype(np.float32) - 0.5) * 0.02
        self.V += (np.random.rand(self.N, self.N).astype(np.float32) - 0.5) * 0.02
        np.clip(self.U, 0.0, 1.0, out=self.U)
        np.clip(self.V, 0.0, 1.0, out=self.V)

    def _laplacian(self, X):
        # 5-point Laplacian with Neumann (zero-flux) boundary via edge padding
        # We implement via roll with wrap disabled by clamping edges.
        # To achieve Neumann, we mirror the edge values.
        Xp = X
        # neighbors
        up = np.vstack([Xp[0:1, :], Xp[:-1, :]])
        down = np.vstack([Xp[1:, :], Xp[-1:, :]])
        left = np.hstack([Xp[:, 0:1], Xp[:, :-1]])
        right = np.hstack([Xp[:, 1:], Xp[:, -1:]])
        lap = up + down + left + right - 4.0 * Xp
        return lap

    def step(self):
        # Gray-Scott update (explicit Euler)
        U, V = self.U, self.V
        Du, Dv, F, k, dt = self.Du, self.Dv, self.F, self.k, self.dt

        lapU = self._laplacian(U)
        lapV = self._laplacian(V)

        UVV = U * V * V
        dU = Du * lapU - UVV + F * (1.0 - U)
        dV = Dv * lapV + UVV - (F + k) * V

        U += dU * dt
        V += dV * dt

        # Keep values bounded
        np.clip(U, 0.0, 1.0, out=U)
        np.clip(V, 0.0, 1.0, out=V)

    def _on_timer(self):
        if self.is_running:
            for _ in range(self.steps_per_frame):
                self.step()
        self._update_image()

    def _update_image(self):
        # Visualize V field, which shows patterns well
        self.img_item.setImage(self.V, autoLevels=False)


def main():
    app = QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=True)

    # Defaults tuned for common interesting patterns
    sim = GrayScottSim(N=256, Du=0.16, Dv=0.08, F=0.035, k=0.065, dt=1.0, steps_per_frame=1)
    sim.resize(1000, 700)
    sim.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()


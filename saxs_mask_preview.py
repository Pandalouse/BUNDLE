"""Azimuthal-integration preview for the Make Mask editor."""

import numpy as np
from silx.gui import qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure


def integrate_frame(data, mask, poni, settings):
    import pyFAI

    if not poni.is_file():
        raise FileNotFoundError(f"Cannot find PONI file: {poni}")
    ai = pyFAI.load(str(poni))
    if not ai.wavelength or not ai.detector.pixel1 or not ai.detector.pixel2:
        raise ValueError("The PONI file needs a wavelength and detector pixel sizes for I(q).")
    if ai.detector.shape is not None and tuple(ai.detector.shape) != data.shape:
        raise ValueError(f"PONI detector shape {ai.detector.shape} differs from frame shape {data.shape}.")
    excluded = (mask != 0) | ~np.isfinite(data)
    if ai.detector.mask is not None:
        excluded |= ai.detector.mask != 0
    result = ai.integrate1d_ng(data, npt=settings["points"], unit="q_A^-1",
                               radial_range=settings["q"], azimuth_range=settings["azimuth"],
                               mask=excluded, correctSolidAngle=True, method=("full", "histogram", "cython"))
    valid = result.count > 0
    return result.radial[valid], result.intensity[valid]


class AveragePanel(qt.QWidget):
    def __init__(self):
        super().__init__()
        self.current = None
        self.fixed = []
        self.targets = {}
        layout = qt.QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        bar = qt.QHBoxLayout()
        self.scale = qt.QComboBox()
        self.scale.addItems(["I(q)", "Log I vs q", "Log I vs log q", "I(q) × q²"])
        bar.addWidget(self.scale)
        for text, fn in (("Fix pattern", self.pin), ("Clear fixed", self.clear_fixed),
                         ("Autoscale", lambda: self.draw(False))):
            button = qt.QPushButton(text)
            button.clicked.connect(fn)
            bar.addWidget(button)
        self.note = qt.QLabel()
        bar.addWidget(self.note)
        bar.addStretch()
        layout.addLayout(bar)
        self.figure = Figure(figsize=(5, 2), constrained_layout=True)
        self.ax = self.figure.add_subplot()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(180, 112)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        self.canvas.mpl_connect("pick_event", self.pick)
        self.scale.currentIndexChanged.connect(lambda _: self.draw(False))

    def pin(self):
        if self.current:
            self.fixed.append(dict(self.current, label=f"{self.current['label']} (fixed)", visible=True))
            self.draw()

    def clear_fixed(self):
        self.fixed.clear()
        self.draw(False)

    def pick(self, event):
        if event.artist in self.targets:
            curve, line, handles = self.targets[event.artist]
            curve["visible"] = not curve["visible"]
            line.set_visible(curve["visible"])
            for handle in handles:
                handle.set_alpha(1 if curve["visible"] else 0.35)
            self.canvas.draw_idle()

    def draw(self, keep=True):
        limits = (self.ax.get_xlim(), self.ax.get_ylim()) if keep and self.ax.lines else None
        self.ax.clear()
        self.targets.clear()
        mode = self.scale.currentIndex()
        curves = self.fixed + ([self.current] if self.current else [])
        lines = []
        for curve in curves:
            q, y = np.asarray(curve["q"]), np.asarray(curve["i"])
            line, = self.ax.plot(q, y*q*q if mode == 3 else y, label=curve["label"])
            lines.append(line)
        self.ax.set(xlabel="q (Å⁻¹)", ylabel="I(q) × q²" if mode == 3 else "I(q)")
        if mode in (1, 2):
            self.ax.set_yscale("log", nonpositive="mask")
        if mode == 2:
            self.ax.set_xscale("log", nonpositive="mask")
        if lines:
            legend = self.ax.legend(fontsize=8)
            for curve, line, text, key in zip(curves, lines, legend.get_texts(), legend.get_lines()):
                line.set_visible(curve["visible"])
                for handle in (text, key):
                    handle.set_picker(5)
                    handle.set_alpha(1 if curve["visible"] else 0.35)
                    self.targets[handle] = curve, line, (text, key)
        if limits:
            self.ax.set_xlim(*limits[0])
            self.ax.set_ylim(*limits[1])
        self.canvas.draw_idle()

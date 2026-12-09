# saxs_map_viewer.py
# ------------------------------------------------------------
# 2D map viewer for the BUNDLE outputs.
#
# Input (OUT folder):
#   OUT/Combined/c_<KIND>_<name>.csv     q | frame1 | frame2 ...  (column names = EDF stems)
#   OUT/Normalized/n_<KIND>_<name>.csv   row0 = [0, T...], col0 = q, body = intensity (no header)
#                                        (row0 is absent when the headers had no Tlinkam)
#   OUT/Headers/h_<name>.csv             file | Monitor | Photo | Tlinkam | epoch ...
#   OUT/Headers/tprog_<name>.txt         optional frame -> temperature table written by this viewer
#
# Features:
#   - map: y = q, x = temperature / time / frame, colour = I, log10(I) or I*q^2
#   - temperature axis: true (linear) axis when T is monotonic in the selection,
#     otherwise one column per frame with temperature tick labels (non-linear axis)
#   - temperature from a header column (Tlinkam, ...) or from a frame/temperature table
#     (interpolated); without any temperature the Temperature x-axis is disabled
#   - bottom plot: any per-frame quantity vs any other (T, time, Photo, Monitor, ...);
#     with Frame/Time as x: heating / cooling / isothermal segments, click a segment
#     to select it, drag the red boundaries
#   - q range, contrast (min/max or percentile auto), colormaps (incl. parula-like)
#   - SAXS, WAXS or both stacked
#   - constant baseline subtraction picked on a frame (toolbar button)
#   - save map / profile images (toolbar), export the shown matrix as CSV
#
# Run:
#   python3 saxs_map_viewer.py [OUT_folder]
# ------------------------------------------------------------

from __future__ import annotations

from copy import deepcopy
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.image import NonUniformImage
from matplotlib.ticker import FuncFormatter, Locator, MaxNLocator, MultipleLocator
from matplotlib.transforms import Bbox

import tkinter as tk
from tkinter import ttk, filedialog, messagebox


# ============================================================
# Colormaps
# ============================================================

# Approximation of MATLAB's parula (sampled anchor colours)
_PARULA_ANCHORS = [
    (0.2422, 0.1504, 0.6603),
    (0.2810, 0.3228, 0.9579),
    (0.1786, 0.5289, 0.9682),
    (0.0689, 0.6948, 0.8394),
    (0.2161, 0.7843, 0.5923),
    (0.6720, 0.7793, 0.2227),
    (0.9970, 0.7659, 0.2199),
    (0.9769, 0.9839, 0.0805),
]
PARULA = LinearSegmentedColormap.from_list("parula", _PARULA_ANCHORS, N=256)

COLORMAP_CHOICES = {
    "viridis (default)": "viridis",
    "parula (MATLAB-like)": "parula",
    "jet": "jet",
    "turbo": "turbo",
    "plasma": "plasma",
    "inferno": "inferno",
    "magma": "magma",
    "cividis": "cividis",
    "black-white (gray)": "gray",
    "white-black (gray_r)": "gray_r",
    "hot": "hot",
    "coolwarm": "coolwarm",
    "RdBu_r": "RdBu_r",
    "Spectral_r": "Spectral_r",
    "cubehelix": "cubehelix",
    "nipy_spectral": "nipy_spectral",
}


def get_cmap(label: str, reverse: bool):
    name = COLORMAP_CHOICES.get(label, "viridis")
    cmap = PARULA if name == "parula" else colormaps[name]
    if reverse:
        cmap = cmap.reversed()
    cmap = cmap.copy()
    cmap.set_bad((1, 1, 1, 0))
    return cmap


def format_temperature(value: float) -> str:
    return f"{value or 0:.5g}"


class ExportIntervalLocator(MultipleLocator):
    def __init__(self, interval, axis_name):
        super().__init__(interval)
        self.interval = interval
        self.axis_name = axis_name

    def tick_values(self, vmin, vmax):
        if abs(vmax - vmin) > 200 * self.interval:
            raise ValueError(f"Increase the {self.axis_name} tick interval to show at most 200 ticks.")
        return super().tick_values(vmin, vmax)


class TemperatureLocator(Locator):
    """Place round temperature ticks on either a temperature or a frame axis."""

    def __init__(self, borders, samples):
        self.borders = np.unique(borders) if borders is not None else np.empty(0)
        self.samples = samples
        self.interval_locator = None
        self._labels = {}

    def _round_ticks(self, low, high, slots):
        span = high - low
        if span == 0:
            return np.array([low])
        locator = self.interval_locator
        if locator is None:
            if span >= 4:
                slots = min(slots, int(span / 2))
            locator = MaxNLocator(nbins=slots, steps=[1, 2, 5, 10], min_n_ticks=1)
        ticks = locator.tick_values(low, high)
        return ticks[(ticks >= low) & (ticks <= high)]

    def _temperature_at(self, x):
        if self.samples is None:
            return x
        frames, temperatures = self.samples
        return np.interp(x, frames, temperatures, left=np.nan, right=np.nan)

    def _frame_ticks(self, low, high, slots):
        frames, _ = self.samples
        low, high = max(low, frames[0]), min(high, frames[-1])
        if low > high:
            return []
        x = np.unique(np.r_[low, frames[(frames > low) & (frames < high)], high])
        t = self._temperature_at(x)
        finite = np.isfinite(t)
        available = t[finite]
        if not available.size:
            return []
        ticks = []
        before, after = t[:-1], t[1:]
        widths = np.diff(x)
        adjacent = finite[:-1] & finite[1:]
        for value in self._round_ticks(available.min(), available.max(), slots):
            exact = t == value
            # A constant stretch needs only one tick at that temperature.
            ticks.extend((pos, value) for pos in x[exact & ~np.r_[False, exact[:-1]]])
            crossing = adjacent & (((before < value) & (value < after)) | ((after < value) & (value < before)))
            fraction = (value - before[crossing]) / (after[crossing] - before[crossing])
            positions = x[:-1][crossing] + fraction * widths[crossing]
            ticks.extend((pos, value) for pos in positions)
        if not ticks:
            i = np.flatnonzero(finite)[available.size // 2]
            ticks.append((x[i], t[i]))
        return ticks

    def __call__(self):
        low, high = sorted(self.axis.get_view_interval())
        capacity = max(2, self.axis.get_tick_space())
        slots = min(capacity, 14)
        visible = self.borders[(self.borders >= low) & (self.borders <= high)]
        self._labels = {pos: format_temperature(self._temperature_at(pos)) for pos in visible}
        if self.samples is None:
            candidates = [(value, value) for value in self._round_ticks(low, high, slots)]
        else:
            candidates = sorted(self._frame_ticks(low, high, slots))
        spacing = 0.8 * (high - low) / capacity
        neighbors = self._labels if self.interval_locator is None else visible
        for pos, value in candidates:
            if all(abs(pos - other) >= spacing for other in neighbors):
                self._labels[pos] = f"{value or 0:.12g}"

        # Small fluctuations can cross the same tick more than once. Keep the
        # border label when successive ticks would have identical labels.
        previous = None
        for pos in sorted(self._labels):
            if previous is not None and self._labels[previous] == self._labels[pos]:
                if pos not in visible:
                    del self._labels[pos]
                    continue
                if previous not in visible:
                    del self._labels[previous]
            previous = pos
        return np.array(sorted(self._labels))

    def format_tick(self, x, _pos):
        if x in self._labels:
            return self._labels[x]
        temperature = self._temperature_at(x)
        return format_temperature(temperature) if np.isfinite(temperature) else ""


# ============================================================
# Data loading
# ============================================================

def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(name))]


def fit_to_screen(win, width: int, height: int, frac: float = 0.88):
    """Size a window to (width, height) but never larger than the screen, and centre it."""
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    w = min(width, int(sw * frac))
    h = min(height, int(sh * frac) - 40)  # leave room for the taskbar / panel
    win.geometry(f"{w}x{h}+{max((sw - w) // 2, 0)}+{max((sh - h) // 2 - 20, 0)}")


class ScrollableFrame(ttk.Frame):
    """Vertically scrollable container; put widgets into `.inner`."""

    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        bg = ttk.Style(self).lookup("TFrame", "background") or None
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, background=bg)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, padding=6)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.vbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner.bind("<Configure>", self._inner_configured)
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _inner_configured(self, _e=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"), width=self.inner.winfo_reqwidth())

    def _bind_wheel(self, _e=None):
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)
        self.canvas.bind_all("<Button-4>", self._on_wheel)
        self.canvas.bind_all("<Button-5>", self._on_wheel)

    def _unbind_wheel(self, _e=None):
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.unbind_all(seq)

    def _on_wheel(self, e):
        if self.inner.winfo_reqheight() <= self.canvas.winfo_height():
            return
        if getattr(e, "num", None) == 4:
            step = -1
        elif getattr(e, "num", None) == 5:
            step = 1
        else:
            step = -1 if e.delta > 0 else 1
        self.canvas.yview_scroll(step, "units")


@dataclass
class Series:
    source: str            # "Combined" or "Normalized"
    kind: str              # "SAXS" / "WAXS"
    name: str
    path: Path
    q: np.ndarray          # (n_q,)
    I: np.ndarray          # (n_q, n_frames)
    frame_names: list[str]
    meta: pd.DataFrame     # n_frames rows, numeric columns from the header file
    embedded_T: Optional[np.ndarray] = None
    notes: list[str] = field(default_factory=list)

    @property
    def n_frames(self) -> int:
        return self.I.shape[1]


def _detect_sep(path: Path) -> str:
    with open(path, "r", encoding="latin1") as fh:
        first = fh.readline()
    return ";" if first.count(";") > first.count(",") else ","


def read_combined(path: Path):
    df = pd.read_csv(path, sep=_detect_sep(path), encoding="latin1")
    q = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(float)
    I = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    names = [str(c) for c in df.columns[1:]]
    return q, I, names


def read_normalized(path: Path):
    """Return (q, I, T or None). Files without temperatures have no [0, T...] first row."""
    arr = pd.read_csv(path, header=None, sep=_detect_sep(path)).to_numpy(float)
    if arr.shape[0] > 1 and arr[0, 0] == 0:  # q is never exactly 0 -> this is the temperature row
        return arr[1:, 0], arr[1:, 1:], arr[0, 1:]
    return arr[:, 0], arr[:, 1:], None


_TIME_FORMATS = ("%a %b %d %H:%M:%S %Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S")


def _parse_time_strings(col: pd.Series) -> pd.Series:
    def one(s):
        s = str(s).strip()
        for fmt in _TIME_FORMATS:
            try:
                return datetime.strptime(s, fmt).timestamp()
            except ValueError:
                pass
        return np.nan
    return col.map(one)


def numeric_meta(hdr: pd.DataFrame) -> pd.DataFrame:
    """Convert header table columns to numbers; parse the 'time' string column to epoch seconds."""
    out = pd.DataFrame(index=hdr.index)
    for c in hdr.columns:
        if c == "file":
            continue
        vals = pd.to_numeric(hdr[c], errors="coerce")
        if vals.notna().any():
            out[c] = vals
        elif c.lower() == "time":
            parsed = _parse_time_strings(hdr[c])
            if parsed.notna().any():
                out[c] = parsed
    return out


def load_header_meta(hdr_path: Path, frame_names: Optional[list[str]], n_frames: int) -> tuple[pd.DataFrame, list[str]]:
    """
    Return (meta, notes): one row per frame.
    Combined files carry the frame names -> rows are matched by file stem.
    Normalized files do not -> header rows are naturally sorted and matched by position.
    """
    notes: list[str] = []
    empty = pd.DataFrame(index=range(n_frames))
    if not hdr_path.exists():
        notes.append(f"No header file {hdr_path.name}: temperature/time unavailable.")
        return empty, notes
    try:
        hdr = pd.read_csv(hdr_path, sep=_detect_sep(hdr_path), encoding="latin1")
    except Exception as e:
        notes.append(f"Header file unreadable: {e}")
        return empty, notes
    if "file" not in hdr.columns:
        hdr.insert(0, "file", [f"row{i}" for i in range(len(hdr))])

    hdr = hdr.copy()
    hdr["_stem"] = hdr["file"].map(lambda s: Path(str(s)).stem)

    if frame_names is not None:
        hdr = hdr.drop_duplicates("_stem").set_index("_stem")
        matched = hdr.reindex(frame_names)
        n_missing = int(matched["file"].isna().sum())
        if n_missing:
            notes.append(f"{n_missing} frame(s) have no header row.")
        meta = numeric_meta(matched.reset_index(drop=True))
    else:
        hdr = hdr.iloc[sorted(range(len(hdr)), key=lambda i: natural_key(hdr["file"].iloc[i]))].reset_index(drop=True)
        if len(hdr) != n_frames:
            notes.append(f"Header rows ({len(hdr)}) != frames ({n_frames}); matched by position.")
        hdr = hdr.reindex(range(n_frames))
        meta = numeric_meta(hdr)
    meta.index = range(n_frames)
    return meta, notes


def load_series(out_dir: Path, source: str, kind: str, name: str) -> Optional[Series]:
    prefix = "c" if source == "Combined" else "n"
    path = out_dir / source / f"{prefix}_{kind}_{name}.csv"
    if not path.exists():
        return None
    hdr_path = out_dir / "Headers" / f"h_{name}.csv"
    if source == "Combined":
        q, I, names = read_combined(path)
        meta, notes = load_header_meta(hdr_path, names, I.shape[1])
        emb = None
    else:
        q, I, emb = read_normalized(path)
        names = [f"frame{i}" for i in range(I.shape[1])]
        meta, notes = load_header_meta(hdr_path, None, I.shape[1])

    good = np.isfinite(q)
    q, I = q[good], I[good, :]
    order = np.argsort(q)
    return Series(source, kind, name, path, q[order], I[order, :], names, meta, emb, notes)


def list_series_names(out_dir: Path, source: str, kinds: list[str]) -> list[tuple[str, list[str]]]:
    """Return [(name, [kinds available])] sorted naturally."""
    prefix = "c" if source == "Combined" else "n"
    found: dict[str, list[str]] = {}
    for kind in kinds:
        pre = f"{prefix}_{kind}_"
        for p in (out_dir / source).glob(f"{pre}*.csv"):
            found.setdefault(p.stem[len(pre):], []).append(kind)
    return sorted(found.items(), key=lambda kv: natural_key(kv[0]))


# ============================================================
# Segment detection
# ============================================================

def detect_segments(T: np.ndarray, tol: float, min_len: int) -> list[tuple[int, int, str]]:
    """
    Split a temperature profile into heating / cooling / isothermal segments.
    tol: |dT| per frame below which a frame counts as isothermal.
    Returns [(start_frame, end_frame_inclusive, label)].
    """
    n = len(T)
    if n == 0:
        return []
    Tf = pd.Series(T, dtype=float).interpolate(limit_direction="both").to_numpy()
    if n < 3 or not np.isfinite(Tf).any():
        return [(0, n - 1, "isothermal")]
    Ts = pd.Series(Tf).rolling(5, center=True, min_periods=1).median().to_numpy()
    d = np.gradient(Ts)
    lab = np.where(d > tol, 1, np.where(d < -tol, -1, 0))

    runs: list[list[int]] = []  # [start, end, label]
    for i, l in enumerate(lab):
        if runs and runs[-1][2] == l:
            runs[-1][1] = i
        else:
            runs.append([i, i, int(l)])

    # absorb short runs into the neighbour, then merge equal neighbours
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for k, r in enumerate(runs):
            if r[1] - r[0] + 1 < min_len:
                if k > 0:
                    runs[k - 1][1] = r[1]
                else:
                    runs[k + 1][0] = r[0]
                del runs[k]
                changed = True
                break
        merged: list[list[int]] = []
        for r in runs:
            if merged and merged[-1][2] == r[2]:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        runs = merged

    names = {1: "heating", -1: "cooling", 0: "isothermal"}
    return [(a, b, names[l]) for a, b, l in runs]


SEG_COLORS = {"heating": "#d62728", "cooling": "#1f77b4", "isothermal": "#7f7f7f"}


# ============================================================
# Temperature table (manual temperature program)
# ============================================================

T_TABLE = "T from table"
T_EMBEDDED = "(embedded row 0)"
T_NONE = "(none)"
NONE_CHOICE = "(none)"


def parse_temperature_table(text: str) -> np.ndarray:
    """
    Parse lines 'frame temperature' (separated by spaces, tabs, ',' or ';').
    Blank lines, '#' comments and a non-numeric header line are ignored.
    Returns an array (k, 2) sorted by frame.
    """
    rows: list[tuple[float, float]] = []
    for ln, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p for p in re.split(r"[,;\s]+", line) if p]
        try:
            if len(parts) != 2:
                raise ValueError
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            if not rows:  # tolerate one header line such as "frame T"
                continue
            raise ValueError(f"Line {ln}: expected 'frame temperature', got: {raw.strip()!r}")
    if not rows:
        raise ValueError("The table is empty. Give at least one line 'frame temperature'.")
    arr = np.array(rows, dtype=float)
    arr = arr[np.argsort(arr[:, 0], kind="stable")]
    dup = arr[1:, 0][np.diff(arr[:, 0]) == 0]
    if dup.size:
        raise ValueError(f"Frame {int(dup[0])} is given twice.")
    if np.any(arr[:, 0] < 0):
        raise ValueError("Frames start at 0; negative frames are not allowed.")
    return arr


def table_temperature(tab: np.ndarray, n_frames: int, extrapolate: str = "hold") -> np.ndarray:
    """
    Temperature for every frame 0..n-1: linear interpolation between the table points.
    Outside the table: 'hold' keeps the first/last temperature, 'linear' extends the first/last ramp.
    """
    f = np.arange(n_frames, dtype=float)
    T = np.interp(f, tab[:, 0], tab[:, 1])
    if extrapolate == "linear" and len(tab) >= 2:
        lo = f < tab[0, 0]
        hi = f > tab[-1, 0]
        s0 = (tab[1, 1] - tab[0, 1]) / (tab[1, 0] - tab[0, 0])
        s1 = (tab[-1, 1] - tab[-2, 1]) / (tab[-1, 0] - tab[-2, 0])
        T[lo] = tab[0, 1] + s0 * (f[lo] - tab[0, 0])
        T[hi] = tab[-1, 1] + s1 * (f[hi] - tab[-1, 0])
    return T


def format_temperature_table(tab: np.ndarray) -> str:
    return "\n".join(f"{int(f) if float(f).is_integer() else f:g}\t{T:g}" for f, T in tab)


def table_file(out_dir: Path, name: str) -> Path:
    return out_dir / "Headers" / f"tprog_{name}.txt"


class TemperatureTableWindow(tk.Toplevel):
    """Edit the frame -> temperature table of the current sample."""

    def __init__(self, viewer: "MapViewer"):
        super().__init__(viewer)
        self.viewer = viewer
        s = viewer.series[0]
        self.name = s.name
        self.n_frames = min(x.n_frames for x in viewer.series)
        self.title(f"Temperature table: {self.name}")
        fit_to_screen(self, 520, 600, frac=0.8)

        ttk.Label(
            self,
            text=(
                "One line per point: frame (0 = first frame) and temperature in °C.\n"
                "Temperatures between the points are interpolated linearly, e.g.\n"
                "   0 25\n   210 200\n   215 200\n   285 30\n"
                f"This sample has {self.n_frames} frames (0 - {self.n_frames - 1})."
            ),
            justify="left",
        ).pack(anchor="w", padx=8, pady=6)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=8)
        self.text = tk.Text(body, width=30, height=14, font="TkFixedFont", undo=True)
        sy = ttk.Scrollbar(body, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=sy.set)
        self.text.pack(side="left", fill="both", expand=True)
        sy.pack(side="right", fill="y")

        tab = viewer.manual_tables.get(self.name)
        self.text.insert("1.0", format_temperature_table(tab) if tab is not None else "0\t25\n")

        opt = ttk.Frame(self)
        opt.pack(fill="x", padx=8, pady=6)
        ttk.Label(opt, text="Before the first / after the last point:").pack(side="left")
        self.extrap_var = tk.StringVar(value=viewer.manual_extrap.get(self.name, "hold"))
        ttk.Radiobutton(opt, text="hold temperature", value="hold", variable=self.extrap_var).pack(side="left", padx=4)
        ttk.Radiobutton(opt, text="extend the ramp", value="linear", variable=self.extrap_var).pack(side="left")

        b1 = ttk.Frame(self)
        b1.pack(fill="x", padx=8, pady=2)
        ttk.Button(b1, text="Fill from detected segments", command=self._from_segments).pack(side="left")
        ttk.Button(b1, text="Load...", command=self._load).pack(side="left", padx=4)
        ttk.Button(b1, text="Save as...", command=self._save_as).pack(side="left")

        b2 = ttk.Frame(self)
        b2.pack(fill="x", padx=8, pady=8)
        ttk.Button(b2, text="Apply (use as temperature)", command=self._apply).pack(side="left")
        ttk.Button(b2, text="Remove table", command=self._remove).pack(side="left", padx=6)
        ttk.Button(b2, text="Close", command=self.destroy).pack(side="right")

        self.status = tk.StringVar(value=f"Applied tables are saved as Headers/tprog_{self.name}.txt")
        ttk.Label(self, textvariable=self.status, foreground="gray30", wraplength=480).pack(anchor="w", padx=8, pady=(0, 8))

    def _from_segments(self):
        """Start from the segment boundaries of the currently selected temperature column."""
        s = self.viewer.series[0]
        T = self.viewer.temperature_of(s)
        if T is None or not self.viewer.segments:
            messagebox.showinfo("Temperature table", "No temperature is available to detect segments from.", parent=self)
            return
        pts = {}
        for a, b, _ in self.viewer.segments:
            for f in (a, b):
                if np.isfinite(T[f]):
                    pts[f] = round(float(T[f]), 1)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", "\n".join(f"{f}\t{T:g}" for f, T in sorted(pts.items())) + "\n")

    def _parse(self) -> Optional[np.ndarray]:
        try:
            tab = parse_temperature_table(self.text.get("1.0", "end"))
        except ValueError as e:
            messagebox.showerror("Temperature table", str(e), parent=self)
            return None
        if tab[-1, 0] > self.n_frames - 1:
            self.status.set(f"Note: points after the last frame ({self.n_frames - 1}) only shape the interpolation.")
        return tab

    def _apply(self):
        tab = self._parse()
        if tab is not None:
            self.viewer.set_manual_table(self.name, tab, self.extrap_var.get())
            self.status.set(f"Applied {len(tab)} points; saved as Headers/tprog_{self.name}.txt")

    def _remove(self):
        self.viewer.remove_manual_table(self.name)
        self.status.set("Table removed.")

    def _load(self):
        p = filedialog.askopenfilename(parent=self, title="Load temperature table",
                                       filetypes=[("Text", "*.txt *.dat *.csv"), ("All", "*.*")])
        if p:
            self.text.delete("1.0", "end")
            self.text.insert("1.0", Path(p).read_text(encoding="utf-8", errors="replace"))

    def _save_as(self):
        tab = self._parse()
        if tab is None:
            return
        p = filedialog.asksaveasfilename(parent=self, title="Save temperature table", defaultextension=".txt",
                                         initialfile=f"tprog_{self.name}.txt", filetypes=[("Text", "*.txt")])
        if p:
            Path(p).write_text("# frame\tT(C)\n" + format_temperature_table(tab) + "\n", encoding="utf-8")


# ============================================================
# Baseline window
# ============================================================

class BaselineWindow(tk.Toplevel):
    """
    Pick a frame (spinbox, slider or click on the main map), look at I(q),
    set a constant baseline (type it, click/drag the line, or estimate from a q-window)
    and apply it to the current series or to every series of this detector.
    """

    def __init__(self, viewer: "MapViewer"):
        super().__init__(viewer)
        self.viewer = viewer
        self.title("Constant baseline subtraction")
        fit_to_screen(self, 900, 680, frac=0.8)
        self._dragging = False

        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")

        ttk.Label(top, text="Series:").grid(row=0, column=0, sticky="w")
        self.series_var = tk.StringVar()
        self.series_box = ttk.Combobox(top, textvariable=self.series_var, state="readonly", width=40)
        self.series_box.grid(row=0, column=1, columnspan=3, sticky="w", padx=4)
        self.series_box.bind("<<ComboboxSelected>>", lambda e: self._series_changed())

        ttk.Label(top, text="Frame:").grid(row=1, column=0, sticky="w")
        self.frame_var = tk.IntVar(value=0)
        self.frame_spin = ttk.Spinbox(top, from_=0, to=0, textvariable=self.frame_var, width=8, command=self._plot)
        self.frame_spin.grid(row=1, column=1, sticky="w", padx=4)
        self.frame_spin.bind("<Return>", lambda e: self._plot())
        self.frame_scale = ttk.Scale(top, from_=0, to=0, orient="horizontal", command=self._scale_moved)
        self.frame_scale.grid(row=1, column=2, sticky="we", padx=4)
        self.frame_info = ttk.Label(top, text="", width=40)
        self.frame_info.grid(row=1, column=3, sticky="w")
        ttk.Label(top, text="Tip: click on the main map to choose a frame.", foreground="gray40").grid(
            row=2, column=0, columnspan=4, sticky="w"
        )
        top.columnconfigure(2, weight=1)

        self.fig = Figure(figsize=(5, 2.5), dpi=100, layout="constrained")
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        tb = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        tb.update()
        tb.pack(side="top", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = tb
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)

        ctl = ttk.Frame(self, padding=6)
        ctl.pack(fill="x")
        self.logy_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctl, text="log y", variable=self.logy_var, command=self._plot).grid(row=0, column=0, sticky="w")
        ttk.Label(ctl, text="Baseline:").grid(row=0, column=1, sticky="e", padx=(12, 2))
        self.base_var = tk.StringVar(value="0")
        e = ttk.Entry(ctl, textvariable=self.base_var, width=14)
        e.grid(row=0, column=2, sticky="w")
        e.bind("<Return>", lambda ev: self._plot())
        ttk.Label(ctl, text="(click / drag on the plot to set it)", foreground="gray40").grid(row=0, column=3, sticky="w", padx=4)

        ttk.Label(ctl, text="Estimate from q-window:").grid(row=1, column=0, sticky="w", pady=4)
        self.qa_var = tk.StringVar()
        self.qb_var = tk.StringVar()
        ttk.Entry(ctl, textvariable=self.qa_var, width=10).grid(row=1, column=1, sticky="e")
        ttk.Entry(ctl, textvariable=self.qb_var, width=10).grid(row=1, column=2, sticky="w")
        self.est_var = tk.StringVar(value="mean")
        ttk.Combobox(ctl, textvariable=self.est_var, values=["mean", "median", "min"], width=8, state="readonly").grid(
            row=1, column=3, sticky="w", padx=4
        )
        ttk.Button(ctl, text="Estimate", command=self._estimate).grid(row=1, column=4, padx=4)

        self.scope_var = tk.StringVar(value="kind")
        ttk.Radiobutton(ctl, text="Apply to this series only", value="series", variable=self.scope_var).grid(
            row=2, column=0, columnspan=2, sticky="w"
        )
        ttk.Radiobutton(
            ctl, text="Apply to all series of this detector (also those opened later)", value="kind", variable=self.scope_var
        ).grid(row=2, column=2, columnspan=3, sticky="w")

        btn = ttk.Frame(self, padding=6)
        btn.pack(fill="x")
        ttk.Button(btn, text="Apply", command=self._apply).pack(side="left")
        ttk.Button(btn, text="Remove baseline", command=self._remove).pack(side="left", padx=6)
        ttk.Button(btn, text="Save corrected data...", command=self._save_corrected).pack(side="left", padx=6)
        ttk.Button(btn, text="Close", command=self.destroy).pack(side="right")

        self.refresh_series()

    # ---------- state ----------
    def refresh_series(self):
        labels = [f"{s.kind}: {s.name} ({s.source})" for s in self.viewer.series]
        self.series_box["values"] = labels
        if labels and self.series_var.get() not in labels:
            self.series_var.set(labels[0])
        self._series_changed()

    def _series(self) -> Optional[Series]:
        labels = list(self.series_box["values"])
        if not labels or self.series_var.get() not in labels:
            return None
        return self.viewer.series[labels.index(self.series_var.get())]

    def _series_changed(self):
        s = self._series()
        if s is None:
            self.ax.clear()
            self.canvas.draw_idle()
            return
        self.frame_spin.configure(to=s.n_frames - 1)
        self.frame_scale.configure(to=max(s.n_frames - 1, 0))
        self.base_var.set(f"{self.viewer.baseline_for(s):.6g}")
        self._plot()

    def set_frame(self, frame: int, series: Optional[Series] = None):
        if series is not None and series in self.viewer.series:
            labels = list(self.series_box["values"])
            self.series_var.set(labels[self.viewer.series.index(series)])
            s = self._series()
            self.frame_spin.configure(to=s.n_frames - 1)
            self.frame_scale.configure(to=max(s.n_frames - 1, 0))
        self.frame_var.set(int(frame))
        self._plot()
        self.lift()

    def _scale_moved(self, val):
        f = int(round(float(val)))
        if f != self.frame_var.get():
            self.frame_var.set(f)
            self._plot(from_scale=True)

    def _baseline(self) -> float:
        try:
            return float(self.base_var.get())
        except ValueError:
            return 0.0

    # ---------- plotting ----------
    def _plot(self, from_scale: bool = False):
        s = self._series()
        self.ax.clear()
        if s is None:
            self.canvas.draw_idle()
            return
        try:
            f = int(self.frame_var.get())
        except (tk.TclError, ValueError):
            f = 0
        f = min(max(f, 0), s.n_frames - 1)
        self.frame_var.set(f)
        if not from_scale:
            self.frame_scale.set(f)

        I = s.I[:, f]
        b = self._baseline()
        self.ax.plot(s.q, I, lw=1.0, label=f"frame {f} (raw)")
        self.ax.plot(s.q, I - b, lw=1.0, alpha=0.8, label="raw - baseline")
        self.base_line = self.ax.axhline(b, color="crimson", lw=1.5, ls="--", label=f"baseline = {b:.4g}")
        if self.logy_var.get():
            self.ax.set_yscale("log")
        self.ax.set_xlabel("q (Å$^{-1}$)")
        self.ax.set_ylabel("Intensity")
        self.ax.legend(loc="best", fontsize=8)
        self.ax.set_title(f"{s.kind}: {s.name}  frame {f}", fontsize=10)
        self.canvas.draw_idle()

        T = self.viewer.temperature_of(s)
        t = self.viewer.time_of(s)
        info = []
        if T is not None and f < len(T) and np.isfinite(T[f]):
            info.append(f"T = {T[f]:.2f} °C")
        if t is not None and f < len(t) and np.isfinite(t[f]):
            info.append(f"t = {t[f]:.2f} min")
        self.frame_info.configure(text="   ".join(info))

    # ---------- mouse ----------
    def _on_press(self, ev):
        if ev.inaxes is not self.ax or ev.ydata is None or self.toolbar.mode:
            return
        self._dragging = True
        self._set_base_from_mouse(ev.ydata)

    def _on_motion(self, ev):
        if self._dragging and ev.inaxes is self.ax and ev.ydata is not None:
            self.base_var.set(f"{ev.ydata:.6g}")
            self.base_line.set_ydata([ev.ydata, ev.ydata])
            self.canvas.draw_idle()

    def _on_release(self, ev):
        if self._dragging:
            self._dragging = False
            self._plot()

    def _set_base_from_mouse(self, y):
        self.base_var.set(f"{y:.6g}")
        self.base_line.set_ydata([y, y])
        self.canvas.draw_idle()

    # ---------- actions ----------
    def _estimate(self):
        s = self._series()
        if s is None:
            return
        try:
            qa, qb = float(self.qa_var.get()), float(self.qb_var.get())
        except ValueError:
            messagebox.showerror("q-window", "Give q min and q max of the window.", parent=self)
            return
        m = (s.q >= min(qa, qb)) & (s.q <= max(qa, qb))
        vals = s.I[m, int(self.frame_var.get())]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            messagebox.showerror("q-window", "No points in this q-window.", parent=self)
            return
        fn = {"mean": np.mean, "median": np.median, "min": np.min}[self.est_var.get()]
        self.base_var.set(f"{fn(vals):.6g}")
        self._plot()

    def _apply(self):
        s = self._series()
        if s is None:
            return
        self.viewer.set_baseline(s, self._baseline(), self.scope_var.get())

    def _remove(self):
        s = self._series()
        if s is None:
            return
        self.viewer.clear_baseline(s)
        self.base_var.set("0")
        self._plot()

    def _save_corrected(self):
        s = self._series()
        if s is None:
            return
        self.viewer.save_corrected(s, parent=self)


# ============================================================
# Main viewer
# ============================================================

IMAGE_FORMATS = {
    "PNG": ("png", (".png",), True),
    "TIFF": ("tiff", (".tif", ".tiff"), True),
    "JPEG": ("jpeg", (".jpg", ".jpeg"), True),
    "SVG": ("svg", (".svg",), False),
    "PDF": ("pdf", (".pdf",), False),
}


@dataclass(frozen=True)
class MapExportStyle:
    panel_size: bool = False
    label_size: Optional[float] = None
    tick_size: Optional[float] = None
    x_interval: Optional[float] = None
    q_interval: Optional[float] = None
    show_legend: bool = True
    show_title: bool = True


@dataclass(frozen=True)
class ImageExportSettings:
    width: float
    height: float
    dpi: int = 300
    format: str = "PNG"
    map_style: Optional[MapExportStyle] = None


def size_export_map_panels(fig, panels, colorbars, width, height):
    """Set each map rectangle in inches and measure the space its decorations need."""
    fig.set_layout_engine("none")
    fig.set_dpi(144)
    # Text measurement needs a renderer but no full-size pixel buffer.
    renderer = RendererAgg(1, 1, fig.dpi)
    to_inches = fig.dpi_scale_trans.inverted()
    pad, legend_gap = 0.08, 0.12
    legend_width = min(0.20, height / 20)
    probe_width = width + legend_gap + legend_width
    fig.set_size_inches(probe_width, height)
    measurements = []
    for ax in panels:
        ax.set_position((0, 0, width / probe_width, 1))
        bounds = ax.get_tightbbox(renderer).transformed(to_inches)
        legend_left = max(width, bounds.x1) + legend_gap
        if ax in colorbars:
            legend = colorbars[ax].ax
            legend.set_box_aspect(None)
            legend.set_position((legend_left / probe_width, 0, legend_width / probe_width, 1))
            bounds = Bbox.union([bounds, legend.get_tightbbox(renderer).transformed(to_inches)])
        measurements.append((ax, bounds, legend_left))

    left = pad + max(0, -min(bounds.x0 for _, bounds, _ in measurements))
    right = pad + max(width, max(bounds.x1 for _, bounds, _ in measurements))
    y = pad
    positions = []
    for ax, bounds, legend_left in reversed(measurements):
        y += max(0, -bounds.y0)
        positions.append((ax, y, legend_left))
        y += max(height, bounds.y1) + pad

    figure_width, figure_height = left + right, y
    fig.set_size_inches(figure_width, figure_height)
    for ax, bottom, legend_left in positions:
        ax.set_position((left / figure_width, bottom / figure_height,
                         width / figure_width, height / figure_height))
        if ax in colorbars:
            colorbars[ax].ax.set_position(((left + legend_left) / figure_width, bottom / figure_height,
                                           legend_width / figure_width, height / figure_height))


def prepare_image_export(source, settings: ImageExportSettings):
    fig = deepcopy(source)
    FigureCanvasAgg(fig)
    fig.set_size_inches(settings.width, settings.height)
    style = settings.map_style
    if style is None:
        return fig

    colorbars = {ax: image.colorbar for ax in fig.axes for image in ax.images if image.colorbar is not None}
    legend_axes = {bar.ax for bar in colorbars.values()}
    panels = [ax for ax in fig.axes if ax not in legend_axes]
    if not style.show_legend:
        for colorbar in colorbars.values():
            colorbar.remove()
        colorbars.clear()

    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if style.label_size is not None:
                axis.label.set_fontsize(style.label_size)
            if style.tick_size is not None:
                axis.set_tick_params(labelsize=style.tick_size)
                axis.get_offset_text().set_fontsize(style.tick_size)
    for ax in panels:
        ax.title.set_visible(style.show_title)
        if style.x_interval is not None:
            locator = ax.xaxis.get_major_locator()
            interval = ExportIntervalLocator(style.x_interval, "X")
            if isinstance(locator, TemperatureLocator):
                locator.interval_locator = interval
            else:
                ax.xaxis.set_major_locator(interval)
        if style.q_interval is not None:
            ax.yaxis.set_major_locator(ExportIntervalLocator(style.q_interval, "q"))
    if style.panel_size and panels:
        size_export_map_panels(fig, panels, colorbars, settings.width, settings.height)
    return fig


class ImageExportToolbar(NavigationToolbar2Tk):
    def __init__(self, canvas, parent, export_image):
        super().__init__(canvas, parent, pack_toolbar=False)
        self.export_image = export_image

    def save_figure(self, *args):
        self.export_image()


class ImageExportWindow(tk.Toplevel):
    def __init__(self, viewer: "MapViewer", fig: Figure, what: str):
        super().__init__(viewer)
        self.title("Export map image" if what == "map" else "Export profile image")
        self.transient(viewer)
        self.viewer = viewer
        self.what = what
        self.figure = deepcopy(fig)
        width, height = fig.get_size_inches()
        previous = viewer.image_exports.get(what)
        settings = previous or ImageExportSettings(width, height)
        self.width_var = tk.StringVar(self, f"{settings.width:.4g}")
        self.height_var = tk.StringVar(self, f"{settings.height:.4g}")
        self.dpi_var = tk.StringVar(self, str(settings.dpi))
        self.format_var = tk.StringVar(self, settings.format)
        self.summary_var = tk.StringVar(self)
        self._preview_job = None
        self._preview_image = None

        options = ttk.Frame(self, padding=10)
        options.pack(fill="x")
        for column, (label, var) in enumerate((("Width (in)", self.width_var), ("Height (in)", self.height_var))):
            ttk.Label(options, text=label).grid(row=0, column=column, sticky="w", padx=4)
            ttk.Entry(options, textvariable=var, width=11).grid(row=1, column=column, padx=4, sticky="w")
        ttk.Label(options, text="DPI").grid(row=0, column=2, sticky="w", padx=4)
        self.dpi_entry = ttk.Entry(options, textvariable=self.dpi_var, width=11)
        self.dpi_entry.grid(row=1, column=2, padx=4, sticky="w")
        ttk.Label(options, text="Format").grid(row=0, column=3, sticky="w", padx=4)
        ttk.Combobox(options, textvariable=self.format_var, values=list(IMAGE_FORMATS), state="readonly", width=9).grid(
            row=1, column=3, padx=4, sticky="w"
        )
        map_vars = self._map_options(settings.map_style or MapExportStyle()) if what == "map" else ()
        ttk.Label(self, textvariable=self.summary_var, padding=(10, 0, 10, 6), wraplength=620).pack(anchor="w")
        self.preview = ttk.Label(self, anchor="center", padding=8)
        self.preview.pack(fill="both", expand=True)
        buttons = ttk.Frame(self, padding=10)
        buttons.pack(fill="x")
        self.save_button = ttk.Button(buttons, text="Save as...", command=self._save)
        self.save_button.pack(side="right", padx=4)
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="right")
        ttk.Button(buttons, text="Export as previous", command=lambda: self._save(previous),
                   state="normal" if previous else "disabled").pack(side="left")

        self._preview_width = min(660, round(self.winfo_screenwidth() * 0.64))
        self._preview_height = min(430, round(self.winfo_screenheight() * 0.46))
        for var in (self.width_var, self.height_var, self.dpi_var, self.format_var, *map_vars):
            var.trace_add("write", self._queue_preview)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda _e: self.destroy())
        self.grab_set()
        self._draw_preview()

    def _map_options(self, style: MapExportStyle):
        options = ttk.LabelFrame(self, text="Map layout", padding=6)
        options.pack(fill="x", padx=10, pady=(0, 8))
        self.size_mode_var = tk.StringVar(self, "Each map panel" if style.panel_size else "Whole figure")
        self.show_legend_var = tk.BooleanVar(self, style.show_legend)
        self.show_title_var = tk.BooleanVar(self, style.show_title)
        ttk.Label(options, text="Size applies to").grid(row=0, column=0, sticky="w", padx=4)
        ttk.Combobox(options, textvariable=self.size_mode_var, values=("Whole figure", "Each map panel"),
                     state="readonly", width=15).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Checkbutton(options, text="Show colour legend", variable=self.show_legend_var).grid(
            row=0, column=2, sticky="w", padx=4)
        ttk.Checkbutton(options, text="Show figure name", variable=self.show_title_var).grid(
            row=0, column=3, sticky="w", padx=4)

        xlabel = next((ax.get_xlabel() for ax in reversed(self.figure.axes) if ax.get_xlabel()), "")
        xunit = {"Temperature (°C)": "°C", "Time (min)": "min", "Frame": "frames"}.get(xlabel)
        x_interval = f"X interval ({xunit})" if xunit else "X interval"
        fields = (("Axis labels (pt)", style.label_size, "Default"),
                  ("Tick labels (pt)", style.tick_size, "Default"),
                  (x_interval, style.x_interval, "Auto"),
                  ("q interval (Å⁻¹)", style.q_interval, "Auto"))
        field_vars = []
        for column, (label, value, default) in enumerate(fields):
            var = tk.StringVar(self, default if value is None else f"{value:g}")
            ttk.Label(options, text=label).grid(row=1, column=column, sticky="w", padx=4, pady=(5, 0))
            ttk.Entry(options, textvariable=var, width=11).grid(row=2, column=column, sticky="w", padx=4)
            field_vars.append(var)
        self.label_size_var, self.tick_size_var, self.x_interval_var, self.q_interval_var = field_vars
        return (self.size_mode_var, self.show_legend_var, self.show_title_var, *field_vars)

    @staticmethod
    def _optional_number(var, name):
        text = var.get().strip().lower()
        if text in {"", "auto", "default"}:
            return None
        try:
            value = float(text.replace(",", "."))
            if np.isfinite(value) and value > 0:
                return value
        except ValueError:
            pass
        raise ValueError(f"Enter a positive number for {name}.")

    def _settings(self):
        fmt = self.format_var.get()
        try:
            width = float(self.width_var.get().replace(",", "."))
            height = float(self.height_var.get().replace(",", "."))
            if not (np.isfinite(width) and np.isfinite(height) and width > 0 and height > 0):
                raise ValueError
        except ValueError:
            raise ValueError("Enter a positive width and height.") from None
        raster = IMAGE_FORMATS[fmt][2]
        try:
            dpi = int(self.dpi_var.get()) if raster else 300
        except ValueError:
            raise ValueError("Enter a positive whole number for DPI.") from None
        if dpi <= 0:
            raise ValueError("Enter a positive whole number for DPI.")
        if raster:
            try:
                if not (np.isfinite(width * dpi) and np.isfinite(height * dpi) and min(width, height) * dpi >= 1):
                    raise ValueError
            except (ValueError, OverflowError):
                raise ValueError("Enter dimensions and DPI that produce a valid pixel size.") from None
        map_style = None
        if self.what == "map":
            map_style = MapExportStyle(
                panel_size=self.size_mode_var.get() == "Each map panel",
                label_size=self._optional_number(self.label_size_var, "axis label size"),
                tick_size=self._optional_number(self.tick_size_var, "tick label size"),
                x_interval=self._optional_number(self.x_interval_var, "X tick interval"),
                q_interval=self._optional_number(self.q_interval_var, "q tick interval"),
                show_legend=self.show_legend_var.get(),
                show_title=self.show_title_var.get(),
            )
        return ImageExportSettings(width, height, dpi, fmt, map_style)

    def _queue_preview(self, *_):
        if self._preview_job is not None:
            self.after_cancel(self._preview_job)
        self._preview_job = self.after(180, self._draw_preview)

    def _draw_preview(self):
        self._preview_job = None
        raster = IMAGE_FORMATS[self.format_var.get()][2]
        self.dpi_entry.configure(state="normal" if raster else "disabled")
        try:
            settings = self._settings()
            fig = prepare_image_export(self.figure, settings)
            width, height = fig.get_size_inches()
            scale = min(self._preview_width / width, self._preview_height / height)
            if min(width, height) * scale < 1:
                raise ValueError("The selected aspect ratio is too extreme to preview.")
            fig.set_dpi(scale)
            with BytesIO() as preview:
                fig.canvas.print_png(preview)
                self._preview_image = tk.PhotoImage(master=self, data=preview.getvalue(), format="png")
        except (ValueError, RuntimeError, OverflowError, tk.TclError) as error:
            self._preview_image = None
            self.preview.configure(image="")
            self.summary_var.set(str(error))
            self.save_button.configure(state="disabled")
            return
        summary = f"{settings.format}  ·  Figure {width:.4g} × {height:.4g} in"
        if settings.map_style and settings.map_style.panel_size:
            summary += f"  ·  Map panel {settings.width:g} × {settings.height:g} in"
        if raster:
            summary += f"  ·  {settings.dpi} DPI  ·  {int(width * settings.dpi):,} × {int(height * settings.dpi):,} px"
        self.summary_var.set(summary)
        self.preview.configure(image=self._preview_image)
        self.save_button.configure(state="normal")

    def _save(self, settings=None):
        try:
            settings = settings or self._settings()
        except ValueError as error:
            messagebox.showerror("Export image", str(error), parent=self)
            return
        if self.viewer._write_image(self.figure, self.what, settings, self):
            self.destroy()

    def destroy(self):
        if self._preview_job is not None:
            self.after_cancel(self._preview_job)
        super().destroy()


class MapViewer(tk.Tk):
    def __init__(self, out_dir: Optional[str] = None):
        super().__init__()
        self.title("SAXS/WAXS 2D map viewer")
        fit_to_screen(self, 1500, 950)
        self.minsize(800, 500)
        if sys.platform.startswith("linux"):
            try:
                ttk.Style(self).theme_use("clam")
            except tk.TclError:
                pass

        self.series: list[Series] = []
        self.cache: dict[tuple, Series] = {}
        self.kind_baseline: dict[str, float] = {}       # kind -> baseline (global for detector)
        self.series_baseline: dict[tuple, float] = {}   # (source, kind, name) -> baseline
        self.segments: list[tuple[int, int, str]] = []
        self.f0 = 0
        self.f1 = 0
        self.temperature_limits: Optional[tuple[float, float]] = None
        self.temperature_frames: Optional[tuple[int, int]] = None
        self.image_exports: dict[str, ImageExportSettings] = {}
        self.image_export_dirs: dict[str, Path] = {}
        self._drag_line: Optional[str] = None
        self._map_axes: list = []
        self._map_xinfo: dict = {}
        self.baseline_win: Optional[BaselineWindow] = None
        self.table_win: Optional[TemperatureTableWindow] = None
        self.manual_tables: dict[str, np.ndarray] = {}   # sample name -> (k, 2) frame/temperature table
        self.manual_extrap: dict[str, str] = {}          # sample name -> "hold" / "linear"
        self._prof_ax2 = None
        self._names: list[str] = []

        self._build_ui()
        self._display_kind = self.kind_var.get()
        self._display_defaults = tuple(var.get() for var in self._display_vars)
        self._detector_display: dict[str, tuple] = {}
        self._sync_temperature_range()
        if out_dir:
            self.out_var.set(out_dir)
            self._refresh_names()

    # ---------------- UI ----------------
    def _build_ui(self):
        # ---- left: data selection ----
        left = ttk.Frame(self, padding=6)
        left.pack(side="left", fill="y")

        ttk.Label(left, text="OUT folder:").pack(anchor="w")
        row = ttk.Frame(left)
        row.pack(fill="x")
        self.out_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.out_var, width=30).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="...", width=3, command=self._pick_out).pack(side="left", padx=2)

        sel = ttk.Frame(left)
        sel.pack(fill="x", pady=6)
        ttk.Label(sel, text="Source:").grid(row=0, column=0, sticky="w")
        self.source_var = tk.StringVar(value="Normalized")
        cb = ttk.Combobox(sel, textvariable=self.source_var, values=["Normalized", "Combined"], state="readonly", width=12)
        cb.grid(row=0, column=1, sticky="w", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self._refresh_names())
        ttk.Label(sel, text="Detector:").grid(row=1, column=0, sticky="w")
        self.kind_var = tk.StringVar(value="SAXS")
        cb = ttk.Combobox(sel, textvariable=self.kind_var, values=["SAXS", "WAXS", "SAXS+WAXS"], state="readonly", width=12)
        cb.grid(row=1, column=1, sticky="w", padx=4)
        cb.bind("<<ComboboxSelected>>", self._detector_changed)
        ttk.Button(sel, text="Refresh", command=self._refresh_names).grid(row=0, column=2, rowspan=2, padx=4)

        ttk.Label(left, text="Samples:").pack(anchor="w")
        lb_frame = ttk.Frame(left)
        lb_frame.pack(fill="both", expand=True)
        self.name_list = tk.Listbox(lb_frame, width=34, exportselection=False)
        sy = ttk.Scrollbar(lb_frame, orient="vertical", command=self.name_list.yview)
        sx = ttk.Scrollbar(lb_frame, orient="horizontal", command=self.name_list.xview)
        self.name_list.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        self.name_list.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        lb_frame.rowconfigure(0, weight=1)
        lb_frame.columnconfigure(0, weight=1)
        self.name_list.bind("<<ListboxSelect>>", lambda e: self._load_selected())

        self.info_var = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.info_var, wraplength=260, justify="left", foreground="gray25").pack(
            anchor="w", pady=6
        )

        # ---- right: controls (scrollable, so nothing is cut off on small screens) ----
        right = ScrollableFrame(self)
        right.pack(side="right", fill="y")
        self._build_controls(right.inner)

        # ---- centre: figures ----
        centre = ttk.PanedWindow(self, orient="vertical")
        centre.pack(side="left", fill="both", expand=True)

        map_frame = ttk.Frame(centre)
        prof_frame = ttk.Frame(centre)
        centre.add(map_frame, weight=3)
        centre.add(prof_frame, weight=1)

        # Small initial figure sizes: the canvases then expand to the space available
        # instead of forcing the window to be taller than the screen.
        self.map_fig = Figure(figsize=(5, 3), dpi=100, layout="constrained")
        self.map_canvas = FigureCanvasTkAgg(self.map_fig, master=map_frame)
        self.map_toolbar = ImageExportToolbar(self.map_canvas, map_frame, lambda: self._save_fig(self.map_fig, "map"))
        ttk.Button(self.map_toolbar, text="Baseline subtraction", command=self._open_baseline).pack(side="left", padx=6)
        ttk.Button(self.map_toolbar, text="Export shown data", command=self._export_shown).pack(side="left", padx=2)
        self.map_toolbar.update()
        self.map_toolbar.pack(side="top", fill="x")
        self.map_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.map_canvas.mpl_connect("button_press_event", self._on_map_click)

        # bottom plot: any per-frame quantity vs any other
        psel = ttk.Frame(prof_frame)
        psel.pack(side="top", fill="x", padx=4, pady=(4, 0))
        ttk.Label(psel, text="Bottom plot:  Y").pack(side="left")
        self.prof_y_var = tk.StringVar()
        self.prof_y_box = ttk.Combobox(psel, textvariable=self.prof_y_var, state="readonly", width=22)
        self.prof_y_box.pack(side="left", padx=3)
        ttk.Label(psel, text="Y2 (right)").pack(side="left", padx=(8, 0))
        self.prof_y2_var = tk.StringVar(value=NONE_CHOICE)
        self.prof_y2_box = ttk.Combobox(psel, textvariable=self.prof_y2_var, state="readonly", width=22)
        self.prof_y2_box.pack(side="left", padx=3)
        ttk.Label(psel, text="vs X").pack(side="left", padx=(8, 0))
        self.prof_x_var = tk.StringVar()
        self.prof_x_box = ttk.Combobox(psel, textvariable=self.prof_x_var, state="readonly", width=16)
        self.prof_x_box.pack(side="left", padx=3)
        for cb in (self.prof_y_box, self.prof_y2_box, self.prof_x_box):
            cb.bind("<<ComboboxSelected>>", lambda e: self._draw_profile())

        self.prof_fig = Figure(figsize=(5, 1.5), dpi=100, layout="constrained")
        self.prof_ax = self.prof_fig.add_subplot(111)
        self.prof_canvas = FigureCanvasTkAgg(self.prof_fig, master=prof_frame)
        self.prof_toolbar = ImageExportToolbar(self.prof_canvas, prof_frame, lambda: self._save_fig(self.prof_fig, "Tprofile"))
        self.prof_toolbar.update()
        self.prof_toolbar.pack(side="top", fill="x")
        self.prof_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.prof_canvas.mpl_connect("button_press_event", self._on_prof_press)
        self.prof_canvas.mpl_connect("motion_notify_event", self._on_prof_motion)
        self.prof_canvas.mpl_connect("button_release_event", self._on_prof_release)

    def _build_controls(self, parent):
        redraw = lambda *_: self._redraw_map()  # noqa: E731

        # X axis
        box = ttk.LabelFrame(parent, text="X axis", padding=6)
        box.pack(fill="x", pady=3)
        self.xmode_var = tk.StringVar(value="Temperature")
        self.xmode_radios: dict[str, ttk.Radiobutton] = {}
        for i, m in enumerate(("Temperature", "Time", "Frame")):
            rb = ttk.Radiobutton(box, text=m, value=m, variable=self.xmode_var, command=redraw)
            rb.grid(row=0, column=i, sticky="w")
            self.xmode_radios[m] = rb
        self.true_T_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Linear T axis when T is monotonic", variable=self.true_T_var, command=redraw).grid(
            row=1, column=0, columnspan=3, sticky="w"
        )
        self.reverse_x_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Reverse x axis", variable=self.reverse_x_var, command=redraw).grid(
            row=2, column=0, columnspan=3, sticky="w"
        )
        ttk.Label(box, text="Temperature column:").grid(row=3, column=0, columnspan=2, sticky="w")
        self.tcol_var = tk.StringVar()
        self.tcol_box = ttk.Combobox(box, textvariable=self.tcol_var, state="readonly", width=16)
        self.tcol_box.grid(row=3, column=2, sticky="w")
        self.tcol_box.bind("<<ComboboxSelected>>", lambda e: self._profile_changed())
        ttk.Label(box, text="Time column:").grid(row=4, column=0, columnspan=2, sticky="w")
        self.timecol_var = tk.StringVar()
        self.timecol_box = ttk.Combobox(box, textvariable=self.timecol_var, state="readonly", width=16)
        self.timecol_box.grid(row=4, column=2, sticky="w")
        self.timecol_box.bind("<<ComboboxSelected>>", lambda e: self._profile_changed())
        ttk.Button(box, text="Temperature table (frame -> °C)...", command=self._open_table).grid(
            row=5, column=0, columnspan=3, sticky="we", pady=(6, 0)
        )

        # Frame selection
        box = ttk.LabelFrame(parent, text="Frame range (selection)", padding=6)
        box.pack(fill="x", pady=3)
        self.f0_var = tk.IntVar(value=0)
        self.f1_var = tk.IntVar(value=0)
        ttk.Label(box, text="from").grid(row=0, column=0)
        self.f0_spin = ttk.Spinbox(box, from_=0, to=0, textvariable=self.f0_var, width=7, command=self._frames_typed)
        self.f0_spin.grid(row=0, column=1)
        ttk.Label(box, text="to").grid(row=0, column=2)
        self.f1_spin = ttk.Spinbox(box, from_=0, to=0, textvariable=self.f1_var, width=7, command=self._frames_typed)
        self.f1_spin.grid(row=0, column=3)
        for w in (self.f0_spin, self.f1_spin):
            w.bind("<Return>", lambda e: self._frames_typed())
        ttk.Button(box, text="All", width=5, command=self._select_all_frames).grid(row=0, column=4, padx=4)

        temperature = ttk.LabelFrame(box, text="Temperature range (°C)", padding=(4, 2))
        temperature.grid(row=1, column=0, columnspan=5, sticky="we", pady=(6, 0))
        self.temperature_from_var = tk.StringVar()
        self.temperature_to_var = tk.StringVar()
        self.temperature_match_var = tk.StringVar()
        ttk.Label(temperature, text="from").grid(row=0, column=0, padx=2)
        self.temperature_from_entry = ttk.Entry(temperature, textvariable=self.temperature_from_var, width=7)
        self.temperature_from_entry.grid(row=0, column=1)
        ttk.Label(temperature, text="to").grid(row=0, column=2, padx=2)
        self.temperature_to_entry = ttk.Entry(temperature, textvariable=self.temperature_to_var, width=7)
        self.temperature_to_entry.grid(row=0, column=3)
        for entry in (self.temperature_from_entry, self.temperature_to_entry):
            entry.bind("<Return>", lambda _e: self._select_temperature_range())
        self.temperature_apply = ttk.Button(temperature, text="Apply", width=6, command=self._select_temperature_range)
        self.temperature_apply.grid(row=0, column=4, padx=(4, 2))
        self.temperature_clear = ttk.Button(temperature, text="Clear", width=6, command=self._clear_temperature_range)
        self.temperature_clear.grid(row=0, column=5)
        ttk.Label(temperature, textvariable=self.temperature_match_var, foreground="gray35",
                  wraplength=275, justify="left").grid(
            row=1, column=0, columnspan=6, sticky="w", pady=(3, 0)
        )

        ttk.Label(box, text="Segments (click to select):").grid(row=2, column=0, columnspan=5, sticky="w", pady=(6, 0))
        self.seg_list = tk.Listbox(box, height=6, width=36, exportselection=False)
        self.seg_list.grid(row=3, column=0, columnspan=5, sticky="we")
        self.seg_list.bind("<<ListboxSelect>>", self._segment_listbox_clicked)
        ttk.Label(box, text="Isothermal tol. (°C/frame):").grid(row=4, column=0, columnspan=3, sticky="w")
        self.tol_var = tk.StringVar(value="0.1")
        ttk.Entry(box, textvariable=self.tol_var, width=7).grid(row=4, column=3, sticky="w")
        ttk.Label(box, text="Min. segment (frames):").grid(row=5, column=0, columnspan=3, sticky="w")
        self.minlen_var = tk.StringVar(value="5")
        ttk.Entry(box, textvariable=self.minlen_var, width=7).grid(row=5, column=3, sticky="w")
        ttk.Button(box, text="Detect", width=7, command=self._profile_changed).grid(row=4, column=4, rowspan=2)

        # q range + intensity
        box = ttk.LabelFrame(parent, text="q range and intensity", padding=6)
        box.pack(fill="x", pady=3)
        ttk.Label(box, text="q min").grid(row=0, column=0, sticky="w")
        self.qmin_var = tk.StringVar()
        e = ttk.Entry(box, textvariable=self.qmin_var, width=9)
        e.grid(row=0, column=1)
        e.bind("<Return>", redraw)
        ttk.Label(box, text="q max").grid(row=0, column=2, sticky="w", padx=(6, 0))
        self.qmax_var = tk.StringVar()
        e = ttk.Entry(box, textvariable=self.qmax_var, width=9)
        e.grid(row=0, column=3)
        e.bind("<Return>", redraw)
        ttk.Label(box, text="(blank = full; Å⁻¹)", foreground="gray40").grid(row=1, column=0, columnspan=4, sticky="w")
        self.imode_var = tk.StringVar(value="log10(I)")
        for i, m in enumerate(("I", "log10(I)", "I·q²")):
            ttk.Radiobutton(box, text=m, value=m, variable=self.imode_var, command=self._imode_changed).grid(
                row=2, column=i, sticky="w"
            )

        # contrast + colormap
        box = ttk.LabelFrame(parent, text="Contrast and colours", padding=6)
        box.pack(fill="x", pady=3)
        ttk.Label(box, text="min").grid(row=0, column=0, sticky="w")
        self.vmin_var = tk.StringVar()
        e = ttk.Entry(box, textvariable=self.vmin_var, width=10)
        e.grid(row=0, column=1)
        e.bind("<Return>", redraw)
        ttk.Label(box, text="max").grid(row=0, column=2, sticky="w", padx=(6, 0))
        self.vmax_var = tk.StringVar()
        e = ttk.Entry(box, textvariable=self.vmax_var, width=10)
        e.grid(row=0, column=3)
        e.bind("<Return>", redraw)
        ttk.Label(box, text="auto percentiles").grid(row=1, column=0, columnspan=2, sticky="w")
        self.plo_var = tk.StringVar(value="1")
        self.phi_var = tk.StringVar(value="99.5")
        ttk.Entry(box, textvariable=self.plo_var, width=5).grid(row=1, column=2, sticky="w")
        ttk.Entry(box, textvariable=self.phi_var, width=5).grid(row=1, column=3, sticky="w")
        ttk.Button(box, text="Auto contrast", command=self._auto_contrast).grid(row=2, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Label(box, text="(blank min/max = auto)", foreground="gray40").grid(row=2, column=2, columnspan=2, sticky="w")
        ttk.Label(box, text="Colormap:").grid(row=3, column=0, sticky="w")
        self.cmap_var = tk.StringVar(value="viridis (default)")
        cb = ttk.Combobox(box, textvariable=self.cmap_var, values=list(COLORMAP_CHOICES), state="readonly", width=20)
        cb.grid(row=3, column=1, columnspan=3, sticky="w")
        cb.bind("<<ComboboxSelected>>", redraw)
        self.cmap_rev_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Reverse colormap", variable=self.cmap_rev_var, command=redraw).grid(
            row=4, column=0, columnspan=4, sticky="w"
        )
        self._display_vars = (self.qmin_var, self.qmax_var, self.imode_var, self.vmin_var, self.vmax_var,
                              self.plo_var, self.phi_var, self.cmap_var, self.cmap_rev_var)

        # baseline status + buttons
        box = ttk.LabelFrame(parent, text="Baseline / output", padding=6)
        box.pack(fill="x", pady=3)
        self.baseline_info = tk.StringVar(value="Baseline: none")
        ttk.Label(box, textvariable=self.baseline_info, wraplength=280).pack(anchor="w")
        ttk.Button(box, text="Baseline subtraction...", command=self._open_baseline).pack(fill="x", pady=2)
        ttk.Button(box, text="Export map image...", command=lambda: self._save_fig(self.map_fig, "map")).pack(fill="x", pady=2)
        self.export_previous_button = ttk.Button(box, text="Export as previous", state="disabled",
                                                 command=self._export_previous_map)
        self.export_previous_button.pack(fill="x", pady=2)
        ttk.Button(box, text="Export profile image...", command=lambda: self._save_fig(self.prof_fig, "Tprofile")).pack(fill="x", pady=2)
        ttk.Button(box, text="Redraw", command=self._redraw_map).pack(fill="x", pady=2)

    # ---------------- data selection ----------------
    def _out_dir(self) -> Optional[Path]:
        s = self.out_var.get().strip()
        return Path(s) if s else None

    def _pick_out(self):
        d = filedialog.askdirectory(title="Select OUT folder (contains Combined/, Normalized/, Headers/)")
        if d:
            self.out_var.set(d)
            self._refresh_names()

    def _kinds(self) -> list[str]:
        k = self.kind_var.get()
        return ["SAXS", "WAXS"] if k == "SAXS+WAXS" else [k]

    def _detector_changed(self, _event=None):
        kind = self.kind_var.get()
        if kind == self._display_kind:
            return
        self._detector_display[self._display_kind] = tuple(var.get() for var in self._display_vars)
        for var, value in zip(self._display_vars, self._detector_display.get(kind, self._display_defaults)):
            var.set(value)
        self._display_kind = kind
        self._refresh_names(keep_sample=True)

    def _refresh_names(self, keep_sample: bool = False):
        current = self.series[0].name if keep_sample and self.series else None
        out = self._out_dir()
        self.name_list.delete(0, "end")
        self._names = []
        items = list_series_names(out, self.source_var.get(), self._kinds()) if out is not None and out.exists() else []
        for name, kinds in items:
            self._names.append(name)
            tag = "" if len(self._kinds()) == 1 else f"   [{'+'.join(kinds)}]"
            self.name_list.insert("end", name + tag)
        if current in self._names:
            idx = self._names.index(current)
            self.name_list.selection_set(idx)
            self.name_list.see(idx)
            if self._load_selected(keep_frames=True):
                return
        if keep_sample:
            self.series = []
            self.info_var.set("")
            self._update_temperature_availability()
            self._draw_profile()
            self._redraw_map()
            self.seg_list.delete(0, "end")
            for window in (self.baseline_win, self.table_win):
                if window is not None and window.winfo_exists():
                    window.destroy()
        if not items and out is not None and out.exists():
            self.info_var.set(f"No {self.source_var.get()} files for {self.kind_var.get()} in {out}.")

    def _load_selected(self, keep_frames: bool = False) -> bool:
        sel = self.name_list.curselection()
        out = self._out_dir()
        if not sel or out is None:
            return False
        name = self._names[sel[0]]
        source = self.source_var.get()
        loaded: list[Series] = []
        notes: list[str] = []
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            for kind in self._kinds():
                key = (source, kind, name)
                s = self.cache.get(key)
                if s is None:
                    try:
                        s = load_series(out, source, kind, name)
                    except Exception as e:
                        messagebox.showerror("Load failed", f"{kind} {name}:\n{e!r}")
                        s = None
                    if s is not None:
                        self.cache[key] = s
                if s is not None and s.n_frames:
                    loaded.append(s)
                    notes += [f"{kind}: {n}" for n in s.notes]
        finally:
            self.config(cursor="")
        if not loaded:
            return False
        self.series = loaded
        if name not in self.manual_tables:
            self._load_table_file(name)
        n = min(s.n_frames for s in loaded)
        self.info_var.set(
            "\n".join([f"{s.kind}: {s.n_frames} frames, {len(s.q)} q-points" for s in loaded] + notes)
        )
        self._fill_column_boxes()
        for w in (self.f0_spin, self.f1_spin):
            w.configure(to=n - 1)
        if keep_frames:
            self.f0, self.f1 = min(self.f0, n - 1), min(self.f1, n - 1)
        else:
            self.f0, self.f1 = 0, n - 1
            self.temperature_limits = None
            self.temperature_from_var.set("")
            self.temperature_to_var.set("")
        self.f0_var.set(self.f0)
        self.f1_var.set(self.f1)
        self._update_baseline_info()
        self._profile_changed(redraw_map=False)
        self._redraw_map()
        if self.baseline_win is not None and self.baseline_win.winfo_exists():
            self.baseline_win.refresh_series()
        if self.table_win is not None and self.table_win.winfo_exists():
            self.table_win.destroy()  # it belongs to the previous sample
        return True

    def _fill_column_boxes(self):
        """Fill the temperature/time choices; the temperature default is re-chosen for every sample."""
        s = self.series[0]
        cols = list(s.meta.columns)

        def usable(c):
            return c in cols and np.isfinite(s.meta[c].to_numpy(float)).any()

        tvals = ([T_TABLE] if s.name in self.manual_tables else []) \
            + ([T_EMBEDDED] if s.embedded_T is not None else []) + cols + [T_NONE]
        self.tcol_box["values"] = tvals
        if s.name in self.manual_tables:
            self.tcol_var.set(T_TABLE)
        elif usable("Tlinkam"):
            self.tcol_var.set("Tlinkam")
        elif s.embedded_T is not None:
            self.tcol_var.set(T_EMBEDDED)
        elif usable("DSTlink"):
            self.tcol_var.set("DSTlink")
        else:
            self.tcol_var.set(T_NONE)
        time_cols = [c for c in cols if c.lower() in ("epoch", "time_of_day", "time")] + [
            c for c in cols if c.lower() not in ("epoch", "time_of_day", "time")
        ]
        tvals2 = ["(none: frame index)"] + time_cols
        self.timecol_box["values"] = tvals2
        if self.timecol_var.get() not in tvals2:
            pref = [c for c in ("epoch", "time_of_day", "time") if c in cols]
            self.timecol_var.set(pref[0] if pref else tvals2[0])

    # ---------------- per-frame quantities ----------------
    def temperature_of(self, s: Series) -> Optional[np.ndarray]:
        """Temperature per frame from the selected source, or None when there is none."""
        c = self.tcol_var.get()
        if c == T_TABLE:
            return self.manual_T(s)
        if c == T_EMBEDDED and s.embedded_T is not None:
            return s.embedded_T.astype(float)
        if c in s.meta.columns:
            T = s.meta[c].to_numpy(float)
            return T if np.isfinite(T).any() else None
        return None

    def manual_T(self, s: Series) -> Optional[np.ndarray]:
        tab = self.manual_tables.get(s.name)
        if tab is None:
            return None
        return table_temperature(tab, s.n_frames, self.manual_extrap.get(s.name, "hold"))

    # ---------------- temperature table ----------------
    def _open_table(self):
        if not self.series:
            messagebox.showinfo("Temperature table", "Open a sample first.")
            return
        if self.table_win is not None and self.table_win.winfo_exists():
            self.table_win.lift()
            return
        self.table_win = TemperatureTableWindow(self)

    def set_manual_table(self, name: str, tab: np.ndarray, extrap: str):
        self.manual_tables[name] = tab
        self.manual_extrap[name] = extrap
        out = self._out_dir()
        if out is not None and out.exists():
            p = table_file(out, name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                f"# temperature table for {name}: frame  T(C)\n# extrapolate: {extrap}\n"
                + format_temperature_table(tab) + "\n",
                encoding="utf-8",
            )
        self._temperature_source_changed(prefer=T_TABLE)

    def remove_manual_table(self, name: str):
        self.manual_tables.pop(name, None)
        self.manual_extrap.pop(name, None)
        out = self._out_dir()
        if out is not None:
            p = table_file(out, name)
            if p.exists():
                p.unlink()
        self._temperature_source_changed()

    def _load_table_file(self, name: str):
        out = self._out_dir()
        if out is None:
            return
        p = table_file(out, name)
        if not p.exists():
            return
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
            self.manual_tables[name] = parse_temperature_table(text)
            m = re.search(r"#\s*extrapolate:\s*(\w+)", text)
            self.manual_extrap[name] = m.group(1) if m and m.group(1) in ("hold", "linear") else "hold"
        except ValueError as e:
            messagebox.showwarning("Temperature table", f"{p.name} could not be read:\n{e}")

    def _temperature_source_changed(self, prefer: Optional[str] = None):
        if not self.series:
            return
        self._fill_column_boxes()
        if prefer and prefer in self.tcol_box["values"]:
            self.tcol_var.set(prefer)
            if prefer == T_TABLE:
                self.xmode_var.set("Temperature")
        self._profile_changed()

    def _update_temperature_availability(self):
        """Disable the Temperature x-axis option when no temperature is available."""
        has_T = bool(self.series) and self.temperature_of(self.series[0]) is not None
        self.xmode_radios["Temperature"].configure(state="normal" if has_T else "disabled")
        has_t = bool(self.series) and self.time_of(self.series[0]) is not None
        self.xmode_radios["Time"].configure(state="normal" if has_t else "disabled")
        if not has_T and self.xmode_var.get() == "Temperature":
            self.xmode_var.set("Time" if has_t else "Frame")
        if not has_t and self.xmode_var.get() == "Time":
            self.xmode_var.set("Frame")
        self._sync_temperature_range()

    def _quantities(self) -> dict[str, np.ndarray]:
        """Every per-frame quantity that can be plotted in the bottom graph."""
        s = self.series[0]
        n = min(x.n_frames for x in self.series)
        q: dict[str, np.ndarray] = {"Frame": np.arange(n, dtype=float)}
        t = self.time_of(s)
        if t is not None:
            q["Time (min)"] = t[:n]
        T = self.temperature_of(s)
        if T is not None:
            q["Temperature (map)"] = T[:n]
        Tm = self.manual_T(s)
        if Tm is not None:
            q[T_TABLE] = Tm[:n]
        if s.embedded_T is not None:
            q["T embedded (row 0)"] = s.embedded_T[:n].astype(float)
        for c in s.meta.columns:
            v = s.meta[c].to_numpy(float)[:n]
            if np.isfinite(v).any():
                q[c] = v
        return q

    def _fill_profile_boxes(self):
        names = list(self._quantities())
        self.prof_x_box["values"] = names
        self.prof_y_box["values"] = names
        self.prof_y2_box["values"] = [NONE_CHOICE] + names
        if self.prof_x_var.get() not in names:
            self.prof_x_var.set("Time (min)" if "Time (min)" in names else "Frame")
        if self.prof_y_var.get() not in names:
            for cand in ("Temperature (map)", "Photo", "Monitor", "Frame"):
                if cand in names:
                    self.prof_y_var.set(cand)
                    break
        if self.prof_y2_var.get() not in [NONE_CHOICE] + names:
            self.prof_y2_var.set(NONE_CHOICE)

    def time_of(self, s: Series) -> Optional[np.ndarray]:
        """Time in minutes from the first frame of the series."""
        c = self.timecol_var.get()
        if c not in s.meta.columns:
            return None
        t = s.meta[c].to_numpy(float)
        if not np.isfinite(t).any():
            return None
        return (t - np.nanmin(t)) / 60.0

    def baseline_for(self, s: Series) -> float:
        key = (s.source, s.kind, s.name)
        if key in self.series_baseline:
            return self.series_baseline[key]
        return self.kind_baseline.get(s.kind, 0.0)

    def set_baseline(self, s: Series, value: float, scope: str):
        if scope == "kind":
            self.kind_baseline[s.kind] = value
            self.series_baseline.pop((s.source, s.kind, s.name), None)
        else:
            self.series_baseline[(s.source, s.kind, s.name)] = value
        self._update_baseline_info()
        self._redraw_map()

    def clear_baseline(self, s: Series):
        self.series_baseline.pop((s.source, s.kind, s.name), None)
        self.kind_baseline.pop(s.kind, None)
        self._update_baseline_info()
        self._redraw_map()

    def _update_baseline_info(self):
        parts = [f"{s.kind}: {self.baseline_for(s):.4g}" for s in self.series if self.baseline_for(s) != 0]
        self.baseline_info.set("Baseline subtracted: " + ", ".join(parts) if parts else "Baseline: none")

    def corrected_I(self, s: Series) -> np.ndarray:
        b = self.baseline_for(s)
        return s.I - b if b else s.I

    # ---------------- temperature profile ----------------
    def _profile_x(self) -> tuple[np.ndarray, str, bool]:
        """x values of the bottom plot, its label, and whether x runs monotonically with the frames
        (only then can segments be clicked and the selection boundaries be dragged)."""
        Q = self._quantities()
        name = self.prof_x_var.get()
        if name not in Q:
            name = "Time (min)" if "Time (min)" in Q else "Frame"
        x = Q[name]
        mono = len(x) < 2 or (bool(np.all(np.isfinite(x))) and bool(np.all(np.diff(x) > 0)))
        return x, name, mono

    def _profile_changed(self, redraw_map: bool = True):
        if not self.series:
            return
        self._update_temperature_availability()
        self._fill_profile_boxes()
        s = self.series[0]
        n = min(x.n_frames for x in self.series)
        T = self.temperature_of(s)
        try:
            tol = float(self.tol_var.get())
            min_len = max(1, int(float(self.minlen_var.get())))
        except ValueError:
            tol, min_len = 0.1, 5
        self.segments = detect_segments(T[:n], tol, min_len) if T is not None else [(0, n - 1, "all")]
        self.seg_list.delete(0, "end")
        for a, b, lab in self.segments:
            if T is not None:
                self.seg_list.insert("end", f"{lab:<10} frames {a}-{b}   {T[a]:.1f} -> {T[b]:.1f} °C")
            else:
                self.seg_list.insert("end", f"{lab} frames {a}-{b}")
        self._draw_profile()
        if redraw_map:
            self._redraw_map()

    @staticmethod
    def _qlabel(name: str) -> str:
        return {"Temperature (map)": "T (°C)", T_TABLE: "T from table (°C)", "T embedded (row 0)": "T (°C)"}.get(name, name)

    def _draw_profile(self):
        ax = self.prof_ax
        ax.clear()
        if self._prof_ax2 is not None:
            self._prof_ax2.remove()
            self._prof_ax2 = None
        self._l0 = self._l1 = None
        if not self.series:
            self.prof_canvas.draw_idle()
            return
        Q = self._quantities()
        x, xname, mono = self._profile_x()
        n = len(x)
        first, last = self._visible_frame_range()
        sel = np.zeros(n, dtype=bool)
        sel[first:last + 1] = True

        if mono:
            for a, b, lab in self.segments:
                xa = x[a] - (x[min(a + 1, n - 1)] - x[a]) / 2 if n > 1 else x[a] - 0.5
                xb = x[b] + (x[b] - x[max(b - 1, 0)]) / 2 if n > 1 else x[b] + 0.5
                ax.axvspan(xa, xb, color=SEG_COLORS.get(lab, "#bbbbbb"), alpha=0.12, lw=0)

        yname = self.prof_y_var.get()
        if yname in Q:
            y = Q[yname]
            if mono:
                ax.plot(x, y, ".-", ms=2, lw=0.8, color="black")
            else:
                ax.plot(x[~sel], y[~sel], ".", ms=3, color="0.6")
                ax.plot(x[sel], y[sel], ".", ms=3, color="black")
            ax.set_ylabel(self._qlabel(yname))
        else:
            ax.text(0.5, 0.5, "nothing to plot", transform=ax.transAxes, ha="center", va="center", color="gray")

        y2name = self.prof_y2_var.get()
        if y2name in Q:
            ax2 = ax.twinx()
            ax2.plot(x, Q[y2name], ".-" if mono else ".", ms=2, lw=0.8, color="tab:blue")
            ax2.set_ylabel(self._qlabel(y2name), color="tab:blue")
            ax2.tick_params(axis="y", colors="tab:blue")
            self._prof_ax2 = ax2

        if mono:
            ax.axvspan(x[first], x[last], color="gold", alpha=0.25, lw=0)
            self._l0 = ax.axvline(x[self.f0], color="red", lw=2)
            self._l1 = ax.axvline(x[self.f1], color="red", lw=2)
            title = "click a segment, drag the red lines to select frames"
            if self.temperature_frames is not None:
                for frame in {first, last} - {self.f0, self.f1}:
                    ax.axvline(x[frame], color="tab:blue", lw=1.4, linestyle="--")
                title = f"Frames {first}–{last} shown · drag the red lines to change frame bounds"
        else:
            title = f"frames {first}-{last} in black ({xname} is not monotonic: select frames with Frame/Time as X)"
        ax.set_xlabel(self._qlabel(xname))
        ax.set_title(title, fontsize=8)
        self.prof_canvas.draw_idle()

    def _x_to_frame_profile(self, xdata: float) -> int:
        x, _, _ = self._profile_x()
        return int(np.nanargmin(np.abs(x - xdata)))

    def _prof_axes(self):
        return (self.prof_ax,) if self._prof_ax2 is None else (self.prof_ax, self._prof_ax2)

    def _on_prof_press(self, ev):
        if not self.series or ev.inaxes not in self._prof_axes() or ev.xdata is None or self.prof_toolbar.mode:
            return
        x, _, mono = self._profile_x()
        if not mono:
            return
        px = {k: self.prof_ax.transData.transform((x[f], 0))[0] for k, f in (("f0", self.f0), ("f1", self.f1))}
        near = min(px, key=lambda k: abs(px[k] - ev.x))
        if abs(px[near] - ev.x) < 8:
            self._drag_line = near
            return
        f = self._x_to_frame_profile(ev.xdata)
        for idx, (a, b, _) in enumerate(self.segments):
            if a <= f <= b:
                self.seg_list.selection_clear(0, "end")
                self.seg_list.selection_set(idx)
                self._set_selection(a, b)
                return

    def _on_prof_motion(self, ev):
        if self._drag_line is None or ev.inaxes not in self._prof_axes() or ev.xdata is None:
            return
        f = self._x_to_frame_profile(ev.xdata)
        x, _, _ = self._profile_x()
        line = self._l0 if self._drag_line == "f0" else self._l1
        line.set_xdata([x[f], x[f]])
        if self._drag_line == "f0":
            self.f0_var.set(f)
        else:
            self.f1_var.set(f)
        self.prof_canvas.draw_idle()

    def _on_prof_release(self, ev):
        if self._drag_line is None:
            return
        self._drag_line = None
        self._frames_typed()

    def _segment_listbox_clicked(self, _ev=None):
        sel = self.seg_list.curselection()
        if sel:
            a, b, _ = self.segments[sel[0]]
            self._set_selection(a, b)

    def _select_all_frames(self):
        if self.series:
            n = min(s.n_frames for s in self.series)
            self.seg_list.selection_clear(0, "end")
            self._set_selection(0, n - 1)

    def _frames_typed(self):
        try:
            a, b = int(self.f0_var.get()), int(self.f1_var.get())
        except (tk.TclError, ValueError):
            return
        self._set_selection(a, b)

    def _set_selection(self, a: int, b: int):
        if not self.series:
            return
        n = min(s.n_frames for s in self.series)
        a, b = sorted((min(max(a, 0), n - 1), min(max(b, 0), n - 1)))
        self.f0, self.f1 = a, b
        self.f0_var.set(a)
        self.f1_var.set(b)
        self._sync_temperature_range()
        self._draw_profile()
        self._redraw_map()

    def _select_temperature_range(self):
        try:
            start = float(self.temperature_from_var.get().replace(",", "."))
            end = float(self.temperature_to_var.get().replace(",", "."))
            if not (np.isfinite(start) and np.isfinite(end)):
                raise ValueError
        except ValueError:
            messagebox.showerror("Temperature range", "Enter two temperatures in °C.", parent=self)
            return
        try:
            a, b = self.f0_var.get(), self.f1_var.get()
        except tk.TclError:
            messagebox.showerror("Frame range", "Enter whole frame numbers.", parent=self)
            return
        self.temperature_limits = start, end
        self._set_selection(a, b)

    def _clear_temperature_range(self):
        self.temperature_limits = None
        self.temperature_from_var.set("")
        self.temperature_to_var.set("")
        self._sync_temperature_range()
        self._draw_profile()
        self._redraw_map()

    def _sync_temperature_range(self):
        self.temperature_frames = None
        values = self.temperature_of(self.series[0]) if self.series else None
        candidates = (np.flatnonzero(np.isfinite(values[self.f0:self.f1 + 1])) + self.f0
                      if values is not None else np.array([], dtype=int))
        state = "normal" if candidates.size else "disabled"
        for control in (self.temperature_from_entry, self.temperature_to_entry, self.temperature_apply):
            control.configure(state=state)
        self.temperature_clear.configure(state="normal" if candidates.size or self.temperature_limits else "disabled")
        if not candidates.size:
            self.temperature_match_var.set("No temperature in the selected frames." if self.series else "")
        elif self.temperature_limits is None:
            self.temperature_match_var.set("")
        else:
            start, end = self.temperature_limits
            temperatures = values[candidates]
            first = candidates[np.argmin(np.abs(temperatures - start))]
            end_errors = np.abs(temperatures - end)
            closest_ends = candidates[end_errors == end_errors.min()]
            # For repeated temperatures prefer a match after the start frame.
            after_start = closest_ends[closest_ends >= first]
            last = after_start[0] if after_start.size else closest_ends[0]
            a, b = sorted((int(first), int(last)))
            self.temperature_frames = a, b
            matched = f"Frames {a}–{b}   ({format_temperature(values[first])} → {format_temperature(values[last])} °C)"
            low, high = temperatures.min(), temperatures.max()
            if min(start, end) < low or max(start, end) > high:
                matched += f"\nAvailable: {format_temperature(low)} to {format_temperature(high)} °C"
            self.temperature_match_var.set(matched)

    def _visible_frame_range(self) -> tuple[int, int]:
        return self.temperature_frames or (self.f0, self.f1)

    # ---------------- map ----------------
    def _float_or_none(self, var: tk.StringVar) -> Optional[float]:
        s = var.get().strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    def _imode_changed(self):
        # contrast values are in the units of the shown quantity -> reset them
        self.vmin_var.set("")
        self.vmax_var.set("")
        self._redraw_map()

    def _map_matrix(self, s: Series):
        """Return (q, Z, frames) for the current q-range, frame selection and intensity mode."""
        qmin, qmax = self._float_or_none(self.qmin_var), self._float_or_none(self.qmax_var)
        m = np.ones_like(s.q, dtype=bool)
        if qmin is not None:
            m &= s.q >= qmin
        if qmax is not None:
            m &= s.q <= qmax
        first, last = self._visible_frame_range()
        frames = np.arange(first, last + 1)
        q = s.q[m]
        Z = self.corrected_I(s)[m][:, frames]
        mode = self.imode_var.get()
        if mode == "log10(I)":
            with np.errstate(divide="ignore", invalid="ignore"):
                Z = np.where(Z > 0, np.log10(np.where(Z > 0, Z, 1.0)), np.nan)
        elif mode == "I·q²":
            Z = Z * (q[:, None] ** 2)
        return q, Z, frames

    def _clim(self, Zs: list[np.ndarray]) -> tuple[float, float]:
        vmin, vmax = self._float_or_none(self.vmin_var), self._float_or_none(self.vmax_var)
        if vmin is None or vmax is None:
            vals = np.concatenate([z[np.isfinite(z)].ravel() for z in Zs]) if Zs else np.array([])
            if vals.size:
                try:
                    lo, hi = float(self.plo_var.get()), float(self.phi_var.get())
                except ValueError:
                    lo, hi = 1.0, 99.5
                a, b = np.percentile(vals, [lo, hi])
                vmin = a if vmin is None else vmin
                vmax = b if vmax is None else vmax
        if vmin is None or vmax is None or not vmax > vmin:
            vmin, vmax = (0.0, 1.0) if vmin is None or vmax is None else (vmin, vmin + 1e-12)
        return vmin, vmax

    def _auto_contrast(self):
        if not self.series:
            return
        self.vmin_var.set("")
        self.vmax_var.set("")
        vmin, vmax = self._clim([self._map_matrix(s)[1] for s in self.series])
        self.vmin_var.set(f"{vmin:.4g}")
        self.vmax_var.set(f"{vmax:.4g}")
        self._redraw_map()

    @staticmethod
    def _edges(c: np.ndarray) -> tuple[float, float]:
        if len(c) == 1:
            return c[0] - 0.5, c[0] + 0.5
        return c[0] - (c[1] - c[0]) / 2, c[-1] + (c[-1] - c[-2]) / 2

    def _x_coordinates(self, s: Series, frames: np.ndarray):
        """
        Decide the x coordinates for the map.
        Returns the x coordinates, column order, and axis label.
          kind 'value': x values are physical (T or t), strictly increasing after `order`
          kind 'frame': x = frame index; temperature mode also supplies the measured values
        """
        mode = self.xmode_var.get()
        T = self.temperature_of(s)
        if mode == "Time":
            t = self.time_of(s)
            if t is not None:
                tt = t[frames]
                if np.all(np.isfinite(tt)) and np.all(np.diff(tt) > 0):
                    return dict(kind="value", x=tt, order=np.arange(len(frames)), label="Time (min)")
            self.info_var.set(self.info_var.get().split("\n(")[0] + "\n(no usable time column: x = frame)")
            mode = "Frame"
        if mode == "Temperature" and T is not None:
            Tt = T[frames]
            d = np.diff(Tt)
            finite = np.all(np.isfinite(Tt))
            matching_limits = self.temperature_frames is not None
            descending = matching_limits and self.temperature_limits[0] > self.temperature_limits[1]
            if self.true_T_var.get() and finite and len(Tt) > 1 and (np.all(d > 0) or np.all(d < 0)):
                order = np.argsort(Tt)
                ordered = Tt[order]
                return dict(kind="value", x=ordered, order=order, label="Temperature (°C)",
                            temperature_samples=None,
                            temperature_borders=(ordered[0], ordered[-1]) if matching_limits else None,
                            reverse=descending)

            endpoints_available = np.isfinite(Tt[[0, -1]]).all()
            reverse = (matching_limits and endpoints_available and Tt[0] != Tt[-1]
                       and bool(Tt[0] > Tt[-1]) != descending)
            return dict(
                kind="frame", x=frames.astype(float), order=np.arange(len(frames)),
                label="Temperature (°C)",
                temperature_samples=(frames, Tt),
                temperature_borders=(frames[0], frames[-1]) if matching_limits and endpoints_available else None,
                reverse=reverse,
            )
        return dict(kind="frame", x=frames.astype(float), order=np.arange(len(frames)), label="Frame")

    def _reverse_map_x(self, coordinates) -> bool:
        return self.reverse_x_var.get() != coordinates.get("reverse", False)

    def _redraw_map(self):
        fig = self.map_fig
        fig.clear()
        self._map_axes = []
        self._map_xinfo.clear()
        self.export_previous_button.configure(state="normal" if self.series and "map" in self.image_exports else "disabled")
        if not self.series:
            self.map_canvas.draw_idle()
            return

        data = [self._map_matrix(s) for s in self.series]
        vmin_vmax_per = None
        if len(self.series) > 1 and (self._float_or_none(self.vmin_var) is None or self._float_or_none(self.vmax_var) is None):
            vmin_vmax_per = [self._clim([Z]) for _, Z, _ in data]  # auto contrast per detector
        clim_all = self._clim([Z for _, Z, _ in data])
        cmap = get_cmap(self.cmap_var.get(), self.cmap_rev_var.get())

        n = len(self.series)
        axes = fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
        cb_label = {"I": "I", "log10(I)": "log$_{10}$(I)", "I·q²": "I·q$^2$"}[self.imode_var.get()]

        for k, (ax, s, (q, Z, frames)) in enumerate(zip(axes, self.series, data)):
            if q.size == 0 or Z.size == 0:
                ax.text(0.5, 0.5, "no data in this q-range", transform=ax.transAxes, ha="center")
                continue
            xi = self._x_coordinates(s, frames)
            x = xi["x"]
            Zx = Z[:, xi["order"]]
            vmin, vmax = vmin_vmax_per[k] if vmin_vmax_per else clim_all

            im = NonUniformImage(ax, interpolation="nearest", cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
            im.set_data(x, q, np.ma.masked_invalid(Zx))
            x0, x1 = self._edges(x)
            y0, y1 = self._edges(q)
            im.set_extent((x0, x1, y0, y1))
            # The zoomed image can extend outside the axes, but its clipped
            # area should not change the space reserved for labels in exports.
            im.set_in_layout(False)
            ax.add_image(im)
            ax.set_xlim((x1, x0) if self._reverse_map_x(xi) else (x0, x1))
            ax.set_ylim(y0, y1)
            if "temperature_samples" in xi:
                locator = TemperatureLocator(xi["temperature_borders"], xi["temperature_samples"])
                ax.xaxis.set_major_locator(locator)
                ax.xaxis.set_major_formatter(FuncFormatter(locator.format_tick))
            ax.set_ylabel("q (Å$^{-1}$)")
            ax.set_title(f"{s.kind}: {s.name}\n{s.source}, frames {frames[0]}-{frames[-1]}", fontsize=9)
            fig.colorbar(im, ax=ax, label=cb_label, pad=0.01)
            self._map_axes.append(ax)
            self._map_xinfo[id(ax)] = (s, xi, frames)

        axes[-1].set_xlabel(self._map_xinfo[id(axes[-1])][1]["label"] if id(axes[-1]) in self._map_xinfo else "")
        self.map_canvas.draw_idle()

    def _on_map_click(self, ev):
        if ev.inaxes not in self._map_axes or ev.xdata is None or self.map_toolbar.mode:
            return
        s, xi, frames = self._map_xinfo[id(ev.inaxes)]
        if xi["kind"] == "frame":
            f = int(round(ev.xdata))
        else:
            j = int(np.argmin(np.abs(xi["x"] - ev.xdata)))
            f = int(frames[xi["order"][j]])
        f = min(max(f, 0), s.n_frames - 1)
        if self.baseline_win is not None and self.baseline_win.winfo_exists():
            self.baseline_win.set_frame(f, s)

    # ---------------- tools ----------------
    def _open_baseline(self):
        if not self.series:
            messagebox.showinfo("Baseline", "Open a sample first.")
            return
        if self.baseline_win is not None and self.baseline_win.winfo_exists():
            self.baseline_win.refresh_series()
            self.baseline_win.lift()
            return
        self.baseline_win = BaselineWindow(self)
        a, b = self._visible_frame_range()
        self.baseline_win.set_frame((a + b) // 2)

    def _save_fig(self, fig: Figure, what: str):
        if self.series:
            ImageExportWindow(self, fig, what)

    def _export_previous_map(self):
        settings = self.image_exports.get("map")
        if self.series and settings is not None:
            self._write_image(self.map_fig, "map", settings, self)

    def _write_image(self, fig: Figure, what: str, settings: ImageExportSettings, parent) -> bool:
        """Write an export copy with the requested layout and dimensions."""
        s = self.series[0]
        out = self._out_dir()
        initdir = out / "Images" if out is not None and (out / "Images").exists() else out
        previous_dir = self.image_export_dirs.get(what)
        if previous_dir is not None and previous_dir.is_dir():
            initdir = previous_dir
        kinds = "+".join(x.kind for x in self.series)
        first, last = self._visible_frame_range()
        fmt, extensions, raster = IMAGE_FORMATS[settings.format]
        p = filedialog.asksaveasfilename(
            parent=parent,
            title="Save map image" if what == "map" else "Save profile image",
            initialdir=str(initdir) if initdir else None,
            initialfile=f"{what}_{kinds}_{s.name}_f{first}-{last}{extensions[0]}",
            defaultextension=extensions[0],
            filetypes=[(settings.format, tuple(f"*{extension}" for extension in extensions))],
        )
        if not p:
            return False
        if Path(p).suffix.lower() not in extensions:
            messagebox.showerror("Export image", f"Use the {extensions[0]} extension for {settings.format}.", parent=parent)
            return False
        try:
            fig = prepare_image_export(fig, settings)
            # Use the complete canvas so the exported dimensions match the dialog.
            with matplotlib.rc_context({"savefig.bbox": None}):
                fig.savefig(p, format=fmt, dpi=settings.dpi if raster else 300)
        except (OSError, ValueError, RuntimeError, OverflowError, MemoryError) as error:
            messagebox.showerror("Export image", str(error), parent=parent)
            return False
        self.image_exports[what] = settings
        self.image_export_dirs[what] = Path(p).parent
        if what == "map":
            self.export_previous_button.configure(state="normal")
        return True

    def _export_shown(self):
        """Export the shown matrix: first row = x values (T / time / frame), first column = q."""
        if not self.series:
            return
        out = self._out_dir()
        for s in self.series:
            q, Z, frames = self._map_matrix(s)
            xi = self._x_coordinates(s, frames)
            if xi["kind"] == "frame":
                T = self.temperature_of(s)
                xrow = T[frames] if (self.xmode_var.get() == "Temperature" and T is not None) else frames.astype(float)
                Zx = Z
            else:
                xrow, Zx = xi["x"], Z[:, xi["order"]]
            if xi.get("temperature_borders") is not None and self._reverse_map_x(xi):
                xrow, Zx = xrow[::-1], Zx[:, ::-1]
            arr = np.vstack([np.concatenate(([0.0], xrow)), np.column_stack([q, Zx])])
            p = filedialog.asksaveasfilename(
                title=f"Export shown {s.kind} data",
                initialdir=str(out) if out else None,
                initialfile=f"shown_{s.kind}_{s.name}_f{frames[0]}-{frames[-1]}.csv",
                defaultextension=".csv",
                filetypes=[("CSV", "*.csv")],
            )
            if p:
                pd.DataFrame(arr).to_csv(p, index=False, header=False)

    def save_corrected(self, s: Series, parent=None):
        """Save the whole series minus its baseline, in the same format as the source file."""
        b = self.baseline_for(s)
        out = self._out_dir()
        target_dir = out / f"{s.source}_baseline" if out is not None else s.path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        p = filedialog.asksaveasfilename(
            parent=parent,
            title="Save baseline-corrected data",
            initialdir=str(target_dir),
            initialfile=f"{s.path.stem}_bl.csv",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not p:
            return
        I = s.I - b
        if s.source == "Combined":
            df = pd.DataFrame(I, columns=s.frame_names)
            df.insert(0, "q", s.q)
            df.to_csv(p, index=False)
        else:
            arr = np.column_stack([s.q, I])
            if s.embedded_T is not None:
                arr = np.vstack([np.concatenate(([0.0], s.embedded_T)), arr])
            pd.DataFrame(arr).to_csv(p, index=False, header=False)
        messagebox.showinfo("Saved", f"Baseline {b:.6g} subtracted.\n{p}", parent=parent)


def main():
    app = MapViewer(sys.argv[1] if len(sys.argv) > 1 else None)
    app.mainloop()


if __name__ == "__main__":
    main()

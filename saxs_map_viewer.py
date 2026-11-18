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

import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.image import NonUniformImage
from matplotlib.ticker import FuncFormatter, MaxNLocator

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
        cb.bind("<<ComboboxSelected>>", lambda e: self._refresh_names())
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
        self.map_toolbar = NavigationToolbar2Tk(self.map_canvas, map_frame, pack_toolbar=False)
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
        self.prof_toolbar = NavigationToolbar2Tk(self.prof_canvas, prof_frame, pack_toolbar=False)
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

        ttk.Label(box, text="Segments (click to select):").grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))
        self.seg_list = tk.Listbox(box, height=6, width=36, exportselection=False)
        self.seg_list.grid(row=2, column=0, columnspan=5, sticky="we")
        self.seg_list.bind("<<ListboxSelect>>", self._segment_listbox_clicked)
        ttk.Label(box, text="Isothermal tol. (°C/frame):").grid(row=3, column=0, columnspan=3, sticky="w")
        self.tol_var = tk.StringVar(value="0.1")
        ttk.Entry(box, textvariable=self.tol_var, width=7).grid(row=3, column=3, sticky="w")
        ttk.Label(box, text="Min. segment (frames):").grid(row=4, column=0, columnspan=3, sticky="w")
        self.minlen_var = tk.StringVar(value="5")
        ttk.Entry(box, textvariable=self.minlen_var, width=7).grid(row=4, column=3, sticky="w")
        ttk.Button(box, text="Detect", width=7, command=self._profile_changed).grid(row=3, column=4, rowspan=2)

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

        # baseline status + buttons
        box = ttk.LabelFrame(parent, text="Baseline / output", padding=6)
        box.pack(fill="x", pady=3)
        self.baseline_info = tk.StringVar(value="Baseline: none")
        ttk.Label(box, textvariable=self.baseline_info, wraplength=280).pack(anchor="w")
        ttk.Button(box, text="Baseline subtraction...", command=self._open_baseline).pack(fill="x", pady=2)
        ttk.Button(box, text="Save map image...", command=lambda: self._save_fig(self.map_fig, "map")).pack(fill="x", pady=2)
        ttk.Button(box, text="Save profile image...", command=lambda: self._save_fig(self.prof_fig, "Tprofile")).pack(fill="x", pady=2)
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

    def _refresh_names(self):
        out = self._out_dir()
        self.name_list.delete(0, "end")
        self._names = []
        if out is None or not out.exists():
            return
        items = list_series_names(out, self.source_var.get(), self._kinds())
        for name, kinds in items:
            self._names.append(name)
            tag = "" if len(self._kinds()) == 1 else f"   [{'+'.join(kinds)}]"
            self.name_list.insert("end", name + tag)
        if not items:
            self.info_var.set(f"No {self.source_var.get()} files for {self.kind_var.get()} in {out}.")

    def _load_selected(self):
        sel = self.name_list.curselection()
        out = self._out_dir()
        if not sel or out is None:
            return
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
                if s is not None:
                    loaded.append(s)
                    notes += [f"{kind}: {n}" for n in s.notes]
        finally:
            self.config(cursor="")
        if not loaded:
            return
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
        self.f0, self.f1 = 0, n - 1
        self.f0_var.set(self.f0)
        self.f1_var.set(self.f1)
        self._update_baseline_info()
        self._profile_changed(redraw_map=False)
        self._redraw_map()
        if self.baseline_win is not None and self.baseline_win.winfo_exists():
            self.baseline_win.refresh_series()
        if self.table_win is not None and self.table_win.winfo_exists():
            self.table_win.destroy()  # it belongs to the previous sample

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
        sel = np.zeros(n, dtype=bool)
        sel[self.f0:self.f1 + 1] = True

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
            ax.axvspan(x[self.f0], x[self.f1], color="gold", alpha=0.25, lw=0)
            self._l0 = ax.axvline(x[self.f0], color="red", lw=2)
            self._l1 = ax.axvline(x[self.f1], color="red", lw=2)
            title = "click a segment, drag the red lines to select frames"
        else:
            title = f"frames {self.f0}-{self.f1} in black ({xname} is not monotonic: select frames with Frame/Time as X)"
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
        self._draw_profile()
        self._redraw_map()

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
        frames = np.arange(self.f0, self.f1 + 1)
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
        Returns dict(kind=..., x=..., order=..., label=..., formatter=...)
          kind 'value': x values are physical (T or t), strictly increasing after `order`
          kind 'frame': x = frame index; optional tick formatter (temperature labels)
        """
        mode = self.xmode_var.get()
        T = self.temperature_of(s)
        if mode == "Time":
            t = self.time_of(s)
            if t is not None:
                tt = t[frames]
                if np.all(np.isfinite(tt)) and np.all(np.diff(tt) > 0):
                    return dict(kind="value", x=tt, order=np.arange(len(frames)), label="Time (min)", formatter=None)
            self.info_var.set(self.info_var.get().split("\n(")[0] + "\n(no usable time column: x = frame)")
            mode = "Frame"
        if mode == "Temperature" and T is not None:
            Tt = T[frames]
            d = np.diff(Tt)
            finite = np.all(np.isfinite(Tt))
            if self.true_T_var.get() and finite and len(Tt) > 1 and (np.all(d > 0) or np.all(d < 0)):
                order = np.argsort(Tt)
                return dict(kind="value", x=Tt[order], order=order, label="Temperature (°C)", formatter=None)

            span = np.nanmax(Tt) - np.nanmin(Tt) if np.isfinite(Tt).any() else 0
            fmt_str = "{:.0f}" if span >= 10 else "{:.1f}"

            def fmt(xv, _pos, T=T, a=frames[0], b=frames[-1]):
                i = int(round(xv))
                if a <= i <= b and np.isfinite(T[i]):
                    return fmt_str.format(T[i])
                return ""

            return dict(
                kind="frame", x=frames.astype(float), order=np.arange(len(frames)),
                label="Temperature (°C)\n(one column per frame, non-linear axis)", formatter=fmt,
            )
        return dict(kind="frame", x=frames.astype(float), order=np.arange(len(frames)), label="Frame", formatter=None)

    def _redraw_map(self):
        fig = self.map_fig
        fig.clear()
        self._map_axes = []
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
            ax.add_image(im)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            if self.reverse_x_var.get():
                ax.invert_xaxis()
            if xi["formatter"] is not None:
                ax.xaxis.set_major_locator(MaxNLocator(nbins="auto", integer=True))
                ax.xaxis.set_major_formatter(FuncFormatter(xi["formatter"]))
            ax.set_ylabel("q (Å$^{-1}$)")
            ax.set_title(f"{s.kind}: {s.name}\n{s.source}, frames {self.f0}-{self.f1}", fontsize=9)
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
        self.baseline_win.set_frame((self.f0 + self.f1) // 2)

    def _save_fig(self, fig: Figure, what: str):
        if not self.series:
            return
        s = self.series[0]
        out = self._out_dir()
        initdir = out / "Images" if out is not None and (out / "Images").exists() else out
        kinds = "+".join(x.kind for x in self.series)
        p = filedialog.asksaveasfilename(
            title=f"Save {what} image",
            initialdir=str(initdir) if initdir else None,
            initialfile=f"{what}_{kinds}_{s.name}_f{self.f0}-{self.f1}.png",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("SVG", "*.svg"), ("PDF", "*.pdf"), ("TIFF", "*.tif")],
        )
        if p:
            fig.savefig(p, dpi=300, bbox_inches="tight")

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
            arr = np.vstack([np.concatenate(([0.0], xrow)), np.column_stack([q, Zx])])
            p = filedialog.asksaveasfilename(
                title=f"Export shown {s.kind} data",
                initialdir=str(out) if out else None,
                initialfile=f"shown_{s.kind}_{s.name}_f{self.f0}-{self.f1}.csv",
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

"""Interactive frame-by-frame viewer for BUNDLE scattering measurements."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk

import numpy as np
import pandas as pd
from matplotlib import rcParams
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from pyfai_macro_normalization import prepare_background_on_data_grid
from saxs_map_viewer import Series, fit_to_screen, load_header_meta, natural_key, read_combined, read_normalized


SCALES = ("I(q)", "Log I vs q", "Log I vs log q", "I(q) × q²")
RESULT = re.compile(r"^([cn])_(SAXS|WAXS)_(.+)$", re.I)
CSV = [("Measurement CSV", "*.csv"), ("All files", "*.*")]


def read_measurement(path):
    path = Path(path).resolve()
    match = RESULT.match(path.stem)
    if match:
        prefix, kind, name = match.groups()
        normalized = prefix.lower() == "n"
    else:
        with path.open(encoding="utf-8-sig", errors="replace") as stream:
            first = re.split("[;,]", stream.readline())[0]
        try:
            float(first)
            normalized = True
        except ValueError:
            normalized = False
        kind, name = "", path.stem
    if normalized:
        q, values, temp = read_normalized(path)
        names = [f"Frame {i+1}" for i in range(values.shape[1])]
    else:
        q, values, names = read_combined(path)
        temp = None
    valid = np.flatnonzero(np.isfinite(q))
    if not valid.size or not values.shape[1]:
        raise ValueError("The file needs a q column and at least one intensity column.")
    idx = valid[np.argsort(q[valid], kind="stable")]
    meta, notes = load_header_meta(path.parent.parent / "Headers" / f"h_{name}.csv",
                                   None if normalized else names, len(names))
    return Series("Normalized" if normalized else "Combined", kind.upper(), name, path,
                  q[idx], values[idx], names, meta, temp, notes)


def read_header(series, path):
    meta, notes = load_header_meta(path, series.frame_names if series.source == "Combined" else None,
                                   series.n_frames)
    if meta.empty or not meta.notna().any().any():
        raise ValueError("The header contains no matching numeric frame data. " + " ".join(notes))
    return meta, notes


def transmission_photo(meta):
    for key in ("Photo", "Monitor"):
        if key not in meta:
            raise ValueError(f"Transmission scaling requires {key} in both headers.")
    photo = meta["Photo"].to_numpy(float)
    monitor = meta["Monitor"].to_numpy(float)
    valid = np.isfinite(photo) & (photo > 0) & np.isfinite(monitor) & (monitor > 0)
    return np.where(valid, photo, np.nan)


@dataclass
class Background:
    rows: slice
    profile: np.ndarray
    divisor: np.ndarray
    description: str
    transmission: bool
    source_path: Path


def make_background(sample, bg, first, last, transmission, coefficient, bg_meta):
    if not 1 <= first <= last <= bg.n_frames:
        raise ValueError(f"Choose an inclusive background range between 1 and {bg.n_frames}.")
    if sample.kind and bg.kind and sample.kind != bg.kind:
        raise ValueError("Choose a background from the same detector.")
    selected = slice(first - 1, last)
    values = bg.I[:, selected]
    valid = np.isfinite(values)
    divisor = np.ones(sample.n_frames)
    if transmission:
        photo = transmission_photo(sample.meta)
        bg_photo = transmission_photo(bg_meta.iloc[selected])
        # Normalize's transmission formula simplifies to I/Photo - B/BackPhoto.
        divisor = photo if sample.source == "Combined" else np.where(np.isfinite(photo), 1.0, np.nan)
        valid &= np.isfinite(bg_photo)
        weights = np.where(valid, bg_photo, 0)
        counts = np.where(valid, values, 0.0)
        if bg.source == "Normalized":
            counts *= weights
        mode = "transmission"
    else:
        if not np.isfinite(coefficient):
            raise ValueError("Enter a finite background coefficient.")
        counts = np.where(valid, values, 0) * coefficient
        weights = valid
        mode = f"× {coefficient:g}"
    denominator = weights.sum(axis=1)
    profile = np.full(bg.q.shape, np.nan, dtype=float)
    np.divide(counts.sum(axis=1), denominator, out=profile, where=denominator != 0)
    q, _, aligned, _ = prepare_background_on_data_grid(sample.q, sample.I, bg.q, profile)
    rows = slice(sample.q.searchsorted(q[0]), sample.q.searchsorted(q[-1], side="right"))
    description = f"{bg.path.name} [{first}–{last}] {mode}"
    usable = int(valid.any(axis=0).sum())
    if usable < last - first + 1:
        description += f" ({usable}/{last - first + 1} usable background frames)"
    return Background(rows, aligned, divisor, description, transmission, bg.path)


@dataclass
class Corrections:
    background: Background | None = None
    baseline: tuple | None = None  # q positions and intensities in linear units

    def curve(self, series, frame, subtract_baseline=True):
        q, intensity = series.q, series.I[:, frame]
        if self.background:
            bg = self.background
            q = q[bg.rows]
            intensity = intensity[bg.rows] / bg.divisor[frame] - bg.profile
        if self.baseline is not None and subtract_baseline:
            intensity = intensity - np.interp(q, *self.baseline)
        return q, intensity


def button(parent, text, command):
    widget = ttk.Button(parent, text=text, command=command)
    widget.pack(side="left", padx=2)
    return widget


@dataclass(eq=False)
class FixedTrace:
    q: np.ndarray
    intensity: np.ndarray
    label: str
    color: str
    visible: bool = True


class Viewer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("1D scattering viewer")
        fit_to_screen(self, 1280, 900)
        self.series = None
        self.paths = []
        self.results_folder = None
        self.settings = {}
        self.headers = {}
        self.fixed = []
        self.fixed_colors = cycle(rcParams["axes.prop_cycle"].by_key()["color"])
        self.fixed_legend_rows = []
        self.fixed_menu = tk.Menu(self, tearoff=False)
        self.anchors = None
        self.timer = None
        self.frame = 0
        self.has_view = False
        self.mode = tk.StringVar(value=SCALES[0])
        self.temp_visible = tk.BooleanVar(value=True)
        self.frame_text = tk.StringVar(value="1")
        self.temperature_col = tk.StringVar()
        self.message = tk.StringVar(value="Open a measurement or a results folder.")
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.close)

    def _build(self):
        top = ttk.Frame(self, padding=4)
        top.pack(fill="x")
        button(top, "Open folder…", self.choose_folder)
        button(top, "Open measurement…", self.choose_measurement)
        button(top, "Refresh", self.refresh)
        self.measurements = ttk.Combobox(top, state="readonly", width=32)
        self.measurements.pack(side="left", fill="x", expand=True, padx=4)
        self.measurements.bind("<<ComboboxSelected>>", lambda _: self.open_path(self.paths[self.measurements.current()]))
        button(top, "Open header…", self.choose_header)
        button(top, "Save series…", self.save)
        controls = ttk.Frame(self, padding=4)
        controls.pack(fill="x")
        scale = ttk.Combobox(controls, textvariable=self.mode, values=SCALES, state="readonly", width=16)
        scale.pack(side="left")
        scale.bind("<<ComboboxSelected>>", lambda _: self.draw(auto=True))
        button(controls, "Autoscale", lambda: self.draw(auto=True))
        button(controls, "Fix pattern", self.pin)
        button(controls, "Clear fixed", self.unpin)
        button(controls, "Constant baseline…", self.constant)
        self.points_button = button(controls, "Pick baseline points", self.pick_points)
        button(controls, "Background…", self.background_dialog)
        button(controls, "Reset corrections", self.reset)

        self.fig = Figure(figsize=(9, 6), constrained_layout=True)
        grid = self.fig.add_gridspec(2, 1, height_ratios=(4, 1))
        self.main_spec, self.full_spec = grid[0], grid[:]
        self.ax = self.fig.add_subplot(grid[0])
        self.temp_ax = self.fig.add_subplot(grid[1])
        self.temp_ax.set_navigate(False)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        ttk.Label(self, textvariable=self.message, wraplength=1050).pack(side="bottom", fill="x", padx=7)
        nav = ttk.Frame(self, padding=4)
        nav.pack(side="bottom", fill="x")
        self.play_button = button(nav, "Play", self.toggle_play)
        button(nav, "◀", lambda: self.goto(self.frame - 1))
        button(nav, "▶", lambda: self.goto(self.frame + 1))
        entry = ttk.Entry(nav, textvariable=self.frame_text, width=6)
        entry.pack(side="left")
        entry.bind("<Return>", self.enter_frame)
        self.count = ttk.Label(nav, text="/ 0")
        self.count.pack(side="left")
        self.slider = tk.Scale(nav, from_=1, to=1, orient="horizontal", showvalue=False, resolution=1,
                               command=lambda val: self.goto(int(float(val))-1))
        self.slider.pack(side="left", fill="x", expand=True, padx=5)
        ttk.Checkbutton(nav, text="Temperature program", variable=self.temp_visible,
                        command=self.draw).pack(side="left")
        self.temp_choices = ttk.Combobox(nav, state="readonly", width=13, textvariable=self.temperature_col)
        self.temp_choices.pack(side="left")
        self.temp_choices.bind("<<ComboboxSelected>>", lambda _: self.draw())
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.plot_click)
        self.bind("<Escape>", lambda _: self.cancel_points())
        self.bind("<Left>", lambda e: self.arrow_key(e, -1))
        self.bind("<Right>", lambda e: self.arrow_key(e, 1))
        self.draw()

    @property
    def corrections(self):
        return self.settings.setdefault(self.series.path, Corrections())

    def choose_folder(self):
        folder = filedialog.askdirectory(parent=self, title="Select Combined, Normalized, or OUT folder")
        if not folder:
            return
        root = Path(folder).resolve()
        paths = self.folder_measurements(root)
        if not paths:
            if not self.series:
                self.results_folder = root
            messagebox.showinfo("Open folder", "No BUNDLE scattering measurements found.", parent=self)
            return
        self.results_folder = root
        self.set_paths(paths)
        self.open_path(self.paths[0])

    @staticmethod
    def folder_measurements(root):
        paths = {p.resolve() for d in (root, root / "Combined", root / "Normalized") if d.is_dir()
                 for p in d.glob("*.csv") if RESULT.match(p.stem)}
        return sorted(paths, key=lambda p: (natural_key(p.name), p))

    def refresh(self):
        paths = {path for path in self.paths if path.is_file()}
        if self.results_folder:
            paths.update(self.folder_measurements(self.results_folder))
        if not paths:
            self.message.set("No measurement files found. Open a measurement or a results folder.")
            return
        current = self.series.path if self.series else None
        self.set_paths(sorted(paths, key=lambda p: (natural_key(p.name), p)))
        self.open_path(current if current in paths else self.paths[0], keep_view=True)

    def choose_measurement(self):
        name = filedialog.askopenfilename(parent=self, filetypes=CSV)
        if name:
            self.open_path(Path(name))

    def set_paths(self, paths):
        self.paths = paths
        self.measurements.configure(values=[p.name for p in paths])

    def open_path(self, path, keep_view=False):
        try:
            series = read_measurement(path)
            header = self.headers.get(series.path)
            if header:
                series.meta, series.notes = read_header(series, header)
        except Exception as exc:
            messagebox.showerror("Open measurement", str(exc), parent=self)
            return
        same = keep_view and self.series is not None and self.series.path == series.path
        frame = 0
        temperature = ""
        background_cleared = False
        if same:
            previous = self.series
            name = previous.frame_names[self.frame]
            frame = series.frame_names.index(name) if name in series.frame_names else min(self.frame, series.n_frames - 1)
            temperature = self.temperature_col.get()
            bg = self.corrections.background
            if bg is not None:
                keys = ["Photo", "Monitor"]
                changed_counters = (bg.transmission
                                    and not previous.meta.reindex(columns=keys).equals(series.meta.reindex(columns=keys)))
                changed_reference = (bg.source_path == series.path
                                     and not np.array_equal(previous.I, series.I, equal_nan=True))
                if (not np.array_equal(previous.q, series.q) or previous.n_frames != series.n_frames
                        or changed_counters or changed_reference):
                    self.corrections.background = None
                    background_cleared = True
        self.stop()
        self.series = series
        if series.path not in self.paths:
            self.set_paths([*self.paths, series.path])
        self.measurements.current(self.paths.index(series.path))
        if not same:
            self.anchors = None
            self.points_button.configure(text="Pick baseline points")
        self.frame = frame
        self.slider.configure(to=series.n_frames)
        self.slider.set(frame + 1)
        self.frame_text.set(str(frame + 1))
        self.count.configure(text=f"/ {series.n_frames}")
        self.temperature_options(temperature)
        self.draw()
        if keep_view:
            status = "Refreshed " + series.path.name
            if background_cleared:
                status += ". Reapply background subtraction to the updated measurement."
            self.message.set("    ·    ".join(filter(None, (status, self.message.get()))))

    def temperature_options(self, previous=""):
        s = self.series
        options = list(s.meta.columns)
        if s.embedded_T is not None:
            options.append("Embedded T")
        preferred = next((key for key in ("Tlinkam", "Embedded T", "Temperature")
                          if key in options), "")
        self.temp_choices.configure(values=options)
        self.temperature_col.set(previous if previous in options else
                                 preferred or next((c for c in options if "temp" in c.lower()), ""))

    def choose_header(self):
        if not self.series:
            return
        name = filedialog.askopenfilename(parent=self, title="Open measurement header", filetypes=CSV)
        if name:
            try:
                meta, notes = read_header(self.series, Path(name))
            except Exception as exc:
                messagebox.showerror("Open header", str(exc), parent=self)
                return
            self.series.meta = meta
            self.headers[self.series.path] = Path(name)
            # A transmission correction depends on the header in effect when applied.
            if self.corrections.background and self.corrections.background.transmission:
                self.corrections.background = None
            self.temperature_options()
            self.draw()
            if notes:
                self.message.set(" ".join(notes))

    def temperature(self):
        key = self.temperature_col.get()
        if key == "Embedded T":
            return self.series.embedded_T
        if key in self.series.meta:
            return self.series.meta[key].to_numpy(float)
        return None

    def goto(self, index):
        if not self.series:
            return
        index = min(max(index, 0), self.series.n_frames-1)
        self.frame_text.set(str(index+1))
        if index != self.frame:
            self.frame = index
            self.slider.set(index+1)
            self.draw()

    def enter_frame(self, _):
        try:
            self.goto(int(self.frame_text.get())-1)
        except ValueError:
            self.frame_text.set(str(self.frame+1))

    def arrow_key(self, event, step):
        if event.widget.winfo_class() not in ("TEntry", "Entry", "TCombobox"):
            self.goto(self.frame+step)

    def stop(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text="Play")

    def toggle_play(self):
        if self.timer is not None:
            self.stop()
        elif self.series and self.series.n_frames > 1:
            self.play_button.configure(text="Pause")
            self.advance()

    def advance(self):
        self.goto((self.frame+1) % self.series.n_frames)
        self.timer = self.after(220, self.advance)

    def close(self):
        self.stop()
        self.destroy()

    def draw(self, auto=False):
        limits = (self.ax.get_xlim(), self.ax.get_ylim()) if self.has_view and not auto else None
        self.ax.clear()
        self.fixed_legend_rows.clear()
        self.temp_ax.clear()
        self.temp_ax.set_navigate(False)
        s = self.series
        temp = self.temperature() if s else None
        show_temp = self.temp_visible.get() and temp is not None
        self.temp_ax.set_visible(show_temp)
        self.ax.set_subplotspec(self.main_spec if show_temp else self.full_spec)
        mode = self.mode.get()
        self.ax.set(xlabel="q (Å⁻¹)", ylabel="I(q) × q²" if mode == SCALES[3] else "I(q)")
        if not s:
            self.canvas.draw_idle()
            return
        log_x = mode == SCALES[2]
        log_y = mode in SCALES[1:3]
        if log_x:
            self.ax.set_xscale("log", nonpositive="mask")
        if log_y:
            self.ax.set_yscale("log", nonpositive="mask")
        q, y = self.corrections.curve(s, self.frame, subtract_baseline=self.anchors is None)
        has_values = False

        def plot(x, values, **kwargs):
            nonlocal has_values
            displayed = values*x*x if mode == SCALES[3] else values
            self.ax.plot(x, displayed, **kwargs)
            if not has_values and kwargs.get("visible", True):
                valid = np.isfinite(x) & np.isfinite(displayed)
                if log_x:
                    valid &= x > 0
                if log_y:
                    valid &= displayed > 0
                has_values = bool(valid.any())
        for trace in self.fixed:
            plot(trace.q, trace.intensity, lw=1, alpha=.75, label=trace.label,
                 color=trace.color, visible=trace.visible)
        plot(q, y, lw=1.4, color="#176a86", label=f"{s.path.stem} · {self.frame+1}")
        if self.anchors:
            points = sorted(self.anchors.items())
            x, values = np.array(points).T
            plot(x, values, color="#b44d26", marker="o", linestyle="--", label="Baseline points")
        if self.fixed or self.anchors:
            legend = self.ax.legend(fontsize=8)
            for trace, handle, label in zip(self.fixed, legend.get_lines(), legend.get_texts()):
                if not trace.visible:
                    handle.set_alpha(.25)
                    label.set_alpha(.45)
                self.fixed_legend_rows.append((trace, handle, label))
        if any(not trace.visible for trace in self.fixed):
            self.ax.relim(visible_only=True)
            self.ax.autoscale_view()
        self.ax.set_title(f"{s.path.stem}   ·   {s.frame_names[self.frame]}")
        if limits:
            self.ax.set_xlim(limits[0])
            self.ax.set_ylim(limits[1])
        elif log_y and not has_values:
            self.ax.set_ylim(1, 10)
        self.has_view = limits is not None or has_values
        if show_temp:
            frames = np.arange(1, s.n_frames+1)
            self.temp_ax.plot(frames, temp, color="#a35a32", lw=1.3)
            self.temp_ax.axvline(self.frame+1, color="#176a86")
            self.temp_ax.set(xlabel="Frame", ylabel=self.temperature_col.get(),
                             xlim=(0.5, s.n_frames+.5))
        bg = self.corrections.background
        status = []
        if not np.isfinite(y).any():
            status.append("No valid intensities for this frame")
        if bg:
            status.append("Background " + bg.description)
        if self.anchors is not None:
            status.append("Click points on the current curve, then Apply points. Esc cancels.")
        elif self.corrections.baseline is not None:
            status.append("Baseline applied")
        if self.temp_visible.get() and temp is None:
            status.append("Load a header or select a temperature column to see the program.")
        self.message.set("    ·    ".join(status))
        self.canvas.draw_idle()

    def plot_click(self, event):
        if not self.series or self.toolbar.mode:
            return
        if event.button in (1, 3) and self.fixed_legend_rows:
            renderer = self.canvas.get_renderer()
            for trace, handle, label in self.fixed_legend_rows:
                bounds = Bbox.union([artist.get_window_extent(renderer) for artist in (handle, label)])
                if bounds.contains(event.x, event.y):
                    if event.button == 1:
                        trace.visible = not trace.visible
                        self.draw()
                    else:
                        self.show_fixed_menu(trace, event.guiEvent)
                    return
        if event.button != 1 or event.xdata is None:
            return
        if event.inaxes is self.temp_ax:
            self.goto(round(event.xdata)-1)
        elif event.inaxes is self.ax and self.anchors is not None:
            q, y = self.corrections.curve(self.series, self.frame, False)
            idx = int(np.argmin(np.abs(q-event.xdata)))
            if np.isfinite(y[idx]):
                self.anchors[q[idx]] = y[idx]
                self.draw()

    def show_fixed_menu(self, trace, event):
        menu = self.fixed_menu
        menu.delete(0, "end")
        menu.add_command(label="Delete", command=lambda: self.delete_fixed(trace))
        menu.add_command(label="Change Colour…", command=lambda: self.change_fixed_color(trace))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def delete_fixed(self, trace):
        self.fixed.remove(trace)
        self.draw()

    def change_fixed_color(self, trace):
        _, color = colorchooser.askcolor(color=trace.color, title="Change trace colour", parent=self)
        if color:
            trace.color = color
            self.draw()

    def constant(self):
        if self.series:
            value = simpledialog.askfloat("Constant baseline", "Intensity to subtract from every frame",
                                          parent=self)
            if value is not None and np.isfinite(value):
                self.corrections.baseline = ([0.], [value])
                self.cancel_points()

    def pick_points(self):
        if not self.series:
            return
        self.stop()
        if self.anchors is None:
            self.anchors = {}
            self.points_button.configure(text="Apply points")
            self.draw()
        elif len(self.anchors) >= 2:
            self.corrections.baseline = tuple(np.array(sorted(self.anchors.items())).T)
            self.cancel_points()
        else:
            self.message.set("Select at least two different q positions, or press Esc to cancel.")

    def cancel_points(self):
        self.anchors = None
        self.points_button.configure(text="Pick baseline points")
        self.draw()

    def pin(self):
        if self.series:
            q, y = self.corrections.curve(self.series, self.frame, subtract_baseline=self.anchors is None)
            label = f"{self.series.path.stem} · {self.frame+1} (fixed)"
            self.fixed.append(FixedTrace(q.copy(), y.copy(), label, to_hex(next(self.fixed_colors))))
            self.draw()

    def unpin(self):
        self.fixed.clear()
        self.fixed_colors = cycle(rcParams["axes.prop_cycle"].by_key()["color"])
        self.draw()

    def reset(self):
        if self.series:
            self.settings[self.series.path] = Corrections()
            self.cancel_points()

    def save(self):
        if not self.series:
            return
        s = self.series
        name = filedialog.asksaveasfilename(parent=self, title="Save corrected series", filetypes=CSV,
                                            defaultextension=".csv", initialfile=s.path.stem+"_corrected.csv")
        if not name:
            return
        temporary = None
        try:
            if Path(name).resolve() == s.path:
                raise ValueError("Choose a new filename for the corrected series.")
            q, _ = self.corrections.curve(s, 0)
            matrix = np.column_stack([q]+[self.corrections.curve(s, i)[1] for i in range(s.n_frames)])
            if s.source == "Normalized" and s.embedded_T is not None:
                matrix = np.vstack((np.r_[0, s.embedded_T], matrix))
            with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=Path(name).parent,
                                    delete=False) as stream:
                temporary = Path(stream.name)
                pd.DataFrame(matrix, columns=["q", *s.frame_names]).to_csv(
                    stream, index=False, header=s.source=="Combined")
            temporary.replace(name)
            self.message.set(f"Saved {name}")
        except Exception as exc:
            messagebox.showerror("Save corrected series", str(exc), parent=self)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def background_dialog(self):
        if self.series:
            self.stop()
            BackgroundDialog(self)


class BackgroundDialog(tk.Toplevel):
    def __init__(self, viewer):
        super().__init__(viewer)
        self.title("Background subtraction")
        fit_to_screen(self, 850, 610)
        self.transient(viewer)
        self.grab_set()
        self.viewer = viewer
        self.sample = viewer.series
        self.bg = self.sample
        self.meta = self.bg.meta
        self.pending = None
        self.file_label = tk.StringVar(value=self.bg.path.name)
        self.header_label = tk.StringVar()
        self.first = tk.StringVar(value=str(viewer.frame+1))
        self.last = tk.StringVar(value=str(viewer.frame+1))
        self.factor = tk.StringVar(value="1")
        self.method = tk.StringVar(value="manual")
        self.note = tk.StringVar()
        box = ttk.Frame(self, padding=7)
        box.pack(fill="x")
        files = ttk.Frame(box)
        files.pack(fill="x")
        button(files, "Open background…", self.open_bg)
        button(files, "Use this measurement", lambda: self.set_bg(self.sample))
        ttk.Label(files, textvariable=self.file_label).pack(side="left", padx=5)
        headers = ttk.Frame(box)
        headers.pack(fill="x", pady=3)
        button(headers, "Background header…", self.open_header)
        ttk.Label(headers, textvariable=self.header_label).pack(side="left", padx=5)
        values = ttk.Frame(box)
        values.pack(fill="x")
        for text, var in (("First background frame", self.first), ("Last (inclusive)", self.last)):
            ttk.Label(values, text=text).pack(side="left", padx=3)
            ttk.Entry(values, width=6, textvariable=var).pack(side="left")
        mode = ttk.Frame(box)
        mode.pack(fill="x", pady=3)
        ttk.Radiobutton(mode, text="Manual coefficient", variable=self.method, value="manual").pack(side="left")
        self.factor_entry = ttk.Entry(mode, textvariable=self.factor, width=9)
        self.factor_entry.pack(side="left")
        ttk.Radiobutton(mode, text="Transmission (Photo and Monitor)", variable=self.method,
                        value="transmission").pack(side="left", padx=8)
        bottom = ttk.Frame(self, padding=6)
        bottom.pack(side="bottom", fill="x")
        button(bottom, "Apply to all frames", self.apply)
        button(bottom, "Cancel", self.close)
        ttk.Label(bottom, textvariable=self.note, wraplength=470).pack(side="left", padx=6)
        fig = Figure(figsize=(7, 4), constrained_layout=True)
        self.ax = fig.add_subplot()
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        bar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        bar.pack(side="bottom", fill="x")
        for var in (self.first, self.last, self.factor, self.method):
            var.trace_add("write", self.changed)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.describe_header()
        self.preview()

    def describe_header(self):
        ok = {"Photo", "Monitor"}.issubset(self.meta.columns)
        self.header_label.set("Photo and Monitor available" if ok else "Load Photo and Monitor for transmission")

    def set_bg(self, series):
        self.bg = series
        self.meta = series.meta
        self.file_label.set(f"{series.path.name}   ({series.n_frames} frames)")
        self.describe_header()
        frame = self.viewer.frame+1 if series.path == self.sample.path else 1
        self.first.set(str(frame))
        self.last.set(str(frame))

    def open_bg(self):
        name = filedialog.askopenfilename(parent=self, title="Open background measurement", filetypes=CSV)
        if name:
            try:
                self.set_bg(read_measurement(Path(name)))
            except Exception as exc:
                messagebox.showerror("Open background", str(exc), parent=self)

    def open_header(self):
        name = filedialog.askopenfilename(parent=self, title="Open background header", filetypes=CSV)
        if name:
            try:
                self.meta, notes = read_header(self.bg, Path(name))
                self.header_label.set(Path(name).name + (" · " + " ".join(notes) if notes else ""))
                self.changed()
            except Exception as exc:
                messagebox.showerror("Open background header", str(exc), parent=self)

    def changed(self, *_):
        if self.pending is not None:
            self.after_cancel(self.pending)
        self.pending = self.after(180, self.preview)

    def correction(self):
        use_transmission = self.method.get() == "transmission"
        if use_transmission and not {"Photo", "Monitor"}.issubset(self.sample.meta.columns):
            raise ValueError("Open the measurement header in the main viewer to use transmission scaling.")
        return make_background(self.sample, self.bg, int(self.first.get()), int(self.last.get()),
                               use_transmission, 1 if use_transmission else float(self.factor.get()), self.meta)

    def preview(self):
        self.pending = None
        self.factor_entry.configure(state="normal" if self.method.get()=="manual" else "disabled")
        self.ax.clear()
        self.ax.set(xlabel="q (Å⁻¹)", ylabel="Intensity")
        try:
            bg = self.correction()
            i = self.viewer.frame
            q = self.sample.q[bg.rows]
            sample = self.sample.I[bg.rows, i] / bg.divisor[i]
            self.ax.plot(q, sample, label=f"Measurement · frame {i+1}")
            self.ax.plot(q, bg.profile, label="Scaled background")
            self.ax.plot(q, sample-bg.profile, label="Difference")
            self.ax.legend()
            self.note.set("Preview over the overlapping q range. Baseline is applied after subtraction.")
        except (ValueError, OSError) as exc:
            self.note.set(str(exc))
        self.canvas.draw_idle()

    def apply(self):
        try:
            bg = self.correction()
        except (ValueError, OSError) as exc:
            messagebox.showerror("Background subtraction", str(exc), parent=self)
            return
        self.viewer.corrections.background = bg
        self.viewer.cancel_points()
        self.close()

    def close(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
        self.destroy()


if __name__ == "__main__":
    Viewer().mainloop()

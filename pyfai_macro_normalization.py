# normalize_series_gui.py
# ------------------------------------------------------------
# GUI tool to normalize integrated SAXS/WAXS combined CSVs.
#
# Input structure:
#   OUT/
#     Combined/
#       c_SAXS_<name>.csv
#       c_WAXS_<name>.csv
#     Headers/
#       h_<name>.csv    (same <name> for both SAXS and WAXS)
#
# Output:
#   OUT/Normalized/
#     n_SAXS_<name>.csv  or n_WAXS_<name>.csv
#   OUT/Images/
#     n_SAXS_<name>.png  or n_WAXS_<name>.png  (heatmap + temperature axis)
#
# Modes:
#   1) Without background subtraction:
#        data_norm[:, m] = I / Photo
#
#   2) With background subtraction:
#        data_norm[:, m] = (I/Monitor - t*(Back/BackMonitor)) * Monitor / Photo
#
#      where:
#        t = (Photo/Monitor) / (BackPhoto/BackMonitor)
#
#   Tlinkam is optional: without it the output has no temperature row
#   (first row) and a warning is shown.
#
# Important background-q handling:
#   - If background q-range is wider than data q-range:
#       background is interpolated onto the data q-grid.
#   - If background q-range is narrower than data q-range:
#       a warning is shown, and the DATA are limited to the overlapping
#       q-range of the background, then the background is interpolated.
#
# Requirements:
#   numpy, pandas, matplotlib
# ------------------------------------------------------------

from __future__ import annotations

import re
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd


import tkinter as tk
from tkinter import ttk, filedialog, messagebox


# ----------------------------- helpers -----------------------------

NO_T_WARNING = "No Tlinkam temperature"

def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def extract_series_name_from_combined(fname: str, kind: str) -> Optional[str]:
    # fname like: c_SAXS_BrijS20_iso10.csv  or c_WAXS_Empty_pan.csv
    prefix = f"c_{kind}_"
    if not fname.startswith(prefix):
        return None
    if not fname.lower().endswith(".csv"):
        return None
    return fname[len(prefix):-4]

def build_header_filename(series_name: str) -> str:
    return f"h_{series_name}.csv"


# ----------------------------- q-grid alignment -----------------------------

def prepare_background_on_data_grid(
    q_data: np.ndarray,
    I_data_2d: np.ndarray,
    q_back: np.ndarray,
    back_raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[str]]:
    """
    Align background to the data q-grid.

    Returns:
      q_used         : q grid after possible cropping
      I_data_used    : data intensities cropped to q_used
      back_used      : background interpolated onto q_used
      warn_msg       : message if data had to be cropped due to narrower background range

    Rules:
      - If background q-range fully covers data q-range:
          keep full data q-grid and interpolate background onto it.
      - If background q-range is narrower:
          crop data to overlap, warn user, and interpolate background there.
    """
    if q_data.ndim != 1 or q_back.ndim != 1:
        raise ValueError("q_data and q_back must be 1D arrays.")
    if I_data_2d.ndim != 2:
        raise ValueError("I_data_2d must be 2D (n_q, n_frames).")
    if len(q_data) != I_data_2d.shape[0]:
        raise ValueError("Length of q_data must match first dimension of I_data_2d.")
    if len(q_back) != len(back_raw):
        raise ValueError("Background q and intensity arrays must have the same length.")

    # Sort background if needed
    if np.any(np.diff(q_back) < 0):
        idx = np.argsort(q_back)
        q_back = q_back[idx]
        back_raw = back_raw[idx]

    # Sort data if needed (unlikely, but safe)
    if np.any(np.diff(q_data) < 0):
        idx = np.argsort(q_data)
        q_data = q_data[idx]
        I_data_2d = I_data_2d[idx, :]

    data_min, data_max = float(np.min(q_data)), float(np.max(q_data))
    back_min, back_max = float(np.min(q_back)), float(np.max(q_back))

    overlap_min = max(data_min, back_min)
    overlap_max = min(data_max, back_max)

    if overlap_max <= overlap_min:
        raise ValueError(
            "Data and background q-ranges do not overlap.\n"
            f"Data: [{data_min:.6g}, {data_max:.6g}], "
            f"Background: [{back_min:.6g}, {back_max:.6g}]"
        )

    warn_msg = None

    # Background covers full data range -> keep all data
    if back_min <= data_min and back_max >= data_max:
        q_used = q_data
        I_data_used = I_data_2d
        back_used = np.interp(q_used, q_back, back_raw)
        return q_used, I_data_used, back_used, warn_msg

    # Background range is narrower -> crop data to overlap
    mask = (q_data >= overlap_min) & (q_data <= overlap_max)
    if not np.any(mask):
        raise ValueError("No data points remain after limiting data to background q-range.")

    q_used = q_data[mask]
    I_data_used = I_data_2d[mask, :]
    back_used = np.interp(q_used, q_back, back_raw)

    warn_msg = (
        "Background q-range is narrower than the data q-range.\n"
        f"Data were limited to the background range.\n\n"
        f"Data q-range: [{data_min:.6g}, {data_max:.6g}]\n"
        f"Background q-range: [{back_min:.6g}, {back_max:.6g}]\n"
        f"Used q-range: [{q_used.min():.6g}, {q_used.max():.6g}]"
    )

    return q_used, I_data_used, back_used, warn_msg


# ----------------------------- core processing -----------------------------

def saxsproc_like_normalize(
    datafile: Path,
    infofile: Path,
    use_background: bool = True,
    backfile: Optional[Path] = None,
    infoback: Optional[Path] = None,
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Normalize combined data.

    Inputs:
      - datafile: combined CSV, col0=q, col1..=I(frame)
      - infofile: headers CSV; must contain: Photo; Tlinkam is optional
        (without it the output has no temperature row and a warning is returned)
      - if use_background=True:
          - infofile must also contain Monitor
          - backfile: combined CSV for background; uses col1 as background intensity vs q
          - infoback: headers CSV for background; must contain Photo, Monitor

    Returns:
      - out: (n_q+1) x (n_frames+1) array:
          row0 = [0, Tlinkam...]
          col0 = q
          body = normalized intensities
      - warn_msg: warning text if data had to be cropped to background q-range
    """

    data_table = pd.read_csv(datafile)
    info = pd.read_csv(infofile)

    # Sort like user's original script
    info = info.sort_values(by=info.columns[0], kind="mergesort").reset_index(drop=True)

    # Required columns (Tlinkam is optional: without it the temperature row is omitted)
    if "Photo" not in info.columns:
        raise KeyError(f"'Photo' column missing in infofile: {infofile.name}")
    has_T = "Tlinkam" in info.columns and pd.to_numeric(info["Tlinkam"], errors="coerce").notna().any()
    t_warn = None if has_T else (
        f"{NO_T_WARNING} in {infofile.name}: normalized file is written without the temperature row (first row)."
    )

    if use_background:
        if backfile is None or infoback is None:
            raise ValueError("Background subtraction is enabled, but backfile/infoback is missing.")

        if "Monitor" not in info.columns:
            raise KeyError(f"'Monitor' column missing in infofile: {infofile.name}")

        back_ground = pd.read_csv(backfile)
        back_info = pd.read_csv(infoback)
        back_info = back_info.sort_values(by=back_info.columns[0], kind="mergesort").reset_index(drop=True)

        for col in ("Photo", "Monitor"):
            if col not in back_info.columns:
                raise KeyError(f"'{col}' column missing in infoback: {infoback.name}")

        if back_ground.shape[1] < 2:
            raise ValueError(
                f"Backfile must have at least 2 columns (q, back). "
                f"Got {back_ground.shape[1]}"
            )

    photo_col = info["Photo"].to_numpy(dtype=float)
    temperature_col = (
        pd.to_numeric(info["Tlinkam"], errors="coerce").to_numpy(dtype=float) if has_T
        else np.full(len(info), np.nan)
    )

    # Data q and intensities
    q_data = data_table.iloc[:, 0].to_numpy(dtype=float)
    I_all = data_table.iloc[:, 1:].to_numpy(dtype=float)  # shape: (n_q, n_frames)

    n_q = I_all.shape[0]
    n_frames = I_all.shape[1]

    if len(photo_col) < n_frames:
        raise ValueError(
            "Infofile has fewer rows than frames in datafile.\n"
            f"Frames: {n_frames}, Info rows: {len(info)}"
        )

    warn_msg = None

    # --- no background subtraction ---
    if not use_background:
        q_used = q_data
        I_used = I_all

        data_norm = np.zeros((len(q_used), n_frames + 1), dtype=float)
        data_norm[:, 0] = q_used

        for i_frame in range(n_frames):
            denom_photo = photo_col[i_frame]
            if denom_photo == 0:
                raise ZeroDivisionError(f"Photo=0 at frame {i_frame} in {infofile.name}")

            I = I_used[:, i_frame]
            data_norm[:, i_frame + 1] = I / denom_photo

        return _with_temperature_row(data_norm, temperature_col, n_frames, has_T, t_warn, warn_msg)

    # --- with background subtraction ---
    monitor_col = info["Monitor"].to_numpy(dtype=float)

    if len(monitor_col) < n_frames:
        raise ValueError(
            "Infofile has fewer Monitor rows than frames in datafile.\n"
            f"Frames: {n_frames}, Monitor rows: {len(monitor_col)}"
        )

    q_back = back_ground.iloc[:, 0].to_numpy(dtype=float)
    back_raw = back_ground.iloc[:, 1].to_numpy(dtype=float)

    back_photo_col = back_info["Photo"].to_numpy(dtype=float)
    back_monitor_col = back_info["Monitor"].to_numpy(dtype=float)

    if len(back_photo_col) < 1 or len(back_monitor_col) < 1:
        raise ValueError("Background header file must have at least one row.")

    back_photo = float(back_photo_col[0])
    back_monitor = float(back_monitor_col[0])

    if back_photo == 0:
        raise ZeroDivisionError(f"Background Photo=0 in {infoback.name}")
    if back_monitor == 0:
        raise ZeroDivisionError(f"Background Monitor=0 in {infoback.name}")

    q_used, I_used, back_used, warn_msg = prepare_background_on_data_grid(
        q_data=q_data,
        I_data_2d=I_all,
        q_back=q_back,
        back_raw=back_raw,
    )

    data_norm = np.zeros((len(q_used), n_frames + 1), dtype=float)
    data_norm[:, 0] = q_used

    t = np.zeros(n_frames, dtype=float)

    for i_frame in range(n_frames):
        denom_photo = photo_col[i_frame]
        mon = monitor_col[i_frame]

        if denom_photo == 0:
            raise ZeroDivisionError(f"Photo=0 at frame {i_frame} in {infofile.name}")
        if mon == 0:
            raise ZeroDivisionError(f"Monitor=0 at frame {i_frame} in {infofile.name}")

        # t = (Photo/Monitor) / (BackPhoto/BackMonitor)
        t[i_frame] = (denom_photo / mon) / (back_photo / back_monitor)

        I = I_used[:, i_frame]

        data_norm[:, i_frame + 1] = (
            (I / mon) - t[i_frame] * (back_used / back_monitor)
        ) * mon / denom_photo

    return _with_temperature_row(data_norm, temperature_col, n_frames, has_T, t_warn, warn_msg)


def _with_temperature_row(data_norm, temperature_col, n_frames, has_T, t_warn, warn_msg):
    """Prepend the [0, T...] row when temperatures exist; merge the warnings."""
    if has_T:
        header_row = np.concatenate(([0.0], temperature_col[:n_frames]))
        out = np.vstack([header_row, data_norm])
    else:
        out = data_norm
    warns = [w for w in (t_warn, warn_msg) if w]
    return out, ("\n\n".join(warns) if warns else None)


def split_normalized(arr: np.ndarray):
    """
    Split a normalized array into (T or None, q, I).
    Files with temperatures have a first row [0, T1, T2, ...]; q values are never exactly 0.
    """
    if arr.shape[0] > 1 and arr[0, 0] == 0:
        return arr[0, 1:], arr[1:, 0], arr[1:, 1:]
    return None, arr[:, 0], arr[:, 1:]


def save_heatmap_with_temperature_axis(
    normalized: np.ndarray,
    out_png: Path,
    title: str = "",
    max_temp_ticks: int = 10,
):
    """
    normalized format:
      row0: [0, T1, T2, ...]
      col0: [0, q1, q2, ...]
      body: intensities
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, q, I = split_normalized(normalized)  # I shape: (n_q, n_frames); T is None without temperatures

    n_frames = I.shape[1]

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(
        I,
        aspect="auto",
        origin="lower",
        interpolation="nearest"
    )
    ax.set_title(title)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("q (1/Å)")
    fig.colorbar(im, ax=ax, label="Normalized intensity")

    if len(q) > 1:
        yticks = np.linspace(0, len(q) - 1, num=min(8, len(q)), dtype=int)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{q[i]:.3g}" for i in yticks])

    if T is None:
        ensure_dir(out_png.parent)
        fig.tight_layout()
        fig.savefig(out_png, dpi=200)
        plt.close(fig)
        return

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())

    if n_frames <= max_temp_ticks:
        xt = np.arange(n_frames)
    else:
        xt = np.linspace(0, n_frames - 1, num=max_temp_ticks, dtype=int)

    ax_top.set_xticks(xt)
    ax_top.set_xticklabels([f"{T[i]:.1f}" for i in xt])
    ax_top.set_xlabel("Temperature (Tlinkam)")

    ensure_dir(out_png.parent)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# ----------------------------- pairing model -----------------------------

@dataclass
class SeriesItem:
    kind: str          # "SAXS" or "WAXS"
    name: str
    combined_path: Path
    header_path: Optional[Path]


def scan_out_folder(out_folder: Path, kind: str) -> list[SeriesItem]:
    combined_dir = out_folder / "Combined"
    headers_dir = out_folder / "Headers"

    if not combined_dir.exists():
        return []
    ensure_dir(headers_dir)

    items: list[SeriesItem] = []
    pattern = f"c_{kind}_*.csv"
    for p in sorted(combined_dir.glob(pattern), key=lambda x: natural_key(x.name)):
        nm = extract_series_name_from_combined(p.name, kind)
        if nm is None:
            continue
        hname = build_header_filename(nm)
        hpath = headers_dir / hname
        items.append(
            SeriesItem(
                kind=kind,
                name=nm,
                combined_path=p,
                header_path=hpath if hpath.exists() else None,
            )
        )
    return items


# ----------------------------- GUI -----------------------------

class NormalizeGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Normalize Combined SAXS/WAXS")
        self.geometry("1220x800")

        self.msg_q: queue.Queue[tuple] = queue.Queue()
        self.worker: Optional[threading.Thread] = None
        self.stop_flag = threading.Event()

        self.items: list[SeriesItem] = []
        self.item_vars: dict[str, tk.BooleanVar] = {}

        self.kind_var = tk.StringVar(value="SAXS")
        self.use_background_var = tk.BooleanVar(value=True)

        self._build_ui()
        self.after(100, self._drain_ui_queue)

    def _build_ui(self):
        pad = {"padx": 8, "pady": 6}

        top = ttk.Frame(self)
        top.pack(fill="x", **pad)

        ttk.Label(top, text="OUT folder:").grid(row=0, column=0, sticky="w")
        self.out_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.out_var, width=85).grid(row=0, column=1, sticky="we", padx=6)
        ttk.Button(top, text="Browse...", command=self._pick_out).grid(row=0, column=2, padx=6)

        ttk.Label(top, text="View:").grid(row=1, column=0, sticky="w")
        kind_box = ttk.Combobox(top, textvariable=self.kind_var, values=["SAXS", "WAXS"], width=10, state="readonly")
        kind_box.grid(row=1, column=1, sticky="w", padx=6)
        kind_box.bind("<<ComboboxSelected>>", lambda e: self._refresh_list())

        ttk.Button(top, text="Refresh list", command=self._refresh_list).grid(row=1, column=2, padx=6)

        top.columnconfigure(1, weight=1)

        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True, **pad)

        # Left panel
        left = ttk.LabelFrame(mid, text="Combined series (tick to process)")
        left.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=6)

        btn_row = ttk.Frame(left)
        btn_row.pack(fill="x", padx=6, pady=6)
        ttk.Button(btn_row, text="Select all", command=lambda: self._select_all(True)).pack(side="left")
        ttk.Button(btn_row, text="Select none", command=lambda: self._select_all(False)).pack(side="left", padx=6)

        self.canvas = tk.Canvas(left, borderwidth=0, highlightthickness=0)
        self.scroll = ttk.Scrollbar(left, orient="vertical", command=self.canvas.yview)
        self.list_frame = ttk.Frame(self.canvas)

        self.list_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.list_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scroll.set)

        self.canvas.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self.scroll.pack(side="right", fill="y", pady=6)

        # Right panel
        right = ttk.LabelFrame(mid, text="Normalization settings")
        right.pack(side="right", fill="both", expand=True, padx=(8, 0), pady=6)

        ttk.Checkbutton(
            right,
            text="Subtract background",
            variable=self.use_background_var,
            command=self._toggle_background_controls
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=6, pady=(6, 10))

        ttk.Label(right, text="Background combined file:").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        self.back_comb_var = tk.StringVar()
        self.back_comb_box = ttk.Combobox(right, textvariable=self.back_comb_var, width=70, state="readonly")
        self.back_comb_box.grid(row=1, column=1, sticky="we", padx=6, pady=4)
        self.back_comb_box.bind("<<ComboboxSelected>>", lambda e: self._auto_pick_background_header())

        ttk.Label(right, text="Background header file:").grid(row=2, column=0, sticky="w", padx=6, pady=4)
        self.back_head_var = tk.StringVar()
        self.back_head_box = ttk.Combobox(right, textvariable=self.back_head_var, width=70, state="readonly")
        self.back_head_box.grid(row=2, column=1, sticky="we", padx=6, pady=4)

        self.warn_missing_hdr_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            right,
            text="Refuse processing if a selected file has no header pair",
            variable=self.warn_missing_hdr_var
        ).grid(row=3, column=0, columnspan=2, sticky="w", padx=6, pady=6)

        ttk.Label(right, text="Image temperature ticks (max):").grid(row=4, column=0, sticky="w", padx=6)
        self.max_ticks_var = tk.IntVar(value=10)
        ttk.Spinbox(right, from_=3, to=30, textvariable=self.max_ticks_var, width=6).grid(row=4, column=1, sticky="w", padx=6)

        right.columnconfigure(1, weight=1)

        bottom = ttk.Frame(self)
        bottom.pack(fill="both", expand=True, **pad)

        run_row = ttk.Frame(bottom)
        run_row.pack(fill="x", padx=6, pady=6)

        self.run_btn = ttk.Button(run_row, text="RUN NORMALIZATION", command=self._run)
        self.run_btn.pack(side="left")

        self.stop_btn = ttk.Button(run_row, text="STOP (after current file)", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)

        ttk.Label(run_row, text="Log:").pack(side="left", padx=12)

        self.log_text = tk.Text(bottom, height=16, wrap="word")
        self.log_text.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        self._toggle_background_controls()

    def _log(self, s: str):
        self.msg_q.put(("log", s))

    def _show_box(self, level: str, title: str, message: str):
        self.msg_q.put(("box", level, title, message))

    def _set_run_state(self, running: bool):
        if running:
            self.run_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
        else:
            self.run_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")

    def _drain_ui_queue(self):
        try:
            while True:
                item = self.msg_q.get_nowait()
                kind = item[0]

                if kind == "log":
                    msg = item[1]
                    self.log_text.insert("end", msg + "\n")
                    self.log_text.see("end")

                elif kind == "box":
                    _, level, title, message = item
                    if level == "warning":
                        messagebox.showwarning(title, message)
                    elif level == "error":
                        messagebox.showerror(title, message)
                    else:
                        messagebox.showinfo(title, message)

                elif kind == "run_state":
                    _, running = item
                    self._set_run_state(running)

        except queue.Empty:
            pass

        self.after(100, self._drain_ui_queue)

    def _pick_out(self):
        d = filedialog.askdirectory(title="Select OUT folder (contains Combined/ and Headers/)")
        if d:
            self.out_var.set(d)
            self._refresh_list()

    def _select_all(self, state: bool):
        for v in self.item_vars.values():
            v.set(state)

    def _stop(self):
        self.stop_flag.set()
        self._log("STOP requested: will stop after the current file.")

    def _refresh_list(self):
        out_folder = Path(self.out_var.get().strip())
        if not out_folder.exists():
            return

        kind = self.kind_var.get().strip()

        self.items = scan_out_folder(out_folder, kind)

        for w in self.list_frame.winfo_children():
            w.destroy()
        self.item_vars.clear()

        combined_paths = [it.combined_path.name for it in self.items]
        self.back_comb_box["values"] = combined_paths
        if combined_paths:
            if self.back_comb_var.get() not in combined_paths:
                self.back_comb_var.set(combined_paths[0])
        else:
            self.back_comb_var.set("")
        self._auto_pick_background_header()

        headers_dir = out_folder / "Headers"
        hdr_values = sorted([p.name for p in headers_dir.glob("h_*.csv")], key=natural_key)
        self.back_head_box["values"] = hdr_values

        for i, it in enumerate(self.items):
            key = it.combined_path.name
            v = tk.BooleanVar(value=False)
            self.item_vars[key] = v

            status = "OK" if it.header_path is not None else "NO HEADER"
            txt = f"{key}    -> {build_header_filename(it.name)}    [{status}]"

            cb = ttk.Checkbutton(self.list_frame, text=txt, variable=v)
            cb.grid(row=i, column=0, sticky="w", padx=6, pady=2)

        self._toggle_background_controls()

    def _auto_pick_background_header(self):
        out_folder = Path(self.out_var.get().strip())
        if not out_folder.exists():
            return

        kind = self.kind_var.get().strip()
        sel = self.back_comb_var.get().strip()
        if not sel:
            self.back_head_var.set("")
            return

        nm = extract_series_name_from_combined(sel, kind)
        if nm is None:
            self.back_head_var.set("")
            return

        guess = build_header_filename(nm)
        guess_path = out_folder / "Headers" / guess
        if guess_path.exists():
            self.back_head_var.set(guess)
        else:
            if self.back_head_var.get() == "":
                self.back_head_var.set("")

    def _toggle_background_controls(self):
        enabled = self.use_background_var.get()
        state = "readonly" if enabled else "disabled"
        self.back_comb_box.configure(state=state)
        self.back_head_box.configure(state=state)

    def _selected_items(self) -> list[SeriesItem]:
        selected = []
        selected_names = {k for k, v in self.item_vars.items() if v.get()}
        for it in self.items:
            if it.combined_path.name in selected_names:
                selected.append(it)
        return selected

    def _run(self):
        if self.worker and self.worker.is_alive():
            messagebox.showwarning("Busy", "A job is already running.")
            return

        out_folder = Path(self.out_var.get().strip())
        if not out_folder.exists():
            messagebox.showerror("Error", "OUT folder not found.")
            return

        kind = self.kind_var.get().strip()
        selected = self._selected_items()
        if not selected:
            messagebox.showerror("Error", "No series selected.")
            return

        use_background = self.use_background_var.get()
        back_comb_path = None
        back_head_path = None

        if use_background:
            back_comb_name = self.back_comb_var.get().strip()
            back_head_name = self.back_head_var.get().strip()

            if not back_comb_name:
                messagebox.showerror("Error", "Background combined file not selected.")
                return
            if not back_head_name:
                messagebox.showerror("Error", "Background header file not selected.")
                return

            back_comb_path = out_folder / "Combined" / back_comb_name
            back_head_path = out_folder / "Headers" / back_head_name

            if not back_comb_path.exists():
                messagebox.showerror("Error", f"Background combined not found:\n{back_comb_path}")
                return
            if not back_head_path.exists():
                messagebox.showerror("Error", f"Background header not found:\n{back_head_path}")
                return

        if self.warn_missing_hdr_var.get():
            missing = [it.combined_path.name for it in selected if it.header_path is None]
            if missing:
                messagebox.showerror(
                    "Missing headers",
                    "These selected files have no matching header pair:\n\n" + "\n".join(missing)
                )
                return

        self.stop_flag.clear()
        self.log_text.delete("1.0", "end")
        self.msg_q.put(("run_state", True))

        max_ticks = int(self.max_ticks_var.get())

        self.worker = threading.Thread(
            target=self._worker_run,
            args=(out_folder, kind, selected, use_background, back_comb_path, back_head_path, max_ticks),
            daemon=True,
        )
        self.worker.start()

    def _worker_run(
        self,
        out_folder: Path,
        kind: str,
        selected: list[SeriesItem],
        use_background: bool,
        back_comb_path: Optional[Path],
        back_head_path: Optional[Path],
        max_ticks: int,
    ):
        try:
            self._log("=== START NORMALIZATION ===")
            self._log(f"OUT: {out_folder}")
            self._log(f"Kind: {kind}")
            self._log(f"Background subtraction: {'ON' if use_background else 'OFF'}")
            if use_background:
                self._log(f"Background: {back_comb_path.name} + {back_head_path.name}")
            self._log(f"Targets: {len(selected)}")

            out_norm = ensure_dir(out_folder / "Normalized")
            out_img = ensure_dir(out_folder / "Images")
            no_T: list[str] = []

            for i, it in enumerate(selected, start=1):
                if self.stop_flag.is_set():
                    self._log("STOP: breaking before next file.")
                    break

                if it.header_path is None:
                    self._log(f"[{i}/{len(selected)}] SKIP (no header): {it.combined_path.name}")
                    continue

                self._log(f"\n--- [{i}/{len(selected)}] {it.combined_path.name} ---")
                self._log(f"Header: {it.header_path.name}")

                norm, warn_msg = saxsproc_like_normalize(
                    datafile=it.combined_path,
                    infofile=it.header_path,
                    use_background=use_background,
                    backfile=back_comb_path,
                    infoback=back_head_path,
                )

                if warn_msg:
                    self._log("WARNING: " + warn_msg.replace("\n", " | "))
                    if NO_T_WARNING in warn_msg:
                        no_T.append(it.combined_path.name)
                    other = [w for w in warn_msg.split("\n\n") if NO_T_WARNING not in w]
                    if other:
                        self._show_box(
                            "warning",
                            "Background q-range is narrower",
                            f"{it.combined_path.name}\n\n" + "\n\n".join(other)
                        )

                out_csv = out_norm / f"n_{kind}_{it.name}.csv"
                pd.DataFrame(norm).to_csv(out_csv, index=False, header=False)
                self._log(f"Saved: {out_csv.name}  shape={norm.shape}")

                out_png = out_img / f"n_{kind}_{it.name}.png"
                save_heatmap_with_temperature_axis(
                    normalized=norm,
                    out_png=out_png,
                    title=f"Normalized {kind}: {it.name}",
                    max_temp_ticks=max_ticks,
                )
                self._log(f"Image : {out_png.name}")

            if no_T:
                self._show_box(
                    "warning",
                    "No temperature (Tlinkam)",
                    "These files were normalized WITHOUT the temperature row (first row),\n"
                    "because their header file has no Tlinkam values:\n\n" + "\n".join(no_T)
                    + "\n\nIn the map viewer you can give the temperature with a frame/temperature table.",
                )

            self._log("\n=== DONE ===")

        except Exception as e:
            self._log(f"\nERROR: {repr(e)}")
            self._show_box("error", "Normalization error", repr(e))
        finally:
            self.msg_q.put(("run_state", False))


def main():
    app = NormalizeGUI()
    app.mainloop()


if __name__ == "__main__":
    main()

# pyfai_macro_proc.py  (BUNDLE version, based on pyfai_macro_proc_v4-azimrange.py)
# ------------------------------------------------------------
# GUI: discover SAXS/WAXS or Lima detector folders, integrate their frames with
# pyFAI, combine profiles into CSV, and optionally extract detector headers.
#
# BUNDLE additions:
# - option to keep the temporary per-frame .dat files (OUT/Temp/<kind>/<program>/)
# - optional normalization of the combined CSVs right after the run
#   (divide by Photo, or background subtraction with a chosen background combined file),
#   using pyfai_macro_normalization.py from the same folder
# - header browser: pick header fields from an EDF or Lima detector file
#
# Key notes:
# - q-range field can be left blank -> parsed as None -> pyFAI uses full available q-range
# - azimuth range field can be left blank -> parsed as None -> pyFAI uses full available azimuth range
# - azimuth range is passed to pyFAI in DEGREES via azimuth_range=(chi_min, chi_max)
# - npt (number of points in 1D integration) is configurable for SAXS and WAXS (default 1000)
# - Program list panel supports vertical + horizontal scrollbars
# - GUI updates are main-thread only (thread-safe), worker uses queue + after()
#
# Requirements:
#   pip install pyfai fabio h5py numpy pandas matplotlib
# ------------------------------------------------------------

from __future__ import annotations

import os
import queue
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Tuple

import numpy as np
import pandas as pd

import fabio

from saxs_detector_frames import open_detector_frames
from saxs_program_files import (
    LIMA_FOLDERS, ProgramEntry, detector_files_in, discover_program_folders_direct_children,
    discover_program_folders_recursive, find_program_mask, natural_key, parse_float_range,
)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Sibling module of the BUNDLE (normalization core functions)
sys.path.insert(0, str(Path(__file__).resolve().parent))

DETECTOR_FILE_TYPES = [("Detector images", "*.edf *.h5"), ("All files", "*.*")]


# ============================================================
# Helpers
# ============================================================

def ensure_dir(p: Path) -> Path:
    """Create directory (including parents) if missing."""
    p.mkdir(parents=True, exist_ok=True)
    return p


def sanitize_suffix(text: str) -> str:
    """Make suffix file-name safe."""
    s = text.strip()
    if not s:
        return ""
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    s = s.strip("_")
    return s


def parse_q_range(text: str) -> Optional[Tuple[float, float]]:
    """
    Parse q-range text.
    Accepted examples:
        0.02, 2.5
        0.02 2.5
        0.02;2.5

    Returns:
        (qmin, qmax) if provided
        None if blank -> pyFAI full available range
    """
    return parse_float_range(text, "q-range")


def output_name_with_suffix(prefix: str, base_name: str, suffix: str, ext: str = ".csv") -> str:
    """Build output filename with optional suffix."""
    sf = sanitize_suffix(suffix)
    if sf:
        return f"{prefix}_{base_name}_{sf}{ext}"
    return f"{prefix}_{base_name}{ext}"


def program_series_name(entry: ProgramEntry) -> str:
    if any((entry.program_dir / folder).is_dir() for folder in LIMA_FOLDERS.values()):
        return f"{entry.program_dir.parent.name}_{entry.program_name}"
    return entry.program_name


def frame_stem(path: Path, index: int) -> str:
    return f"{path.stem}_{index:04d}" if path.suffix.lower() == ".h5" else path.stem


# ============================================================
# pyFAI integration
# ============================================================

def integrate_frame_to_dat(
    data: np.ndarray,
    out_dat_path: Path,
    ai,
    q_range: Optional[Tuple[float, float]] = None,
    azimuth_range: Optional[Tuple[float, float]] = None,
    npt: int = 1000,
    mask_array: Optional[np.ndarray] = None,
):
    """
    Integrate one detector frame to 1D and save as .dat (q, I).
    If q_range is None -> pyFAI uses full available radial range.
    If azimuth_range is None -> pyFAI uses full available azimuth range.
    azimuth_range is in degrees.
    """
    if mask_array is None:
        raise ValueError("Integration requires a mask.")

    res = ai.integrate1d_ng(
        data,
        npt=npt,
        unit="q_A^-1",
        radial_range=q_range,           # None => full available q-range
        azimuth_range=azimuth_range,    # None => full available azimuth range; values in degrees
        correctSolidAngle=True,
        mask=mask_array,
        method=("full", "histogram", "cython"),
    )

    arr = np.column_stack([res.radial, res.intensity])
    np.savetxt(out_dat_path, arr, fmt="%.10g")


def run_pyfai_integrate_batch_python(
    detector_files: list[Path],
    poni_file: Path,
    out_dir: Path,
    q_range: Optional[Tuple[float, float]],
    azimuth_range: Optional[Tuple[float, float]],
    mask_file: Optional[Path],
    npt: int = 1000,
    log=lambda s: None,
    stop_requested=lambda: False,
) -> list[Path]:
    """Integrate detector files one frame at a time."""
    if not detector_files:
        raise FileNotFoundError("No detector files provided for integration.")

    if mask_file is None or not mask_file.is_file():
        raise FileNotFoundError(f"Cannot find integration mask: {mask_file}")
    log(f"Loading mask: {mask_file}")
    with fabio.open(str(mask_file)) as mask_img:
        mask_array = np.asarray(mask_img.data)

    out_dir = ensure_dir(out_dir).resolve()
    poni_file = poni_file.resolve()

    log(f"Loading PONI: {poni_file}")
    import pyFAI

    ai = pyFAI.load(str(poni_file))

    if q_range is None:
        log("q-range: None (full available range will be used)")
    else:
        log(f"q-range: {q_range[0]} to {q_range[1]} Å^-1")

    if azimuth_range is None:
        log("azimuth range: None (full available azimuth range will be used)")
    else:
        log(f"azimuth range: {azimuth_range[0]} to {azimuth_range[1]} deg")

    log(f"npt (1D points): {npt}")

    profiles = []
    for path in detector_files:
        if stop_requested():
            return profiles
        is_hdf5 = path.suffix.lower() == ".h5"
        with open_detector_frames(path) as (nframes, read_frame):
            frame_count = nframes if is_hdf5 else 1
            for index in range(frame_count):
                if stop_requested():
                    return profiles
                data = read_frame(index)
                if data is None or data.ndim != 2 or data.shape != mask_array.shape:
                    shape = None if data is None else data.shape
                    raise ValueError(f"{path.name}, frame {index + 1}: image shape {shape} "
                                     f"does not match mask shape {mask_array.shape}.")
                out_dat = out_dir / f"{frame_stem(path, index)}.dat"
                if out_dat.exists():
                    raise ValueError(f"Two input frames produce the same profile name: {out_dat.name}")
                integrate_frame_to_dat(
                    data=data,
                    out_dat_path=out_dat,
                    ai=ai,
                    q_range=q_range,
                    azimuth_range=azimuth_range,
                    npt=npt,
                    mask_array=(mask_array != 0) | (data < 0) if is_hdf5 else mask_array,
                )
                profiles.append(out_dat)
                if len(profiles) % 20 == 0:
                    log(f" Integrated {len(profiles)} frames ({path.name}, frame {index + 1}/{frame_count})")
    log(f" Integrated {len(profiles)} frames from {len(detector_files)} files")
    return profiles


# ============================================================
# Combining .dat files
# ============================================================

def read_two_columns(path: Path, x_name: str = "q") -> pd.DataFrame:
    """Read 2-column whitespace file and name intensity col by file stem."""
    df = pd.read_csv(
        path,
        comment="#",
        sep=r"\s+",
        header=None,
        names=[x_name, path.stem],
        engine="python",
        encoding="latin1",
    )
    df[x_name] = pd.to_numeric(df[x_name], errors="coerce")
    df[path.stem] = pd.to_numeric(df[path.stem], errors="coerce")
    df = df.dropna(subset=[x_name, path.stem]).sort_values(x_name).reset_index(drop=True)
    return df


def combine_dat_strict(
    dat_files: list[Path],
    x_name: str = "q",
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> pd.DataFrame:
    """
    Combine many .dat files into one dataframe:
      q | file1 | file2 | ...

    Requires identical q-grid in all files.
    """
    if not dat_files:
        raise FileNotFoundError("No .dat files found to combine.")

    dat_files = sorted(dat_files, key=lambda p: natural_key(p.name))
    base = read_two_columns(dat_files[0], x_name=x_name)
    base_x = base[x_name].to_numpy()

    data = {x_name: base_x, dat_files[0].stem: base[dat_files[0].stem].to_numpy()}

    for p in dat_files[1:]:
        cur = read_two_columns(p, x_name=x_name)
        cur_x = cur[x_name].to_numpy()
        same = (len(cur_x) == len(base_x)) and np.allclose(cur_x, base_x, rtol=rtol, atol=atol)
        if not same:
            raise ValueError(
                f"X grid mismatch while combining:\n"
                f"  Reference: {dat_files[0].name}\n"
                f"  Current  : {p.name}\n"
                f"Fix: use identical integration settings (same q-range/npt/unit/azimuth-range)."
            )
        data[p.stem] = cur[p.stem].to_numpy()

    return pd.DataFrame(data)


# ============================================================
# Header extraction
# ============================================================

def detector_header(path: Path, scan_blocks=()) -> tuple[int, dict]:
    """Read detector metadata and any verified matching per-frame scan fields."""
    if path.suffix.lower() != ".h5":
        with fabio.open(str(path)) as image:
            return 1, dict(image.header)

    import h5py

    from saxs_hdf5_headers import align_scan_headers, lima_header_fields

    with h5py.File(path, "r") as source:
        nframes, fields = lima_header_fields(source)
    return nframes, {**fields, **align_scan_headers(scan_blocks, nframes)}


def header_columns(keys: list[str]) -> dict[str, str]:
    """Resolve plain field names and explicit CSV-column=HDF5-field mappings."""
    columns = {}
    for key in keys:
        column, separator, field = map(str.strip, key.partition("="))
        if not column or (separator and not field):
            raise ValueError(f"Invalid header selection: {key!r}.")
        columns[column] = field if separator else column
    return columns


def extract_headers(
    detector_files: list[Path],
    header_keys: list[str],
    out_csv: Path,
    log=lambda s: None,
) -> None:
    """Export one row per frame, aligned with the BLISS virtual dataset when present."""
    from saxs_hdf5_headers import find_scan_headers, header_value

    scan_matches = find_scan_headers(detector_files)
    columns = header_columns(header_keys)
    rows = []
    unavailable = set()
    for i, path in enumerate(detector_files, start=1):
        is_hdf5 = path.suffix.lower() == ".h5"
        try:
            nframes, header = detector_header(path, scan_matches.get(path.resolve(), ()))
        except Exception as e:
            if is_hdf5:
                raise ValueError(f"Cannot read header for {path.name}: {e}") from e
            log(f"WARNING: header read failed for {path.name}: {e}")
            nframes, header = 1, {}
        if is_hdf5:
            unavailable.update(field for field in columns.values() if field not in header)
        values = {column: header.get(field) if is_hdf5 else header.get(field, header.get(column))
                  for column, field in columns.items()}
        for index in range(nframes):
            row = {"file": f"{frame_stem(path, index)}{path.suffix}"}
            for column, value in values.items():
                frame_value = header_value(value, index)
                row[column] = "" if frame_value is None else str(frame_value).strip()
            rows.append(row)

        if i % 50 == 0 or i == len(detector_files):
            log(f" Header extraction {i}/{len(detector_files)} files")
    if unavailable:
        log(f" HDF5 metadata lacks these fields in one or more files: {', '.join(sorted(unavailable))}")

    df = pd.DataFrame(rows, columns=["file", *columns])
    ensure_dir(out_csv.parent)
    df.to_csv(out_csv, index=False)
    log(f" Extracted headers for {len(df)} frames")


# ============================================================
# Settings
# ============================================================

@dataclass
class JobSettings:
    use_root_scan: bool
    input_folder: Path

    out_base: Path
    add_to_name: str

    do_saxs: bool
    do_waxs: bool

    saxs_poni: Optional[Path]
    waxs_poni: Optional[Path]

    # None means full available q-range (pyFAI default)
    saxs_qrange: Optional[Tuple[float, float]]
    waxs_qrange: Optional[Tuple[float, float]]

    # None means full available azimuth range (pyFAI default); values in degrees
    saxs_azimuth_range: Optional[Tuple[float, float]]
    waxs_azimuth_range: Optional[Tuple[float, float]]

    use_global_mask: bool
    global_mask_saxs: Optional[Path]
    global_mask_waxs: Optional[Path]

    extract_headers_flag: bool
    header_keys: list[str]

    x_name: str = "q"
    csv_sep: str = ","

    npt_saxs: int = 1000
    npt_waxs: int = 1000

    keep_temp: bool = False

    # Normalization after combining
    do_normalize: bool = False
    norm_mode: str = "photo"              # "photo" or "background"
    bg_combined_saxs: Optional[Path] = None
    bg_combined_waxs: Optional[Path] = None
    bg_header_saxs: Optional[Path] = None  # None -> auto: <OUT>/Headers/h_<bg name>.csv
    bg_header_waxs: Optional[Path] = None
    norm_images: bool = True


# ============================================================
# Header browser
# ============================================================

class HeaderBrowser(tk.Toplevel):
    """
    Show the header keys and values of an EDF or Lima file and let the user pick keys
    for extraction. Selected keys are written back into `keys_var`
    (comma-separated, existing keys are kept unless 'Replace' is used).
    """

    def __init__(self, master, path: Path, keys_var: tk.StringVar):
        super().__init__(master)
        self.title("Detector headers")
        self.geometry("950x620")
        self.keys_var = keys_var
        self.views = {}
        self.header: dict[str, str] = {}

        top = ttk.Frame(self)
        top.pack(fill="x", padx=8, pady=6)
        self.file_label = ttk.Label(top, text="")
        self.file_label.pack(side="left", fill="x", expand=True)
        ttk.Button(top, text="Open other file...", command=self._pick_other).pack(side="right")
        self.entry_box = ttk.Combobox(top, state="readonly", width=26)
        self.entry_box.bind("<<ComboboxSelected>>", self._show_entry)

        flt = ttk.Frame(self)
        flt.pack(fill="x", padx=8)
        ttk.Label(flt, text="Filter:").pack(side="left")
        self.filter_var = tk.StringVar()
        self.filter_var.trace_add("write", lambda *_: self._fill())
        ttk.Entry(flt, textvariable=self.filter_var, width=30).pack(side="left", padx=6)
        ttk.Label(flt, text="(Ctrl/Shift-click for multiple; double-click toggles a key)").pack(side="left")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=8, pady=6)
        self.tree = ttk.Treeview(body, columns=("key", "value"), show="headings", selectmode="extended")
        self.tree.heading("key", text="Key")
        self.tree.heading("value", text="Value / first frame")
        self.tree.column("key", width=360, anchor="w")
        self.tree.column("value", width=520, anchor="w")
        sy = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sy.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.tree.bind("<Double-1>", self._toggle_clicked)
        self.tree.tag_configure("chosen", background="#cfe8ff")

        ttk.Label(self, text="Fields to export (use column=field to rename a CSV column)").pack(anchor="w", padx=8)
        ttk.Entry(self, textvariable=self.keys_var).pack(fill="x", padx=8)

        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=8, pady=8)
        ttk.Button(btns, text="Add selected", command=lambda: self._apply(replace=False)).pack(side="left")
        ttk.Button(btns, text="Replace with selected", command=lambda: self._apply(replace=True)).pack(side="left", padx=6)
        ttk.Button(btns, text="Close", command=self.destroy).pack(side="right")

        self._load(path)

    def _current_keys(self) -> list[str]:
        return [k.strip() for k in self.keys_var.get().split(",") if k.strip()]

    def _load(self, path: Path):
        try:
            if path.suffix.lower() == ".h5":
                from saxs_hdf5_headers import browser_headers

                self.views = browser_headers(path)
            else:
                _, header = detector_header(path)
                self.views = {path.name: header}
        except Exception as e:
            messagebox.showerror("Header read failed", f"{path}\n\n{e}", parent=self)
            self.views = {path.name: {}}

        self.entry_box["values"] = list(self.views)
        self.entry_box.current(0)
        if len(self.views) > 1:
            self.entry_box.pack(side="left", padx=(0, 8), before=self.file_label)
        else:
            self.entry_box.pack_forget()
        self._show_entry()

    def _show_entry(self, _event=None):
        fields = self.views[self.entry_box.get()]
        if fields.get("instrument/name") == "ESRF-BM26":
            # The BM26 manual identifies photo as the beamstop diode and i1 as incident intensity.
            aliases = {}
            for name, path in (("Photo", "measurement/photoD1"), ("Monitor", "measurement/i1")):
                if path in fields and name not in fields:
                    aliases[f"{name}={path}"] = fields[path]
            fields = {**aliases, **fields}

        self.header = {}
        for key, value in fields.items():
            first = value[0] if isinstance(value, np.ndarray) else value
            self.header[str(key)] = "" if first is None else str(first).strip()
        self.file_label.configure(text=f"{self.entry_box.get()}   ({len(self.header)} fields)")
        self._fill()

    def _fill(self):
        self.tree.delete(*self.tree.get_children())
        flt = self.filter_var.get().strip().lower()
        chosen = set(self._current_keys())
        for k, v in self.header.items():
            if flt and flt not in k.lower() and flt not in v.lower():
                continue
            self.tree.insert("", "end", iid=k, values=(k, v), tags=("chosen",) if k in chosen else ())

    def _pick_other(self):
        p = filedialog.askopenfilename(
            parent=self, title="Select a detector, scan or index file", filetypes=DETECTOR_FILE_TYPES
        )
        if p:
            self._load(Path(p))

    def _toggle_clicked(self, event):
        k = self.tree.identify_row(event.y)
        if not k:
            return
        keys = self._current_keys()
        if k in keys:
            keys.remove(k)
        else:
            keys.append(k)
        self.keys_var.set(",".join(keys))
        self._fill()

    def _apply(self, replace: bool):
        sel = list(self.tree.selection())
        if not sel:
            return
        keys = [] if replace else self._current_keys()
        for k in sel:
            if k not in keys:
                keys.append(k)
        self.keys_var.set(",".join(keys))
        self._fill()


# ============================================================
# GUI
# ============================================================

class IntegrateGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("pyFAI Macro Processor (recursive + per-program masks)")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1280, int(sw * 0.92)), min(900, int(sh * 0.92) - 40)
        self.geometry(f"{w}x{h}+{max((sw - w) // 2, 0)}+{max((sh - h) // 2 - 20, 0)}")

        self.msg_q: queue.Queue[str] = queue.Queue()
        self.worker: Optional[threading.Thread] = None
        self.stop_flag = threading.Event()
        self.closing = False

        self.program_vars: dict[str, tk.BooleanVar] = {}
        self.program_map: dict[str, ProgramEntry] = {}
        self.program_rows = {}

        self._program_canvas_window = None
        self._log_after_id = None

        self._build_ui()

        self._log_after_id = self.after(100, self._drain_log_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------- Thread-safe GUI helpers ----------------

    def _ui_call(self, func, *args, **kwargs):
        """Run a GUI operation safely in the main Tk thread."""
        if self.closing:
            return
        try:
            self.after(0, lambda: func(*args, **kwargs))
        except Exception:
            pass

    def _set_run_state(self, running: bool):
        """Enable/disable RUN/STOP buttons (main thread only)."""
        if self.closing:
            return
        self.run_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")

    def _on_close(self):
        self.closing = True
        self.stop_flag.set()

        try:
            if self._log_after_id is not None:
                self.after_cancel(self._log_after_id)
                self._log_after_id = None
        except Exception:
            pass

        try:
            self._unbind_program_mousewheel()
        except Exception:
            pass

        try:
            self.destroy()
        except Exception:
            pass

    # ---------------- UI construction ----------------

    def _build_ui(self):
        pad = {"padx": 8, "pady": 6}

        top = ttk.Frame(self)
        top.pack(fill="x", **pad)

        self.use_root_scan_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            top,
            text="Recursive root scan mode (find program folders anywhere below selected folder)",
            variable=self.use_root_scan_var
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=4)

        ttk.Label(top, text="Input folder (root or sample folder):").grid(row=1, column=0, sticky="w")
        self.input_folder_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.input_folder_var, width=95).grid(row=1, column=1, sticky="we", padx=6)
        ttk.Button(top, text="Browse...", command=self._pick_input_folder).grid(row=1, column=2, sticky="e")

        ttk.Label(top, text="OUT base folder:").grid(row=2, column=0, sticky="w")
        self.out_base_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.out_base_var, width=95).grid(row=2, column=1, sticky="we", padx=6)
        ttk.Button(top, text="Browse...", command=self._pick_out_base).grid(row=2, column=2, sticky="e")

        ttk.Label(top, text="Add to name (optional suffix):").grid(row=3, column=0, sticky="w")
        self.add_to_name_var = tk.StringVar(value="")
        ttk.Entry(top, textvariable=self.add_to_name_var, width=40).grid(row=3, column=1, sticky="w", padx=6)

        top.columnconfigure(1, weight=1)

        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True, **pad)

        # Left panel: program folders list
        left = ttk.LabelFrame(mid, text="Program folders to process")
        left.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=6)

        btn_row = ttk.Frame(left)
        btn_row.pack(fill="x", padx=6, pady=6)
        ttk.Button(btn_row, text="Refresh list", command=self._refresh_programs).pack(side="left")
        ttk.Button(btn_row, text="Select all", command=lambda: self._select_all(True)).pack(side="left", padx=6)
        ttk.Button(btn_row, text="Select none", command=lambda: self._select_all(False)).pack(side="left")

        display = ttk.Frame(left)
        display.pack(fill="x", padx=6)
        self.names_only = tk.BooleanVar(value=False)
        self.show_processed = tk.BooleanVar(value=False)
        ttk.Checkbutton(display, text="Program names only", variable=self.names_only).pack(side="left")
        ttk.Checkbutton(display, text="Show integrated detectors (I)", variable=self.show_processed).pack(side="left")

        prog_list_container = ttk.Frame(left)
        prog_list_container.pack(fill="both", expand=True, padx=6, pady=6)

        self.program_canvas = tk.Canvas(prog_list_container, borderwidth=0, highlightthickness=0)
        self.program_scroll_y = ttk.Scrollbar(prog_list_container, orient="vertical", command=self.program_canvas.yview)
        self.program_scroll_x = ttk.Scrollbar(prog_list_container, orient="horizontal", command=self.program_canvas.xview)

        self.program_frame = ttk.Frame(self.program_canvas)
        self.program_frame.columnconfigure(0, weight=1)

        self.program_frame.bind(
            "<Configure>",
            lambda e: self.program_canvas.configure(scrollregion=self.program_canvas.bbox("all"))
        )

        self._program_canvas_window = self.program_canvas.create_window(
            (0, 0), window=self.program_frame, anchor="nw"
        )

        self.program_canvas.configure(
            yscrollcommand=self.program_scroll_y.set,
            xscrollcommand=self.program_scroll_x.set,
        )

        self.program_canvas.grid(row=0, column=0, sticky="nsew")
        self.program_scroll_y.grid(row=0, column=1, sticky="ns")
        self.program_scroll_x.grid(row=1, column=0, sticky="ew")

        prog_list_container.rowconfigure(0, weight=1)
        prog_list_container.columnconfigure(0, weight=1)

        self.program_canvas.bind("<Enter>", self._bind_program_mousewheel)
        self.program_canvas.bind("<Leave>", self._unbind_program_mousewheel)
        self.program_canvas.bind("<Configure>", self._on_program_canvas_configure)

        # Right panel: settings
        right_box = ttk.LabelFrame(mid, text="Processing settings")
        right_box.pack(side="right", fill="both", expand=True, padx=(8, 0), pady=6)

        nb = ttk.Notebook(right_box)
        nb.pack(fill="both", expand=True, padx=4, pady=4)
        tab_integ = ttk.Frame(nb)
        tab_post = ttk.Frame(nb)
        nb.add(tab_integ, text="Integration")
        nb.add(tab_post, text="Headers & normalization")

        right = tab_integ
        row = 0

        self.do_saxs_var = tk.BooleanVar(value=True)
        self.do_waxs_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(right, text="Process SAXS", variable=self.do_saxs_var).grid(row=row, column=0, sticky="w", padx=6, pady=4)
        ttk.Checkbutton(right, text="Process WAXS", variable=self.do_waxs_var).grid(row=row, column=1, sticky="w", padx=6, pady=4)
        row += 1

        ttk.Label(right, text="SAXS PONI file:").grid(row=row, column=0, sticky="w", padx=6)
        self.saxs_poni_var = tk.StringVar()
        ttk.Entry(right, textvariable=self.saxs_poni_var, width=56).grid(row=row, column=1, sticky="we", padx=6)
        ttk.Button(right, text="Browse...", command=lambda: self._pick_file(self.saxs_poni_var, [("PONI", "*.poni"), ("All", "*.*")])).grid(row=row, column=2, padx=6)
        row += 1

        ttk.Label(right, text="SAXS q-range qmin,qmax [Å⁻¹] (blank = full):").grid(row=row, column=0, sticky="w", padx=6)
        self.saxs_qrange_var = tk.StringVar(value="")
        ttk.Entry(right, textvariable=self.saxs_qrange_var, width=20).grid(row=row, column=1, sticky="w", padx=6)
        row += 1

        ttk.Label(right, text="SAXS azimuth χmin,χmax [deg] (blank = full):").grid(row=row, column=0, sticky="w", padx=6)
        self.saxs_azimuth_var = tk.StringVar(value="")
        ttk.Entry(right, textvariable=self.saxs_azimuth_var, width=20).grid(row=row, column=1, sticky="w", padx=6)
        row += 1

        ttk.Label(right, text="SAXS number of points in 1D (npt):").grid(row=row, column=0, sticky="w", padx=6)
        self.saxs_npt_var = tk.IntVar(value=1000)
        ttk.Spinbox(right, from_=50, to=100000, increment=50, textvariable=self.saxs_npt_var, width=12).grid(row=row, column=1, sticky="w", padx=6)
        row += 1

        ttk.Label(right, text="WAXS PONI file:").grid(row=row, column=0, sticky="w", padx=6)
        self.waxs_poni_var = tk.StringVar()
        ttk.Entry(right, textvariable=self.waxs_poni_var, width=56).grid(row=row, column=1, sticky="we", padx=6)
        ttk.Button(right, text="Browse...", command=lambda: self._pick_file(self.waxs_poni_var, [("PONI", "*.poni"), ("All", "*.*")])).grid(row=row, column=2, padx=6)
        row += 1

        ttk.Label(right, text="WAXS q-range qmin,qmax [Å⁻¹] (blank = full):").grid(row=row, column=0, sticky="w", padx=6)
        self.waxs_qrange_var = tk.StringVar(value="")
        ttk.Entry(right, textvariable=self.waxs_qrange_var, width=20).grid(row=row, column=1, sticky="w", padx=6)
        row += 1

        ttk.Label(right, text="WAXS azimuth χmin,χmax [deg] (blank = full):").grid(row=row, column=0, sticky="w", padx=6)
        self.waxs_azimuth_var = tk.StringVar(value="")
        ttk.Entry(right, textvariable=self.waxs_azimuth_var, width=20).grid(row=row, column=1, sticky="w", padx=6)
        row += 1

        ttk.Label(right, text="WAXS number of points in 1D (npt):").grid(row=row, column=0, sticky="w", padx=6)
        self.waxs_npt_var = tk.IntVar(value=1000)
        ttk.Spinbox(right, from_=50, to=100000, increment=50, textvariable=self.waxs_npt_var, width=12).grid(row=row, column=1, sticky="w", padx=6)
        row += 1

        self.use_global_mask_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            right,
            text="Use one global mask per detector (unchecked = auto-find per-program masks)",
            variable=self.use_global_mask_var
        ).grid(row=row, column=0, columnspan=3, sticky="w", padx=6, pady=6)
        row += 1

        ttk.Label(right, text="Global SAXS mask:").grid(row=row, column=0, sticky="w", padx=6)
        self.global_mask_saxs_var = tk.StringVar()
        ttk.Entry(right, textvariable=self.global_mask_saxs_var, width=56).grid(row=row, column=1, sticky="we", padx=6)
        ttk.Button(right, text="Browse...", command=lambda: self._pick_file(self.global_mask_saxs_var, [("EDF", "*.edf"), ("All", "*.*")])).grid(row=row, column=2, padx=6)
        row += 1

        ttk.Label(right, text="Global WAXS mask:").grid(row=row, column=0, sticky="w", padx=6)
        self.global_mask_waxs_var = tk.StringVar()
        ttk.Entry(right, textvariable=self.global_mask_waxs_var, width=56).grid(row=row, column=1, sticky="we", padx=6)
        ttk.Button(right, text="Browse...", command=lambda: self._pick_file(self.global_mask_waxs_var, [("EDF", "*.edf"), ("All", "*.*")])).grid(row=row, column=2, padx=6)
        row += 1

        ttk.Label(right, text="Combine x-column name (usually q):").grid(row=row, column=0, sticky="w", padx=6)
        self.xname_var = tk.StringVar(value="q")
        ttk.Entry(right, textvariable=self.xname_var, width=12).grid(row=row, column=1, sticky="w", padx=6)
        row += 1

        ttk.Label(right, text="CSV separator (',' or ';'):").grid(row=row, column=0, sticky="w", padx=6)
        self.sep_var = tk.StringVar(value=",")
        ttk.Entry(right, textvariable=self.sep_var, width=12).grid(row=row, column=1, sticky="w", padx=6)
        row += 1

        self.keep_temp_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            right,
            text="Keep temporary per-frame .dat files (OUT/Temp/<kind>/<program>/)",
            variable=self.keep_temp_var,
        ).grid(row=row, column=0, columnspan=3, sticky="w", padx=6, pady=4)
        row += 1

        right.columnconfigure(1, weight=1)

        # ---- Tab 2: headers + normalization ----
        right = tab_post
        row = 0

        self.headers_flag_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(right, text="Extract detector headers", variable=self.headers_flag_var).grid(row=row, column=0, sticky="w", padx=6, pady=4)
        row += 1

        ttk.Label(right, text="Header keys (comma-separated):").grid(row=row, column=0, sticky="w", padx=6)
        self.header_keys_var = tk.StringVar(value="Monitor,Photo,DSTlink,Tlinkam,epoch")
        ttk.Entry(right, textvariable=self.header_keys_var, width=56).grid(row=row, column=1, sticky="we", padx=6)
        ttk.Button(right, text="Browse detector headers...", command=self._open_header_browser).grid(row=row, column=2, padx=6)
        row += 1

        ttk.Label(
            right,
            text="Tip: 'epoch' (or 'time_of_day') gives the acquisition time used by the 2D map viewer.",
            foreground="gray40",
        ).grid(row=row, column=0, columnspan=3, sticky="w", padx=6, pady=(0, 8))
        row += 1

        norm_box = ttk.LabelFrame(right, text="Normalize combined frames after the run (-> OUT/Normalized)")
        norm_box.grid(row=row, column=0, columnspan=3, sticky="we", padx=6, pady=6)
        row += 1

        nrow = 0
        self.do_norm_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            norm_box,
            text="Normalize (needs headers with Photo; + Monitor for background; Tlinkam optional -> temperature row)",
            variable=self.do_norm_var,
            command=self._toggle_norm_controls,
        ).grid(row=nrow, column=0, columnspan=3, sticky="w", padx=6, pady=4)
        nrow += 1

        self.norm_mode_var = tk.StringVar(value="photo")
        ttk.Radiobutton(
            norm_box, text="Divide by Photo only", value="photo",
            variable=self.norm_mode_var, command=self._toggle_norm_controls,
        ).grid(row=nrow, column=0, sticky="w", padx=6)
        ttk.Radiobutton(
            norm_box, text="Subtract background (empty measurement)", value="background",
            variable=self.norm_mode_var, command=self._toggle_norm_controls,
        ).grid(row=nrow, column=1, sticky="w", padx=6)
        nrow += 1

        self.bg_comb_saxs_var = tk.StringVar()
        self.bg_head_saxs_var = tk.StringVar()
        self.bg_comb_waxs_var = tk.StringVar()
        self.bg_head_waxs_var = tk.StringVar()
        self._norm_widgets: list = []

        for label, var, ftypes in (
            ("SAXS background combined (c_SAXS_*.csv):", self.bg_comb_saxs_var, [("Combined CSV", "c_SAXS_*.csv"), ("CSV", "*.csv")]),
            ("SAXS background header (blank = auto h_<name>.csv):", self.bg_head_saxs_var, [("Header CSV", "h_*.csv"), ("CSV", "*.csv")]),
            ("WAXS background combined (c_WAXS_*.csv):", self.bg_comb_waxs_var, [("Combined CSV", "c_WAXS_*.csv"), ("CSV", "*.csv")]),
            ("WAXS background header (blank = auto h_<name>.csv):", self.bg_head_waxs_var, [("Header CSV", "h_*.csv"), ("CSV", "*.csv")]),
        ):
            ttk.Label(norm_box, text=label).grid(row=nrow, column=0, sticky="w", padx=6)
            e = ttk.Entry(norm_box, textvariable=var, width=50)
            e.grid(row=nrow, column=1, sticky="we", padx=6, pady=2)
            b = ttk.Button(norm_box, text="Browse...", command=lambda v=var, f=ftypes: self._pick_out_file(v, f))
            b.grid(row=nrow, column=2, padx=6)
            self._norm_widgets.extend([e, b])
            nrow += 1

        ttk.Label(
            norm_box,
            text="The background may be one of the programs processed in this run: normalization runs after all programs.",
            foreground="gray40",
        ).grid(row=nrow, column=0, columnspan=3, sticky="w", padx=6)
        nrow += 1

        self.norm_images_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(norm_box, text="Also save heatmap PNGs (-> OUT/Images)", variable=self.norm_images_var).grid(
            row=nrow, column=0, columnspan=3, sticky="w", padx=6, pady=4
        )
        nrow += 1
        norm_box.columnconfigure(1, weight=1)

        right.columnconfigure(1, weight=1)
        self._toggle_norm_controls()

        # Bottom block
        bottom = ttk.Frame(self)
        bottom.pack(fill="both", expand=True, **pad)

        run_row = ttk.Frame(bottom)
        run_row.pack(fill="x", padx=6, pady=6)

        self.run_btn = ttk.Button(run_row, text="RUN", command=self._run)
        self.run_btn.pack(side="left")

        self.stop_btn = ttk.Button(run_row, text="STOP (after current step)", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)

        ttk.Label(run_row, text="Log:").pack(side="left", padx=12)

        self.log_text = tk.Text(bottom, height=8, wrap="word")
        self.log_text.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        for variable in (self.names_only, self.show_processed, self.do_saxs_var, self.do_waxs_var,
                         self.use_global_mask_var, self.out_base_var):
            variable.trace_add("write", self._update_program_rows)

    # ---------------- Scroll helpers ----------------

    def _on_program_canvas_configure(self, _event):
        try:
            self.program_canvas.configure(scrollregion=self.program_canvas.bbox("all"))
        except Exception:
            pass

    def _bind_program_mousewheel(self, _event=None):
        self.program_canvas.bind_all("<MouseWheel>", self._on_program_mousewheel)
        self.program_canvas.bind_all("<Shift-MouseWheel>", self._on_program_shiftwheel)
        self.program_canvas.bind_all("<Button-4>", self._on_program_mousewheel_linux)
        self.program_canvas.bind_all("<Button-5>", self._on_program_mousewheel_linux)

    def _unbind_program_mousewheel(self, _event=None):
        try:
            self.program_canvas.unbind_all("<MouseWheel>")
            self.program_canvas.unbind_all("<Shift-MouseWheel>")
            self.program_canvas.unbind_all("<Button-4>")
            self.program_canvas.unbind_all("<Button-5>")
        except Exception:
            pass

    def _on_program_mousewheel(self, event):
        if event.delta:
            self.program_canvas.yview_scroll(int(-event.delta / 120), "units")

    def _on_program_shiftwheel(self, event):
        if event.delta:
            self.program_canvas.xview_scroll(int(-event.delta / 120), "units")

    def _on_program_mousewheel_linux(self, event):
        if event.num == 4:
            self.program_canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self.program_canvas.yview_scroll(1, "units")

    # ---------------- Logging ----------------

    def _log(self, msg: str):
        if self.closing:
            return
        self.msg_q.put(msg)

    def _drain_log_queue(self):
        if self.closing:
            return
        try:
            while True:
                msg = self.msg_q.get_nowait()
                self.log_text.insert("end", msg + "\n")
                self.log_text.see("end")
        except queue.Empty:
            pass
        self._log_after_id = self.after(100, self._drain_log_queue)

    # ---------------- File/folder pickers ----------------

    def _pick_input_folder(self):
        d = filedialog.askdirectory(title="Select root/sample folder")
        if d:
            self.input_folder_var.set(d)
            self._refresh_programs()

    def _pick_out_base(self):
        d = filedialog.askdirectory(title="Select OUT base folder")
        if d:
            self.out_base_var.set(d)

    def _pick_file(self, var: tk.StringVar, filetypes):
        p = filedialog.askopenfilename(title="Select file", filetypes=filetypes)
        if p:
            var.set(p)

    def _pick_out_file(self, var: tk.StringVar, filetypes):
        """File picker that starts in OUT/Combined or OUT/Headers when they exist."""
        out = Path(self.out_base_var.get().strip()) if self.out_base_var.get().strip() else None
        initial = None
        if out is not None:
            sub = "Headers" if filetypes and filetypes[0][1].startswith("h_") else "Combined"
            for cand in (out / sub, out):
                if cand.exists():
                    initial = str(cand)
                    break
        p = filedialog.askopenfilename(title="Select file", filetypes=filetypes, initialdir=initial)
        if p:
            var.set(p)

    def _toggle_norm_controls(self):
        on = self.do_norm_var.get() and self.norm_mode_var.get() == "background"
        for w in self._norm_widgets:
            w.configure(state="normal" if on else "disabled")

    def _open_header_browser(self):
        """Browse a detector file in the first selected or listed program."""
        candidates = self._selected_programs() or list(self.program_map.values())
        first_file = None
        for entry in candidates:
            for kind in ("SAXS", "WAXS"):
                files = detector_files_in(entry.program_dir, kind)
                if files:
                    first_file = files[0]
                    break
            if first_file:
                break
        if first_file is None:
            p = filedialog.askopenfilename(title="Select a detector, scan or index file", filetypes=DETECTOR_FILE_TYPES)
            if not p:
                return
            first_file = Path(p)
        HeaderBrowser(self, first_file, self.header_keys_var)

    # ---------------- Program discovery/list ----------------

    def _refresh_programs(self):
        folder = Path(self.input_folder_var.get().strip())
        selected = {entry.program_dir for entry in self._selected_programs()}

        for w in self.program_frame.winfo_children():
            w.destroy()
        self.program_vars.clear()
        self.program_map.clear()
        self.program_rows.clear()

        if not folder.exists():
            self._log("Input folder does not exist.")
            self.program_canvas.configure(scrollregion=(0, 0, 0, 0))
            return

        discover = (discover_program_folders_recursive if self.use_root_scan_var.get()
                    else discover_program_folders_direct_children)
        entries = discover(folder, detector_aliases=LIMA_FOLDERS)

        for i, e in enumerate(entries):
            v = tk.BooleanVar(value=e.program_dir in selected)
            key = e.rel_path
            self.program_vars[key] = v
            self.program_map[key] = e

            row = tk.Checkbutton(self.program_frame, variable=v, anchor="w")
            row.grid(row=i, column=0, sticky="ew", padx=6, pady=2)
            self.program_rows[key] = row

        self._update_program_rows()

        self.program_frame.update_idletasks()
        self.program_canvas.update_idletasks()
        self.program_canvas.configure(scrollregion=self.program_canvas.bbox("all"))

        self._log(f"Discovered {len(entries)} program folders.")

    def _update_program_rows(self, *_):
        detectors = [kind for kind, enabled in (("SAXS", self.do_saxs_var), ("WAXS", self.do_waxs_var))
                     if enabled.get()]
        individual = not self.use_global_mask_var.get()
        out = self.out_base_var.get().strip()
        combined = Path(out) / "Combined"
        processed_by_program = {}
        if self.show_processed.get() and combined.is_dir():
            names = {os.path.normcase(program_series_name(entry)) for entry in self.program_map.values()}
            for path in combined.glob("*.csv"):
                prefix, _, tail = path.stem.partition("_")
                kind, _, name = tail.partition("_")
                if prefix.lower() != "c" or kind.upper() not in ("SAXS", "WAXS") or not path.is_file():
                    continue
                # Prefer the longest listed program name before an optional output suffix.
                name = os.path.normcase(name)
                while name and name not in names:
                    name = name.rpartition("_")[0]
                if name:
                    processed_by_program.setdefault(name, set()).add(kind.upper())
        for key, row in self.program_rows.items():
            entry = self.program_map[key]
            text = entry.program_name if self.names_only.get() else entry.rel_path
            if not self.names_only.get():
                available = [kind for kind, present in (("SAXS", entry.has_saxs), ("WAXS", entry.has_waxs))
                             if present]
                text += f"   [{', '.join(available)}]"
            processed = sorted(processed_by_program.get(os.path.normcase(program_series_name(entry)), ()))
            if processed:
                text = f"I ({' + '.join(processed)})   {text}"
            color = row.cget("highlightbackground")
            if individual and detectors:
                present = [kind for kind in detectors if getattr(entry, f"has_{kind.lower()}")]
                complete = bool(present) and all(
                    find_program_mask(entry.program_dir, kind, entry.program_name) for kind in present
                )
                color = "#b9e7bd" if complete else "#fff0ab"
            row.configure(text=text, background=color, activebackground=color)

    def _select_all(self, state: bool):
        for v in self.program_vars.values():
            v.set(state)

    def _selected_programs(self) -> list[ProgramEntry]:
        selected = []
        for key, var in self.program_vars.items():
            if var.get():
                selected.append(self.program_map[key])
        return selected

    def _stop(self):
        self.stop_flag.set()
        self._log("STOP requested: will stop after current step finishes.")

    # ---------------- Settings validation ----------------

    def _collect_settings(self) -> JobSettings:
        input_folder = Path(self.input_folder_var.get().strip())
        out_base = Path(self.out_base_var.get().strip())

        if not input_folder.exists():
            raise ValueError("Input folder does not exist.")
        if not str(out_base).strip():
            raise ValueError("OUT base folder is empty.")

        do_saxs = bool(self.do_saxs_var.get())
        do_waxs = bool(self.do_waxs_var.get())
        if not (do_saxs or do_waxs):
            raise ValueError("Select SAXS and/or WAXS to process.")

        saxs_poni = None
        if do_saxs:
            p = self.saxs_poni_var.get().strip()
            if not p:
                raise ValueError("SAXS selected, but SAXS PONI file is not provided.")
            saxs_poni = Path(p)
            if not saxs_poni.exists():
                raise ValueError("SAXS PONI file not found.")

        waxs_poni = None
        if do_waxs:
            p = self.waxs_poni_var.get().strip()
            if not p:
                raise ValueError("WAXS selected, but WAXS PONI file is not provided.")
            waxs_poni = Path(p)
            if not waxs_poni.exists():
                raise ValueError("WAXS PONI file not found.")

        saxs_qrange = parse_q_range(self.saxs_qrange_var.get()) if do_saxs else None
        waxs_qrange = parse_q_range(self.waxs_qrange_var.get()) if do_waxs else None

        saxs_azimuth_range = (
            parse_float_range(self.saxs_azimuth_var.get(), "SAXS azimuth range")
            if do_saxs else None
        )
        waxs_azimuth_range = (
            parse_float_range(self.waxs_azimuth_var.get(), "WAXS azimuth range")
            if do_waxs else None
        )

        try:
            saxs_npt = int(self.saxs_npt_var.get())
            waxs_npt = int(self.waxs_npt_var.get())
        except Exception:
            raise ValueError("npt must be an integer.")

        if do_saxs and saxs_npt <= 0:
            raise ValueError("SAXS npt must be > 0.")
        if do_waxs and waxs_npt <= 0:
            raise ValueError("WAXS npt must be > 0.")

        use_global_mask = bool(self.use_global_mask_var.get())
        global_mask_saxs = Path(self.global_mask_saxs_var.get().strip()) if self.global_mask_saxs_var.get().strip() else None
        global_mask_waxs = Path(self.global_mask_waxs_var.get().strip()) if self.global_mask_waxs_var.get().strip() else None

        extract_headers_flag = bool(self.headers_flag_var.get())
        header_keys = [k.strip() for k in self.header_keys_var.get().split(",") if k.strip()]
        if extract_headers_flag and not header_keys:
            raise ValueError("Header extraction enabled, but header keys list is empty.")
        columns = header_columns(header_keys) if extract_headers_flag else {}

        x_name = self.xname_var.get().strip() or "q"
        sep = self.sep_var.get().strip() or ","

        do_normalize = bool(self.do_norm_var.get())
        norm_mode = self.norm_mode_var.get()
        bg_comb = {"SAXS": None, "WAXS": None}
        bg_head = {"SAXS": None, "WAXS": None}
        if do_normalize:
            if sep != ",":
                raise ValueError("Normalization reads the combined CSVs with ',' as separator; set the CSV separator to ','.")
            if not extract_headers_flag:
                raise ValueError("Normalization needs the header files: enable 'Extract detector headers'.")
            need = ["Photo"] + (["Monitor"] if norm_mode == "background" else [])
            missing = [k for k in need if k not in columns]
            if missing:
                raise ValueError(f"Normalization needs these header keys in the extraction list: {', '.join(missing)}")
            if norm_mode == "background":
                for kind, cvar, hvar, active in (
                    ("SAXS", self.bg_comb_saxs_var, self.bg_head_saxs_var, do_saxs),
                    ("WAXS", self.bg_comb_waxs_var, self.bg_head_waxs_var, do_waxs),
                ):
                    if not active:
                        continue
                    c = cvar.get().strip()
                    if not c:
                        raise ValueError(f"Background subtraction selected, but no {kind} background combined file is given.")
                    bg_comb[kind] = Path(c)
                    h = hvar.get().strip()
                    bg_head[kind] = Path(h) if h else None
                    # Files may still be produced by this run, so existence is checked at normalization time.

        return JobSettings(
            use_root_scan=bool(self.use_root_scan_var.get()),
            input_folder=input_folder,
            out_base=out_base,
            add_to_name=self.add_to_name_var.get(),
            do_saxs=do_saxs,
            do_waxs=do_waxs,
            saxs_poni=saxs_poni,
            waxs_poni=waxs_poni,
            saxs_qrange=saxs_qrange,
            waxs_qrange=waxs_qrange,
            saxs_azimuth_range=saxs_azimuth_range,
            waxs_azimuth_range=waxs_azimuth_range,
            use_global_mask=use_global_mask,
            global_mask_saxs=global_mask_saxs,
            global_mask_waxs=global_mask_waxs,
            extract_headers_flag=extract_headers_flag,
            header_keys=header_keys,
            x_name=x_name,
            csv_sep=sep,
            npt_saxs=saxs_npt,
            npt_waxs=waxs_npt,
            keep_temp=bool(self.keep_temp_var.get()),
            do_normalize=do_normalize,
            norm_mode=norm_mode,
            bg_combined_saxs=bg_comb["SAXS"],
            bg_combined_waxs=bg_comb["WAXS"],
            bg_header_saxs=bg_head["SAXS"],
            bg_header_waxs=bg_head["WAXS"],
            norm_images=bool(self.norm_images_var.get()),
        )

    # ---------------- Run pipeline ----------------

    def _run(self):
        if self.worker and self.worker.is_alive():
            messagebox.showwarning("Busy", "A job is already running.")
            return

        try:
            settings = self._collect_settings()
            programs = self._selected_programs()
            if not programs:
                raise ValueError("No program folders selected.")
        except Exception as e:
            messagebox.showerror("Invalid settings", str(e))
            return

        self.stop_flag.clear()
        self._set_run_state(True)
        self.log_text.delete("1.0", "end")

        self.worker = threading.Thread(
            target=self._worker_run,
            args=(settings, programs),
            daemon=True,
        )
        self.worker.start()

    def _worker_run(self, settings: JobSettings, programs: list[ProgramEntry]):
        try:
            self._log("=== START ===")
            self._log(f"Input folder: {settings.input_folder}")
            self._log(f"Mode       : {'recursive root scan' if settings.use_root_scan else 'direct subfolders'}")
            self._log(f"OUT base   : {settings.out_base}")
            self._log(f"Programs   : {len(programs)}")
            self._log(f"Suffix     : '{sanitize_suffix(settings.add_to_name)}'")

            if settings.do_saxs:
                self._log(f"SAXS q-range      : {settings.saxs_qrange}  (None means full available range)")
                self._log(f"SAXS azimuth range: {settings.saxs_azimuth_range} deg  (None means full available range)")
                self._log(f"SAXS npt          : {settings.npt_saxs}")
            if settings.do_waxs:
                self._log(f"WAXS q-range      : {settings.waxs_qrange}  (None means full available range)")
                self._log(f"WAXS azimuth range: {settings.waxs_azimuth_range} deg  (None means full available range)")
                self._log(f"WAXS npt          : {settings.npt_waxs}")

            masks = self._require_batch_masks(settings, programs)
            out_temp = ensure_dir(settings.out_base / "Temp")
            out_combined = ensure_dir(settings.out_base / "Combined")
            out_headers = ensure_dir(settings.out_base / "Headers")

            names = [program_series_name(p) for p in programs]
            duplicates = sorted({n for n in names if names.count(n) > 1})
            if duplicates:
                self._log("WARNING: duplicate program folder names detected. Output names may collide:")
                for d in duplicates:
                    self._log(f"  - {d}")
                self._log("Consider using 'Add to name' or renaming folders to avoid overwriting.")

            produced: list[tuple[str, Path, Optional[Path]]] = []  # (kind, combined csv, header csv)

            for idx, entry in enumerate(programs, start=1):
                if self.stop_flag.is_set():
                    self._log("STOP: breaking before next program.")
                    break

                self._log(f"\n--- [{idx}/{len(programs)}] Program: {entry.program_name} ({entry.rel_path}) ---")

                if settings.do_saxs and entry.has_saxs:
                    res = self._process_one_kind(
                        settings=settings,
                        entry=entry,
                        kind="SAXS",
                        mask_file=masks[(entry.program_dir, "SAXS")],
                        poni_file=settings.saxs_poni,
                        q_range=settings.saxs_qrange,
                        azimuth_range=settings.saxs_azimuth_range,
                        out_temp=out_temp,
                        out_combined=out_combined,
                        out_headers=out_headers,
                    )
                    if res:
                        produced.append(("SAXS", *res))

                if settings.do_waxs and entry.has_waxs:
                    res = self._process_one_kind(
                        settings=settings,
                        entry=entry,
                        kind="WAXS",
                        mask_file=masks[(entry.program_dir, "WAXS")],
                        poni_file=settings.waxs_poni,
                        q_range=settings.waxs_qrange,
                        azimuth_range=settings.waxs_azimuth_range,
                        out_temp=out_temp,
                        out_combined=out_combined,
                        out_headers=out_headers,
                    )
                    if res:
                        produced.append(("WAXS", *res))

            if settings.do_normalize and produced and not self.stop_flag.is_set():
                self._normalize_produced(settings, produced)

            self._log("\n=== DONE ===")

        except Exception as e:
            self._log(f"\nERROR: {repr(e)}")
            self._ui_call(messagebox.showerror, "Integration stopped", str(e))

        finally:
            self._ui_call(self._set_run_state, False)
            self._ui_call(self._update_program_rows)

    def _normalize_produced(self, settings: JobSettings, produced: list[tuple[str, Path, Optional[Path]]]):
        """Normalize every combined CSV produced in this run (photo or background mode)."""
        import pyfai_macro_normalization as norm_mod

        use_bg = settings.norm_mode == "background"
        out_norm = ensure_dir(settings.out_base / "Normalized")
        out_img = ensure_dir(settings.out_base / "Images")

        self._log("\n=== NORMALIZATION ===")
        self._log(f"Mode: {'background subtraction' if use_bg else 'divide by Photo'}")

        for kind, comb_path, hdr_path in produced:
            if self.stop_flag.is_set():
                self._log("STOP: breaking before next normalization.")
                break

            name = norm_mod.extract_series_name_from_combined(comb_path.name, kind)
            self._log(f"\n  {kind}: {comb_path.name}")
            if hdr_path is None or not hdr_path.exists():
                self._log("    SKIP: header file missing.")
                continue
            if hdr_path.name == f"h_{kind}_{name}.csv":
                required = ["Photo", "Monitor"] if use_bg else ["Photo"]
                headers = pd.read_csv(hdr_path, usecols=lambda key: key in required)
                missing = [key for key in required if key not in headers or headers[key].isna().all()]
                if missing:
                    self._log(f"    SKIP: HDF5 detector headers have no {', '.join(missing)} values.")
                    continue

            back_comb = back_head = None
            if use_bg:
                back_comb = settings.bg_combined_saxs if kind == "SAXS" else settings.bg_combined_waxs
                back_head = settings.bg_header_saxs if kind == "SAXS" else settings.bg_header_waxs
                if back_comb is None or not back_comb.exists():
                    self._log(f"    SKIP: background combined file not found: {back_comb}")
                    continue
                if back_comb.resolve() == comb_path.resolve():
                    self._log("    SKIP: this is the background itself.")
                    continue
                if back_head is None:
                    bname = norm_mod.extract_series_name_from_combined(back_comb.name, kind)
                    if bname is None:
                        self._log(f"    SKIP: cannot derive background name from {back_comb.name}; give the header file explicitly.")
                        continue
                    back_head = norm_mod.find_series_header(back_comb.parent.parent / "Headers", bname, kind)
                if not back_head.exists():
                    self._log(f"    SKIP: background header file not found: {back_head}")
                    continue
                self._log(f"    background: {back_comb.name} + {back_head.name}")

            try:
                arr, warn_msg = norm_mod.saxsproc_like_normalize(
                    datafile=comb_path,
                    infofile=hdr_path,
                    use_background=use_bg,
                    backfile=back_comb,
                    infoback=back_head,
                )
            except Exception as e:
                self._log(f"    ERROR: {e!r}")
                continue

            if warn_msg:
                self._log("    WARNING: " + warn_msg.replace("\n", " | "))

            out_csv = out_norm / f"n_{kind}_{name}.csv"
            pd.DataFrame(arr).to_csv(out_csv, index=False, header=False)
            self._log(f"    Normalized -> {out_csv}  shape={arr.shape}")

            if settings.norm_images:
                out_png = out_img / f"n_{kind}_{name}.png"
                try:
                    norm_mod.save_heatmap_with_temperature_axis(
                        normalized=arr, out_png=out_png, title=f"Normalized {kind}: {name}"
                    )
                    self._log(f"    Image -> {out_png.name}")
                except Exception as e:
                    self._log(f"    WARNING: image failed: {e!r}")

    def _resolve_mask_for_kind(self, settings: JobSettings, entry: ProgramEntry, kind: str) -> Optional[Path]:
        """Choose mask for this program and detector kind."""
        if settings.use_global_mask:
            return settings.global_mask_saxs if kind == "SAXS" else settings.global_mask_waxs
        return find_program_mask(entry.program_dir, kind, entry.program_name)

    def _require_batch_masks(self, settings, programs):
        masks = {}
        missing = set()
        for entry in programs:
            for kind, requested in (("SAXS", settings.do_saxs), ("WAXS", settings.do_waxs)):
                if not requested or not getattr(entry, f"has_{kind.lower()}"):
                    continue
                path = self._resolve_mask_for_kind(settings, entry, kind)
                if path is None or not path.is_file():
                    if settings.use_global_mask:
                        missing.add(f"Global {kind} mask: {path or '(no file selected)'}")
                    else:
                        missing.add(f"{entry.rel_path}: mask_{kind}_{entry.program_name}.edf")
                else:
                    masks[entry.program_dir, kind] = path
        if missing:
            raise FileNotFoundError("Cannot find the following required masks. No samples were started.\n\n"
                                    + "\n".join(sorted(missing)))
        return masks

    def _process_one_kind(
        self,
        settings: JobSettings,
        entry: ProgramEntry,
        kind: str,
        mask_file: Path,
        poni_file: Optional[Path],
        q_range: Optional[Tuple[float, float]],
        azimuth_range: Optional[Tuple[float, float]],
        out_temp: Path,
        out_combined: Path,
        out_headers: Path,
    ):
        """
        Process SAXS or WAXS for one program:
          1) find detector files
          2) resolve mask
          3) integrate frames -> .dat
          4) combine .dat -> CSV
          5) optionally extract headers
        """
        assert kind in ("SAXS", "WAXS")

        if kind == "SAXS" and not entry.has_saxs:
            self._log("  SAXS folder not present -> skipped")
            return
        if kind == "WAXS" and not entry.has_waxs:
            self._log("  WAXS folder not present -> skipped")
            return

        if poni_file is None:
            raise ValueError(f"{kind} PONI file missing in settings.")

        files = detector_files_in(entry.program_dir, kind)
        if not files:
            self._log(f"  {kind}: no detector files found under {entry.program_dir}")
            return

        self._log(f"  {kind}: detector files = {len(files)}")
        self._log(f"  {kind}: mask = {mask_file}")

        series_name = program_series_name(entry)
        npt = settings.npt_saxs if kind == "SAXS" else settings.npt_waxs
        combined_path = out_combined / output_name_with_suffix(
            prefix=f"c_{kind}", base_name=series_name, suffix=settings.add_to_name
        )
        hdr_path = None
        with TemporaryDirectory(prefix="integrate-", dir=out_temp) as work_dir:
            work = Path(work_dir)
            profiles = run_pyfai_integrate_batch_python(
                detector_files=files,
                poni_file=poni_file,
                out_dir=work,
                q_range=q_range,
                azimuth_range=azimuth_range,
                mask_file=mask_file,
                npt=npt,
                log=self._log,
                stop_requested=self.stop_flag.is_set,
            )
            if self.stop_flag.is_set():
                self._log("  STOP requested, skipping combine/headers for this item.")
                return

            combined = combine_dat_strict(profiles, x_name=settings.x_name)
            combined.to_csv(work / combined_path.name, index=False, sep=settings.csv_sep)
            if settings.extract_headers_flag:
                # Each Lima detector has its own file headers and frame identifiers.
                prefix = f"h_{kind}" if any(path.suffix.lower() == ".h5" for path in files) else "h"
                hdr_path = out_headers / output_name_with_suffix(
                    prefix=prefix, base_name=series_name, suffix=settings.add_to_name
                )
                extract_headers(files, settings.header_keys, work / hdr_path.name, log=self._log)

            if self.stop_flag.is_set():
                self._log("  STOP requested, skipping output for this item.")
                return
            if settings.keep_temp:
                temp_dir = ensure_dir(out_temp / kind / series_name)
                for profile in profiles:
                    profile.replace(temp_dir / profile.name)
                self._log(f"  {kind}: per-frame .dat files kept in {temp_dir}")
            if hdr_path:
                (work / hdr_path.name).replace(hdr_path)
                self._log(f"Headers -> {hdr_path}")
            (work / combined_path.name).replace(combined_path)
            self._log(f"Combined -> {combined_path}  (rows={len(combined)}, cols={len(combined.columns)})")

        return combined_path, hdr_path


# ============================================================
# main
# ============================================================

def main():
    app = IntegrateGUI()
    app.mainloop()


if __name__ == "__main__":
    main()

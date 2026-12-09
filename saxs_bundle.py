# saxs_bundle.py
# ------------------------------------------------------------
# Main launcher of the SAXS/WAXS BUNDLE.
#
# Opens, each in its own window/process:
#   - pyFAI-calib2                     (calibration -> .poni file, mask)
#   - pyFAI-integrate / diffmap / diffmap-view / drawmask (native pyFAI tools)
#   - pyfai_macro_proc.py              (EDF -> integrate -> combine -> headers [-> normalize])
#   - pyfai_macro_normalization.py     (normalize combined CSVs)
#   - saxs_map_viewer.py               (2D maps vs temperature / time / frame)
#   - saxs_make_mask.py                (per-program mask editor and generation)
#
# Every tool is started with the same Python interpreter as this launcher,
# so it works the same on Linux and Windows.
#
# Run:
#   python3 saxs_bundle.py
# ------------------------------------------------------------

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

HERE = Path(__file__).resolve().parent
BRANDING = HERE / "assets"

PYFAI_TOOLS = [
    (
        "pyFAI-calib2",
        "Calibrate the detector geometry with a standard (AgBh, LaB6, ...) and save the .poni file.",
        "calib",
        ["pyFAI"],
    ),
    (
        "pyFAI-integrate",
        "Open pyFAI's standard GUI for 1D and 2D azimuthal integration.",
        "pyFAI.app.integrate",
        ["pyFAI", "silx"],
    ),
    (
        "pyFAI-diffmap",
        "Reduce spatial diffraction scans into integrated HDF5 maps.",
        "pyFAI.app.diff_map",
        ["pyFAI", "silx", "h5py"],
    ),
    (
        "pyFAI-diffmap-view",
        "Explore a diffraction map and its patterns from an HDF5 file.",
        "pyFAI.app.pilx",
        ["pyFAI", "silx", "h5py"],
    ),
    (
        "pyFAI-drawmask",
        "Open pyFAI's standalone mask editor on a detector image.",
        "pyFAI.app.drawmask",
        ["pyFAI", "silx", "fabio"],
    ),
]

TOOLS = [
    (
        "Make Mask",
        "Edit, generate, and save a SAXS or WAXS mask for a program.",
        "saxs_make_mask.py",
        ["numpy", "pandas", "fabio", "h5py", "matplotlib", "pyFAI", "silx"],
    ),
    (
        "Integrate + Combine",
        "EDF and HDF5 detector frames -> 1D profiles -> combined CSVs; optional headers and normalization.",
        "pyfai_macro_proc.py",
        ["numpy", "pandas", "fabio", "h5py", "pyFAI", "matplotlib"],
    ),
    (
        "Normalize combined files",
        "Divide by Photo or subtract an empty-cell background; writes OUT/Normalized and OUT/Images.",
        "pyfai_macro_normalization.py",
        ["numpy", "pandas", "matplotlib"],
    ),
    (
        "1D scattering view",
        "Browse, animate, compare, and correct SAXS or WAXS scattering profiles.",
        "saxs_1d_viewer.py",
        ["numpy", "pandas", "matplotlib"],
    ),
    (
        "2D scattering view",
        "Open Combined/Normalized series as q vs temperature/time maps; select segments, contrast, colormaps.",
        "saxs_map_viewer.py",
        ["numpy", "pandas", "matplotlib"],
    ),
]

PACKAGES = ["numpy", "pandas", "matplotlib", "fabio", "pyFAI"]


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def python_command() -> list[str]:
    command = [sys.executable]
    if sys.flags.ignore_environment:
        command.append("-E")
    return command


def calib2_command() -> list[str] | None:
    """Resolve the calibration command, using the current Python directly on Windows."""
    if sys.platform == "win32" and has_module("pyFAI"):
        # Launch the GUI process directly so its windows belong to the tracked PID.
        return [*python_command(), "-m", "pyFAI.app.calib2"]
    exe_dir = Path(sys.executable).parent
    for cand in (
        exe_dir / "pyFAI-calib2",
        exe_dir / "pyFAI-calib2.exe",
        exe_dir / "Scripts" / "pyFAI-calib2.exe",
    ):
        if cand.exists():
            return [str(cand)]
    w = shutil.which("pyFAI-calib2")
    if w:
        return [w]
    if has_module("pyFAI"):
        return [*python_command(), "-m", "pyFAI.app.calib2"]
    return None


def has_visible_window(pid: int) -> bool:
    """Find a visible, titled Windows GUI window owned by the tool process."""
    from ctypes import POINTER, WinDLL, WINFUNCTYPE, byref
    from ctypes.wintypes import BOOL, DWORD, HWND, LPARAM

    user32 = WinDLL("user32")
    callback_type = WINFUNCTYPE(BOOL, HWND, LPARAM)
    user32.EnumWindows.argtypes = [callback_type, LPARAM]
    user32.IsWindowVisible.argtypes = [HWND]
    user32.GetWindowTextLengthW.argtypes = [HWND]
    user32.GetWindowThreadProcessId.argtypes = [HWND, POINTER(DWORD)]
    found = False

    @callback_type
    def check_window(hwnd, _):
        nonlocal found
        owner = DWORD()
        user32.GetWindowThreadProcessId(hwnd, byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd) and user32.GetWindowTextLengthW(hwnd):
            found = True
            return False
        return True

    user32.EnumWindows(check_window, 0)
    return found


class BundleLauncher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.withdraw()
        self._load_branding()
        splash = self._show_splash()
        if splash is not None:
            self.wait_visibility(splash)
            self.update_idletasks()
        self.title("SAXS/WAXS BUNDLE")
        self.geometry(f"760x{min(780, self.winfo_screenheight() - 80)}")
        self.minsize(600, 420)
        self.procs: list[subprocess.Popen] = []
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.deiconify()
        if splash is not None:
            self.after_idle(splash.destroy)

    def _load_branding(self):
        icon = BRANDING / "bundle.ico"
        logo = BRANDING / "bundle_splash.png"
        windows = sys.platform == "win32"
        self.splash_artwork = None
        if windows and icon.is_file():
            try:
                self.iconbitmap(default=str(icon))
            except tk.TclError:
                pass
        if not logo.is_file():
            return None
        try:
            artwork = tk.PhotoImage(master=self, file=str(logo))
        except tk.TclError:
            return None
        if not windows or not icon.is_file():
            icon_scale = max(1, (max(artwork.width(), artwork.height()) + 63) // 64)
            self.iconphoto(True, artwork.subsample(icon_scale))

        max_size = min(440, self.winfo_screenwidth() // 2, self.winfo_screenheight() // 2)
        scale = max(1, (max(artwork.width(), artwork.height()) + max_size - 1) // max_size)
        self.splash_artwork = artwork.subsample(scale)

    def _show_splash(self, *, loading=False):
        if self.splash_artwork is None:
            return None
        windows = sys.platform == "win32"
        splash = tk.Toplevel(self)
        splash.overrideredirect(True)
        background = "#ff00ff" if windows else "#151515"
        splash.configure(background=background)
        if windows:
            splash.attributes("-transparentcolor", background)
        tk.Label(splash, image=self.splash_artwork, bg=background, borderwidth=0,
                 highlightthickness=0, padx=0, pady=0).pack()
        width, height = self.splash_artwork.width(), self.splash_artwork.height()
        if loading:
            bar = ttk.Progressbar(splash, mode="indeterminate", length=width // 2)
            bar.pack(pady=(8, 0))
            height += bar.winfo_reqheight() + 8
            bar.start(16)
        x = (self.winfo_screenwidth() - width) // 2
        y = (self.winfo_screenheight() - height) // 2
        splash.geometry(f"{width}x{height}+{x}+{y}")
        return splash

    def _watch_tool_startup(self, process, splash, deadline):
        if process.poll() is not None or monotonic() >= deadline or has_visible_window(process.pid):
            splash.destroy()
            return
        self.after(80, self._watch_tool_startup, process, splash, deadline)

    def _build_ui(self):
        ttk.Label(self, text="SAXS/WAXS processing BUNDLE", font=("TkDefaultFont", 14, "bold")).pack(
            anchor="w", padx=12, pady=(12, 2)
        )
        ttk.Label(
            self,
            text="Typical order: calibrate -> integrate/combine -> normalize -> view. Each tool opens in its own window.",
            foreground="gray30",
        ).pack(anchor="w", padx=12, pady=(0, 8))

        core = ttk.LabelFrame(self, text="PyFAI core")
        core.pack(fill="x", padx=12, pady=(0, 6))
        for parent, tools in ((core, PYFAI_TOOLS), (self, TOOLS)):
            for title, desc, target, mods in tools:
                box = ttk.Frame(parent, padding=(12, 6))
                box.pack(fill="x")
                ttk.Button(box, text=title, width=26 if parent is core else 44,
                           command=lambda t=target, m=mods: self._launch(t, m)).pack(side="left")
                ttk.Label(box, text=desc, wraplength=400, justify="left").pack(side="left", padx=10, fill="x", expand=True)

        ttk.Separator(self).pack(fill="x", padx=12, pady=10)

        env = ttk.LabelFrame(self, text="Python environment", padding=8)
        env.pack(fill="x", padx=12)
        ttk.Label(env, text=f"Interpreter: {sys.executable}  (Python {sys.version.split()[0]})").pack(anchor="w")
        status = "   ".join(f"{p}: {'OK' if has_module(p) else 'MISSING'}" for p in PACKAGES)
        ttk.Label(env, text=status).pack(anchor="w", pady=(4, 0))
        missing = [p for p in PACKAGES if not has_module(p)]
        if missing:
            ttk.Label(
                env,
                text=f"Install missing packages:  {Path(sys.executable).name} -m pip install {' '.join(m.lower() for m in missing)}",
                foreground="firebrick",
            ).pack(anchor="w", pady=(4, 0))

        self.status_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.status_var, foreground="gray30").pack(anchor="w", padx=12, pady=8)

    def _launch(self, target: str, mods: list[str]):
        missing = [m for m in mods if not has_module(m)]
        if missing:
            messagebox.showerror(
                "Missing packages",
                "This tool needs: " + ", ".join(missing)
                + f"\n\nInstall with:\n{sys.executable} -m pip install " + " ".join(m.lower() for m in missing),
            )
            return

        if (target == "calib" or target.startswith("pyFAI.app.") or target == "saxs_make_mask.py") and not any(
            has_module(binding) for binding in ("PySide6", "PyQt6", "PyQt5")
        ):
            messagebox.showerror(
                "Missing Qt binding",
                f'Install the pyFAI GUI dependencies with:\n{sys.executable} -m pip install "pyFAI[gui]"',
            )
            return

        if target == "calib":
            cmd = calib2_command()
            if cmd is None:
                messagebox.showerror("pyFAI-calib2 not found", "pyFAI-calib2 is not installed in this Python environment.")
                return
        elif target.startswith("pyFAI.app."):
            cmd = [*python_command(), "-m", target]
            if target in ("pyFAI.app.pilx", "pyFAI.app.drawmask"):
                mapping = target == "pyFAI.app.pilx"
                filename = filedialog.askopenfilename(
                    parent=self,
                    title="Open diffraction map" if mapping else "Open image for mask editing",
                    filetypes=[("HDF5 / NeXus maps", "*.h5 *.hdf5 *.nxs *.nx5"), ("All files", "*.*")]
                    if mapping else [
                        ("Detector images", "*.edf *.tif *.tiff *.cbf *.mccd *.img"),
                        ("All files", "*.*"),
                    ],
                )
                if not filename:
                    return
                cmd.append(filename)
        else:
            script = HERE / target
            if not script.exists():
                messagebox.showerror("Not found", f"Script not found:\n{script}")
                return
            cmd = [*python_command(), str(script)]

        try:
            p = subprocess.Popen(cmd, cwd=str(HERE))
        except Exception as e:
            messagebox.showerror("Launch failed", f"{' '.join(cmd)}\n\n{e}")
            return
        self.procs.append(p)
        self.status_var.set(f"Started: {' '.join(Path(c).name for c in cmd)}  (pid {p.pid})")
        if sys.platform == "win32":
            splash = self._show_splash(loading=True)
            if splash is not None:
                self.after(80, self._watch_tool_startup, p, splash, monotonic() + 60)

    def _on_close(self):
        running = [p for p in self.procs if p.poll() is None]
        if running and not messagebox.askyesno(
            "Quit", f"{len(running)} tool window(s) are still open.\nClose the launcher anyway? (tools keep running)"
        ):
            return
        self.destroy()


def main():
    app = BundleLauncher()
    app.mainloop()


if __name__ == "__main__":
    main()

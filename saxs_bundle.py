# saxs_bundle.py
# ------------------------------------------------------------
# Main launcher of the SAXS/WAXS BUNDLE.
#
# Opens, each in its own window/process:
#   - pyFAI-calib2                     (calibration -> .poni file, mask)
#   - pyfai_macro_proc.py              (EDF -> integrate -> combine -> headers [-> normalize])
#   - pyfai_macro_normalization.py     (normalize combined CSVs)
#   - saxs_map_viewer.py               (2D maps vs temperature / time / frame)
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

import tkinter as tk
from tkinter import ttk, messagebox

HERE = Path(__file__).resolve().parent

TOOLS = [
    (
        "1. Calibration (pyFAI-calib2)",
        "Calibrate the detector geometry with a standard (AgBh, LaB6, ...) and save the .poni file.",
        "calib",
        ["pyFAI"],
    ),
    (
        "2. Integrate + combine (+ headers, normalization)",
        "EDF files -> 1D profiles -> one combined CSV per program; extract headers; optional normalization.",
        "pyfai_macro_proc.py",
        ["numpy", "pandas", "fabio", "pyFAI", "matplotlib"],
    ),
    (
        "3. Normalize combined files",
        "Divide by Photo or subtract an empty-cell background; writes OUT/Normalized and OUT/Images.",
        "pyfai_macro_normalization.py",
        ["numpy", "pandas", "matplotlib"],
    ),
    (
        "4. 2D map viewer",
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


def calib2_command() -> list[str] | None:
    """Prefer the pyFAI-calib2 entry point next to this interpreter, then PATH, then 'python -m'."""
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
        return [sys.executable, "-m", "pyFAI.app.calib2"]
    return None


class BundleLauncher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SAXS/WAXS BUNDLE")
        self.geometry("760x520")
        self.minsize(600, 420)
        self.procs: list[subprocess.Popen] = []
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        ttk.Label(self, text="SAXS/WAXS processing BUNDLE", font=("TkDefaultFont", 14, "bold")).pack(
            anchor="w", padx=12, pady=(12, 2)
        )
        ttk.Label(
            self,
            text="Typical order: calibrate -> integrate/combine -> normalize -> view. Each tool opens in its own window.",
            foreground="gray30",
        ).pack(anchor="w", padx=12, pady=(0, 8))

        for title, desc, target, mods in TOOLS:
            box = ttk.Frame(self, padding=(12, 6))
            box.pack(fill="x")
            ttk.Button(box, text=title, width=44, command=lambda t=target, m=mods: self._launch(t, m)).pack(side="left")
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

        if target == "calib":
            cmd = calib2_command()
            if cmd is None:
                messagebox.showerror("pyFAI-calib2 not found", "pyFAI-calib2 is not installed in this Python environment.")
                return
        else:
            script = HERE / target
            if not script.exists():
                messagebox.showerror("Not found", f"Script not found:\n{script}")
                return
            cmd = [sys.executable, str(script)]

        try:
            p = subprocess.Popen(cmd, cwd=str(HERE))
        except Exception as e:
            messagebox.showerror("Launch failed", f"{' '.join(cmd)}\n\n{e}")
            return
        self.procs.append(p)
        self.status_var.set(f"Started: {' '.join(Path(c).name for c in cmd)}  (pid {p.pid})")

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

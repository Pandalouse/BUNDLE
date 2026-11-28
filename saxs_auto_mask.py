"""Build an EDF detector mask from a folder or a selection of EDF images."""

from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import fabio
from fabio.edfimage import EdfImage
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
import numpy as np


def build_mask(files, upper_limit, on_preview, *, frame_ranges=None, exact_zero=False):
    dead = hot = None
    next_preview = 0.0
    for file_number, path in enumerate(files, start=1):
        try:
            with fabio.open(str(path)) as image:
                indices = range(image.nframes) if frame_ranges is None else frame_ranges[file_number - 1]
                for index in indices:
                    frame_number = index + 1
                    frame = image.getframe(index) if image.nframes > 1 else image
                    data = frame.data
                    if data is None or data.ndim != 2 or not data.size:
                        raise ValueError(f"Frame {frame_number} is not a 2D image")
                    dead_here = data == 0 if exact_zero else data <= 0
                    if dead is None:
                        dead = dead_here
                        if upper_limit is not None:
                            hot = data > upper_limit
                    else:
                        if data.shape != dead.shape:
                            raise ValueError(
                                f"Frame {frame_number} has shape {data.shape}, expected {dead.shape}"
                            )
                        dead &= dead_here
                        if hot is not None:
                            hot |= data > upper_limit

                    finished = file_number == len(files) and index == indices[-1]
                    if finished or monotonic() >= next_preview:
                        mask = dead.copy() if hot is None else dead | hot
                        label = f"{file_number}/{len(files)} files · {path.name}"
                        if image.nframes > 1:
                            label += f" · frame {frame_number}/{image.nframes}"
                        on_preview(data, mask, label, finished)
                        next_preview = monotonic() + 0.2
        except Exception as exc:
            raise ValueError(f"{path.name}: {exc}") from exc


class AutoMaskWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Auto Mask")
        self.geometry("910x740")
        self.minsize(645, 460)
        self.directory = tk.StringVar()
        self.selection = tk.StringVar(value="All EDF files in the directory")
        self.upper_limit = tk.StringVar()
        self.status = tk.StringVar(value="Choose a directory or select EDF files.")
        self.selected_files = ()
        self.input_paths = set()
        self.mask = None
        self.events = Queue(maxsize=1)
        self.preview = None
        self.overlay = None
        self.directory.trace_add("write", self._directory_changed)

        controls = ttk.Frame(self, padding=10)
        controls.pack(fill="x")
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="Directory").grid(row=0, column=0, sticky="w")
        directory = ttk.Entry(controls, textvariable=self.directory)
        directory.grid(row=0, column=1, sticky="ew", padx=6)
        folder = ttk.Button(controls, text="Choose Folder…", command=self._choose_folder)
        folder.grid(row=0, column=2, padx=(0, 6))
        files = ttk.Button(controls, text="Choose EDF Files…", command=self._choose_files)
        files.grid(row=0, column=3)
        ttk.Label(controls, textvariable=self.selection).grid(
            row=1, column=1, columnspan=3, sticky="w", padx=6, pady=(4, 8)
        )
        ttk.Label(controls, text="Upper intensity limit (optional)").grid(
            row=2, column=0, sticky="w"
        )
        limit = ttk.Entry(controls, textvariable=self.upper_limit, width=18)
        limit.grid(row=2, column=1, sticky="w", padx=6)
        build = ttk.Button(controls, text="Build Mask", command=self._start)
        build.grid(row=2, column=2, padx=(0, 6))
        self.save = ttk.Button(controls, text="Save Mask…", command=self._save, state="disabled")
        self.save.grid(row=2, column=3, sticky="ew")
        self.inputs = (directory, folder, files, limit, build)

        self.figure = Figure()
        self.axes = self.figure.add_subplot()
        self.axes.set_axis_off()
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        ttk.Label(self, textvariable=self.status, padding=(10, 5)).pack(side="bottom", fill="x")
        toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _directory_changed(self, *_):
        self.selected_files = ()
        self.selection.set("All EDF files in the directory")

    def _choose_folder(self):
        folder = filedialog.askdirectory(parent=self, initialdir=self.directory.get() or None)
        if folder:
            self.directory.set(folder)

    def _choose_files(self):
        names = filedialog.askopenfilenames(
            parent=self, initialdir=self.directory.get() or None, filetypes=[("EDF files", "*.edf")]
        )
        if names:
            self.directory.set(str(Path(names[0]).parent))
            self.selected_files = tuple(map(Path, names))
            self.selection.set(f"{len(names)} EDF files selected")

    def _start(self):
        try:
            files = self.selected_files
            if not files:
                directory = self.directory.get().strip()
                if not directory:
                    raise ValueError("Choose a directory or select EDF files.")
                files = sorted(
                    (path for path in Path(directory).iterdir()
                     if path.is_file() and path.suffix.lower() == ".edf"),
                    key=lambda path: path.name.casefold(),
                )
            if not files:
                raise ValueError("The selected directory contains no EDF files.")
            limit_text = self.upper_limit.get().strip()
            upper_limit = float(limit_text) if limit_text else None
            if upper_limit is not None and not np.isfinite(upper_limit):
                raise ValueError("Enter a finite upper intensity limit.")
            self.input_paths = {path.resolve() for path in files}
        except (OSError, ValueError) as exc:
            messagebox.showerror("Auto Mask", str(exc), parent=self)
            return

        self.mask = None
        self.save.state(["disabled"])
        for widget in self.inputs:
            widget.state(["disabled"])
        self.axes.clear()
        self.axes.set_axis_off()
        self.preview = self.overlay = None
        self.canvas.draw_idle()
        self.status.set(f"Reading {len(files)} EDF files…")
        Thread(target=self._process, args=(files, upper_limit), daemon=True).start()
        self.after(30, self._poll)

    def _process(self, files, upper_limit):
        try:
            build_mask(files, upper_limit, lambda *preview: self.events.put(preview))
        except Exception as exc:
            self.events.put(str(exc))

    def _poll(self):
        try:
            event = self.events.get_nowait()
        except Empty:
            self.after(30, self._poll)
            return

        if isinstance(event, str):
            self.status.set("Mask creation failed.")
            messagebox.showerror("Auto Mask", event, parent=self)
        else:
            data, mask, label, finished = event
            self._show_preview(data, mask)
            count = np.count_nonzero(mask)
            self.status.set(f"{label} · {count:,} masked pixels")
            if not finished:
                self.after(30, self._poll)
                return
            self.mask = mask
            self.save.state(["!disabled"])

        for widget in self.inputs:
            widget.state(["!disabled"])

    def _show_preview(self, data, mask):
        sample = data[::max(1, data.shape[0] // 256), ::max(1, data.shape[1] // 256)]
        finite = sample[np.isfinite(sample)]
        low, high = np.percentile(finite, [1, 99]) if finite.size else (0, 1)
        if high <= low:
            high = low + 1
        if self.preview is None:
            self.preview = self.axes.imshow(
                data, cmap="gray", origin="lower", interpolation="nearest", vmin=low, vmax=high
            )
            self.overlay = self.axes.imshow(
                mask, cmap=ListedColormap([(0, 0, 0, 0), (1, 0.1, 0.65, 0.5)]),
                origin="lower", interpolation="nearest", vmin=0, vmax=1,
            )
            self.canvas.toolbar.update()
        else:
            self.preview.set_data(data)
            self.preview.set_clim(low, high)
            self.overlay.set_data(mask)
        self.canvas.draw_idle()

    def _save(self):
        name = filedialog.asksaveasfilename(
            parent=self, initialdir=self.directory.get(), initialfile="Auto_mask.edf",
            defaultextension=".edf", filetypes=[("EDF mask", "*.edf")],
        )
        if not name:
            return
        try:
            if Path(name).resolve() in self.input_paths:
                raise ValueError("Choose a filename that does not overwrite an input EDF.")
            EdfImage(data=self.mask.astype(np.uint8)).write(name)
        except Exception as exc:
            messagebox.showerror("Could not save mask", str(exc), parent=self)
            return
        self.status.set(f"Saved {name}")


if __name__ == "__main__":
    AutoMaskWindow().mainloop()

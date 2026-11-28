"""Edit and generate the per-program EDF masks used by BUNDLE integration."""

from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import re
from tempfile import NamedTemporaryFile
from threading import Event

import numpy as np
from silx.gui import icons, qt

from saxs_program_files import (
    discover_program_folders_direct_children,
    discover_program_folders_recursive,
    edf_files_in,
    find_program_mask,
    parse_float_range,
)


STREAK_DEFAULTS = {"fill": True, "percent": 25, "radius": 2, "reference": "Median",
                   "q_range": None, "azimuth_range": None}


def fit_mask(mask, shape):
    """Keep detector coordinates in the shared rows and columns."""
    fitted = np.zeros(shape, dtype=np.uint8)
    rows = min(mask.shape[0], shape[0])
    columns = min(mask.shape[1], shape[1])
    fitted[:rows, :columns] = mask[:rows, :columns] != 0
    return fitted


def read_image(path, index=0):
    import fabio

    with fabio.open(str(path)) as image:
        frame = image.getframe(index) if image.nframes > 1 else image
        data = frame.data
        if data is None or data.ndim != 2 or not data.size:
            raise ValueError(f"{path.name}, frame {index + 1} is not a 2D image.")
        return data


def generate_mask(frames, limit):
    from saxs_auto_mask import build_mask

    files = []
    ranges = []
    for path, index in frames:
        if not files or path != files[-1]:
            files.append(path)
            ranges.append([])
        ranges[-1].append(index)

    result = None

    def collect(_data, mask, _label, finished):
        nonlocal result
        if finished:
            result = mask

    build_mask(files, limit, collect, frame_ranges=ranges)
    return result


def streaks_in_range(frames, mask, poni, threshold, **fill_options):
    """Accumulate one frame at a time, then run the detector once on the mean."""
    import fabio

    total = np.zeros(mask.shape, dtype=np.float64)
    counts = np.zeros(mask.shape, dtype=np.int32)
    for path, group in groupby(frames, key=lambda frame: frame[0]):
        with fabio.open(str(path)) as image:
            for _, index in group:
                frame = image.getframe(index) if image.nframes > 1 else image
                data = frame.data
                if data is None or data.shape != mask.shape:
                    raise ValueError(f"{path.name}, frame {index + 1}: expected detector shape {mask.shape}.")
                valid = np.isfinite(data)
                np.add(total, data, out=total, where=valid)
                counts += valid
    np.divide(total, counts, out=total, where=counts > 0)
    total[counts == 0] = np.nan
    return total, detect_streaks(total, mask, poni, threshold, **fill_options)


def load_geometry(poni, shape):
    import pyFAI

    if not poni.is_file():
        raise FileNotFoundError(f"Cannot find calibration file: {poni}")
    geometry = pyFAI.load(str(poni))
    detector = geometry.detector
    if detector.shape is not None and tuple(detector.shape) != shape:
        raise ValueError(f"PONI detector shape {detector.shape} differs from frame shape {shape}.")
    if not detector.pixel1 or not detector.pixel2 or geometry.dist <= 0:
        raise ValueError("The PONI file needs a detector pixel size and a positive sample distance.")
    return geometry


def radial_coordinates(geometry, z, y, x):
    """q in inverse angstroms (or two-theta in degrees), and azimuth in radians."""
    radial = np.arctan2(np.hypot(x, y), z)
    if geometry.wavelength:
        radial = (4e-10 * np.pi / geometry.wavelength) * np.sin(radial / 2)
    else:
        radial = np.degrees(radial)
    return radial, np.arctan2(y, x)


def detect_streaks(data, mask, poni, threshold, *, fill_sectors=False, min_bright_percent=25,
                   gap_radius=2, reference="Median", q_range=None, azimuth_range=None):
    """Find unusually bright pixels supported at the same azimuth across radial bands."""
    geometry = load_geometry(poni, data.shape)
    if q_range and not geometry.wavelength:
        raise ValueError("A q range requires a wavelength in the detector PONI file.")
    radial, chi = radial_coordinates(geometry, *np.moveaxis(geometry.position_array(data.shape), -1, 0))
    usable = np.isfinite(data) & np.isfinite(radial) & np.isfinite(chi) & (mask == 0)
    if geometry.detector.mask is not None:
        usable &= geometry.detector.mask == 0
    result = np.zeros(data.shape, dtype=bool)
    if not usable.any():
        return result

    # Estimate the angular background separately in thin rings so a bright
    # isotropic diffraction ring does not set the threshold for its neighbours.
    radius = radial[usable]
    span = np.ptp(radius)
    if span == 0:
        return result
    ring_count = max(12, min(2048, max(data.shape) // 2))
    ring = np.minimum(((radius - radius.min()) * (ring_count / span)).astype(int), ring_count - 1)
    order = np.argsort(ring, kind="stable")
    values = data[usable][order].astype(np.float64)
    bounds = np.r_[0, np.cumsum(np.bincount(ring, minlength=ring_count))]
    bright = np.zeros(ring.size, dtype=bool)
    excess = np.zeros(ring.size, dtype=float)
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end - start < 12:
            continue
        samples = values[start:end]
        median = np.median(samples)
        noise = 1.4826 * np.median(np.abs(samples - median))
        if noise == 0:
            # Quantized, low-count images often have a zero median deviation.
            noise = (np.percentile(samples, 90) - median) / 1.2816
        baseline = median
        if reference == "Mean":
            baseline = samples.mean()
        elif reference == "Minimum non-zero":
            nonzero = samples[samples != 0]
            if not nonzero.size:
                continue
            baseline = nonzero.min()
        bright[order[start:end]] = samples > baseline + threshold * noise
        excess[order[start:end]] = (samples - baseline) / max(noise, np.sqrt(max(median, 1)))

    # Estimate brightness against the full ring, even for a narrow search sector.
    selected = np.ones(radius.size, dtype=bool)
    if q_range:
        selected &= (radius >= q_range[0]) & (radius <= q_range[1])
    if azimuth_range:
        lo, hi = np.radians(azimuth_range)
        angles = chi[usable]
        selected &= ((angles >= lo) & (angles <= hi) if lo < hi
                     else (angles >= lo) | (angles <= hi))
    if not selected.any():
        return result
    usable[usable] = selected
    ring = ring[selected]
    bright = bright[selected]
    excess = excess[selected]

    # Require support in three consecutive radial bands. Two half-bin-offset
    # angular grids keep a narrow streak on an angular boundary detectable.
    band = ring // 4
    bands = (ring_count + 3) // 4
    # Keep sectors about two pixels wide even for a WAXS panel far off axis.
    centre = chi[:-1:16, :-1:16]
    dx = chi[:-1:16, 1::16] - centre
    dy = chi[1::16, :-1:16] - centre
    angular_step = np.hypot(np.sin(dx), np.sin(dy))
    steps = angular_step[np.isfinite(angular_step) & (angular_step > 0)]
    if not steps.size:
        return result
    sectors = int(np.clip(np.pi / np.median(steps), 36, 2_000_000))
    # Near the beam centre one detector pixel spans a much larger angle.
    # Use additional angular grids there so a continuous ray is not split
    # between nearly empty bins in successive radial bands.
    sampled_radius = radial[:-1:16, :-1:16]
    sampled_band = np.clip(((sampled_radius - radius.min()) * (ring_count / span)).astype(int),
                           0, ring_count - 1) // 4
    band_step = np.full(bands, np.median(steps))
    for b in range(bands):
        local = angular_step[(sampled_band == b) & np.isfinite(angular_step) & (angular_step > 0)]
        if local.size:
            band_step[b] = np.median(local)
    accepted = np.zeros_like(bright)
    grid_sizes = [sectors]
    while grid_sizes[-1] > 36:
        grid_sizes.append(max(36, grid_sizes[-1] // 2))
    for count in grid_sizes:
        width = 2 * np.pi / count
        eligible_bands = (width <= 4 * band_step) & (width >= band_step)
        if count == sectors:
            eligible_bands[:] = True
        if not eligible_bands.any():
            continue
        angle = chi[usable] * (count / (2 * np.pi))
        for offset in (0, 0.5):
            sector = np.floor(angle + offset).astype(int) % count
            occupied, sector = np.unique(sector, return_inverse=True)
            cell = band * occupied.size + sector
            totals = np.bincount(cell, minlength=bands * occupied.size)
            hits = np.bincount(cell[bright], minlength=totals.size)
            required_percent = min_bright_percent if fill_sectors else 25
            supported = ((hits > 0) & (100 * hits >= required_percent * totals)).reshape(bands, occupied.size)
            # A faint ray can be significant over a radial band even when its
            # individual pixels do not exceed the single-pixel threshold.
            # Cap individual contributions so an isolated hot pixel cannot
            # supply the evidence for an entire band.
            sums = np.bincount(cell, weights=np.clip(excess, -threshold, threshold),
                               minlength=totals.size)
            coherent = (totals >= 3) & (sums > threshold * np.sqrt(totals))
            positive = np.bincount(cell[excess > 0], minlength=totals.size)
            coherent &= 100 * positive >= max(50, required_percent) * totals
            supported |= coherent.reshape(bands, occupied.size)
            supported &= eligible_bands[:, None]
            runs = supported[:-2] & supported[1:-1] & supported[2:]
            persistent = np.zeros_like(supported)
            for shift in range(3):
                persistent[shift:shift + len(runs)] |= runs
            accepted |= persistent[band, sector]
    if not fill_sectors:
        accepted &= bright
    result[usable] = accepted
    if fill_sectors and gap_radius > 0 and accepted.any():
        from scipy.ndimage import binary_closing

        # Join narrow cracks between neighbouring supported sectors at pixel scale.
        dy, dx = np.ogrid[-gap_radius:gap_radius+1, -gap_radius:gap_radius+1]
        closed = binary_closing(result, structure=(dx * dx + dy * dy <= gap_radius**2))
        result |= closed & usable
    return result


def index_files(files, updates, cancelled):
    import fabio

    try:
        for path in files:
            if cancelled.is_set():
                return
            with fabio.open(str(path)) as image:
                updates.put((path, image.nframes))
    except Exception as exc:
        updates.put((None, f"{path.name}: {exc}"))
    else:
        updates.put((None, None))


def mask_icon(document=None, letter=None):
    pixmap = qt.QPixmap(32, 32)
    pixmap.fill(qt.Qt.GlobalColor.transparent)
    painter = qt.QPainter(pixmap)
    if document:
        icons.getQIcon(document).paint(painter, 0, 0, 27, 27)
        painter.fillRect(15, 15, 17, 17, qt.QColor("#245477"))
        painter.setPen(qt.QColor("white"))
        font = painter.font()
        font.setBold(True)
        font.setPixelSize(15)
        painter.setFont(font)
        painter.drawText(qt.QRect(15, 15, 17, 17), qt.Qt.AlignmentFlag.AlignCenter, letter)
    else:
        painter.setRenderHint(qt.QPainter.RenderHint.Antialiasing)
        painter.setPen(qt.QPen(qt.QColor("#245477"), 2))
        font = painter.font()
        font.setBold(True)
        font.setPixelSize(17)
        painter.setFont(font)
        painter.drawText(1, 25, "G")
        path = qt.QPainterPath()
        path.moveTo(18, 5)
        path.cubicTo(33, 5, 33, 18, 24, 18)
        path.lineTo(16, 18)
        painter.drawPath(path)
        painter.drawLine(16, 18, 21, 13)
        painter.drawLine(16, 18, 21, 23)
    painter.end()
    return qt.QIcon(pixmap)


def plot_icon(label="", checked=False):
    pixmap = qt.QPixmap(64, 64)
    pixmap.fill(qt.Qt.GlobalColor.transparent)
    p = qt.QPainter(pixmap)
    p.setRenderHint(qt.QPainter.RenderHint.Antialiasing)
    p.setPen(qt.QPen(qt.QColor("#346487"), 3))
    if label:
        p.drawLine(7, 5, 7, 51)
        p.drawLine(7, 51, 61, 51)
        font = p.font()
        font.setPixelSize(16)
        font.setBold(True)
        p.setFont(font)
        p.drawText(qt.QRect(8, 13, 55, 29), qt.Qt.AlignmentFlag.AlignCenter, label)
        if checked:
            p.setPen(qt.QPen(qt.QColor("#189743"), 6))
            p.drawLine(41, 49, 47, 56)
            p.drawLine(47, 56, 61, 39)
    else:
        p.drawEllipse(5, 5, 54, 54)
        p.setBrush(qt.QBrush(qt.QColor("#438aa3"), qt.Qt.BrushStyle.BDiagPattern))
        p.drawPie(5, 5, 54, 54, 90*16, 95*16)
        p.drawArc(17, 17, 30, 30, 205*16, 160*16)
        p.drawLine(47, 31, 41, 36)
        p.drawLine(47, 31, 51, 39)
    p.end()
    return qt.QIcon(pixmap)


def create_mask_tools(plot):
    from silx.gui.plot.MaskToolsWidget import MaskToolsWidget

    class SampleMaskTools(MaskToolsWidget):
        saved = qt.Signal(str)
        loaded = qt.Signal(str)

        def load(self, filename):
            try:
                super().load(filename)
            except RuntimeWarning:
                self.loaded.emit(str(filename))
                raise
            self.loaded.emit(str(filename))

        def save(self, filename, kind):
            if Path(filename).resolve() in self.raw_files:
                raise ValueError("Choose a filename that does not overwrite a raw EDF frame.")
            super().save(filename, kind)
            self.saved.emit(str(filename))

    return SampleMaskTools(plot=plot)


class MakeMaskWindow(qt.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Make Mask")
        self.resize(1350, 800)
        self.frames = []
        self.program = None
        self.active_kind = None
        self.shape = None
        self.displayed_frame = 1
        self.general_mask = None
        self.general_path = self.mask_path = self.single_file = None
        self.pending_frame = None
        self.average_settings = {"points": 1000, "q": None, "azimuth": None}
        self.dead_settings = {"all": True, "first": 1, "last": None, "limit": ""}
        self.range_settings = (1, None)
        self.streak_settings = STREAK_DEFAULTS.copy()
        self.averaging = False
        self.preferences = qt.QSettings(qt.QSettings.Format.IniFormat, qt.QSettings.Scope.UserScope,
                                       "BUNDLE", "Make Mask")
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.poni_files = {}
        self.cursor_key = self.cursor_geometry = None
        self.cursor_label = qt.QLabel()
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.streak_overlay = None
        self.streak_range = None
        self.preview_raw = None
        self.finding_streaks = False
        self.cancel_index = Event()
        self.index_timer = qt.QTimer(self)
        self.index_timer.setInterval(60)
        self.index_timer.timeout.connect(self.poll_index)
        self.index_complete = False
        self.future = None
        self.timer = qt.QTimer(self)
        self.timer.setInterval(75)
        self.timer.timeout.connect(self.finish_generation)

        panel = qt.QWidget()
        self.setCentralWidget(panel)
        layout = qt.QVBoxLayout(panel)
        source = qt.QHBoxLayout()
        self.folder = qt.QLineEdit()
        self.folder.setPlaceholderText("Source folder")
        self.folder.returnPressed.connect(self.refresh)
        self.recursive = qt.QCheckBox("Scan recursively")
        self.recursive.setChecked(True)
        self.recursive.toggled.connect(self.refresh)
        self.detector = qt.QComboBox()
        self.detector.addItems(["SAXS", "WAXS"])
        self.detector.currentIndexChanged.connect(self.change_detector)
        source.addWidget(self.folder, 1)
        source.addWidget(self.button("Browse…", self.choose_folder))
        source.addWidget(self.button("Refresh", self.refresh))
        source.addWidget(self.recursive)
        source.addWidget(self.detector)
        layout.addLayout(source)

        body = qt.QSplitter()
        self.samples = qt.QTreeWidget()
        self.samples.setHeaderLabels(["Program folder", "Program", "Detectors", "Mask"])
        self.samples.setSelectionMode(qt.QAbstractItemView.SelectionMode.SingleSelection)
        self.samples.currentItemChanged.connect(self.select_sample)
        body.addWidget(self.samples)
        self.plot = self.mask_tools = self.average_panel = None
        self.centre = qt.QSplitter(qt.Qt.Orientation.Vertical)
        self.empty_plot = qt.QLabel("Choose a sample folder or open an EDF file.")
        self.empty_plot.setAlignment(qt.Qt.AlignmentFlag.AlignCenter)
        self.centre.addWidget(self.empty_plot)
        self.average_tabs = qt.QTabWidget()
        self.centre.addWidget(self.average_tabs)
        self.average_tabs.hide()
        self.centre.setSizes([540, 260])
        body.addWidget(self.centre)
        self.scroll = qt.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.custom_tools = qt.QWidget()
        groups = qt.QVBoxLayout(self.custom_tools)
        self.scroll.setWidget(self.custom_tools)
        body.addWidget(self.scroll)
        self.body = body
        body.setSizes([350, 680, 270])
        layout.addWidget(body, 1)

        frame_bar = qt.QHBoxLayout()
        self.frame_label = qt.QLabel("Choose a program")
        self.slider = qt.QSlider(qt.Qt.Orientation.Horizontal)
        self.slider.setTracking(False)
        self.slider.valueChanged.connect(self.change_frame)
        self.play_timer = qt.QTimer(self)
        self.play_timer.setInterval(200)
        self.play_timer.timeout.connect(self.advance_playback)
        self.frame_steps = {}
        for step in (-10, -1, 1, 10):
            button = qt.QToolButton()
            button.setText(f"{step:+d}")
            button.setToolTip(f"Move {abs(step)} frame(s) {'forward' if step > 0 else 'back'}")
            button.clicked.connect(lambda _, n=step: self.slider.setValue(self.slider.value() + n))
            self.frame_steps[step] = button
        frame_bar.addWidget(self.frame_steps[-10])
        frame_bar.addWidget(self.frame_steps[-1])
        frame_bar.addWidget(self.slider, 1)
        frame_bar.addWidget(self.frame_steps[1])
        frame_bar.addWidget(self.frame_steps[10])
        self.play = qt.QToolButton()
        self.play.setText("Play")
        self.play.setCheckable(True)
        self.play.setToolTip("Play or pause the frame sequence")
        self.play.toggled.connect(self.toggle_playback)
        self.slider.sliderPressed.connect(lambda: self.play.setChecked(False))
        frame_bar.addWidget(self.play)
        frame_bar.addWidget(self.frame_label)
        layout.addLayout(frame_bar)

        self.progress = qt.QProgressBar()
        self.progress.hide()
        frame_bar.addWidget(self.progress)
        general = qt.QGroupBox("General mask")
        actions = qt.QHBoxLayout(general)
        self.tool_icon(actions, mask_icon("document-open", "G"), "Open general mask", self.open_general)
        self.restore_general = self.tool_icon(actions, mask_icon(), "Go back to general mask", self.reset_general)
        actions.addStretch()
        groups.addWidget(general)
        sample = qt.QGroupBox("Sample mask")
        actions = qt.QHBoxLayout(sample)
        self.open_selected = self.tool_icon(actions, mask_icon("document-open", "S"),
                                            "Open mask for selected frame (sample and detector)", self.open_sample_mask)
        self.save_selected = self.tool_icon(actions, mask_icon("document-save", "S"), "Save mask for selected sample", self.save_sample)
        actions.addStretch()
        detector_group = qt.QGroupBox("Detector")
        detectors = qt.QHBoxLayout(detector_group)
        detectors.setSpacing(1)
        self.poni_buttons = {}
        for kind in ("SAXS", "WAXS"):
            b = self.tool_icon(detectors, plot_icon(kind), f"Open {kind} PONI", lambda _, k=kind: self.choose_poni(k))
            b.setIconSize(qt.QSize(38, 38))
            self.poni_buttons[kind] = b
        self.integrate_button = qt.QToolButton()
        self.integrate_button.setIconSize(qt.QSize(32, 32))
        detectors.addWidget(self.integrate_button)
        pair = qt.QHBoxLayout()
        pair.addWidget(sample)
        pair.addWidget(detector_group)
        groups.addLayout(pair)
        streaks = qt.QGroupBox("Generate")
        tools = qt.QFormLayout(streaks)
        tools.setRowWrapPolicy(qt.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.generate = self.button("Dead pixels", self.start_generation)
        self.generate.setToolTip("Generate a mask from all frames or a selected frame range")
        tools.addRow(self.generate)
        self.streak_threshold = qt.QDoubleSpinBox()
        self.streak_threshold.setRange(1, 30)
        self.streak_threshold.setValue(4)
        self.streak_threshold.setSingleStep(0.5)
        self.streak_threshold.setToolTip("Brightness above the selected ring reference in robust standard deviations. Also tests combined evidence along radial bands for faint streaks. Lower values detect weaker streaks.")
        tools.addRow("Threshold", self.streak_threshold)
        self.advanced_streaks = self.button("Advanced streak settings…", self.edit_streak_settings)
        tools.addRow(self.advanced_streaks)
        self.find_streaks = self.button("Find streaks", self.start_streaks)
        self.find_streaks.setToolTip("Preview bright radial streaks in the displayed frame using its detector's PONI file")
        tools.addRow(self.find_streaks)
        self.find_range = self.button("Find streaks in range…", self.choose_streak_range)
        self.find_range.setToolTip("Average the selected frames, then preview streaks on the mean image.")
        tools.addRow(self.find_range)
        self.accept_streaks = self.button("Mask streaks", self.apply_streaks)
        self.dismiss_streaks = self.button("Discard preview", self.clear_streaks)
        tools.addRow(self.accept_streaks)
        tools.addRow(self.dismiss_streaks)
        groups.addWidget(streaks)
        groups.addStretch()
        self.data_groups = [general, sample, streaks]
        self.build_menus()
        self.streak_threshold.valueChanged.connect(self.clear_streaks)
        self.update_actions()

    def ensure_detector_plot(self):
        if self.plot is not None:
            return
        from silx.gui.colors import Colormap
        from silx.gui.plot import PlotWindow

        plot = PlotWindow(mask=False, roi=False)
        plot.setKeepDataAspectRatio(True)
        plot.setDefaultColormap(Colormap(name="inferno", normalization="arcsinh", vmin=0))
        mask_tools = create_mask_tools(plot)
        mask_tools.setDirection(qt.QBoxLayout.Direction.TopToBottom)
        self.plot, self.mask_tools = plot, mask_tools
        plot.sigPlotSignal.connect(self.update_cursor)
        plot.getWidgetHandle().installEventFilter(self)
        self.centre.replaceWidget(0, plot)
        self.empty_plot.deleteLater()
        self.scroll.takeWidget()
        # The same controls remain connected when the native drawing tools appear.
        custom_layout = self.custom_tools.layout()
        custom_layout.takeAt(custom_layout.count()-1)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        groups = mask_tools.layout()
        groups.insertWidget(1, self.custom_tools)
        compact = qt.QHBoxLayout()
        compact.setSpacing(2)
        self.mask_tools.maskNanBtn.setText("Mask NaN\nand inf")
        for box in (self.mask_tools.thresholdGroup, self.mask_tools.otherToolGroup):
            groups.removeWidget(box)
            compact.addWidget(box)
            box.layout().setContentsMargins(3, 3, 3, 3)
            small_font = box.font()
            if small_font.pointSizeF() > 9:
                small_font.setPointSizeF(9)
                box.setFont(small_font)
            for b in box.findChildren(qt.QToolButton):
                b.setIconSize(qt.QSize(16, 16))
            for bar in box.findChildren(qt.QToolBar):
                bar.setIconSize(qt.QSize(16, 16))
        groups.insertLayout(groups.count()-1, compact)
        # Reserve the tool column once, including its label widths at the user's DPI.
        tools_width = self.mask_tools.minimumSizeHint().width() + 20
        self.body.setSizes([310, max(400, self.width()-tools_width-350), tools_width])
        self.data_groups.extend([box for box in mask_tools.findChildren(qt.QGroupBox)
                                 if box.title() in ("Mask", "Draw tools", "Threshold", "Other tools")])
        self.scroll.setWidget(mask_tools)
        mask_tools.saved.connect(self.mask_saved)
        mask_tools.loaded.connect(lambda path: setattr(self, "mask_path", Path(path)))
        mask_tools.sigMaskChanged.connect(self.clear_streaks)
        mask_tools.sigMaskChanged.connect(self.mark_average_stale)

    def ensure_average_panel(self):
        if self.average_panel is None:
            from saxs_mask_preview import AveragePanel

            self.average_panel = AveragePanel()
            self.average_tabs.addTab(self.average_panel, "Integrated")

    def eventFilter(self, watched, event):
        if event.type() == qt.QEvent.Type.Leave and getattr(self, "plot", None) is not None:
            if watched is self.plot.getWidgetHandle():
                self.cursor_label.clear()
        return super().eventFilter(watched, event)

    def update_cursor(self, event):
        if event["event"] != "mouseMoved" or not self.frames:
            return
        poni = self.poni_files.get(self.active_kind)
        if not poni:
            return
        image = self.plot.getImage("Detector frame")
        if image is None:
            return
        data = image.getData(copy=False)
        x, y = image.getOrigin()
        sx, sy = image.getScale()
        col = int(np.floor((event["x"] - x) / sx))
        row = int(np.floor((event["y"] - y) / sy))
        if not (0 <= row < data.shape[0] and 0 <= col < data.shape[1]):
            self.cursor_label.clear()
            return
        key = (poni, data.shape)
        try:
            if self.cursor_key != key:
                self.cursor_key = key
                self.cursor_geometry = load_geometry(poni, data.shape)
            geom = self.cursor_geometry
            if geom is None:
                self.cursor_label.setText(self.cursor_error)
                return
            pos = geom.calc_pos_zyx(d1=np.array([row], dtype=float), d2=np.array([col], dtype=float),
                                    do_parallax=True)
            radial, chi = radial_coordinates(geom, *pos)
            distance = f"q {radial.item():.5g} Å⁻¹" if geom.wavelength else f"2θ {radial.item():.5g}°"
            self.cursor_label.setText(f"{distance}   χ {np.degrees(chi).item():.2f}°   I {data[row, col]:.7g}")
        except Exception as exc:
            self.cursor_geometry = None
            self.cursor_error = f"Cursor calibration unavailable: {exc}"
            self.cursor_label.setText(self.cursor_error)

    def build_menus(self):
        file = self.menuBar().addMenu("File")
        file.addAction("Open session…", self.open_session)
        file.addAction("Save session…", self.save_session)
        file.addSeparator()
        file.addAction("Choose Sample Folder…", self.choose_folder)
        file.addAction("Choose Sample File…", self.choose_file)
        self.file_mask_actions = [file.addAction(title, fn) for title, fn in (
            ("Open mask…", lambda: self.mask_tools._loadMask()), ("Save mask…", lambda: self.mask_tools._saveMask()),
            ("Open General mask…", self.open_general), ("Save General Mask…", self.save_general))]
        self.linked_actions = []
        for title, button in (("Find Sample Mask", self.open_selected), ("Save Sample Mask", self.save_selected)):
            self.linked_actions.append((file.addAction(title, button.click), button))
        detectors = self.menuBar().addMenu("Detector")
        for kind in ("SAXS", "WAXS"):
            menu = detectors.addMenu(f"PONI {kind}")
            menu.aboutToShow.connect(lambda m=menu, k=kind: self.populate_ponis(m, k))
            self.populate_ponis(menu, kind)
        preview = self.menuBar().addMenu("Integration preview")
        self.show_average = preview.addAction("Show integrated pattern")
        self.show_average.setCheckable(True)
        self.show_average.toggled.connect(self.toggle_average)
        preview.addAction("Settings…", self.edit_average_settings)
        self.average_action = preview.addAction(plot_icon(), "Integrate current frame", self.average_current)
        self.average_action.setIconVisibleInMenu(False)
        self.average_action.setToolTip("Integrate the selected raw frame with the applied mask")
        self.integrate_button.setDefaultAction(self.average_action)
        generate = self.menuBar().addMenu("Generate")
        for button in (self.generate, self.find_streaks, self.find_range, self.advanced_streaks,
                       self.accept_streaks, self.dismiss_streaks):
            self.linked_actions.append((generate.addAction(button.text(), button.click), button))

    def populate_ponis(self, menu, kind):
        menu.clear()
        menu.addAction(f"Open {kind} PONI…", lambda: self.choose_poni(kind))
        for path in self.preferences.value(kind, [], type=list)[:4]:
            act = menu.addAction(path, lambda checked=False, p=path: self.set_poni(kind, Path(p)))
            act.setCheckable(True)
            act.setChecked(str(self.poni_files.get(kind, "")) == path)

    def edit_average_settings(self):
        dialog = qt.QDialog(self)
        dialog.setWindowTitle("Integration settings")
        form = qt.QFormLayout(dialog)
        fields = {}
        for key, label in (("q", "q range (Å⁻¹)"), ("azimuth", "Azimuth range (°)")):
            field = qt.QLineEdit()
            values = self.average_settings[key]
            field.setText(", ".join(map(str, values)) if values else "")
            field.setPlaceholderText("Full range, or min, max")
            form.addRow(label, field)
            fields[key] = field
        points = qt.QSpinBox()
        points.setRange(1, 100000)
        points.setValue(self.average_settings["points"])
        form.addRow("Number of points", points)
        buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.StandardButton.Ok | qt.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        while dialog.exec():
            try:
                ranges = {key: parse_float_range(field.text(), key) for key, field in fields.items()}
                if any(v and not np.all(np.isfinite(v)) for v in ranges.values()):
                    raise ValueError("Range limits must be finite.")
                self.average_settings = dict(points=points.value(), **ranges)
                self.mark_average_stale()
                break
            except ValueError as exc:
                self.error(exc)

    def mark_average_stale(self):
        if self.average_panel is not None and self.average_panel.current:
            self.average_panel.note.setText("Out of date · integrate current frame to refresh")

    def toggle_average(self, visible):
        if visible:
            self.ensure_average_panel()
        self.average_tabs.setVisible(visible)
        if visible and self.average_action.isEnabled():
            self.average_current()
        elif visible:
            self.average_panel.note.setText("Select a frame and its PONI to integrate.")

    def average_current(self):
        if not self.show_average.isChecked():
            self.show_average.setChecked(True)
            return
        if self.future is not None or not self.frames:
            return
        data = self.preview_raw if self.preview_raw is not None else self.plot.getImage("Detector frame").getData(copy=False)
        self.averaging = True
        self.set_busy(True)
        self.statusBar().showMessage("Integrating current raw frame…")
        from saxs_mask_preview import integrate_frame

        self.future = self.executor.submit(integrate_frame, data, self.mask_tools.getSelectionMask(),
                                           self.poni_files[self.active_kind], self.average_settings.copy())
        self.timer.start()

    def set_busy(self, busy):
        if busy:
            self.play.setChecked(False)
        self.centralWidget().setDisabled(busy)
        self.menuBar().setDisabled(busy)

    def save_session(self):
        name, _ = qt.QFileDialog.getSaveFileName(self, "Save session", "experiment.json", "BUNDLE session (*.json)")
        if not name:
            return
        path = Path(name)
        if not path.suffix:
            path = path.with_suffix(".json")
        state = {
            "version": 1, "folder": str(Path(self.folder.text()).resolve()) if self.folder.text() and not self.single_file else "",
            "file": str(self.single_file or ""), "recursive": self.recursive.isChecked(),
            "program": self.program.rel_path if self.program else None, "detector": self.detector.currentText(),
            "frame": self.displayed_frame, "poni": {k: str(p) for k, p in self.poni_files.items()},
            "edf_frame": ([str(self.frames[self.displayed_frame-1][0]), self.frames[self.displayed_frame-1][1]]
                          if self.frames else None),
            "mask": str(self.mask_path or ""), "general": str(self.general_path or ""),
            "dead_pixels": self.dead_settings, "streak_range": self.range_settings,
            "streaks": {**self.streak_settings, "threshold": self.streak_threshold.value()},
            "average": self.average_settings, "show_average": self.show_average.isChecked(),
            "scale": self.average_panel.scale.currentIndex() if self.average_panel else 0,
            "fixed": self.average_panel.fixed if self.average_panel else [],
        }
        try:
            data = json.dumps(state, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
            output = qt.QSaveFile(str(path))
            if not output.open(qt.QIODevice.OpenModeFlag.WriteOnly) or output.write(data) != len(data) or not output.commit():
                raise OSError(output.errorString())
            self.statusBar().showMessage(f"Saved session {path.name}")
        except (OSError, ValueError) as exc:
            self.error(exc)

    def open_session(self):
        name, _ = qt.QFileDialog.getOpenFileName(self, "Open session", "", "BUNDLE session (*.json)")
        if not name:
            return
        try:
            state = json.loads(Path(name).read_text(encoding="utf-8"))
            if state["version"] != 1 or state["detector"] not in ("SAXS", "WAXS"):
                raise ValueError("Unsupported BUNDLE session.")
            for value in [state["file"], state["mask"], state["general"], *state["poni"].values()]:
                if value and not Path(value).is_file():
                    raise FileNotFoundError(value)
            if state["folder"] and not Path(state["folder"]).is_dir():
                raise FileNotFoundError(state["folder"])
            general = read_image(Path(state["general"])) if state["general"] else None
            self.show_average.setChecked(False)
            self.clear_streaks()
            self.detector.blockSignals(True)
            self.recursive.blockSignals(True)
            self.detector.setCurrentText(state["detector"])
            self.recursive.setChecked(state["recursive"])
            self.detector.blockSignals(False)
            self.recursive.blockSignals(False)
            self.poni_files.clear()
            for kind, button in self.poni_buttons.items():
                button.setIcon(plot_icon(kind))
                button.setToolTip(f"Open {kind} PONI")
            for kind, path in state["poni"].items():
                self.set_poni(kind, Path(path))
            self.single_file = self.program = None
            self.folder.setText(state["folder"])
            if state["file"]:
                self.open_single(Path(state["file"]))
            elif state["folder"]:
                self.refresh()
                if state["program"] is not None:
                    for row in range(self.samples.topLevelItemCount()):
                        item = self.samples.topLevelItem(row)
                        if item.text(0) == state["program"]:
                            self.samples.setCurrentItem(item)
                            break
                    else:
                        raise FileNotFoundError(f"Program folder missing: {state['program']}")
            else:
                self.samples.clear()
                self.select_sample(None)
            self.general_mask = general
            self.general_path = Path(state["general"]) if general is not None else None
            self.mask_path = None
            if self.shape is not None:
                self.mask_tools.resetSelectionMask()
            if state["mask"] and self.frames:
                try:
                    self.mask_tools.load(state["mask"])
                except RuntimeWarning:
                    pass  # silx applied the saved mask with the current detector shape
            self.average_settings = state["average"]
            self.dead_settings = state["dead_pixels"]
            self.range_settings = state["streak_range"]
            params = state["streaks"]
            self.streak_threshold.setValue(params["threshold"])
            self.streak_settings = {k: params.get(k, v) for k, v in STREAK_DEFAULTS.items()}
            if self.average_panel or state["fixed"] or state["scale"] or state["show_average"]:
                self.ensure_average_panel()
                self.average_panel.current = None
                self.average_panel.fixed = state["fixed"]
                self.average_panel.scale.setCurrentIndex(state["scale"])
                self.average_panel.draw(False)
            if self.index_timer.isActive():
                self.pending_frame = (state["frame"], state.get("edf_frame"), state["show_average"])
            else:
                self.show_average.setChecked(state["show_average"])
            self.update_actions()
            self.statusBar().showMessage(f"Opened session {Path(name).name}")
        except Exception as exc:
            self.error(exc)

    def choose_file(self):
        name, _ = qt.QFileDialog.getOpenFileName(self, "Choose sample file", self.folder.text(), "EDF images (*.edf)")
        if name:
            self.open_single(Path(name))

    def open_single(self, path):
        self.single_file = path.resolve()
        self.samples.blockSignals(True)
        self.samples.clear()
        self.samples.blockSignals(False)
        self.folder.setText(str(self.single_file))
        self.select_sample(None)

    def tool_icon(self, layout, icon, hint, callback):
        button = qt.QToolButton()
        button.setIcon(icon)
        button.setIconSize(qt.QSize(25, 25))
        button.setToolTip(hint)
        button.setAccessibleName(hint)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def button(self, label, callback):
        button = qt.QPushButton(label)
        button.clicked.connect(callback)
        return button

    def error(self, message):
        qt.QMessageBox.warning(self, "Make Mask", str(message))

    def update_actions(self):
        available = bool(self.frames and self.shape is not None)
        self.slider.setEnabled(available and len(self.frames) > 1)
        self.play.setEnabled(self.slider.isEnabled())
        for step, button in self.frame_steps.items():
            can_step = self.displayed_frame > 1 if step < 0 else self.displayed_frame < len(self.frames)
            button.setEnabled(available and can_step)
        for group in self.data_groups:
            group.setEnabled(available)
        item = self.samples.currentItem()
        self.open_selected.setEnabled(bool(available and item and item.toolTip(3)))
        self.restore_general.setEnabled(available and self.general_mask is not None)
        self.save_selected.setEnabled(available and self.program is not None)
        self.generate.setEnabled(available and self.index_complete and self.program is not None)
        self.find_streaks.setEnabled(available and self.active_kind in self.poni_files and self.program is not None)
        self.find_range.setEnabled(available and self.active_kind in self.poni_files and self.program is not None and self.index_complete)
        self.accept_streaks.setEnabled(self.streak_overlay is not None)
        self.dismiss_streaks.setEnabled(self.streak_overlay is not None)
        self.average_action.setEnabled(available and self.active_kind in self.poni_files)
        for action, widget in self.linked_actions:
            action.setEnabled(widget.isEnabled())
        for action in self.file_mask_actions:
            action.setEnabled(available)

    def choose_poni(self, kind):
        path, _ = qt.QFileDialog.getOpenFileName(self, f"Open {kind} calibration",
                                                 self.folder.text(), "pyFAI geometry (*.poni)")
        if path:
            self.set_poni(kind, Path(path))

    def set_poni(self, kind, path):
        if not path.is_file():
            self.error(f"Cannot find {path}")
            return
        self.poni_files[kind] = path
        self.poni_buttons[kind].setIcon(plot_icon(kind, True))
        self.poni_buttons[kind].setToolTip(f"{kind} PONI — {path}")
        history = self.preferences.value(kind, [], type=list)
        self.preferences.setValue(kind, ([str(path)] + [p for p in history if p != str(path)])[:4])
        if kind == self.active_kind:
            self.cursor_key = None
            self.cursor_label.clear()
            self.clear_streaks()
            self.mark_average_stale()
        self.update_actions()

    def edit_streak_settings(self):
        dialog = qt.QDialog(self)
        dialog.setWindowTitle("Advanced streak settings")
        form = qt.QFormLayout(dialog)
        settings = self.streak_settings
        threshold = qt.QDoubleSpinBox()
        threshold.setRange(self.streak_threshold.minimum(), self.streak_threshold.maximum())
        threshold.setSingleStep(self.streak_threshold.singleStep())
        threshold.setValue(self.streak_threshold.value())
        threshold.setToolTip(self.streak_threshold.toolTip())
        form.addRow("Threshold", threshold)
        reference = qt.QComboBox()
        reference.addItems(["Median", "Mean", "Minimum non-zero"])
        reference.setCurrentText(settings["reference"])
        reference.setToolTip("Reference intensity of unmasked pixels around the full ring at the same q.")
        form.addRow("Ring reference", reference)
        fields = {}
        for key, label in (("q_range", "q range (Å⁻¹)"), ("azimuth_range", "Azimuth range (°)")):
            field = qt.QLineEdit()
            field.setPlaceholderText("Full range, or start, end")
            field.setText(", ".join(map(str, settings[key] or [])))
            fields[key] = field
            form.addRow(label, field)
        fields["azimuth_range"].setToolTip("Use −180 to 180°. A range such as 170, -170 crosses the ±180° boundary.")
        fill = qt.QCheckBox("Fill detected sectors")
        fill.setChecked(settings["fill"])
        form.addRow(fill)
        percent = qt.QSpinBox()
        percent.setRange(1, 100)
        percent.setSuffix(" %")
        percent.setValue(settings["percent"])
        percent.setToolTip("Share of eligible pixels above the single-pixel threshold in each of three consecutive radial bands. Faint bands can also qualify through combined brightness, with at least this fraction (and at least 50%) above the ring reference.")
        form.addRow("Minimum bright fraction", percent)
        radius = qt.QSpinBox()
        radius.setRange(0, 12)
        radius.setSuffix(" px")
        radius.setValue(settings["radius"])
        radius.setToolTip("Close narrow gaps with a disk of this radius in detector pixels. Zero skips gap closing.")
        form.addRow("Gap-closing radius", radius)
        for control in (percent, radius):
            control.setEnabled(fill.isChecked())
            fill.toggled.connect(control.setEnabled)
        buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.StandardButton.Ok | qt.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        while dialog.exec():
            try:
                q_range = parse_float_range(fields["q_range"].text(), "q")
                if q_range and (q_range[0] < 0 or not np.all(np.isfinite(q_range))):
                    raise ValueError("Enter two finite, non-negative q limits in increasing order.")
                angle_text = fields["azimuth_range"].text().strip()
                angles = tuple(map(float, re.split(r"[,;\s]+", angle_text))) if angle_text else None
                if angles and (len(angles) != 2 or not all(-180 <= a <= 180 for a in angles)
                               or angles[0] == angles[1] or angles == (180, -180)):
                    raise ValueError("Enter two distinct azimuth limits between −180° and 180°.")
            except ValueError as exc:
                self.error(exc)
                continue
            self.streak_settings = dict(fill=fill.isChecked(), percent=percent.value(), radius=radius.value(),
                                        reference=reference.currentText(), q_range=q_range, azimuth_range=angles)
            self.streak_threshold.setValue(threshold.value())
            if settings != self.streak_settings:
                self.clear_streaks()
            break
        dialog.deleteLater()

    def choose_streak_range(self):
        dialog = qt.QDialog(self)
        dialog.setWindowTitle("Find streaks in range")
        form = qt.QFormLayout(dialog)
        first, last = qt.QSpinBox(), qt.QSpinBox()
        for field in (first, last):
            field.setRange(1, len(self.frames))
        first.setValue(self.range_settings[0])
        last.setValue(self.range_settings[1] or len(self.frames))
        first.valueChanged.connect(last.setMinimum)
        form.addRow("First frame (inclusive)", first)
        form.addRow("Last frame (inclusive)", last)
        buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.StandardButton.Ok | qt.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            self.range_settings = (first.value(), last.value())
            self.run_streak_search(self.range_settings)

    def start_streaks(self):
        self.run_streak_search(None)

    def run_streak_search(self, frame_range):
        self.clear_streaks()
        self.streak_range = frame_range
        if frame_range is None:
            function = detect_streaks
            source = self.plot.getImage("Detector frame").getData(copy=False)
            message = f"Finding streaks in {self.active_kind} frame {self.displayed_frame}…"
        else:
            first, last = frame_range
            function = streaks_in_range
            source = self.frames[first - 1:last]
            message = f"Averaging {self.active_kind} frames {first}–{last} and finding streaks…"
        self.set_busy(True)
        self.statusBar().showMessage(message)
        self.finding_streaks = True
        self.future = self.executor.submit(function, source, self.mask_tools.getSelectionMask(), self.poni_files[self.active_kind],
                                           self.streak_threshold.value(), fill_sectors=self.streak_settings["fill"],
                                           min_bright_percent=self.streak_settings["percent"], gap_radius=self.streak_settings["radius"],
                                           reference=self.streak_settings["reference"], q_range=self.streak_settings["q_range"],
                                           azimuth_range=self.streak_settings["azimuth_range"])
        self.timer.start()

    def preview_streaks(self, candidate):
        count = np.count_nonzero(candidate)
        if count:
            from silx.gui.colors import Colormap
            from silx.gui.plot import items

            overlay = items.MaskImageData()
            overlay.setName("Streak preview")
            overlay.setData(candidate.astype(np.uint8), copy=False)
            colors = np.array([[0, 0, 0, 0], [0, 255, 255, 200]], dtype=np.uint8)
            overlay.setColormap(Colormap(colors=colors, vmin=0, vmax=1))
            overlay.setZValue(20)
            self.plot.addItem(overlay)
            self.streak_overlay = overlay
            self.statusBar().showMessage(f"{count:,} streak pixels highlighted in cyan. Choose Mask streaks to apply.")
        else:
            self.statusBar().showMessage("No streaks detected at this threshold.")
        self.update_actions()

    def clear_streaks(self):
        if self.streak_overlay is not None:
            overlay, self.streak_overlay = self.streak_overlay, None
            self.plot.removeItem(overlay)
            if self.preview_raw is not None:
                raw, self.preview_raw = self.preview_raw, None
                self.replace_frame_image(raw)
                self.update_frame_label()
            self.statusBar().clearMessage()
            self.update_actions()

    def apply_streaks(self):
        mask = self.mask_tools.getSelectionMask()
        mask[self.streak_overlay.getData(copy=False) != 0] = 1
        self.clear_streaks()
        self.mask_tools.setSelectionMask(mask)
        self.statusBar().showMessage("Streak pixels added to the editable mask.")

    def choose_folder(self):
        folder = qt.QFileDialog.getExistingDirectory(self, "Select source folder", self.folder.text())
        if folder:
            self.single_file = None
            self.folder.setText(folder)
            self.refresh()

    def refresh(self):
        name = self.folder.text().strip()
        if not name:
            return
        root = Path(name)
        if self.single_file and root == self.single_file:
            self.open_single(root)
            return
        if not root.is_dir():
            self.error("Choose an existing source folder.")
            return
        discover = (discover_program_folders_recursive if self.recursive.isChecked()
                    else discover_program_folders_direct_children)
        self.single_file = None
        try:
            entries = discover(root)
            selected = self.program.program_dir if self.program else None
            self.samples.blockSignals(True)
            try:
                self.samples.clear()
                for entry in entries:
                    detectors = " / ".join(
                        kind for kind, present in (("SAXS", entry.has_saxs), ("WAXS", entry.has_waxs))
                        if present
                    )
                    item = qt.QTreeWidgetItem([entry.rel_path, entry.program_name, detectors])
                    item.setData(0, qt.Qt.ItemDataRole.UserRole, entry)
                    self.samples.addTopLevelItem(item)
                    self.color_sample(item)
                    if entry.program_dir == selected:
                        self.samples.setCurrentItem(item)
            finally:
                self.samples.blockSignals(False)
            self.select_sample(self.samples.currentItem())
        except OSError as exc:
            self.error(exc)

    def color_sample(self, item):
        entry = item.data(0, qt.Qt.ItemDataRole.UserRole)
        kind = self.detector.currentText()
        present = (entry.program_dir / kind).is_dir()
        mask = find_program_mask(entry.program_dir, kind, entry.program_name)
        item.setText(3, "Found" if mask else "Missing" if present else f"No {kind}")
        item.setToolTip(3, str(mask) if mask else "")
        brush = qt.QBrush(qt.QColor("#b9e7bd" if mask else "#fff0ab"))
        for column in range(self.samples.columnCount()):
            item.setBackground(column, brush)
            item.setForeground(column, qt.QBrush(qt.QColor("#202020")))

    def change_detector(self):
        for row in range(self.samples.topLevelItemCount()):
            self.color_sample(self.samples.topLevelItem(row))
        self.select_sample(self.samples.currentItem())

    def select_sample(self, item, _previous=None):
        self.play.setChecked(False)
        self.cursor_label.clear()
        self.pending_frame = None
        self.mark_average_stale()
        self.clear_streaks()
        self.cancel_index.set()
        self.index_timer.stop()
        self.progress.hide()
        self.index_complete = False
        self.program = item.data(0, qt.Qt.ItemDataRole.UserRole) if item else None
        self.active_kind = self.detector.currentText()
        self.frames = []
        try:
            files = []
            if self.single_file:
                files = [self.single_file]
            elif self.program:
                files = [p for p in edf_files_in(self.program.program_dir, self.active_kind)
                         if not p.name.lower().startswith("mask_")]
            self.slider.blockSignals(True)
            self.slider.setRange(1, 1)
            self.slider.setValue(1)
            self.slider.blockSignals(False)
            if files:
                self.ensure_detector_plot()
                self.mask_tools.raw_files = set(files)
                self.mask_tools.maskFileDir = str(self.single_file.parent if self.single_file else self.program.program_dir)
                self.frames = [(files[0], 0)]
                self.show_frame(1, reset_zoom=True)
                self.cancel_index = Event()
                self.index_updates = SimpleQueue()
                self.progress.setRange(0, len(files))
                self.progress.setValue(0)
                self.progress.setFormat("Indexing EDF files  %v/%m")
                self.progress.show()
                self.executor.submit(index_files, files, self.index_updates, self.cancel_index)
                self.index_timer.start()
            else:
                self.frame_label.setText(f"No {self.active_kind} EDF frames" if self.program else "Choose a program")
        except Exception as exc:
            self.frames = []
            self.frame_label.setText("Could not load program")
            self.error(exc)
        self.update_actions()
        self.statusBar().clearMessage()

    def poll_index(self):
        while True:
            try:
                path, count = self.index_updates.get_nowait()
            except Empty:
                break
            if path is None:
                self.index_timer.stop()
                self.progress.hide()
                self.index_complete = count is None
                if count is not None:
                    self.error(count)
                break
            first_index = 1 if path == self.frames[0][0] else 0
            self.frames.extend((path, index) for index in range(first_index, count))
            self.progress.setValue(self.progress.value() + 1)
        self.slider.setMaximum(len(self.frames))
        if self.pending_frame is not None and not self.index_timer.isActive():
            number, saved, visible = self.pending_frame
            self.pending_frame = None
            if saved and (Path(saved[0]), saved[1]) not in self.frames:
                self.error(f"Saved frame is missing: {saved[0]}, EDF frame {saved[1]+1}")
            else:
                if saved:
                    number = self.frames.index((Path(saved[0]), saved[1]))+1
                self.slider.setValue(min(number, len(self.frames)))
                if visible:
                    self.show_average.setChecked(True)
        self.update_frame_label()
        self.update_actions()

    def toggle_playback(self, playing):
        self.play.setText("Pause" if playing else "Play")
        if playing:
            self.play_timer.start()
        else:
            self.play_timer.stop()

    def advance_playback(self):
        if qt.QApplication.activeModalWidget() is not None:
            self.play.setChecked(False)
        elif self.slider.value() < len(self.frames):
            self.slider.setValue(self.slider.value() + 1)
        elif not self.index_timer.isActive():
            self.slider.setValue(1)

    def change_frame(self, number):
        try:
            self.show_frame(number)
        except Exception as exc:
            self.play.setChecked(False)
            self.slider.blockSignals(True)
            self.slider.setValue(self.displayed_frame)
            self.slider.blockSignals(False)
            self.error(exc)
        self.update_actions()

    def show_frame(self, number, reset_zoom=False):
        if not self.frames:
            return
        path, index = self.frames[number - 1]
        data = read_image(path, index)
        self.clear_streaks()
        self.replace_frame_image(data, reset_zoom)
        self.displayed_frame = number
        self.mark_average_stale()
        self.update_frame_label()

    def replace_frame_image(self, data, reset_zoom=False):
        self.cursor_label.clear()
        mask = self.mask_tools.getSelectionMask() if self.shape is not None else None
        self.plot.addImage(data, legend="Detector frame", resetzoom=reset_zoom)
        self.shape = data.shape
        if mask is not None:
            self.mask_tools.setSelectionMask(mask if mask.shape == self.shape else fit_mask(mask, self.shape))

    def update_frame_label(self):
        number = self.displayed_frame
        path, index = self.frames[number - 1]
        self.frame_label.setText(f"{number}/{len(self.frames)}  ·  {path.name}  ·  EDF frame {index + 1}")

    def open_sample_mask(self):
        try:
            path = find_program_mask(self.program.program_dir, self.active_kind, self.program.program_name)
            if path is None:
                self.color_sample(self.samples.currentItem())
                self.update_actions()
                raise FileNotFoundError("The selected sample mask could not be found.")
            self.mask_tools.setSelectionMask(fit_mask(read_image(path), self.shape))
            self.mask_path = path
            self.statusBar().showMessage(f"Opened {path}")
        except Exception as exc:
            self.error(exc)

    def open_general(self):
        try:
            name, _ = qt.QFileDialog.getOpenFileName(self, "Open general mask", self.mask_tools.maskFileDir,
                                                     "EDF mask (*.edf);;All files (*)")
            if name:
                self.general_mask = read_image(Path(name))
                self.general_path = Path(name)
                self.reset_general()
                self.update_actions()
        except Exception as exc:
            self.error(exc)

    def reset_general(self):
        self.mask_tools.setSelectionMask(fit_mask(self.general_mask, self.shape))
        self.mask_path = self.general_path

    def save_general(self):
        path, _ = qt.QFileDialog.getSaveFileName(self, "Save general mask",
                                                 str(self.general_path or Path(self.mask_tools.maskFileDir)/"general.edf"),
                                                 "EDF mask (*.edf)")
        if path:
            dest = Path(path)
            if not dest.suffix:
                dest = dest.with_suffix(".edf")
            if self.save_mask(dest):
                self.general_mask = self.mask_tools.getSelectionMask()
                self.general_path = dest
                self.update_actions()

    def save_sample(self):
        kind = self.active_kind
        path = self.program.program_dir / f"mask_{kind}_{self.program.program_name}.edf"
        if path.exists() and qt.QMessageBox.question(
            self, "Replace sample mask", f"Replace {path.name}?"
        ) != qt.QMessageBox.StandardButton.Yes:
            return
        self.save_mask(path)

    def save_mask(self, path):
        from fabio.edfimage import EdfImage

        temporary = None
        try:
            if path.resolve() in self.mask_tools.raw_files:
                raise ValueError("Choose a filename that does not overwrite a raw EDF.")
            mask = fit_mask(self.mask_tools.getSelectionMask(), self.shape)
            with NamedTemporaryFile(dir=path.parent, suffix=".edf", delete=False) as stream:
                temporary = Path(stream.name)
            EdfImage(data=mask).write(str(temporary))
            temporary.replace(path)
            self.mask_saved(str(path))
            return True
        except Exception as exc:
            self.error(exc)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def mask_saved(self, path):
        self.mask_path = Path(path)
        if self.samples.currentItem():
            self.color_sample(self.samples.currentItem())
        self.update_actions()
        self.statusBar().showMessage(f"Saved {path}")

    def start_generation(self):
        dialog = qt.QDialog(self)
        dialog.setWindowTitle("Dead pixels")
        form = qt.QFormLayout(dialog)
        form.addRow(qt.QLabel("Mask pixels at or below zero in every selected frame."))
        all_frames = qt.QCheckBox("Use all frames")
        all_frames.setChecked(self.dead_settings["all"])
        first, last = qt.QSpinBox(), qt.QSpinBox()
        for field in (first, last):
            field.setRange(1, len(self.frames))
            field.setDisabled(all_frames.isChecked())
            all_frames.toggled.connect(field.setDisabled)
        first.setValue(self.dead_settings["first"])
        last.setValue(self.dead_settings["last"] or len(self.frames))
        threshold = qt.QLineEdit()
        threshold.setText(self.dead_settings["limit"])
        threshold.setPlaceholderText("Optional")
        form.addRow(all_frames)
        form.addRow("First frame (inclusive)", first)
        form.addRow("Last frame (inclusive)", last)
        form.addRow("Upper intensity limit", threshold)
        buttons = qt.QDialogButtonBox(
            qt.QDialogButtonBox.StandardButton.Ok | qt.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        while dialog.exec():
            start, end = (1, len(self.frames)) if all_frames.isChecked() else (first.value(), last.value())
            try:
                if start > end:
                    raise ValueError("The first frame must be at or before the last frame.")
                text = threshold.text().strip()
                limit = float(text) if text else None
                if limit is not None and not np.isfinite(limit):
                    raise ValueError("Enter a finite upper intensity limit.")
            except ValueError as exc:
                self.error(exc)
                continue
            self.dead_settings = dict(all=all_frames.isChecked(), first=first.value(), last=last.value(), limit=text)
            self.set_busy(True)
            self.statusBar().showMessage(f"Generating mask from {end - start + 1} frame(s)…")
            self.future = self.executor.submit(generate_mask, self.frames[start - 1:end], limit)
            self.timer.start()
            return

    def finish_generation(self):
        if not self.future.done():
            return
        self.timer.stop()
        self.set_busy(False)
        try:
            generated = self.future.result()
            if self.averaging:
                q, intensity = generated
                path, index = self.frames[self.displayed_frame - 1]
                self.average_panel.current = dict(label=f"{path.name} · {index+1}", q=q.tolist(),
                                                  i=intensity.tolist(), visible=True)
                self.average_panel.draw(keep=bool(self.average_panel.fixed))
                self.average_panel.note.setText("")
                self.statusBar().showMessage(f"Integrated {self.active_kind} frame {self.displayed_frame}")
                return
            if self.finding_streaks:
                if self.streak_range is not None:
                    mean, generated = generated
                    if generated.any():
                        self.preview_raw = self.plot.getImage("Detector frame").getData(copy=False)
                        self.replace_frame_image(mean)
                        first, last = self.streak_range
                        self.frame_label.setText(f"{self.active_kind} mean · frames {first}–{last}")
                self.preview_streaks(generated)
                return
            if generated.shape != self.shape:
                raise ValueError(f"Generated mask shape {generated.shape} differs from displayed frame {self.shape}.")
            current = self.mask_tools.getSelectionMask() != 0
            self.mask_tools.setSelectionMask((current | generated).astype(np.uint8))
            added = np.count_nonzero(generated & ~current)
            self.statusBar().showMessage(f"Generated mask added {added:,} pixels")
        except Exception as exc:
            self.statusBar().showMessage("Integration failed" if self.averaging else "Mask calculation failed")
            self.error(exc)
        finally:
            self.averaging = False
            self.finding_streaks = False
            self.streak_range = None
            self.future = None
            self.update_actions()

    def closeEvent(self, event):
        self.play.setChecked(False)
        if self.future is not None:
            operation = "integration" if self.averaging else "streak detection" if self.finding_streaks else "mask generation"
            self.statusBar().showMessage(f"Wait for {operation} to finish before closing.")
            event.ignore()
            return
        self.cancel_index.set()
        self.index_timer.stop()
        self.executor.shutdown(wait=False)
        super().closeEvent(event)


if __name__ == "__main__":
    app = qt.QApplication([])
    window = MakeMaskWindow()
    window.show()
    app.exec()

"""Metadata from Lima detector files and their matching BLISS scan entries."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from saxs_detector_frames import lima_dataset
from saxs_program_files import LIMA_FOLDERS


@dataclass(frozen=True)
class ScanBlock:
    entry: str
    detector_rows: slice
    scan_rows: slice
    fields: dict


def _read_field(dataset, nframes):
    reader = dataset.asstr(errors="replace") if h5py.check_string_dtype(dataset.dtype) else dataset
    if dataset.ndim == 0:
        return reader[()]
    if dataset.shape == (nframes,):
        return reader[:]
    if dataset.ndim == 1 and 0 < dataset.size <= 16:
        return str(reader[:].tolist())
    return None


def _metadata(group, nframes):
    fields = {}

    def collect(path, dataset):
        if isinstance(dataset, h5py.Dataset):
            value = _read_field(dataset, nframes)
            if value is not None:
                fields[path] = value

    group.visititems(collect)
    if "measurement" in group:
        # NeXus measurement entries are often soft links, which visititems skips.
        for name, dataset in group["measurement"].items():
            path = f"measurement/{name}"
            if path not in fields:
                collect(path, dataset)
    return fields


def _scan_fields(entry, nframes):
    fields = _metadata(entry, nframes)
    for path, value in list(fields.items()):
        if path.startswith("measurement/"):
            fields.setdefault(path.removeprefix("measurement/"), value)
    return fields


def lima_header_fields(source):
    """Keep the original Lima header keys and expose the other header paths."""
    data = lima_dataset(source)
    nframes = data.shape[0]
    fields = {f"detector/{path}": value for path, value in _metadata(source["entry_0000"], nframes).items()}
    link = data.parent.get("data", getlink=True)
    detector = data.parent[link.path].parent if isinstance(link, h5py.SoftLink) else data.parent
    header_prefix = f"detector/{detector.name.removeprefix('/entry_0000/')}/header/"
    for path, value in list(fields.items()):
        if path.startswith(header_prefix):
            fields[path.removeprefix(header_prefix)] = value
    return nframes, fields


def _scan_entries(source):
    for name in source:
        entry = source.get(name)
        if isinstance(entry, h5py.Group) and entry.attrs.get("NX_class") == "NXentry":
            yield name, entry


def _virtual_detectors(entry):
    for detector in LIMA_FOLDERS.values():
        dataset = entry.get(f"measurement/{detector}")
        if isinstance(dataset, h5py.Dataset) and dataset.ndim == 3 and dataset.is_virtual:
            yield dataset


def _frame_slice(space, image_shape):
    """Return a contiguous slice only when the mapping selects whole frames."""
    selection = space.get_select_type()
    if selection == h5py.h5s.SEL_ALL:
        shape = space.get_simple_extent_dims()
        return slice(0, shape[0]) if len(shape) == 3 and shape[1:] == image_shape else None
    if selection != h5py.h5s.SEL_HYPERSLABS:
        return None
    first, last = space.get_select_bounds()
    if (len(first) != 3 or first[1:] != (0, 0)
            or last[1:] != (image_shape[0] - 1, image_shape[1] - 1)):
        return None
    count = last[0] - first[0] + 1
    if space.get_select_npoints() != count * image_shape[0] * image_shape[1]:
        return None
    return slice(first[0], last[0] + 1)


def find_scan_headers(detector_files):
    """Find scan metadata via the virtual dataset's explicit file and frame map."""
    directories = {}
    for path in detector_files:
        if path.suffix.lower() == ".h5" and path.parent.name.lower() in LIMA_FOLDERS.values():
            path = path.resolve()
            directories.setdefault(path.parent.parent.parent, set()).add(path)

    matches = {}
    for directory, paths in directories.items():
        seen_entries = set()
        for scan_path in directory.glob("*.h5"):
            try:
                with h5py.File(scan_path, "r") as source:
                    for _, entry in _scan_entries(source):
                        entry_file = Path(entry.file.filename).resolve()
                        identity = (entry_file, entry.name)
                        if identity in seen_entries:
                            continue
                        seen_entries.add(identity)
                        fields = None
                        for virtual in _virtual_detectors(entry):
                            for mapping in virtual.virtual_sources():
                                path = (entry_file.parent / mapping.file_name).resolve()
                                if path not in paths:
                                    continue
                                scan_rows = _frame_slice(mapping.vspace, virtual.shape[1:])
                                raw_rows = _frame_slice(mapping.src_space, virtual.shape[1:])
                                if (scan_rows is None or raw_rows is None
                                        or scan_rows.stop - scan_rows.start != raw_rows.stop - raw_rows.start):
                                    continue
                                with h5py.File(path, "r") as raw:
                                    data = lima_dataset(raw)
                                    if raw.get(mapping.dset_name) != data or data.shape[1:] != virtual.shape[1:]:
                                        continue
                                if fields is None:
                                    fields = _scan_fields(entry, virtual.shape[0])
                                entry_label = f"{entry_file.name} {entry.name}"
                                matches.setdefault(path, []).append(ScanBlock(entry_label, raw_rows, scan_rows, fields))
            except OSError:
                # The companion is optional. Detached detector files still have Lima headers.
                continue
    return matches


def align_scan_headers(blocks, nframes):
    if not blocks or len({block.entry for block in blocks}) != 1:
        return {}
    covered = np.zeros(nframes, dtype=bool)
    for block in blocks:
        if block.detector_rows.stop > nframes or covered[block.detector_rows].any():
            return {}
        covered[block.detector_rows] = True

    fields = {}
    for key, value in blocks[0].fields.items():
        if isinstance(value, np.ndarray):
            aligned = np.full(nframes, None, dtype=object)
            for block in blocks:
                aligned[block.detector_rows] = value[block.scan_rows]
            fields[key] = aligned
        else:
            fields[key] = value
    return fields


def header_value(value, index):
    return value[index] if isinstance(value, np.ndarray) else value


def browser_headers(path):
    """Read detector and companion metadata, or browse a BLISS scan/index directly."""
    with h5py.File(path, "r") as source:
        if "/entry_0000/measurement/data" in source:
            nframes, fields = lima_header_fields(source)
            blocks = find_scan_headers([path]).get(path.resolve(), [])
            scan = align_scan_headers(blocks, nframes)
            label = f"{path.name} + {blocks[0].entry}" if scan else path.name
            return {label: {**fields, **scan}}

        views = {}
        for name, entry in _scan_entries(source):
            virtual = next(_virtual_detectors(entry), None)
            if virtual is not None:
                views[name] = _scan_fields(entry, virtual.shape[0])
        if not views:
            raise ValueError(f"{path.name}: no detector metadata or BLISS detector scan found.")
        return views

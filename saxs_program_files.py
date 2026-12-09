"""Program discovery, file ordering and range parsing shared by BUNDLE tools."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


LIMA_FOLDERS = {"SAXS": "p1m", "WAXS": "p300k"}


def natural_key(name: str):
    """Natural sorting helper: file2 before file10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def edf_files_in(program_dir: Path, kind: str) -> list[Path]:
    """Return sorted EDF files from <program_dir>/<kind>/*.edf."""
    d = program_dir / kind
    if not d.exists():
        return []
    return sorted(d.glob("*.edf"), key=lambda p: natural_key(p.name))


def detector_files_in(program_dir: Path, kind: str) -> list[Path]:
    """Find EDFs in SAXS/WAXS and Lima files in the corresponding detector folder."""
    lima_folder = program_dir / LIMA_FOLDERS[kind]
    h5_files = (path for path in lima_folder.glob("*.h5") if path.is_file())
    return edf_files_in(program_dir, kind) + sorted(h5_files, key=lambda p: natural_key(p.name))


def parse_float_range(text: str, field_name: str) -> Optional[Tuple[float, float]]:
    """
    Parse a generic 2-number range.
    Accepted examples:
        0.02, 2.5
        0.02 2.5
        0.02;2.5
        -90, 90
        -90 90

    Returns:
        (vmin, vmax) if provided
        None if blank
    """
    s = text.strip()
    if not s:
        return None
    parts = [x for x in re.split(r"[,\s;]+", s) if x]
    if len(parts) != 2:
        raise ValueError(f"Invalid {field_name} '{text}'. Use e.g. 0.02, 2.5 or -90, 90")
    vmin, vmax = float(parts[0]), float(parts[1])
    if vmax <= vmin:
        raise ValueError(f"For {field_name}, max must be > min")
    return (vmin, vmax)


# ============================================================
# Program discovery
# ============================================================

@dataclass
class ProgramEntry:
    program_name: str
    program_dir: Path
    rel_path: str
    has_saxs: bool
    has_waxs: bool


def discover_program_folders_recursive(root: Path, *, detector_aliases=None) -> list[ProgramEntry]:
    """
    Find folders that contain SAXS or WAXS subfolders, including supplied aliases.
    """
    root = root.resolve()
    aliases = detector_aliases or {}
    found: list[ProgramEntry] = []

    for current_dir, dirnames, _ in os.walk(root):
        d = Path(current_dir)
        names = {x.lower() for x in dirnames}
        has_saxs = "saxs" in names or aliases.get("SAXS") in names
        has_waxs = "waxs" in names or aliases.get("WAXS") in names

        if has_saxs or has_waxs:
            rel = str(d.relative_to(root)) if d != root else "."
            found.append(
                ProgramEntry(
                    program_name=d.name,
                    program_dir=d,
                    rel_path=rel,
                    has_saxs=has_saxs,
                    has_waxs=has_waxs,
                )
            )

    found.sort(key=lambda e: e.rel_path.lower())
    return found


def discover_program_folders_direct_children(sample_folder: Path, *, detector_aliases=None) -> list[ProgramEntry]:
    """Legacy mode: treat direct subfolders as program folders."""
    sample_folder = sample_folder.resolve()
    aliases = detector_aliases or {}
    found: list[ProgramEntry] = []
    if not sample_folder.exists():
        return found

    for p in sorted([x for x in sample_folder.iterdir() if x.is_dir()], key=lambda x: x.name.lower()):
        has_saxs = (p / "SAXS").exists() or ("SAXS" in aliases and (p / aliases["SAXS"]).is_dir())
        has_waxs = (p / "WAXS").exists() or ("WAXS" in aliases and (p / aliases["WAXS"]).is_dir())
        found.append(
            ProgramEntry(
                program_name=p.name,
                program_dir=p,
                rel_path=p.name,
                has_saxs=has_saxs,
                has_waxs=has_waxs,
            )
        )
    return found


# ============================================================
# Mask handling
# ============================================================

def find_program_mask(program_dir: Path, kind: str, program_name: str) -> Optional[Path]:
    """
    Auto-find per-program mask:
      mask_SAXS_<program>.edf
      mask_WAXS_<program>.edf

    Search order:
      1) <program_dir>/mask_<kind>_<program>.edf
      2) <program_dir>/<kind>/mask_<kind>_<program>.edf
      3) case-insensitive exact-name fallback
    """
    expected = f"mask_{kind}_{program_name}.edf"

    candidates = [
        program_dir / expected,
        program_dir / kind / expected,
    ]
    for c in candidates:
        if c.is_file():
            return c

    expected_low = expected.lower()
    for d in [program_dir, program_dir / kind]:
        if not d.exists():
            continue
        for p in d.glob("*.edf"):
            if p.name.lower() == expected_low and p.is_file():
                return p

    return None

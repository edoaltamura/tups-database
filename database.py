from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Iterable


@dataclass(slots=True)
class SystemFiles:
    """
    Files for a single system (e.g. 'H6_linear', 'H6_triangular', 'N2').

    Attributes
    ----------
    name : str
        System name (matches the directory name under gmin_minima / fci_overlaps).
    minima_dir : Path
        Directory with GMIN minima for this system.
    overlaps_dir : Optional[Path]
        Directory with FCI overlaps for this system (if present).
    fci_energy : Optional[Path]
        Path to fci_energy.txt, if present.
    nuclear_repulsion_energy : Optional[Path]
        Path to nuclear_repulsion_energy.txt, if present.
    minima : Dict[str, Path]
        Mapping stem -> file for all minima (excluding the *_energy.txt files).
        e.g. 'min_oo3_H6_linear_2_L2' -> Path(...)
    overlaps : Dict[str, Path]
        Mapping stem -> file for all overlaps.
        e.g. 'overlap_pp_oo3_H6_linear_2_L1' -> Path(...)
    """

    name: str
    minima_dir: Path
    overlaps_dir: Optional[Path] = None

    fci_energy: Optional[Path] = None
    nuclear_repulsion_energy: Optional[Path] = None

    minima: Dict[str, Path] = field(default_factory=dict)
    overlaps: Dict[str, Path] = field(default_factory=dict)

    @classmethod
    def from_roots(
        cls,
        name: str,
        gmin_root: Path,
        overlaps_root: Optional[Path] = None,
    ) -> "SystemFiles":
        """Build a SystemFiles for a given system name by scanning the filesystem."""
        minima_dir = gmin_root / name
        if not minima_dir.is_dir():
            raise FileNotFoundError(f"Minima directory not found for system {name!r}: {minima_dir}")

        overlaps_dir: Optional[Path] = None
        if overlaps_root is not None:
            candidate = overlaps_root / name
            if candidate.is_dir():
                overlaps_dir = candidate

        fci_energy = minima_dir / "fci_energy.txt"
        if not fci_energy.is_file():
            fci_energy = None

        nre = minima_dir / "nuclear_repulsion_energy.txt"
        if not nre.is_file():
            nre = None

        minima_files: Dict[str, Path] = {}
        for p in minima_dir.iterdir():
            if not p.is_file():
                continue
            if p.name in {"fci_energy.txt", "nuclear_repulsion_energy.txt"}:
                continue
            minima_files[p.stem] = p

        overlap_files: Dict[str, Path] = {}
        if overlaps_dir is not None:
            for p in overlaps_dir.iterdir():
                if p.is_file():
                    overlap_files[p.stem] = p

        return cls(
            name=name,
            minima_dir=minima_dir,
            overlaps_dir=overlaps_dir,
            fci_energy=fci_energy,
            nuclear_repulsion_energy=nre,
            minima=minima_files,
            overlaps=overlap_files,
        )

    # Convenience helpers (optional but nice to have)

    def iter_minima(self, prefix: str | None = None) -> Iterable[Path]:
        """Iterate over minima, optionally filtered by stem prefix."""
        for stem, path in self.minima.items():
            if prefix is None or stem.startswith(prefix):
                yield path

    def iter_overlaps(self, prefix: str | None = None) -> Iterable[Path]:
        """Iterate over overlaps, optionally filtered by stem prefix."""
        for stem, path in self.overlaps.items():
            if prefix is None or stem.startswith(prefix):
                yield path

    def minima_by_stem(self, stem: str) -> Path:
        """Get a minima file by its stem."""
        return self.minima[stem]

    def overlap_by_stem(self, stem: str) -> Path:
        """Get an overlap file by its stem."""
        return self.overlaps[stem]


@dataclass(slots=True)
class TupsDatabase:
    """
    Index for the whole tups-database tree.

    Construct once, then use attribute/lookup access for speed.
    """

    root: Path
    gmin_minima_root: Path
    fci_overlaps_root: Path

    systems: Dict[str, SystemFiles] = field(default_factory=dict)

    @classmethod
    def discover(cls, root: Path | str = ".") -> "TupsDatabase":
        """
        Discover all systems under gmin_minima and fci_overlaps starting from `root`.

        Parameters
        ----------
        root : Path or str
            Root directory containing `gmin_minima` and `fci_overlaps`.
            For your case: the repo root (`tups-database`).
        """
        root = Path(root).resolve()
        gmin_root = root / "gmin_minima"
        overlaps_root = root / "fci_overlaps"

        if not gmin_root.is_dir():
            raise FileNotFoundError(f"gmin_minima directory not found under {root}")

        systems: Dict[str, SystemFiles] = {}
        # Systems are the subdirectories of gmin_minima (H6_linear, H6_triangular, N2, ...)
        for sub in gmin_root.iterdir():
            if not sub.is_dir():
                continue
            name = sub.name
            systems[name] = SystemFiles.from_roots(
                name=name,
                gmin_root=gmin_root,
                overlaps_root=overlaps_root if overlaps_root.is_dir() else None,
            )

        return cls(
            root=root,
            gmin_minima_root=gmin_root,
            fci_overlaps_root=overlaps_root,
            systems=systems,
        )

    def __getitem__(self, system: str) -> SystemFiles:
        """Shortcut: db['H6_linear'] -> SystemFiles for that system."""
        return self.systems[system]

    # Optional very direct properties if you like dot access:
    @property
    def H6_linear(self) -> SystemFiles:
        return self.systems["H6_linear"]

    @property
    def H6_triangular(self) -> SystemFiles:
        return self.systems["H6_triangular"]

    @property
    def N2(self) -> SystemFiles:
        return self.systems["N2"]


# from pathlib import Path
#
# db = TupsDatabase.discover(Path("."))
#
# # Get H6_linear system
# sys_lin = db["H6_linear"]        # or db.H6_linear
#
# # Paths to FCI and NRE
# print(sys_lin.fci_energy)
# print(sys_lin.nuclear_repulsion_energy)
#
# # Get a specific minima file by stem
# min_path = sys_lin.minima_by_stem("min_oo3_H6_linear_2_L2")
# print(min_path.read_text())
#
# # Iterate over all pp_oo3 minima for H6_linear
# for path in sys_lin.iter_minima(prefix="min_pp_oo3_"):
#     print("pp_oo3 minima:", path)
#
# # Iterate over all overlaps for H6_triangular
# for path in db.H6_triangular.iter_overlaps():
#     print("triangular overlap:", path)

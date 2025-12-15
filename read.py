import pandas as pd
from pathlib import Path
import warnings


def read_overlaps(filename):
    text = Path(filename).read_text().strip()

    if not text:
        return pd.Series([], dtype=float)

    # Split by comma, strip whitespace, filter empty strings
    parts = [p.strip() for p in text.split(",") if p.strip()]

    floats = [float(p) for p in parts]
    return pd.Series(floats)


def read_minima_energies(filename):
    path = Path(filename)

    # Check empty file
    if path.stat().st_size == 0:
        warnings.warn(f"{filename}: file is empty.", RuntimeWarning)
        return pd.Series([], dtype=float)

    try:
        df = pd.read_csv(
            filename,
            sep=r"\s+",
            header=None,
            usecols=[0],
        )
    except pd.errors.EmptyDataError:
        # handles files that contain only whitespace
        warnings.warn(f"{filename}: file contains no readable data.", RuntimeWarning)
        return pd.Series([], dtype=float)

    # df is a 1-column DataFrame; convert safely to Series
    s = df.iloc[:, 0]

    # Ensure dtype is float (optional but usually intended for numeric files)
    s = s.astype(float)

    return s


def read_metadata(directory, filename):
    path = Path(directory) / filename
    text = path.read_text().strip()

    if not text:
        return pd.Series([], dtype=float)

    # Split by comma, strip whitespace, filter empty strings
    parts = [p.strip() for p in text.split(",") if p.strip()]

    floats = [float(p) for p in parts]

    if len(floats) > 1:
        raise RuntimeError(f"Expected only one float, found {len(floats)} in {path}")

    return floats[0]


def read_nr_energy(directory):
    return read_metadata(directory, "nuclear_repulsion_energy.txt")


def read_fci_energy(directory):
    return read_metadata(directory, "fci_energy.txt")


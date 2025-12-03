import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Iterable, Tuple

# ---------- User settings / constants ----------
OUTPUT_PDF = "renders/histograms_abs_energy.pdf"
PLOT_STYLE = "tups.mplstyle"

NRE_H6_LINEAR = 2.301920867502001
NRE_H6_TRIANGULAR = 3.236461265089468
FCI_LINEAR_H6 = -2.847192133956
FCI_TRIANGULAR_H6 = -2.830755972481

# File patterns
LINEAR_DIR = "gmin_minima/H6_linear"
TRIANGULAR_DIR = "gmin_minima/H6_triangular"


# ------------------------------------------------


def apply_style(style: str) -> None:
    """Apply a Matplotlib style if available (non-fatal if missing)."""
    try:
        plt.style.use(style)
    except OSError:
        # Style file not found—fallback silently to default.
        pass


def load_series(
        base_dir: str,
        prefix: str,
        L_values: Iterable[int],
        ucc_filename: str,
        nre_shift: float,
) -> Dict[str, np.ndarray]:
    """
    Load multiple 1D datasets (per L plus a UCC series) from text files and shift by NRE.

    Returns a dict mapping legend labels to 1D numpy arrays.
    """
    series: Dict[str, dict | np.ndarray] = {}

    tups_prefixes: Dict[str, str] = {
        "tUPS": "min_H6",
        "tUPS-oo3": "min_oo3_H6",
        "tUPS-oo3-pp": "min_pp_oo3_H6",
    }

    for variant_label, variant_prefix in tups_prefixes.items():
        series[variant_label]: Dict[str, np.ndarray] = {}

        # L=1..N
        for L in L_values:
            path = Path(base_dir) / f"{variant_prefix}_{prefix}_2_L{L}"
            arr = np.genfromtxt(path.as_posix()).T[0] + nre_shift
            arr = np.ravel(arr)
            series[variant_label][fr"$L={L}$"] = arr

    # UCC
    ucc_path = Path(base_dir) / f"{ucc_filename}"
    ucc = np.genfromtxt(ucc_path.as_posix()).T[0] + nre_shift
    series["UCCSD"] = np.ravel(ucc)

    return series


def make_bins(fci_value: float, upper: float = -2.8, n: int = 100) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Create linearly spaced bins from FCI to an upper bound.
    Returns (bin_edges, bin_centers, dE).
    """
    bins = np.linspace(fci_value, upper, n)
    centers = 0.5 * (bins[1:] + bins[:-1])
    dE = abs(bins[1] - bins[0])
    return bins, centers, dE


def histogram_density(data: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """
    Return a histogram normalized as frequency per unit energy: counts / dE / N.
    """
    counts, _ = np.histogram(data, bins=bins)
    dE = abs(bins[1] - bins[0])
    N = len(data) if len(data) > 0 else 1
    return counts / dE / N


def build_figure(figsize=(3.321 * 2, 3.0 * 3)) -> Tuple[plt.Figure, np.ndarray]:
    """Create the 2x2 grid figure and return (fig, axes)."""
    fig, axes = plt.subplots(
        3, 2,
        figsize=figsize,
        sharex=False,
        sharey=False,
        constrained_layout=True
    )

    axes[0, 0].set_title(r"Linear H$_6$")
    axes[0, 1].set_title(r"Triangular H$_6$")
    axes[2, 0].set_xlabel("Energy [Ha]")
    axes[2, 1].set_xlabel("Energy [Ha]")

    for i in range(3):
        ax = axes[i, 0]
        ax.set_yscale("log")
        ax.set_ylabel("Frequency $/ dE$")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.axvline(FCI_LINEAR_H6, color="k", lw=2, label="FCI", zorder=1)

        ax = axes[i, 1]
        ax.set_yscale("log")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.axvline(FCI_TRIANGULAR_H6, color="k", lw=2, label="FCI", zorder=1)

    return fig, axes


def make_plots(fig: plt.Figure, axes: np.ndarray) -> None:
    """
    Fill the 2x2 grid. Only the top row is used here, matching the original example.
    Extend to axes[1, *] as needed.
    """
    LINEAR_PREFIX = "linear"

    # --- left: H6 linear ---
    bins, centers, _ = make_bins(FCI_LINEAR_H6, upper=-2.4, n=100)
    linear_series = load_series(
        base_dir=LINEAR_DIR,
        prefix=LINEAR_PREFIX,
        L_values=range(1, 7),
        ucc_filename="min_H6_linear_ucc_2",
        nre_shift=NRE_H6_LINEAR,
    )

    ax = axes[0, 0]

    for label, arr in linear_series["tUPS"].items():
        dens = histogram_density(arr, bins)
        ax.step(centers, dens, where="mid", label=label, zorder=1)

    arr = linear_series["UCCSD"]
    dens = histogram_density(arr, bins)
    # ax.step(centers, dens, where="mid", label=label)
    ax.fill_between(centers, np.zeros_like(dens), dens, step='post', facecolor="grey", zorder=0, label="UCCSD")

    ax = axes[1, 0]

    for label, arr in linear_series["tUPS-oo3"].items():
        dens = histogram_density(arr, bins)
        ax.step(centers, dens, where="mid", label=label, zorder=1)

    arr = linear_series["UCCSD"]
    dens = histogram_density(arr, bins)
    # ax.step(centers, dens, where="mid", label=label)
    ax.fill_between(centers, np.zeros_like(dens), dens, step='post', facecolor="grey", zorder=0, label="UCCSD")

    ax = axes[2, 0]

    for label, arr in linear_series["tUPS-oo3-pp"].items():
        dens = histogram_density(arr, bins)
        ax.step(centers, dens, where="mid", label=label, zorder=1)

    arr = linear_series["UCCSD"]
    dens = histogram_density(arr, bins)
    # ax.step(centers, dens, where="mid", label=label)
    ax.fill_between(centers, np.zeros_like(dens), dens, step='post', facecolor="grey", zorder=0, label="UCCSD")

    TRIANGULAR_PREFIX = "triangular"
    # --- left: H6 triangular ---
    bins, centers, _ = make_bins(FCI_TRIANGULAR_H6, upper=-2.4, n=100)
    triangular_series = load_series(
        base_dir=TRIANGULAR_DIR,
        prefix=TRIANGULAR_PREFIX,
        L_values=range(1, 7),
        ucc_filename="min_H6_triangular_ucc_2",
        nre_shift=NRE_H6_TRIANGULAR,
    )

    ax = axes[0, 1]

    for label, arr in triangular_series["tUPS"].items():
        dens = histogram_density(arr, bins)
        ax.step(centers, dens, where="mid", label=label, zorder=1)

    arr = triangular_series["UCCSD"]
    dens = histogram_density(arr, bins)
    # ax.step(centers, dens, where="mid", label=label)
    ax.fill_between(centers, np.zeros_like(dens), dens, step='post', facecolor="grey", zorder=0, label="UCCSD")

    ax = axes[1, 1]

    for label, arr in triangular_series["tUPS-oo3"].items():
        dens = histogram_density(arr, bins)
        ax.step(centers, dens, where="mid", label=label, zorder=1)

    arr = triangular_series["UCCSD"]
    dens = histogram_density(arr, bins)
    # ax.step(centers, dens, where="mid", label=label)
    ax.fill_between(centers, np.zeros_like(dens), dens, step='post', facecolor="grey", zorder=0, label="UCCSD")

    ax = axes[2, 1]

    for label, arr in triangular_series["tUPS-oo3-pp"].items():
        dens = histogram_density(arr, bins)
        ax.step(centers, dens, where="mid", label=label, zorder=1)

    arr = triangular_series["UCCSD"]
    dens = histogram_density(arr, bins)
    # ax.step(centers, dens, where="mid", label=label)
    ax.fill_between(centers, np.zeros_like(dens), dens, step='post', facecolor="grey", zorder=0, label="UCCSD")

    for i, tups_variant in enumerate(["tUPS",
                                      "tUPS-oo3",
                                      "tUPS-oo3-pp"]):
        axes[i, 0].legend(title=tups_variant, ncol=3, loc="upper center")
        axes[i, 1].legend(title=tups_variant, ncol=3, loc="upper center")


def save_figure(path: str | Path, fig: plt.Figure) -> Path:
    """Save the figure as a PDF and return the absolute path."""
    path = Path(path)
    fig.savefig(path.with_suffix(".pdf"))
    return path.resolve()


def main(show: bool = True, save: bool = False, output_pdf: str = OUTPUT_PDF) -> None:
    apply_style(PLOT_STYLE)
    fig, axes = build_figure()
    make_plots(fig, axes)

    if save:
        out = save_figure(output_pdf, fig)
        print(f"Saved: {out}")

    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    # Adjust flags as needed
    main(show=True, save=True)

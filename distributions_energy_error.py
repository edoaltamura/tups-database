import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
from pathlib import Path

from database import TupsDatabase
from read import read_minima_energies, read_fci_energy, read_nr_energy

# ---------- User settings / constants ----------
OUTPUT_PDF = "renders/histograms_energy_error.pdf"
plt.style.use("tups.mplstyle")
db = TupsDatabase.discover(Path("."))

pe1 = [mpe.Stroke(linewidth=2, foreground='white'),
       mpe.Stroke(foreground='grey', alpha=1),
       mpe.Normal()]


def get_data(min_path):
    minima = read_minima_energies(min_path)
    fci_energy = read_fci_energy(min_path.parent)
    nre_shift = read_nr_energy(min_path.parent)
    minima = minima.to_numpy() + nre_shift
    delta_e = np.ravel(minima - fci_energy) / np.abs(fci_energy)
    return delta_e


def bin_data(delta_es, min=1.e-7, max=0.2, nbins=80):
    bins = np.logspace(np.log10(min), np.log10(max), nbins)

    # Geometric centers work nicely with log-spacing
    centers = np.sqrt(bins[:-1] * bins[1:])
    widths = np.abs(np.log10(bins[:-1] / bins[1:]))

    if delta_es.size == 0:
        return centers, np.zeros(len(bins) - 1)  # all zero

    counts, _ = np.histogram(delta_es, bins=bins)
    N = delta_es.size
    density = counts / (widths * N)

    return centers, density


def plot_data(ax, x, y, l, ucc=False):
    if ucc:
        ax.step(x, y, where="mid", label="UCCSD", color='k', zorder=8 - l, alpha=1, lw=1.2, path_effects=pe1)[0]
        ax.fill_between(x, np.zeros_like(y), y,
                        facecolor='grey', step="mid", alpha=0.85, zorder=8 - l)
        ax.scatter([np.min(x[y > 0])], [30], marker="v", fc='k', ec='none')

    else:
        line = ax.step(x, y, where="mid", label=fr"$L={l}$", zorder=8 - l, alpha=0.9, lw=1.2, path_effects=pe1)[0]
        ax.fill_between(x, np.zeros_like(y), y,
                        facecolor=line.get_color(), step="mid", alpha=0.2, zorder=8 - l)
        ax.scatter([np.min(x[y > 0])], [30], marker="v", fc=line.get_color(), ec='none')
    return


fig, axes = plt.subplots(
    3, 2,
    figsize=(3.321 * 2 * 0.7, 3.0 * 3 * 0.7),
    sharex='col',
    sharey=True,
    constrained_layout=True
)

# Titles (top row)
axes[0, 0].set_title("Linear H$_6$")
axes[0, 1].set_title("Triangular H$_6$")

axes[2, 0].set_xlabel(r"$\delta E = E\,/\, E_{\mathrm{FCI}} - 1$")
axes[2, 1].set_xlabel(r"$\delta E = E\,/\, E_{\mathrm{FCI}} - 1$")

# Initialise data handles
sys_lin = db.H6_linear
sys_tri = db.H6_triangular

configs = ["", "oo3_", "pp_oo3_"]

for i, config in enumerate(configs):
    ax = axes[i, 0]
    for l in range(1, 7):
        min_path = sys_lin.minima_by_stem(f"min_{config}H6_linear_2_L{l}")
        raw = get_data(min_path)
        x, y = bin_data(raw, min=1.e-7)
        plot_data(ax, x, y, l)

    min_path = min_path.parent / "min_H6_linear_ucc_2"
    raw = get_data(min_path)
    x, y = bin_data(raw, min=1.e-7)
    plot_data(ax, x, y, l=0, ucc=True)
    ax.set_xlim(8.e-8, 0.25)

for i, config in enumerate(configs):
    ax = axes[i, 1]
    for l in range(1, 7):
        min_path = sys_tri.minima_by_stem(f"min_{config}H6_triangular_2_L{l}")
        raw = get_data(min_path)
        x, y = bin_data(raw, min=1.e-5)
        plot_data(ax, x, y, l)

    min_path = min_path.parent / "min_H6_triangular_ucc_2"
    raw = get_data(min_path)
    x, y = bin_data(raw, min=1.e-7)
    plot_data(ax, x, y, l=0, ucc=True)
    ax.set_xlim(8.e-6, 0.25)

# Legends
for i, config in enumerate(configs):
    axes[i, 0].set_ylabel(r"Frequency / $\delta \log_{10}E_{\rm binwidth}$")

    for j in range(2):
        ax = axes[i, j]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, linestyle=":", alpha=0.4)

        if i == 0:
            ax.legend(
                ncol=1,
                loc="center left",
                fontsize="small",
                title_fontsize="medium",
            )

        ax.text(0.1, 0.90, f"tUPS_{config}".rstrip('_'),
                horizontalalignment='left',
                verticalalignment='top',
                fontsize="medium",
                transform=ax.transAxes)

path = Path(OUTPUT_PDF)
fig.savefig(path.with_suffix(".pdf"))
plt.show()

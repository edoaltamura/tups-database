import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from database import TupsDatabase
from read import read_overlaps, read_minima_energies, read_fci_energy, read_nr_energy

# ---------- User settings / constants ----------
OUTPUT_PDF = "renders/overlaps_energy_error.pdf"
plt.style.use("tups.mplstyle")
db = TupsDatabase.discover(Path("."))


def get_data(min_path, overlap_path):
    minima = read_minima_energies(min_path)
    fci_energy = read_fci_energy(min_path.parent)
    nre_shift = read_nr_energy(min_path.parent)
    minima = minima.to_numpy() + nre_shift
    delta_e = np.ravel(minima - fci_energy) / np.abs(fci_energy)

    overlaps = read_overlaps(overlap_path)
    overlaps_inv = 1 - overlaps.to_numpy()

    return delta_e, overlaps_inv


def plot_data(ax, x, y, l):
    try:
        line = ax.plot(x, y, marker=',', ls='none', alpha=0.3)[0]

        if len(y) > 3:
            sortkey = np.argsort(x)
            ax.scatter(x[sortkey][-3:], y[sortkey][-3:], marker=".", fc="none", ec=line.get_color())
            ax.scatter(x[sortkey][:3], y[sortkey][:3], marker=".", ec="none", fc=line.get_color(), label=fr"$L={l}$")
            print(f"\tWorst 3 overlaps:", 1 - y[sortkey][-3:])
            print(f"\tBest 3 overlaps:", 1 - y[sortkey][:3])
        else:
            print(f"\tUnsorted overlaps:", 1 - y)
    except:
        print(f"\tERROR shapes:", x.shape, y.shape)
        pass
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

configs_min = ["", "oo3_", "pp_oo3_"]
configs_overlap = ["standard_", "oo3_", "pp-oo3_"]

for i, (config_min, config_overlap) in enumerate(zip(configs_min, configs_overlap)):
    ax = axes[i, 0]
    for l in range(6, 0, -1):
        min_path = sys_lin.minima_by_stem(f"min_{config_min}H6_linear_2_L{l}")
        overlap_path = sys_lin.overlap_by_stem(f"overlap_{config_overlap}H6_linear_L{l}_State_0")
        x, y = get_data(min_path, overlap_path)
        plot_data(ax, x, y, l)

    ax = axes[i, 1]
    for l in range(6, 0, -1):
        min_path = sys_tri.minima_by_stem(f"min_{config_min}H6_triangular_2_L{l}")
        overlap_path = sys_tri.overlap_by_stem(f"overlap_{config_overlap}H6_triangular_L{l}_State_0")
        x, y = get_data(min_path, overlap_path)
        plot_data(ax, x, y, l)

# Legends
for i, config in enumerate(configs_overlap):
    axes[i, 0].set_ylabel(r"$1 - \langle \Psi\,|\, \Psi_{\mathrm{FCI}} \rangle$")

    for j in range(2):
        ax = axes[i, j]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, linestyle=":", alpha=0.4)

        ax.legend(
            ncol=2,
            loc="lower right",
            fontsize="small",
            title_fontsize="medium",
        )

        ax.text(0.1, 0.90, f"tUPS_{config}".rstrip('_'),
                horizontalalignment='left',
                verticalalignment='top',
                fontsize="medium",
                transform=ax.transAxes)

        ax.text(1e-3, 1e-4, r"$\propto \delta E$",
                horizontalalignment='left',
                verticalalignment='top',
                fontsize="medium")

        ax.plot([1e-4, 1e-2], [1e-5, 1e-3], color="lightgrey", ls='-', lw=2)

path = Path(OUTPUT_PDF)
fig.savefig(path.with_suffix(".png"), dpi=200)
plt.show()

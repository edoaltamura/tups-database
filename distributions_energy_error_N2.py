import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
from pathlib import Path

from database import TupsDatabase
from read import read_minima_energies, read_fci_energy, read_nr_energy

# ---------- User settings / constants ----------
OUTPUT_PDF = "renders/histograms_energy_error_N2.pdf"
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


def plot_data(ax, x, y, label, ucc=False, zorder=0):
    if ucc:
        ax.step(x, y, where="mid", label="UCCSD", color='k', zorder=zorder, alpha=1, lw=1.2, path_effects=pe1)[0]
        ax.fill_between(x, np.zeros_like(y), y,
                        facecolor='grey', step="mid", alpha=0.85, zorder=zorder)
        ax.scatter([np.min(x[y > 0])], [30], marker="v", fc='k', ec='none')

    else:
        line = ax.step(x, y, where="mid", label=label, zorder=zorder, alpha=0.9, lw=1.2, path_effects=pe1)[0]
        ax.fill_between(x, np.zeros_like(y), y,
                        facecolor=line.get_color(), step="mid", alpha=0.2, zorder=zorder)
        ax.scatter([np.min(x[y > 0])], [30], marker="v", fc=line.get_color(), ec='none')
    return


fig, ax = plt.subplots(constrained_layout=True)

# Titles (top row)
ax.set_title("N$_2$ 1.1 A - Check FCI and NE energies!")
ax.set_xlabel(r"$\delta E = E\,/\, E_{\mathrm{FCI}} - 1$")

# Initialise data handles
sys_n2 = db.N2
# gmin_minima/N2/min_ucc_N2_1_1
# gmin_minima/N2/min_pp_oo4_N2_1_1_L1
# gmin_minima/N2/min_pp_oo4_N2_1_1_L2
# gmin_minima/N2/min_pp_oo4_N2_1_1_L3
# gmin_minima/N2/min_pp_oo5_N2_1_1_L1
# gmin_minima/N2/min_pp_oo6_N2_1_1_L1

for l in range(1, 4):
    min_path = sys_n2.minima_by_stem(f"min_pp_oo4_N2_1_1_L{l}")
    raw = get_data(min_path)
    raw = raw - np.min(raw)
    x, y = bin_data(raw, min=1.e-7)
    plot_data(ax, x, y, label=f"pp_oo4_L{l}", zorder=l)

for oo in range(5, 7):
    min_path = sys_n2.minima_by_stem(f"min_pp_oo{oo}_N2_1_1_L1")
    raw = get_data(min_path)
    raw = raw - np.min(raw)
    x, y = bin_data(raw, min=1.e-7)
    plot_data(ax, x, y,label=f"pp_oo{oo}_L1", zorder=oo+10)

min_path = min_path.parent / "min_ucc_N2_1_1"
raw = get_data(min_path)
raw = raw - np.min(raw)
x, y = bin_data(raw, min=1.e-7)
plot_data(ax, x, y, label=None, ucc=True, zorder=20)
ax.set_xlim(8.e-8, 0.25)

# Legends
ax.set_ylabel(r"Frequency / $\delta \log_{10}E_{\rm binwidth}$")
ax.set_xscale("log")
ax.set_yscale("log")
ax.grid(True, linestyle=":", alpha=0.4)

ax.legend(
    ncol=1,
    loc="center left",
    fontsize="small",
    title_fontsize="medium",
)

path = Path(OUTPUT_PDF)
fig.savefig(path.with_suffix(".pdf"))
plt.show()
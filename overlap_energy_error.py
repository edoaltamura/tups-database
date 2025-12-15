import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
from pathlib import Path
from typing import Dict, Iterable, Tuple

# ---------- User settings / constants ----------
OUTPUT_PDF = "renders/overlaps_energy_error.pdf"
PLOT_STYLE = "tups.mplstyle"

# Nuclear repulsion energies (for shifting)
NRE_H6_LINEAR = 2.301920867502001
NRE_H6_TRIANGULAR = 3.236461265089468

# FCI reference energies
FCI_LINEAR_H6 = -2.847192133956
FCI_TRIANGULAR_H6 = -2.830755972481

# Directories
LINEAR_DIR = "gmin_minima/H6_linear"
TRIANGULAR_DIR = "gmin_minima/H6_triangular"
LINEAR_OVERLAP_DIR = "fci_overlaps/H6_linear"
TRIANGULAR_OVERLAP_DIR = "fci_overlaps/H6_triangular"



class EnergyErrorHistogramGrid:
    """
    Plot histograms of energy errors ΔE = E - E_FCI for different tUPS variants and geometries.
    X-axis: log-scale in ΔE (Ha).
    Y-axis: frequency / dE (normalized).
    """

    def __init__(self, plot_style: str | None = PLOT_STYLE):
        self.tups_variants: Dict[str, str] = {
            "tUPS": "min_H6",
            "tUPS-oo3": "min_oo3_H6",
            "tUPS-oo3-pp": "min_pp_oo3_H6",
        }

        # Geometry-specific settings
        self.geometries = {
            "linear": {
                "title": r"Linear H$_6$",
                "base_dir": LINEAR_DIR,
                "fci_overlap_dir": LINEAR_OVERLAP_DIR,
                "prefix": "linear",
                "nre_shift": NRE_H6_LINEAR,
                "fci": FCI_LINEAR_H6,
                "ucc_filename": "min_H6_linear_ucc_2",
                "delta_min": 1e-7,
                "delta_max": 0.2,
                "n_bins": 80,
            },
            "triangular": {
                "title": r"Triangular H$_6$",
                "base_dir": TRIANGULAR_DIR,
                "fci_overlap_dir": TRIANGULAR_OVERLAP_DIR,
                "prefix": "triangular",
                "nre_shift": NRE_H6_TRIANGULAR,
                "fci": FCI_TRIANGULAR_H6,
                "ucc_filename": "min_H6_triangular_ucc_2",
                "delta_min": 1e-5,
                "delta_max": 0.2,
                "n_bins": 80,
            },
        }

        self._apply_style(plot_style)

    # ---------- Styling ----------

    @staticmethod
    def _apply_style(style: str | None) -> None:
        """Apply a Matplotlib style if available (non-fatal if missing)."""
        if style is None:
            return
        try:
            plt.style.use(style)
        except OSError:
            # Style file not found—fallback silently to default.
            pass

    # ---------- Data loading & preprocessing ----------

    def _load_series(
            self,
            base_dir: str,
            overlap_dir: str,
            prefix: str,
            L_values: Iterable[int],
            ucc_filename: str,
            nre_shift: float,
            fci_value: float,
    ) -> Dict[str, Dict[str, np.ndarray] | np.ndarray]:
        """
        Load multiple 1D datasets (per L plus a UCC series) from text files,
        shift by NRE, and convert to energy errors ΔE = E - E_FCI.

        Returns a dict:
            {
              "tUPS": { "L=1": ΔE array, ... },
              "tUPS-oo3": { ... },
              "tUPS-oo3-pp": { ... },
              "UCCSD": ΔE array
            }
        """
        series: Dict[str, Dict[str, np.ndarray] | np.ndarray] = {}

        for variant_label, variant_prefix in self.tups_variants.items():
            series[variant_label] = {}
            for L in L_values:
                path = Path(base_dir) / f"{variant_prefix}_{prefix}_2_L{L}"
                energies = np.genfromtxt(path.as_posix()).T[0] + nre_shift
                delta_e = np.ravel(energies - fci_value) / np.abs(fci_value)

                path = Path(overlap_dir) / f"{variant_prefix}_{prefix}_2_L{L}".replace("min", "overlap")
                overlap = np.genfromtxt(path.as_posix(), delimiter=',')
                series[variant_label][fr"$L={L}$"] = (delta_e, 1. - overlap)

                if delta_e.shape != overlap.shape:
                    print("!!!", path, delta_e.shape, overlap.shape)

        return series

    # ---------- Figure creation & plotting ----------

    @staticmethod
    def _build_figure(figsize=(3.321 * 2 * 0.7, 3.0 * 3 * 0.7)) -> Tuple[plt.Figure, np.ndarray]:
        """Create the 3x2 grid figure and return (fig, axes)."""
        fig, axes = plt.subplots(
            3, 2,
            figsize=figsize,
            sharex='col',
            sharey=True,
            constrained_layout=True
        )
        return fig, axes

    def _setup_axes(self, axes: np.ndarray) -> None:
        """Configure titles, labels, scales, and grid on the axes."""
        # Titles (top row)
        axes[0, 0].set_title(self.geometries["linear"]["title"])
        axes[0, 1].set_title(self.geometries["triangular"]["title"])

        # X-labels only on bottom row
        axes[2, 0].set_xlabel(r"$\delta E = E\,/\, E_{\mathrm{FCI}} - 1$")
        axes[2, 1].set_xlabel(r"$\delta E = E\,/\, E_{\mathrm{FCI}} - 1$")

        # Y-labels for each row (left column)
        for i, variant_label in enumerate(self.tups_variants.keys()):
            axes[i, 0].set_ylabel(r"$1 - \langle \Psi\,|\, \Psi_{\mathrm{FCI}} \rangle$")


        # Log scales and grid
        for i in range(3):
            for j in range(2):
                ax = axes[i, j]
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.grid(True, linestyle=":", alpha=0.4)

    def _plot_geometry_column(
            self,
            axes: np.ndarray,
            col_index: int,
            geom_key: str,
            L_values: Iterable[int],
            bins: np.ndarray,
    ) -> np.ndarray:
        """
        Plot all tUPS variants and UCCSD for a given geometry in one column.

        Returns the UCCSD ΔE array for that geometry (used for stats annotations).
        """
        geom = self.geometries[geom_key]
        series = self._load_series(
            base_dir=geom["base_dir"],
            overlap_dir=geom["fci_overlap_dir"],
            prefix=geom["prefix"],
            L_values=L_values,
            ucc_filename=geom["ucc_filename"],
            nre_shift=geom["nre_shift"],
            fci_value=geom["fci"],
        )

        pe1 = [mpe.Stroke(linewidth=2, foreground='white'),
               mpe.Stroke(foreground='grey', alpha=1),
               mpe.Normal()]

        # Plot tUPS variants row-wise
        variant_order = list(self.tups_variants.keys())
        for row_idx, variant_label in enumerate(variant_order):
            ax = axes[row_idx, col_index]
            tups_dict: Dict[str, np.ndarray] = series[variant_label]  # type: ignore[assignment]
            i = 0
            for L_label, (x, y) in tups_dict.items():
                try:
                    line = ax.plot(x, y, marker=',', ls='none')[0]
                    if len(y) > 3:
                        sortkey = np.argsort(y)
                        ax.scatter(x[sortkey][-3:], y[sortkey][-3:], marker=".", fc="none", ec=line.get_color())
                        ax.scatter(x[sortkey][:3], y[sortkey][:3], marker=".", ec="none", fc=line.get_color(), label=L_label)
                        print(L_label, variant_label, geom_key)
                        print(f"\tWorst 3 overlaps:", 1 - y[sortkey][-3:])
                        print(f"\tBest 3 overlaps:", 1 - y[sortkey][:3])
                    else:
                        print(L_label, variant_label, geom_key)
                        print(f"\tUnsorted overlaps:", 1 - y)
                except:
                    pass
                i += 1

        # Legends
        for row_idx, variant_label in enumerate(variant_order):

            # if row_idx == 0:
            axes[row_idx, col_index].legend(
                ncol=2,
                loc="lower right",
                fontsize="small",
                title_fontsize="medium",
            )

            axes[row_idx, col_index].text(0.1, 0.90, variant_label,
                                          horizontalalignment='left',
                                          verticalalignment='top',
                                          fontsize="medium",
                                          transform=axes[row_idx, col_index].transAxes)

            # axes[row_idx, col_index].set_ylim(None, 1e2)

        return


    # ---------- Public API ----------

    def create_figure(self) -> Tuple[plt.Figure, np.ndarray]:
        """Build and populate the figure, returning (fig, axes)."""
        fig, axes = self._build_figure()
        self._setup_axes(axes)

        # Left column: linear
        bins = np.logspace(
            np.log10(self.geometries["linear"]["delta_min"]),
            np.log10(self.geometries["linear"]["delta_max"]),
            self.geometries["linear"]["n_bins"]
        )
        L_values = range(1, 7)
        self._plot_geometry_column(
            axes=axes,
            col_index=0,
            geom_key="linear",
            L_values=L_values,
            bins=bins,
        )

        # Right column: triangular

        bins = np.logspace(
            np.log10(self.geometries["triangular"]["delta_min"]),
            np.log10(self.geometries["triangular"]["delta_max"]),
            self.geometries["triangular"]["n_bins"]
        )
        ucc_triangular = self._plot_geometry_column(
            axes=axes,
            col_index=1,
            geom_key="triangular",
            L_values=L_values,
            bins=bins,
        )


        return fig, axes

    @staticmethod
    def save_figure(path: str | Path, fig: plt.Figure) -> Path:
        """Save the figure as a PDF and return the absolute path."""
        path = Path(path)
        fig.savefig(path.with_suffix(".pdf"))
        return path.resolve()

    def run(self, show: bool = True, save: bool = False, output_pdf: str = OUTPUT_PDF) -> None:
        fig, axes = self.create_figure()

        if save:
            out = self.save_figure(output_pdf, fig)
            print(f"Saved: {out}")

        if show:
            plt.show()
        else:
            plt.close(fig)


def main(show: bool = True, save: bool = False, output_pdf: str = OUTPUT_PDF) -> None:
    plotter = EnergyErrorHistogramGrid()
    plotter.run(show=show, save=save, output_pdf=output_pdf)


if __name__ == "__main__":
    # Adjust flags as needed
    main(show=True, save=True)

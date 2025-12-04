import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as mpe
from pathlib import Path
from typing import Dict, Iterable, Tuple

# ---------- User settings / constants ----------
OUTPUT_PDF = "renders/histograms_energy_error.pdf"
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
                delta_e = np.ravel(energies - fci_value) / np.abs(fci_value)  # ΔE = E / E_FCI - 1
                series[variant_label][fr"$L={L}$"] = delta_e

        # UCC
        ucc_path = Path(base_dir) / ucc_filename
        ucc_energies = np.genfromtxt(ucc_path.as_posix()).T[0] + nre_shift
        series["UCCSD"] = np.ravel(ucc_energies - fci_value) / np.abs(fci_value)

        return series

    @staticmethod
    def _histogram_density(data: np.ndarray, bins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute histogram density of ΔE > 0:
            density[i] = counts[i] / (width[i] * N)
        Returns (bin_centers, density).
        """
        data = np.asarray(data)
        # For log-x we must exclude non-positive values
        data = data[data > 0]

        if data.size == 0:
            counts = np.zeros(len(bins) - 1)
            widths = np.abs(np.log10(bins[:-1] / bins[1:]))
            centers = np.sqrt(bins[:-1] * bins[1:])
            return centers, counts  # all zero
        counts, _ = np.histogram(data, bins=bins)
        widths = np.abs(np.log10(bins[:-1] / bins[1:]))
        N = data.size
        density = counts / (widths * N)

        # Geometric centers work nicely with log-spacing
        centers = np.sqrt(bins[:-1] * bins[1:])
        return centers, density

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
            axes[i, 0].set_ylabel(r"Frequency / $\delta \log_{10}E_{\rm binwidth}$")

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
            for L_label, arr in tups_dict.items():
                centers, dens = self._histogram_density(arr, bins)
                line = ax.step(centers, dens, where="mid", label=L_label, zorder=8 - i, alpha=0.9, lw=1.2, path_effects=pe1)[0]
                ax.fill_between(
                    centers,
                    np.zeros_like(dens),
                    dens,
                    facecolor=line.get_color(),
                    step="mid",
                    alpha=0.15,
                    zorder=8 - i,
                )
                i += 1

                ax.scatter([np.min(centers[dens > 0])], [30], marker="v", fc=line.get_color(), ec='none')

        # UCCSD filled histogram in all rows
        ucc_arr: np.ndarray = series["UCCSD"]  # type: ignore[assignment]
        ucc_centers, ucc_dens = self._histogram_density(ucc_arr, bins)
        for row_idx in range(3):
            ax = axes[row_idx, col_index]
            ax.step(ucc_centers, ucc_dens, where="mid", label="UCCSD", zorder=11, alpha=1, lw=1.2, color='black', path_effects=pe1)
            ax.fill_between(
                ucc_centers,
                np.zeros_like(ucc_dens),
                ucc_dens,
                step="mid",
                facecolor="grey",
                alpha=0.85,
                zorder=10,
                # label="UCCSD" if row_idx == 0 else None,  # avoid duplicated legend text
            )
            ax.scatter([np.min(ucc_centers[ucc_dens > 0])], [30], marker="v", fc="black", ec='none')

        # Legends
        for row_idx, variant_label in enumerate(variant_order):

            if row_idx == 0:
                axes[row_idx, col_index].legend(
                    ncol=1,
                    loc="center left",
                    fontsize="small",
                    title_fontsize="medium",
                )

            axes[row_idx, col_index].text(0.1, 0.90, variant_label,
                                          horizontalalignment='left',
                                          verticalalignment='top',
                                          fontsize="medium",
                                          transform=axes[row_idx, col_index].transAxes)

        return ucc_arr

    def _annotate_stats(
            self,
            ax: plt.Axes,
            ucc_deltas: np.ndarray,
            color: str = "k",
            label_prefix: str = "UCCSD",
    ) -> None:
        """
        Annotate mean and median ΔE for UCCSD on a given axis (bottom row).
        Draw vertical dashed/dotted lines and a text box.
        """
        data = np.asarray(ucc_deltas)
        data = data[data > 0]
        if data.size == 0:
            return

        mean_val = float(np.mean(data))
        med_val = float(np.median(data))
        min_val = float(np.nanmin(data))

        # Vertical lines
        ax.text(min_val, 10, r"v",
                                      horizontalalignment='center',
                                      verticalalignment='bottom',
                                      fontsize="small")

        # Annotate in mHa for readability
        # mean_mha = mean_val * 1e3
        # med_mha = med_val * 1e3
        # text = (
        #         rf"{label_prefix} $\mu \approx {mean_mha:.1f}$ mHa" + "\n" +
        #         rf"median $\approx {med_mha:.1f}$ mHa"
        # )
        #
        # # Place text in the upper-right corner of the axis
        # ax.text(
        #     0.98,
        #     0.98,
        #     text,
        #     transform=ax.transAxes,
        #     ha="right",
        #     va="top",
        #     fontsize="x-small",
        #     bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"),
        # )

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
        ucc_linear = self._plot_geometry_column(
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

        # Add mean/median annotations on bottom row (tUPS-oo3-pp) for each geometry
        # self._annotate_stats(
        #     ax=axes[2, 0],
        #     ucc_deltas=ucc_linear,
        #     label_prefix="UCCSD (linear)",
        # )
        # self._annotate_stats(
        #     ax=axes[2, 1],
        #     ucc_deltas=ucc_triangular,
        #     label_prefix="UCCSD (triangular)",
        # )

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

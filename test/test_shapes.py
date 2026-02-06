from pathlib import Path
import unittest

from read import read_overlaps, read_minima_energies


PAIRS = [
    ("gmin_minima/H6_linear/min_H6_linear_2_L1", "fci_overlaps/H6_linear/overlap_standard_H6_linear_L1_State_0"),
    ("gmin_minima/H6_linear/min_H6_linear_2_L2", "fci_overlaps/H6_linear/overlap_standard_H6_linear_L2_State_0"),
    ("gmin_minima/H6_linear/min_H6_linear_2_L3", "fci_overlaps/H6_linear/overlap_standard_H6_linear_L3_State_0"),
    ("gmin_minima/H6_linear/min_H6_linear_2_L4", "fci_overlaps/H6_linear/overlap_standard_H6_linear_L4_State_0"),
    ("gmin_minima/H6_linear/min_H6_linear_2_L5", "fci_overlaps/H6_linear/overlap_standard_H6_linear_L5_State_0"),
    ("gmin_minima/H6_linear/min_H6_linear_2_L6", "fci_overlaps/H6_linear/overlap_standard_H6_linear_L6_State_0"),

    ("gmin_minima/H6_linear/min_oo3_H6_linear_2_L1", "fci_overlaps/H6_linear/overlap_oo3_H6_linear_L1_State_0"),
    ("gmin_minima/H6_linear/min_oo3_H6_linear_2_L2", "fci_overlaps/H6_linear/overlap_oo3_H6_linear_L2_State_0"),
    ("gmin_minima/H6_linear/min_oo3_H6_linear_2_L3", "fci_overlaps/H6_linear/overlap_oo3_H6_linear_L3_State_0"),
    ("gmin_minima/H6_linear/min_oo3_H6_linear_2_L4", "fci_overlaps/H6_linear/overlap_oo3_H6_linear_L4_State_0"),
    ("gmin_minima/H6_linear/min_oo3_H6_linear_2_L5", "fci_overlaps/H6_linear/overlap_oo3_H6_linear_L5_State_0"),
    ("gmin_minima/H6_linear/min_oo3_H6_linear_2_L6", "fci_overlaps/H6_linear/overlap_oo3_H6_linear_L6_State_0"),

    ("gmin_minima/H6_linear/min_pp_oo3_H6_linear_2_L1", "fci_overlaps/H6_linear/overlap_pp-oo3_H6_linear_L1_State_0"),
    ("gmin_minima/H6_linear/min_pp_oo3_H6_linear_2_L2", "fci_overlaps/H6_linear/overlap_pp-oo3_H6_linear_L2_State_0"),
    ("gmin_minima/H6_linear/min_pp_oo3_H6_linear_2_L3", "fci_overlaps/H6_linear/overlap_pp-oo3_H6_linear_L3_State_0"),
    ("gmin_minima/H6_linear/min_pp_oo3_H6_linear_2_L4", "fci_overlaps/H6_linear/overlap_pp-oo3_H6_linear_L4_State_0"),
    ("gmin_minima/H6_linear/min_pp_oo3_H6_linear_2_L5", "fci_overlaps/H6_linear/overlap_pp-oo3_H6_linear_L5_State_0"),
    ("gmin_minima/H6_linear/min_pp_oo3_H6_linear_2_L6", "fci_overlaps/H6_linear/overlap_pp-oo3_H6_linear_L6_State_0"),


    ("gmin_minima/H6_triangular/min_H6_triangular_2_L1", "fci_overlaps/H6_triangular/overlap_standard_H6_triangular_L1_State_0"),
    ("gmin_minima/H6_triangular/min_H6_triangular_2_L2", "fci_overlaps/H6_triangular/overlap_standard_H6_triangular_L2_State_0"),
    ("gmin_minima/H6_triangular/min_H6_triangular_2_L3", "fci_overlaps/H6_triangular/overlap_standard_H6_triangular_L3_State_0"),
    ("gmin_minima/H6_triangular/min_H6_triangular_2_L4", "fci_overlaps/H6_triangular/overlap_standard_H6_triangular_L4_State_0"),
    ("gmin_minima/H6_triangular/min_H6_triangular_2_L5", "fci_overlaps/H6_triangular/overlap_standard_H6_triangular_L5_State_0"),
    ("gmin_minima/H6_triangular/min_H6_triangular_2_L6", "fci_overlaps/H6_triangular/overlap_standard_H6_triangular_L6_State_0"),

    ("gmin_minima/H6_triangular/min_oo3_H6_triangular_2_L1", "fci_overlaps/H6_triangular/overlap_oo3_H6_triangular_L1_State_0"),
    ("gmin_minima/H6_triangular/min_oo3_H6_triangular_2_L2", "fci_overlaps/H6_triangular/overlap_oo3_H6_triangular_L2_State_0"),
    ("gmin_minima/H6_triangular/min_oo3_H6_triangular_2_L3", "fci_overlaps/H6_triangular/overlap_oo3_H6_triangular_L3_State_0"),
    ("gmin_minima/H6_triangular/min_oo3_H6_triangular_2_L4", "fci_overlaps/H6_triangular/overlap_oo3_H6_triangular_L4_State_0"),
    ("gmin_minima/H6_triangular/min_oo3_H6_triangular_2_L5", "fci_overlaps/H6_triangular/overlap_oo3_H6_triangular_L5_State_0"),
    ("gmin_minima/H6_triangular/min_oo3_H6_triangular_2_L6", "fci_overlaps/H6_triangular/overlap_oo3_H6_triangular_L6_State_0"),

    ("gmin_minima/H6_triangular/min_pp_oo3_H6_triangular_2_L1", "fci_overlaps/H6_triangular/overlap_pp-oo3_H6_triangular_L1_State_0"),
    ("gmin_minima/H6_triangular/min_pp_oo3_H6_triangular_2_L2", "fci_overlaps/H6_triangular/overlap_pp-oo3_H6_triangular_L2_State_0"),
    ("gmin_minima/H6_triangular/min_pp_oo3_H6_triangular_2_L3", "fci_overlaps/H6_triangular/overlap_pp-oo3_H6_triangular_L3_State_0"),
    ("gmin_minima/H6_triangular/min_pp_oo3_H6_triangular_2_L4", "fci_overlaps/H6_triangular/overlap_pp-oo3_H6_triangular_L4_State_0"),
    ("gmin_minima/H6_triangular/min_pp_oo3_H6_triangular_2_L5", "fci_overlaps/H6_triangular/overlap_pp-oo3_H6_triangular_L5_State_0"),
    ("gmin_minima/H6_triangular/min_pp_oo3_H6_triangular_2_L6", "fci_overlaps/H6_triangular/overlap_pp-oo3_H6_triangular_L6_State_0"),
]

PARENT = Path(__file__).parent.parent

class TestShapeConsistency(unittest.TestCase):
    """Ensure that minima energies and overlap matrices have matching shapes."""

    def test_minima_overlap_shapes_match(self):
        with open(PARENT / "test" / "report_shapes_CI_GENERATED.log", 'w') as report:
            print("# Mismatching shapes", file=report)

            for minima, overlaps in PAIRS:
                minima_path = PARENT / minima
                overlaps_path = PARENT / overlaps

                shape_minima = read_minima_energies(minima_path).to_numpy().shape
                shape_overlaps = read_overlaps(overlaps_path).to_numpy().shape

                self.assertEqual(
                    shape_minima,
                    shape_overlaps,
                    msg=(
                        f"Shape mismatch for pair:\n"
                        f"\tminima:   {minima}  -> {shape_minima}\n"
                        f"\toverlaps: {overlaps} -> {shape_overlaps}"
                    ),
                )

                if shape_minima != shape_overlaps:
                    print(
                        (f"Shape mismatch for pair:\n"
                         f"\tminima:   {minima}  -> {shape_minima}\n"
                         f"\toverlaps: {overlaps} -> {shape_overlaps}"),
                        file=report, end='\n'
                    )


if __name__ == "__main__":
    unittest.main()

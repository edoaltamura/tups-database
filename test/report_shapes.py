from read import read_overlaps, read_minima_energies
from test_shapes import PAIRS, PARENT

with open(PARENT / "test" / "report_shapes.log", 'w') as report:
    print("# Mismatching shapes", file=report)

    for minima, overlaps in PAIRS:
        minima_path = PARENT / minima
        overlaps_path = PARENT / overlaps

        shape_minima = read_minima_energies(minima_path).to_numpy().shape
        shape_overlaps = read_overlaps(overlaps_path).to_numpy().shape

        if shape_minima != shape_overlaps:
            print(
                (f"Shape mismatch for pair:\n"
                 f"  minima:   {minima}  -> {shape_minima}\n"
                 f"  overlaps: {overlaps} -> {shape_overlaps}"),
                file=report
            )

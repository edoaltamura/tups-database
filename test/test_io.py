import unittest
import tempfile
from pathlib import Path

import pandas as pd
from pandas.testing import assert_series_equal

from read import read_overlaps, read_minima_energies, read_metadata


class TestReadOverlaps(unittest.TestCase):
    def test_empty_file_returns_empty_series(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "overlaps_empty.txt"
            path.write_text("")  # truly empty

            result = read_overlaps(path)

            expected = pd.Series([], dtype=float)
            assert_series_equal(result, expected, check_names=False)

    def test_whitespace_only_file_returns_empty_series(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "overlaps_whitespace.txt"
            path.write_text("   \n  \t  ")

            result = read_overlaps(path)

            expected = pd.Series([], dtype=float)
            assert_series_equal(result, expected, check_names=False)

    def test_valid_comma_separated_values(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "overlaps_values.txt"
            # includes spaces and trailing comma
            path.write_text("1.0, 2.5,3, 4.25 , ")

            result = read_overlaps(path)

            expected = pd.Series([1.0, 2.5, 3.0, 4.25], dtype=float)
            assert_series_equal(result, expected, check_names=False)


class TestReadMinimaEnergies(unittest.TestCase):
    def test_empty_file_emits_warning_and_returns_empty_series(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "minima_empty.txt"
            path.write_text("")  # size == 0

            with self.assertWarnsRegex(RuntimeWarning, "file is empty"):
                result = read_minima_energies(path)

            expected = pd.Series([], dtype=float)
            assert_series_equal(result, expected, check_names=False)

    def test_whitespace_only_file_emits_warning_and_returns_empty_series(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "minima_whitespace.txt"
            # non-zero size, but only whitespace -> triggers EmptyDataError path
            path.write_text("   \n  \t  ")

            with self.assertWarnsRegex(RuntimeWarning, "file contains no readable data"):
                result = read_minima_energies(path)

            expected = pd.Series([], dtype=float)
            assert_series_equal(result, expected, check_names=False)

    def test_valid_numeric_file_returns_float_series(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "minima_values.txt"
            # whitespace-separated values (multiple columns would be allowed, but we only read col 0)
            path.write_text("1.0\n2.5\n3.25\n")

            result = read_minima_energies(path)

            expected = pd.Series([1.0, 2.5, 3.25], dtype=float)
            # index will be [0,1,2] for both; dtype should be float
            assert_series_equal(result, expected, check_names=False)


class TestReadMetadata(unittest.TestCase):
    def test_single_float_value_is_returned_as_float(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            filename = "metadata_single.txt"
            path = directory / filename
            path.write_text("  3.14159  ")

            result = read_metadata(directory, filename)

            self.assertIsInstance(result, float)
            self.assertAlmostEqual(result, 3.14159)

    def test_empty_file_returns_empty_series(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            filename = "metadata_empty.txt"
            path = directory / filename
            path.write_text("")

            result = read_metadata(directory, filename)

            expected = pd.Series([], dtype=float)
            assert_series_equal(result, expected)

    def test_whitespace_only_file_returns_empty_series(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            filename = "metadata_whitespace.txt"
            path = directory / filename
            path.write_text("   \n  ")

            result = read_metadata(directory, filename)

            expected = pd.Series([], dtype=float)
            assert_series_equal(result, expected)

    def test_multiple_values_raise_runtime_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            filename = "metadata_multi.txt"
            path = directory / filename
            path.write_text("1.0, 2.0")

            with self.assertRaisesRegex(RuntimeError, "Expected only one float"):
                _ = read_metadata(directory, filename)


if __name__ == "__main__":
    unittest.main()

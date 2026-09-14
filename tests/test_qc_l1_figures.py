import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from QC_L1_functions import Final_Figure, _detect_water_parameter, consolidate_time_axis
from variable_naming import is_valid_variable_name


class FinalFigureTests(unittest.TestCase):
    def test_time_consolidation_removes_irrelevant_rows_and_exact_duplicates(self):
        times = pd.to_datetime(
            ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03"]
        )
        data = pd.Series([10.0, 10.0, np.nan, 11.0], name="TEMP")
        qc = pd.Series([1.0, 1.0, np.nan, 2.0], name="TEMP_QC")
        dictionary = {"TEMP": data, "TEMP_QC": qc}

        result_times = consolidate_time_axis(times, [dictionary])

        np.testing.assert_array_equal(
            result_times, pd.to_datetime(["2026-01-01", "2026-01-03"])
        )
        np.testing.assert_allclose(dictionary["TEMP"], [10.0, 11.0])
        np.testing.assert_allclose(dictionary["TEMP_QC"], [1.0, 2.0])

    def test_time_consolidation_rejects_conflicting_values(self):
        times = pd.to_datetime(["2026-01-01", "2026-01-01"])
        dictionary = {
            "TEMP": pd.Series([10.0, 11.0]),
            "TEMP_QC": pd.Series([1.0, 1.0]),
        }
        with self.assertRaisesRegex(ValueError, "Conflicting TEMP values"):
            consolidate_time_axis(times, [dictionary])

    def test_water_parameter_detection_excludes_analysis_temperature(self):
        cases = [
            ("TMES_1", "temperature_of_analysis_of_sea_water", "SDN:P01::TEMPMEAS", None),
            ("TEMP", "sea_water_temperature", "SDN:P01::TEMPPR01", "TEMP"),
            ("PSAL", "sea_water_salinity", "SDN:P01::PSLTZZ01", "PSAL"),
            ("CNDC", "sea_water_electrical_conductivity", "SDN:P01::CNDCZZ01", "CNDC"),
            ("DOXY", "volume_fraction_of_oxygen_in_sea_water", "SDN:P01::DOXYZZXX", "DOX"),
            ("DOXY_QC", "", "", None),
        ]
        for name, standard_name, urn, expected in cases:
            with self.subTest(name=name):
                variable = SimpleNamespace(
                    standard_name=standard_name, sdn_parameter_urn=urn
                )
                self.assertEqual(_detect_water_parameter(name, variable), expected)

    def test_variable_names_use_shared_regex(self):
        valid = ["TEMP", "TEMP_1200", "DOX2", "DOXY", "TEMP_QC_L1"]
        invalid = ["TEMP 1200", "TEMP-1200", "1200_TEMP", "TEMP__1200", "TEMP_"]
        for name in valid:
            with self.subTest(name=name):
                self.assertTrue(is_valid_variable_name(name))
        for name in invalid:
            with self.subTest(name=name):
                self.assertFalse(is_valid_variable_name(name))

        variable = SimpleNamespace(standard_name="sea_water_temperature")
        self.assertIsNone(_detect_water_parameter("TEMP-1200", variable))

    def test_each_panel_has_the_correct_annotation_and_salinity_label(self):
        times = pd.date_range("2026-01-01", periods=4, freq="h")
        values = pd.Series([35.0, 35.1, 35.2, 35.3])
        checks = [
            np.array([True, False, False, False]),
            np.array([False, True, True, False]),
            np.array([False, False, True, False]),
            np.array([False, False, False, False]),
            np.array([True, False, False, True]),
        ]

        with patch("QC_L1_functions.plt.show", new=Mock()), patch(
            "QC_L1_functions.logger", create=True
        ):
            logger = Mock()
            Final_Figure("DATASET", times, values, *checks, "PSAL", logger)

        from matplotlib import pyplot as plt

        figure = plt.gcf()
        expected = [
            "Initial data: 4",
            "Gross range: 1",
            "Spike: 2",
            "ROC: 1",
            "Flat line: 0",
            "Outlier: 2",
        ]
        self.assertEqual([axis.texts[0].get_text() for axis in figure.axes], expected)
        self.assertTrue(all(axis.get_ylabel() == "Practical salinity" for axis in figure.axes))
        self.assertEqual(figure.axes[0].get_title(), "DATASET - PSAL")
        plt.close(figure)

    def test_figure_is_saved_when_output_path_is_supplied(self):
        times = pd.date_range("2026-01-01", periods=4, freq="h")
        values = pd.Series([35.0, 35.1, 35.2, 35.3])
        checks = [np.zeros(4, dtype=bool) for _ in range(5)]

        with tempfile.TemporaryDirectory() as folder, patch("QC_L1_functions.plt.show"):
            output_path = Path(folder) / "l1_overview.png"
            Final_Figure("DATASET", times, values, *checks, "PSAL", Mock(), output_path)
            self.assertTrue(output_path.is_file())


if __name__ == "__main__":
    unittest.main()

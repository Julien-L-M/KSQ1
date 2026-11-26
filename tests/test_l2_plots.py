import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from L2_plots import create_l2_overview_plot


def make_dataset(variable):
    values = np.array([10.0, 11.0, 12.0, 13.0])
    dataset = xr.Dataset(
        {
            variable: ("time", values),
            "{}_QC_L1".format(variable): ("time", [1, 1, 1, 1]),
            "{}_L2".format(variable): ("time", values),
            "{}_QC_L2".format(variable): ("time", [9, 1, 2, 4]),
            "{}_L2_climatology_check".format(variable): ("time", [1, 1, 2, 0]),
            "{}_L2_reference_check".format(variable): ("time", [1, 0, 2, 1]),
            "{}_L2_drift_check".format(variable): ("time", [1, 1, 1, 1]),
            "{}_L2_adaptation_check".format(variable): ("time", [0, 1, 2, 1]),
        },
        coords={"time": pd.date_range("2024-01-01", periods=len(values), freq="h")},
    )
    dataset[variable].attrs["units"] = "test units"
    dataset["{}_QC_L2".format(variable)].attrs["L1_qc_source"] = "{}_QC_L1".format(variable)
    return dataset


class L2PlotTests(unittest.TestCase):
    def test_adaptation_panel_is_only_shown_for_oxygen(self):
        temperature_figure = create_l2_overview_plot(make_dataset("TEMP"), "TEMP", "test")
        oxygen_figure = create_l2_overview_plot(make_dataset("DOXY"), "DOXY", "test")
        try:
            temperature_titles = [axis.get_title() for axis in temperature_figure.axes]
            oxygen_titles = [axis.get_title() for axis in oxygen_figure.axes]

            self.assertFalse(any("Adaptation" in title for title in temperature_titles))
            self.assertTrue(any("Adaptation check" == title for title in oxygen_titles))
        finally:
            plt.close(temperature_figure)
            plt.close(oxygen_figure)

    def test_check_legend_shows_count_and_tested_percentage(self):
        figure = create_l2_overview_plot(make_dataset("TEMP"), "TEMP", "test")
        try:
            legend_labels = [
                text.get_text()
                for text in figure.axes[1].get_legend().get_texts()
            ]

            self.assertIn("Passed (2) [66.7%]", legend_labels)
            self.assertIn("Failed (1) [33.3%]", legend_labels)
            self.assertIn("Not evaluated (1) [25.0%]", legend_labels)
        finally:
            plt.close(figure)

    def test_missing_qc_flag_is_drawn_before_other_flags(self):
        figure = create_l2_overview_plot(make_dataset("TEMP"), "TEMP", "test")
        try:
            final_qc_axis = figure.axes[4]
            flag_labels = [
                line.get_label()
                for line in final_qc_axis.lines
                if line.get_label().startswith("QC ")
            ]

            self.assertEqual(flag_labels[0].split(":")[0], "QC 9")
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()

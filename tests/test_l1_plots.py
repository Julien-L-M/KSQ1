import unittest
import logging
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from QC_L1_functions import Final_Figure, _format_test_count


class L1PlotTests(unittest.TestCase):
    def test_small_nonzero_percentages_do_not_round_to_zero(self):
        self.assertEqual(_format_test_count("Spike", 1, 1000), "Spike: 1 (0.1%)")
        self.assertEqual(_format_test_count("ROC", 1, 2832), "ROC: 1 (0.04%)")

    def test_figure_labels_use_variable_name_units_and_test_percentages(self):
        count = 1000
        variable = pd.Series(np.arange(count, dtype=float), name="DOXY")
        variable.attrs["units"] = "umol/kg"
        checks = [np.zeros(count, dtype=bool) for _ in range(5)]
        checks[1][0] = True
        time = pd.date_range("2024-01-01", periods=count, freq="h")

        with patch("QC_L1_functions.plt.show"):
            Final_Figure(
                "local_profile",
                time,
                variable,
                checks[0],
                checks[1],
                checks[2],
                checks[3],
                checks[4],
                "DOX",
                logger=logging.getLogger("l1_plot_test"),
            )
        figure = plt.gcf()
        try:
            self.assertTrue(
                all(axis.get_ylabel() == "DOXY (umol/kg)" for axis in figure.axes)
            )
            test_labels = [text.get_text() for text in figure.axes[2].texts]
            self.assertIn("Spike: 1 (0.1%)", test_labels)
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()

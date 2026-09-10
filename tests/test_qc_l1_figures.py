import unittest
from unittest.mock import Mock, patch

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from QC_L1_functions import Final_Figure


class FinalFigureTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

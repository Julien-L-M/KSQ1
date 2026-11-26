import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

import main_L2
from Additionary_functions import derive_psal_from_conductivity


class L2RegressionTests(unittest.TestCase):
    def test_salinity_derivation_skips_when_inputs_are_missing(self):
        datasets = (
            xr.Dataset(
                {
                    "TEMP": ("time", [10.0]),
                    "DOX": ("time", [5.0]),
                },
                coords={"time": pd.to_datetime(["2020-01-01"])},
            ),
            xr.Dataset(
                {"CNDC": ("time", [40.0])},
                coords={"time": pd.to_datetime(["2020-01-01"])},
            ),
        )

        for dataset in datasets:
            with self.subTest(variables=list(dataset.data_vars)):
                self.assertIs(derive_psal_from_conductivity(dataset), dataset)

    def test_near_reference_report_normalizes_timezone_aware_times(self):
        data = xr.DataArray(
            [10.0],
            dims="time",
            coords={"time": pd.to_datetime(["2020-01-01T00:00:00"])},
            name="TEMP",
            attrs={"units": "degree_C"},
        )
        reference_rows = pd.DataFrame(
            {
                "time": ["2020-01-02T00:00:00Z"],
                "value": [10.5],
                "source": ["test"],
                "comment": [""],
            }
        )

        with patch("main_L2.reference_table", return_value=reference_rows):
            report = main_L2.report_near_reference_comparisons(
                "TEMP",
                "TEMP",
                data,
                np.array([10.0]),
                {"enabled": True, "file": "mock.csv", "time_tolerance": "12h"},
                np.array(["deployment-1"]),
            )

        self.assertEqual(len(report), 1)
        self.assertEqual(report[0]["time_offset_hours"], -24.0)

    def test_correction_recommendations_retain_drift_metrics(self):
        details = pd.DataFrame(
            [
                {
                    "variable": "TEMP",
                    "deployment_id": "deployment-1",
                    "information_type": "drift",
                    "difference": np.nan,
                    "absolute_difference": np.nan,
                    "drift_per_day": 0.002,
                    "drift_duration_days": 90.0,
                    "estimated_total_drift": 0.18,
                }
            ]
        )

        recommendations = main_L2.build_correction_recommendations(
            details, {"TEMP": 0.05}
        )

        self.assertEqual(recommendations.loc[0, "drift_per_day"], 0.002)
        self.assertEqual(recommendations.loc[0, "drift_duration_days"], 90.0)
        self.assertEqual(recommendations.loc[0, "estimated_total_drift"], 0.18)


if __name__ == "__main__":
    unittest.main()

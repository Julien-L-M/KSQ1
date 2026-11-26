import logging
import tempfile
import unittest
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

from QC_L1_functions import (
    consolidate_time_axis,
    numeric_values_for_time,
    remove_duplicate_qc9,
)
from main_L1 import ensure_single_depth


class L1DepthTests(unittest.TestCase):
    def test_scalar_depth_is_broadcast_for_time_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scalar_depth.nc"
            with nc.Dataset(path, "w") as dataset:
                dataset.createDimension("time", 3)
                depth = dataset.createVariable("depth", "f8")
                depth.units = "m"
                depth.assignValue(50.0)

            with nc.Dataset(path) as dataset:
                values = numeric_values_for_time(
                    dataset.variables["depth"], 3, "Depth"
                )

        np.testing.assert_array_equal(values, [50.0, 50.0, 50.0])

    def test_single_depth_indexed_by_time_is_kept_as_time_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "time_depth.nc"
            with nc.Dataset(path, "w") as dataset:
                dataset.createDimension("time", 3)
                depth = dataset.createVariable("depth", "f8", ("time",))
                depth[:] = [50.0, 50.0, 50.0]

            with nc.Dataset(path) as dataset:
                values = numeric_values_for_time(
                    dataset.variables["depth"], 3, "Depth"
                )

        np.testing.assert_array_equal(values, [50.0, 50.0, 50.0])

    def test_depth_uses_the_time_variable_observation_dimension(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "row_depth.nc"
            with nc.Dataset(path, "w") as dataset:
                dataset.createDimension("row", 2)
                time = dataset.createVariable("time", "i4", ("row",))
                depth = dataset.createVariable("depth", "f8", ("row",))
                time[:] = [0, 1]
                depth[:] = [50.0, 50.0]

            with nc.Dataset(path) as dataset:
                values = numeric_values_for_time(
                    dataset.variables["depth"], 2, "Depth",
                    dataset.variables["time"].dimensions,
                )

        np.testing.assert_array_equal(values, [50.0, 50.0])

    def test_scalar_depth_supports_qc9_duplicate_cleanup_after_sensor_filter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scalar_depth.nc"
            with nc.Dataset(path, "w") as dataset:
                dataset.createDimension("time", 4)
                time = dataset.createVariable("time", "i4", ("time",))
                time[:] = [0, 1, 2, 3]
                depth = dataset.createVariable("depth", "f8")
                depth.assignValue(50.0)

            times = pd.to_datetime(
                ["2024-01-01", "2024-01-01", "2024-01-02"]
            )
            values = pd.Series([10.0, 10.0, 12.0], name="TEMP")
            qc = pd.Series([9.0, 1.0, 1.0], name="TEMP_QC")
            dictionaries = [{"TEMP": values, "TEMP_QC": qc}, {}, {}, {}]
            row_mask = np.array([True, False, True, True])

            with nc.Dataset(path) as dataset:
                result = remove_duplicate_qc9(
                    times, dictionaries, dataset, logging.getLogger("test"),
                    row_mask=row_mask,
                )

        self.assertEqual(len(result), 3)
        self.assertTrue(np.isnan(dictionaries[0]["TEMP"].iloc[0]))
        np.testing.assert_array_equal(
            dictionaries[0]["TEMP"].to_numpy()[1:], [10.0, 12.0]
        )

    def test_time_metadata_stays_aligned_after_observation_and_duplicate_handling(self):
        times = pd.to_datetime(
            ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03"]
        )
        values = pd.Series([10.0, 10.0, np.nan, 12.0], name="TEMP")
        qc = pd.Series([1.0, 1.0, 9.0, 1.0], name="TEMP_QC")
        dictionaries = [{"TEMP": values, "TEMP_QC": qc}, {}, {}, {}]
        metadata = {
            "depth": (pd.Series([50.0, 50.0, 60.0, 50.0]), {"units": "m"}),
            "pressure": (pd.Series([5.0, 5.0, 6.0, 7.0]), {"units": "dbar"}),
        }

        result = consolidate_time_axis(times, dictionaries, metadata=metadata)

        self.assertEqual(
            list(result),
            list(pd.to_datetime(["2024-01-01", "2024-01-03"])),
        )
        np.testing.assert_array_equal(
            metadata["depth"][0].to_numpy(), [50.0, 50.0]
        )
        np.testing.assert_array_equal(
            metadata["pressure"][0].to_numpy(), [5.0, 7.0]
        )

    def test_multiple_depths_must_be_selected_before_consolidation(self):
        with self.assertRaisesRegex(ValueError, "Rerun with --depth VALUE"):
            ensure_single_depth([10.0, 50.0, 10.0])

        ensure_single_depth([50.0, 50.0, np.nan])


if __name__ == "__main__":
    unittest.main()

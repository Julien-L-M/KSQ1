import tempfile
import unittest
from pathlib import Path

import netCDF4 as nc
import pandas as pd

from main_L1 import decode_time_axis


class L1InputTests(unittest.TestCase):
    def test_decodes_cf_time_units_and_calendar(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local.nc"
            with nc.Dataset(path, "w") as dataset:
                dataset.createDimension("time", 2)
                time = dataset.createVariable("time", "f8", ("time",))
                time.units = "hours since 2024-01-01 00:00:00"
                time.calendar = "standard"
                time[:] = [0.0, 3.0]

            with nc.Dataset(path) as dataset:
                decoded = decode_time_axis(dataset.variables["time"])

        self.assertEqual(
            list(decoded),
            list(pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 03:00:00"])),
        )

    def test_uses_unix_seconds_when_time_units_are_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local.nc"
            with nc.Dataset(path, "w") as dataset:
                dataset.createDimension("time", 1)
                time = dataset.createVariable("time", "i8", ("time",))
                time[:] = [0]

            with nc.Dataset(path) as dataset:
                decoded = decode_time_axis(dataset.variables["time"])

        self.assertEqual(decoded[0], pd.Timestamp("1970-01-01"))


if __name__ == "__main__":
    unittest.main()

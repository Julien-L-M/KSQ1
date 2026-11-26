import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import netCDF4 as nc
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKED_FILL_VALUE = -32768


def write_packed_variable(dataset, name, dimensions, raw_values, attrs):
    variable = dataset.createVariable(
        name, "i2", dimensions, fill_value=PACKED_FILL_VALUE
    )
    variable.scale_factor = 0.1
    variable.add_offset = 0.0
    for attr_name, attr_value in attrs.items():
        setattr(variable, attr_name, attr_value)
    variable.set_auto_maskandscale(False)
    if dimensions:
        variable[:] = raw_values
    else:
        variable.assignValue(raw_values)


def decoded_float_values(values):
    if np.ma.isMaskedArray(values):
        values = values.astype(float).filled(np.nan)
    return np.asarray(values, dtype=float)


class L1MetadataExportTests(unittest.TestCase):
    def test_packed_metadata_export_preserves_decoded_values(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            for scalar_depth in (True, False):
                with self.subTest(scalar_depth=scalar_depth):
                    stem = "packed_scalar" if scalar_depth else "packed_time"
                    source_path = workdir / "{}.nc".format(stem)
                    with nc.Dataset(source_path, "w") as dataset:
                        dataset.createDimension("row", 4)
                        time = dataset.createVariable("time", "i8", ("row",))
                        time.units = "hours since 2024-01-01 00:00:00"
                        time.calendar = "standard"
                        time[:] = [0, 1, 2, 3]

                        temperature = dataset.createVariable(
                            "TEMP", "f8", ("row",)
                        )
                        temperature.units = "degree_C"
                        temperature.standard_name = "sea_water_temperature"
                        temperature[:] = [10.0, 11.0, 12.0, 13.0]
                        qc = dataset.createVariable("TEMP_QC", "i1", ("row",))
                        qc[:] = [1, 1, 1, 1]

                        depth_dimensions = () if scalar_depth else ("row",)
                        depth_values = 500 if scalar_depth else [500, 700, 500, 700]
                        write_packed_variable(
                            dataset, "depth", depth_dimensions, depth_values,
                            {
                                "units": "m",
                                "standard_name": "depth",
                                "positive": "down",
                            },
                        )
                        write_packed_variable(
                            dataset, "PRES", ("row",),
                            [500, 600, PACKED_FILL_VALUE, 800],
                            {
                                "units": "dbar",
                                "standard_name": "sea_water_pressure",
                                "positive": "down",
                            },
                        )
                        write_packed_variable(
                            dataset, "latitude", ("row",),
                            [450, 460, PACKED_FILL_VALUE, 480],
                            {"units": "degrees_north", "standard_name": "latitude"},
                        )
                        write_packed_variable(
                            dataset, "longitude", ("row",),
                            [600, 610, 620, PACKED_FILL_VALUE],
                            {"units": "degrees_east", "standard_name": "longitude"},
                        )

                    result = subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "main_L1.py"),
                            "--input",
                            str(source_path),
                            "--depth",
                            "50",
                            "--no-figures",
                        ],
                        cwd=workdir,
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    self.assertEqual(
                        result.returncode, 0,
                        result.stdout[-3000:] + result.stderr[-3000:],
                    )

                    output_path = (
                        workdir / "outputs" / "L1" / "netcdf"
                        / "{}_50m_L1_QC.nc".format(stem)
                    )
                    selected_positions = np.array([0, 1, 2, 3])
                    if not scalar_depth:
                        selected_positions = np.array([0, 2])

                    with nc.Dataset(source_path) as source, nc.Dataset(output_path) as output:
                        source_depth = decoded_float_values(
                            source.variables["depth"][:]
                        )
                        expected_depth = (
                            source_depth
                            if source.variables["depth"].ndim == 0
                            else source_depth[selected_positions]
                        )
                        actual_depth = decoded_float_values(
                            output.variables["depth"][:]
                        )
                        np.testing.assert_allclose(
                            actual_depth, expected_depth, equal_nan=True
                        )

                        for name in ("PRES", "latitude", "longitude"):
                            expected = decoded_float_values(
                                source.variables[name][:]
                            )[selected_positions]
                            actual = decoded_float_values(output.variables[name][:])
                            np.testing.assert_allclose(
                                actual, expected, equal_nan=True
                            )
                            attrs = output.variables[name].ncattrs()
                            self.assertNotIn("scale_factor", attrs)
                            self.assertNotIn("add_offset", attrs)
                            for attr_name in ("units", "standard_name"):
                                self.assertEqual(
                                    getattr(output.variables[name], attr_name),
                                    getattr(source.variables[name], attr_name),
                                )
                            if name in ("PRES",):
                                self.assertEqual(
                                    output.variables[name].positive, "down"
                                )

                        depth_attrs = output.variables["depth"].ncattrs()
                        self.assertNotIn("scale_factor", depth_attrs)
                        self.assertNotIn("add_offset", depth_attrs)
                        self.assertEqual(output.variables["depth"].units, "m")
                        self.assertEqual(
                            output.variables["depth"].standard_name,
                            source.variables["depth"].standard_name,
                        )
                        self.assertEqual(output.variables["depth"].positive, "down")
                        self.assertEqual(len(output.dimensions["time"]), len(selected_positions))


if __name__ == "__main__":
    unittest.main()

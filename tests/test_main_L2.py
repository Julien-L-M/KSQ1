import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")

import main_L2
from L2_plots import create_l2_overview_plot


class L2WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.folder = Path(self.tempdir.name)
        self.times = pd.date_range("2024-01-01", periods=6, freq="D")
        self.input_file = self.folder / "station_L1_QC.nc"
        self.dataset = xr.Dataset(
            {
                "TEMP": xr.DataArray(
                    [10.0, 11.0, 12.0, 13.0, np.nan, 15.0], dims="time",
                    attrs={"standard_name": "sea_water_temperature", "units": "degC"},
                ),
                "TEMP_QC_L1": xr.DataArray(
                    np.array([1, 2, 4, 7, 1, 8], dtype=np.int8), dims="time",
                    attrs={"conventions": "OceanSITES QC Flags"},
                ),
                "PSAL": xr.DataArray(
                    [35.0, 35.1, 35.2, 35.3, 35.4, 35.5], dims="time",
                    attrs={"standard_name": "sea_water_salinity", "units": "PSU"},
                ),
                "PSAL_QC_L1": xr.DataArray(np.ones(6, dtype=np.int8), dims="time"),
                "DOXY": xr.DataArray(
                    [5.0, 5.1, 5.2, 5.3, 5.4, 5.5], dims="time",
                    attrs={"standard_name": "volume_fraction_of_oxygen_in_sea_water", "units": "ml/l"},
                ),
                "DOXY_QC_L1": xr.DataArray(np.ones(6, dtype=np.int8), dims="time"),
            },
            coords={"time": self.times},
            attrs={"history": "source history"},
        )
        self.dataset.to_netcdf(self.input_file)

    def tearDown(self):
        self.tempdir.cleanup()

    @staticmethod
    def disabled_checks():
        return {
            parameter: {
                "climatology": {"enabled": False},
                "reference": {"enabled": False},
                "drift": {"enabled": False},
            }
            for parameter in main_L2.SUPPORTED_PARAMETERS
        }

    def write_csv(self, name, rows):
        path = self.folder / name
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def test_initialises_l2_from_l1_and_records_disabled_checks(self):
        result, summary = main_L2.run_l2_qc(self.input_file, checks=self.disabled_checks())
        np.testing.assert_allclose(result["TEMP"], self.dataset["TEMP"], equal_nan=True)
        np.testing.assert_allclose(result["TEMP_L2"], self.dataset["TEMP"], equal_nan=True)
        np.testing.assert_array_equal(result["TEMP_QC_L2"], [1, 2, 4, 7, 9, 8])
        np.testing.assert_array_equal(result["TEMP_L2_climatology_check"], np.zeros(6))
        self.assertEqual(len(summary), 15)
        self.assertTrue((summary["status"] == "not_evaluated").all())
        self.assertIn("source history", result.attrs["history"])

    def test_derives_psal_from_conductivity_with_teos10_when_psal_is_absent(self):
        dataset = self.dataset.drop_vars(["PSAL", "PSAL_QC_L1"]).assign({
            "CNDC": xr.DataArray(
                np.full(6, 42.914), dims="time",
                attrs={"standard_name": "sea_water_electrical_conductivity", "units": "S/m"},
            ),
            "CNDC_QC_L1": xr.DataArray(np.ones(6, dtype=np.int8), dims="time"),
        }).assign_attrs(geospatial_vertical_min=100.0, geospatial_vertical_max=100.0,
                        geospatial_lat_min=37.0)
        input_file = self.folder / "conductivity_only_L1_QC.nc"
        dataset.to_netcdf(input_file)

        result, summary = main_L2.run_l2_qc(input_file, checks=self.disabled_checks())

        self.assertIn("PSAL", result)
        self.assertEqual(result["PSAL"].attrs["comment"], "Derived with TEOS-10 gsw.SP_from_C.")
        self.assertIn("TEOS-10", result["PSAL"].attrs["pressure_source"])
        np.testing.assert_allclose(result["PSAL_QC_L1"], 1)
        self.assertEqual(summary.query("variable == 'PSAL'").shape[0], 5)

    def test_calibration_is_applied_before_climatology(self):
        calibration = self.write_csv("calibration.csv", [{
            "variable": "TEMP", "start_time": "2024-01-02", "end_time": "2024-01-02",
            "correction_type": "offset", "value": -1.0, "units": "degC",
            "source": "synthetic certificate", "comment": "test correction",
        }])
        climatology = self.write_csv("climatology.csv", [{
            "variable": "TEMP", "month": 1, "climatology_min": 0,
            "climatology_max": 10.5, "units": "degC",
        }])
        checks = self.disabled_checks()
        checks["TEMP"]["climatology"] = {
            "enabled": True, "file": climatology, "qc_on_fail": "suspect",
        }
        result, summary = main_L2.run_l2_qc(
            self.input_file, checks=checks, calibration_file=calibration,
        )
        self.assertEqual(result["TEMP_L2"].values[1], 10.0)
        self.assertEqual(result["TEMP_L2_correction"].values[1], -1.0)
        self.assertEqual(result["TEMP_L2_climatology_check"].values[1], 1)
        self.assertEqual(result["TEMP_L2_climatology_check"].values[2], 2)
        self.assertEqual(summary.query("variable == 'TEMP' and test_or_action == 'climatology'")["n_failed"].item(), 3)

    def test_automatic_failure_worsens_flags_without_numeric_maximum(self):
        qc = np.array([1, 2, 3, 4, 7, 8, 9], dtype=np.int8)
        values = np.arange(7.0)
        failed = np.ones(7, dtype=bool)
        suspect = main_L2.worsen_qc(qc, failed, "suspect", values)
        bad = main_L2.worsen_qc(qc, failed, "bad", values)
        np.testing.assert_array_equal(suspect, [3, 3, 3, 4, 3, 3, 9])
        np.testing.assert_array_equal(bad, [4, 4, 4, 4, 4, 4, 9])

    def test_missing_values_always_remain_qc_9(self):
        climatology = self.write_csv("climatology.csv", [{
            "variable": "TEMP", "month": 1, "climatology_min": 20,
            "climatology_max": 30, "units": "degC",
        }])
        checks = self.disabled_checks()
        checks["TEMP"]["climatology"] = {
            "enabled": True, "file": climatology, "qc_on_fail": "bad",
        }
        result, _ = main_L2.run_l2_qc(self.input_file, checks=checks)
        self.assertEqual(result["TEMP_QC_L2"].values[4], 9)
        self.assertEqual(result["TEMP_L2_climatology_check"].values[4], 0)

    def test_reference_row_evaluates_only_its_nearest_sample(self):
        reference = self.write_csv("reference.csv", [{
            "time": "2024-01-03T01:00:00Z", "variable": "TEMP",
            "value": 20.0, "units": "degC",
        }])
        checks = self.disabled_checks()
        checks["TEMP"]["reference"] = {
            "enabled": True, "file": reference, "time_tolerance": "12h",
            "max_abs_difference": 1.0, "qc_on_fail": "suspect",
        }
        result, summary = main_L2.run_l2_qc(self.input_file, checks=checks)
        np.testing.assert_array_equal(result["TEMP_L2_reference_check"], [0, 0, 2, 0, 0, 0])
        row = summary.query("variable == 'TEMP' and test_or_action == 'reference'").iloc[0]
        self.assertEqual(row["n_evaluated"], 1)
        self.assertEqual(row["n_failed"], 1)

    def test_drift_is_diagnostic_and_does_not_correct_values(self):
        reference = self.write_csv("drift.csv", [
            {"time": time.isoformat(), "variable": "PSAL", "value": 35.0, "units": "PSU"}
            for time in self.times[:4]
        ])
        checks = self.disabled_checks()
        checks["PSAL"]["drift"] = {
            "enabled": True, "reference_file": reference, "time_tolerance": "1h",
            "min_points": 4, "max_abs_slope_per_day": 0.05,
            "qc_on_fail": "suspect",
        }
        result, summary = main_L2.run_l2_qc(self.input_file, checks=checks)
        np.testing.assert_allclose(result["PSAL_L2"], self.dataset["PSAL"])
        np.testing.assert_allclose(result["PSAL_L2_correction"], 0)
        np.testing.assert_array_equal(result["PSAL_L2_drift_check"], [2, 2, 2, 2, 0, 0])
        row = summary.query("variable == 'PSAL' and test_or_action == 'drift'").iloc[0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("no correction applied", row["details"])

    def test_explicit_manual_good_can_improve_an_l1_flag(self):
        manual = self.write_csv("manual.csv", [{
            "variable": "TEMP", "start_time": "2024-01-03", "end_time": "2024-01-03",
            "action": "good", "comment": "synthetic expert decision",
        }])
        result, _ = main_L2.run_l2_qc(
            self.input_file, checks=self.disabled_checks(), manual_decisions_file=manual,
        )
        self.assertEqual(self.dataset["TEMP_QC_L1"].values[2], 4)
        self.assertEqual(result["TEMP_QC_L2"].values[2], 1)

    def test_multidimensional_input_is_rejected_explicitly(self):
        profile = xr.Dataset(
            {"TEMP": (("time", "depth"), np.ones((2, 2)))},
            coords={"time": self.times[:2], "depth": [10, 20]},
        )
        path = self.folder / "profile.nc"
        profile.to_netcdf(path)
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            main_L2.run_l2_qc(path, checks=self.disabled_checks())

    def test_analysis_temperature_is_not_mistaken_for_seawater_temperature(self):
        attrs = {"standard_name": "temperature_of_analysis_of_sea_water",
                 "sdn_parameter_urn": "SDN:P01::TEMPMEAS"}
        self.assertIsNone(main_L2.detect_parameter("TMES_1", attrs))
        self.assertIsNone(main_L2.detect_parameter("TEMP-1200", {"standard_name": "sea_water_temperature"}))

    def test_output_round_trip_and_file_names(self):
        result, summary = main_L2.run_l2_qc(self.input_file, checks=self.disabled_checks())
        output_dir, summary_dir = self.folder / "out", self.folder / "logs"
        with patch.object(main_L2, "OUTDIR", output_dir), patch.object(main_L2, "SUMMARY_DIR", summary_dir):
            netcdf_path, summary_path = main_L2.save_outputs(result, summary, self.input_file)
        self.assertEqual(netcdf_path.name, "station_L2_QC.nc")
        self.assertTrue(summary_path.is_file())
        with xr.open_dataset(netcdf_path) as saved:
            self.assertIn("TEMP_L2", saved)
            self.assertIn("TEMP_QC_L2", saved)
            self.assertEqual(saved["TEMP_QC_L2"].dtype, np.int8)

    def test_overview_plot_has_six_clear_panels(self):
        result, _ = main_L2.run_l2_qc(self.input_file, checks=self.disabled_checks())
        figure = create_l2_overview_plot(result, "TEMP", "synthetic")
        self.assertEqual(len(figure.axes), 6)
        titles = [axis.get_title() for axis in figure.axes]
        self.assertTrue(any("Reference comparison" in title for title in titles))
        self.assertTrue(any("QC_L1" in title for title in titles))


if __name__ == "__main__":
    unittest.main()

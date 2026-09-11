import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import xarray as xr

import main_L2


class L2WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.times = pd.date_range("2026-01-01", periods=6, freq="h")
        self.dataset = xr.Dataset(
            {
                "TEMP_SENSOR": ("time", [10.0, 11.0, 12.0, np.nan, 14.0, 15.0]),
                "TEMP_SENSOR_QC_L1": ("time", [1.0, 3.0, 4.0, np.nan, 1.0, 1.0]),
                "DOX_SENSOR": ("time", [200.0, 201.0, 203.0, 206.0, 210.0, 215.0]),
                "DOX_SENSOR_QC_L1": ("time", [1, 1, 1, 1, 1, 1]),
            },
            coords={"time": self.times},
            attrs={"site": "TEST-SITE", "instrument": "TEST-INSTRUMENT"},
        )
        self.dataset["TEMP_SENSOR"].attrs["units"] = "degree_Celsius"
        self.dataset["DOX_SENSOR"].attrs["units"] = "umol L-1"
        self.metadata = {
            "emso_site": "TEST-SITE",
            "instrument": "TEST-INSTRUMENT",
            "data_operator": "Test Operator - EMSO",
            "qc_date": "2026-09-10",
        }

    def _run(self, anomalies, climatology_config=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input_L1_QC.nc"
            self.dataset.to_netcdf(path)
            return main_L2.run_l2_qc(
                path,
                anomalies=anomalies,
                metadata=self.metadata,
                climatology_config=climatology_config,
            )

    def test_individual_offset_can_deliberately_set_good_flag(self):
        anomaly = {
            "anomaly_number": "A-001",
            "variable": "TEMP_SENSOR",
            "indices": [1, 2],
            "evidence": ["calibration_or_cruise_report"],
            "evidence_details": "Calibration report CR-01",
            "description": "Stable +0.5 degree sensor bias",
            "correction_type": "offset",
            "offset": -0.5,
            "no_correction_reason": "not_applicable",
            "qc_action": "good",
            "scientific_justification": "Post-deployment calibration quantified the bias",
            "supporting_documents": ["CR-01.pdf"],
        }
        result, audit = self._run([anomaly])

        np.testing.assert_allclose(
            result["TEMP_SENSOR_L2"].values[[1, 2]], [10.5, 11.5]
        )
        np.testing.assert_array_equal(
            result["TEMP_SENSOR_QC_L2"].values[[1, 2]], [1, 1]
        )
        self.assertEqual(result["TEMP_SENSOR_QC_L2"].values[3], 9)
        self.assertEqual(result["TEMP_SENSOR_QC_L2"].dtype, np.dtype("int8"))
        self.assertEqual(audit.loc[0, "anomaly_number"], "A-001")
        self.assertEqual(audit.loc[0, "n_selected"], 2)
        self.assertEqual(audit.loc[0, "n_corrected"], 2)
        self.assertEqual(audit.loc[0, "n_flags_changed"], 2)
        self.assertIn("CR-01.pdf", audit.loc[0, "supporting_documents"])
        self.assertEqual(audit.loc[0, "variable_units"], "degree_Celsius")
        self.assertEqual(len(audit.loc[0, "record_id"]), 64)
        self.assertEqual(len(audit.loc[0, "decision_hash"]), 64)
        self.assertTrue(result.attrs["L2_run_id"])
        self.assertIn("L2 scientific QC", result.attrs["history"])
        self.assertIn(
            "TEMP_SENSOR_QC_L2", result["TEMP_SENSOR_L2"].attrs["ancillary_variables"]
        )

    def test_linear_drift_only_changes_selected_period(self):
        anomaly = {
            "anomaly_number": "A-002",
            "variable": "TEMP_SENSOR",
            "start_index": 0,
            "end_index": 2,
            "evidence": ["independent_instrument"],
            "description": "Drift confirmed over first interval",
            "correction_type": "linear_drift",
            "drift_start": 0.0,
            "drift_end": 2.0,
            "no_correction_reason": "not_applicable",
            "qc_action": "no_update",
            "scientific_justification": "Matched reference instrument",
        }
        result, audit = self._run([anomaly])

        np.testing.assert_allclose(
            result["TEMP_SENSOR_L2"].values[:3], [10.0, 12.0, 14.0]
        )
        self.assertEqual(result["TEMP_SENSOR_L2"].values[4], 14.0)
        self.assertEqual(audit.loc[0, "n_corrected"], 2)
        self.assertEqual(audit.loc[0, "n_flags_changed"], 0)

    def test_linear_drift_uses_elapsed_time_for_irregular_samples(self):
        times = pd.DatetimeIndex(
            pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-11"])
        )
        drift = main_L2._linear_drift(
            (3,), 0, times, np.array([True, True, True]), 0.0, 10.0
        )
        np.testing.assert_allclose(drift, [0.0, 1.0, 10.0])

    def test_index_scopes_reject_values_that_would_be_coerced(self):
        data = self.dataset["TEMP_SENSOR"]
        invalid_scopes = [
            {"indices": [1.5]},
            {"indices": ["1"]},
            {"indices": [True]},
            {"start_index": 1.5, "end_index": 2},
            {"start_index": 1, "end_index": "2"},
        ]
        for scope_fields in invalid_scopes:
            with self.subTest(scope=scope_fields), self.assertRaisesRegex(
                ValueError, "must be an integer"
            ):
                main_L2.build_scope(
                    data, {"anomaly_number": "A-INDEX", **scope_fields}
                )

    def test_timezone_aware_and_partial_time_scopes_are_normalized_to_utc(self):
        data = self.dataset["TEMP_SENSOR"]
        scope, _, _, definition, start, end = main_L2.build_scope(
            data,
            {
                "anomaly_number": "A-TIME",
                "start_time": "2026-01-01T02:00:00+01:00",
            },
        )
        np.testing.assert_array_equal(scope, [False, True, True, True, True, True])
        self.assertEqual(start, pd.Timestamp("2026-01-01T01:00:00"))
        self.assertEqual(end, self.times[-1])
        self.assertEqual(definition["start_time"], "2026-01-01T01:00:00")

    def test_undeclared_input_qc_value_is_rejected(self):
        invalid = self.dataset.copy(deep=True)
        invalid["TEMP_SENSOR_QC_L1"].values[0] = 127
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid_L1_QC.nc"
            invalid.to_netcdf(path)
            with self.assertRaisesRegex(ValueError, "not declared"):
                main_L2.run_l2_qc(path, metadata=self.metadata)

    def test_declared_source_qc_extension_is_preserved(self):
        extended = self.dataset.copy(deep=True)
        extended["TEMP_SENSOR_QC_L1"].values[0] = 5
        extended["TEMP_SENSOR_QC_L1"].attrs.update(
            {
                "flag_values": np.array([0, 1, 2, 3, 4, 5, 7, 8, 9]),
                "flag_meanings": (
                    "unknown good_data probably_good_data potentially_correctable_bad_data "
                    "bad_data value_changed nominal_value interpolated_value missing_value"
                ),
                "conventions": "EMSO OceanSITES v1.4",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "extended_L1_QC.nc"
            extended.to_netcdf(path)
            result, _ = main_L2.run_l2_qc(path, metadata=self.metadata)

        self.assertEqual(result["TEMP_SENSOR_QC_L2"].values[0], 5)
        self.assertIn(5, result["TEMP_SENSOR_QC_L2"].attrs["flag_values"])
        self.assertEqual(
            result["TEMP_SENSOR_QC_L2"].attrs["conventions"],
            "EMSO OceanSITES v1.4",
        )

    def test_duplicate_source_qc_values_and_meanings_are_rejected(self):
        for flag_values, flag_meanings, message in [
            ([0, 1, 1], "unknown good_data suspect_data", "duplicate QC flag values"),
            ([0, 1, 2], "unknown good_data good_data", "duplicate QC flag meanings"),
        ]:
            source = xr.DataArray([0, 1, 2], dims="time", name="SOURCE_QC")
            source.attrs.update(
                {"flag_values": flag_values, "flag_meanings": flag_meanings}
            )
            with self.subTest(message=message), self.assertRaisesRegex(
                ValueError, message
            ):
                main_L2.qc_output_attributes(source)

    def test_missing_source_qc_variable_generates_no_qc_and_missing_flags(self):
        without_qc = self.dataset.drop_vars("TEMP_SENSOR_QC_L1")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "without_qc.nc"
            without_qc.to_netcdf(path)
            result, _ = main_L2.run_l2_qc(path, metadata=self.metadata)
        np.testing.assert_array_equal(
            result["TEMP_SENSOR_QC_L2"].values, [0, 0, 0, 9, 0, 0]
        )
        self.assertEqual(
            result["TEMP_SENSOR_QC_L2"].attrs["source_qc_variable"],
            "generated_no_qc_flags",
        )

    def test_incomplete_anomaly_is_rejected_before_processing(self):
        anomaly = {
            "anomaly_number": "A-003",
            "variable": "TEMP_SENSOR",
            "indices": [0],
            "evidence": ["visual_inspection"],
            "description": "Anomaly without justification",
            "correction_type": "none",
            "no_correction_reason": "natural_variability",
            "qc_action": "no_update",
        }
        with self.assertRaisesRegex(ValueError, "scientific_justification"):
            self._run([anomaly])

    def test_missing_flag_cannot_be_assigned_to_finite_data(self):
        anomaly = {
            "anomaly_number": "A-MISSING",
            "variable": "TEMP_SENSOR",
            "indices": [0],
            "evidence": ["visual_inspection"],
            "description": "Incorrect attempt to mark an existing value missing",
            "correction_type": "none",
            "no_correction_reason": "insufficient_or_conflicting_evidence",
            "qc_action": "missing",
            "scientific_justification": "Test flag validation",
        }
        with self.assertRaisesRegex(ValueError, "only target samples"):
            self._run([anomaly])

    def test_oxygen_adaptation_correction_is_restricted_to_oxygen(self):
        anomaly = {
            "anomaly_number": "A-004",
            "variable": "TEMP_SENSOR",
            "indices": [0, 1],
            "evidence": ["expert_knowledge"],
            "description": "Wrong variable correction",
            "correction_type": "oxygen_adaptation_time",
            "adaptation_time_seconds": 30,
            "method_approved": True,
            "smoothing_window": 3,
            "max_gap_seconds": 7200,
            "no_correction_reason": "not_applicable",
            "qc_action": "no_update",
            "scientific_justification": "Test validation",
        }
        with self.assertRaisesRegex(ValueError, "only valid for DOX"):
            self._run([anomaly])

    def test_oxygen_adaptation_correction_is_scoped_and_documented(self):
        anomaly = {
            "anomaly_number": "A-005",
            "variable": "DOX_SENSOR",
            "start_index": 1,
            "end_index": 4,
            "evidence": ["reference_samples"],
            "description": "Oxygen sensor response lag",
            "correction_type": "oxygen_adaptation_time",
            "adaptation_time_seconds": 3600,
            "method_approved": True,
            "smoothing_window": 3,
            "max_gap_seconds": 7200,
            "no_correction_reason": "not_applicable",
            "qc_action": "no_update",
            "scientific_justification": "Response time established by laboratory test",
        }
        result, audit = self._run([anomaly])

        self.assertEqual(result["DOX_SENSOR_L2"].values[0], 200.0)
        self.assertGreater(result["DOX_SENSOR_L2"].values[2], 203.0)
        self.assertEqual(result["DOX_SENSOR_L2"].values[5], 215.0)
        self.assertIn("adaptation_time_seconds", audit.loc[0, "correction_parameters"])
        self.assertIn("full_series_context", audit.loc[0, "correction_parameters"])

    def test_correction_boundary_uses_full_series_context_but_only_replaces_scope(self):
        values = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
        times = pd.date_range("2026-01-01", periods=5, freq="h")
        scope = np.array([False, False, True, False, False])

        oxygen, oxygen_parameters = main_L2.apply_anomaly_correction(
            values,
            {
                "correction_type": "oxygen_adaptation_time",
                "adaptation_time_seconds": 3600,
                "smoothing_window": 1,
                "max_gap_seconds": 7200,
            },
            scope,
            0,
            times,
        )
        shifted, shift_parameters = main_L2.apply_anomaly_correction(
            values,
            {
                "correction_type": "time_shift",
                "time_shift_seconds": 3600,
                "time_shift_mode": "resample_values_to_original_time",
            },
            scope,
            0,
            times,
        )

        np.testing.assert_allclose(oxygen, [0, 10, 30, 30, 40])
        np.testing.assert_allclose(shifted, [0, 10, 10, 30, 40])
        self.assertEqual(oxygen_parameters["boundary_policy"], "full_series_context")
        self.assertEqual(shift_parameters["boundary_policy"], "full_series_context")

    def test_multidimensional_time_shift_is_independent_per_series_and_scoped(self):
        values = np.array([[0.0, 100.0], [10.0, 110.0], [20.0, 120.0]])
        times = pd.date_range("2026-01-01", periods=3, freq="h")
        scope = np.array([[False, False], [True, False], [True, False]])
        corrected, _ = main_L2.apply_anomaly_correction(
            values,
            {
                "correction_type": "time_shift",
                "time_shift_seconds": 3600,
                "time_shift_mode": "resample_values_to_original_time",
            },
            scope,
            0,
            times,
        )
        np.testing.assert_allclose(
            corrected, [[0, 100], [0, 110], [10, 120]]
        )

    def test_multidimensional_qc_is_aligned_by_dimension_name(self):
        data = xr.DataArray(
            np.zeros((2, 3)), dims=("time", "depth"), name="TEMP_GRID"
        )
        qc = xr.DataArray(
            [[1, 2], [3, 4], [7, 8]],
            dims=("depth", "time"),
            name="TEMP_GRID_QC_L1",
        )
        aligned = main_L2._aligned_qc_values(qc, data)
        np.testing.assert_array_equal(aligned, [[1, 3, 7], [2, 4, 8]])

    def test_qc_with_different_dimensions_is_rejected_even_when_shape_matches(self):
        data = xr.DataArray(
            np.zeros((2, 2)), dims=("time", "depth"), name="TEMP_GRID"
        )
        qc = xr.DataArray(
            np.ones((2, 2)), dims=("time", "sensor"), name="TEMP_GRID_QC_L1"
        )
        with self.assertRaisesRegex(ValueError, "dimensions.*do not match"):
            main_L2._aligned_qc_values(qc, data)

    def test_oxygen_adaptation_requires_explicit_method_approval(self):
        anomaly = {
            "anomaly_number": "A-UNAPPROVED",
            "variable": "DOX_SENSOR",
            "indices": [1, 2],
            "evidence": ["reference_samples"],
            "description": "Oxygen sensor response lag",
            "correction_type": "oxygen_adaptation_time",
            "adaptation_time_seconds": 30,
            "smoothing_window": 3,
            "max_gap_seconds": 7200,
            "no_correction_reason": "not_applicable",
            "qc_action": "no_update",
            "scientific_justification": "Method has not yet been approved",
        }
        with self.assertRaisesRegex(ValueError, "experimental"):
            self._run([anomaly])

    def test_oxygen_adaptation_does_not_differentiate_across_gaps(self):
        times = pd.date_range("2026-01-01", periods=5, freq="h")
        values = np.array([1.0, 2.0, np.nan, 100.0, 101.0])
        corrected = main_L2._oxygen_adaptation_correction(
            values,
            pd.DatetimeIndex(times),
            time_axis=0,
            tau_seconds=3600,
            smoothing_window=1,
            max_gap_seconds=7200,
        )
        np.testing.assert_allclose(corrected[[0, 1, 3, 4]], [2.0, 3.0, 101.0, 102.0])
        self.assertTrue(np.isnan(corrected[2]))

    def test_time_shift_uses_documented_sign_convention(self):
        anomaly = {
            "anomaly_number": "A-006",
            "variable": "DOX_SENSOR",
            "start_index": 1,
            "end_index": 5,
            "evidence": ["independent_instrument"],
            "description": "Logger clock was one hour early",
            "correction_type": "time_shift",
            "time_shift_seconds": 3600,
            "time_shift_mode": "resample_values_to_original_time",
            "no_correction_reason": "not_applicable",
            "qc_action": "no_update",
            "scientific_justification": "Clock comparison confirmed the offset",
        }
        result, audit = self._run([anomaly])

        self.assertEqual(result["DOX_SENSOR_L2"].values[1], 200.0)
        self.assertEqual(result["DOX_SENSOR_L2"].values[5], 210.0)
        self.assertIn("added to source timestamps", audit.loc[0, "correction_parameters"])

    def test_dimension_selector_limits_anomaly_to_one_depth(self):
        data = xr.DataArray(
            np.ones((3, 2)),
            dims=("time", "depth"),
            coords={"time": self.times[:3], "depth": [10.0, 20.0]},
            name="TEMP_GRID",
        )
        anomaly = {
            "anomaly_number": "A-DEPTH",
            "start_index": 0,
            "end_index": 2,
            "dimension_selectors": {"depth": {"values": [20.0]}},
        }
        scope, _, _, definition, _, _ = main_L2.build_scope(data, anomaly)
        np.testing.assert_array_equal(scope[:, 0], [False, False, False])
        np.testing.assert_array_equal(scope[:, 1], [True, True, True])
        self.assertIn("dimension_selectors", definition)

    def test_external_climatology_logs_each_contiguous_period(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_path = root / "input_L1_QC.nc"
            climatology_path = root / "climatology.csv"
            self.dataset.to_netcdf(dataset_path)
            pd.DataFrame(
                [
                    {
                        "parameter": "TEMP",
                        "variable": "TEMP_SENSOR",
                        "emso_site": "TEST-SITE",
                        "instrument": "TEST-INSTRUMENT",
                        "month": 1,
                        "depth_min": np.nan,
                        "depth_max": np.nan,
                        "depth_units": np.nan,
                        "units": "degree_Celsius",
                        "climatology_min": 10.5,
                        "climatology_max": 14.5,
                        "source": "Published monthly climatology",
                        "scientific_justification": "Validated site-specific January bounds",
                    }
                ]
            ).to_csv(climatology_path, index=False)

            result, audit = main_L2.run_l2_qc(
                dataset_path,
                anomalies=[],
                metadata=self.metadata,
                climatology_config={
                    "enabled": True,
                    "file": str(climatology_path),
                    "qc_action": "suspect",
                },
            )

        climate_rows = audit[audit["auto_generated"]]
        self.assertEqual(len(climate_rows), 2)
        self.assertEqual(set(climate_rows["source_evidence"]), {'["climatology"]'})
        self.assertEqual(result["TEMP_SENSOR_QC_L2"].values[0], 3)
        self.assertEqual(result["TEMP_SENSOR_QC_L2"].values[5], 3)
        np.testing.assert_array_equal(
            result["TEMP_SENSOR_L2_climatology_check"].values,
            [2, 1, 1, 0, 1, 2],
        )
        self.assertEqual(
            result["TEMP_SENSOR_L2_climatology_check"].attrs["evaluated_count"], 5
        )
        self.assertIn("climatology_min", climate_rows.iloc[0]["correction_parameters"])

    def test_multidimensional_failures_are_separate_regions(self):
        failed = np.array(
            [
                [True, False],
                [True, True],
                [False, True],
            ]
        )
        regions = list(main_L2._failure_regions(failed, time_axis=0))
        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0][3], (0,))
        self.assertEqual(regions[1][3], (1,))

    def test_climatology_depth_bounds_only_evaluate_matching_depth(self):
        dataset = xr.Dataset(
            {
                "TEMP_GRID": (("time", "depth"), np.full((3, 2), 20.0)),
                "TEMP_GRID_QC_L1": (("time", "depth"), np.ones((3, 2))),
            },
            coords={"time": self.times[:3], "depth": [10.0, 20.0]},
            attrs={"site": "TEST-SITE", "instrument": "TEST-INSTRUMENT"},
        )
        dataset["TEMP_GRID"].attrs["units"] = "degree_Celsius"
        dataset["depth"].attrs["standard_name"] = "depth"
        dataset["depth"].attrs["units"] = "m"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_path = root / "grid_L1_QC.nc"
            climate_path = root / "climate.csv"
            dataset.to_netcdf(dataset_path)
            pd.DataFrame(
                [
                    {
                        "parameter": "TEMP",
                        "variable": "TEMP_GRID",
                        "emso_site": "TEST-SITE",
                        "instrument": "TEST-INSTRUMENT",
                        "month": 1,
                        "depth_min": 15,
                        "depth_max": 25,
                        "depth_units": "m",
                        "units": "degree_Celsius",
                        "climatology_min": 0,
                        "climatology_max": 15,
                        "source": "Depth climatology",
                        "scientific_justification": "Validated depth-specific bound",
                    }
                ]
            ).to_csv(climate_path, index=False)
            result, audit = main_L2.run_l2_qc(
                dataset_path,
                metadata=self.metadata,
                climatology_config={
                    "enabled": True,
                    "file": str(climate_path),
                    "qc_action": "no_update",
                },
            )

        status = result["TEMP_GRID_L2_climatology_check"].values
        np.testing.assert_array_equal(status[:, 0], [0, 0, 0])
        np.testing.assert_array_equal(status[:, 1], [2, 2, 2])
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit.loc[0, "n_flags_changed"], 0)
        self.assertIn('"depth_min": 15.0', audit.loc[0, "correction_parameters"])

    def test_climatology_rejects_incompatible_units(self):
        data = xr.DataArray(
            [10.0],
            dims=("time",),
            coords={"time": self.times[:1]},
            attrs={"units": "degree_Celsius"},
            name="TEMP_SENSOR",
        )
        climatology = pd.DataFrame(
            [
                {
                    "parameter": "TEMP",
                    "variable": "TEMP_SENSOR",
                    "emso_site": "TEST-SITE",
                    "instrument": "TEST-INSTRUMENT",
                    "month": 1,
                    "depth_min": np.nan,
                    "depth_max": np.nan,
                    "depth_units": np.nan,
                    "units": "kelvin",
                    "climatology_min": 270,
                    "climatology_max": 290,
                    "source": "Test",
                    "scientific_justification": "Test",
                }
            ]
        )
        metadata = {**self.metadata, "variable_units": "degree_Celsius"}
        with self.assertRaisesRegex(ValueError, "do not match"):
            main_L2.climatology_bounds(data, "TEMP", climatology, metadata)

    def test_climatology_rejects_conflicting_overlaps(self):
        data = self.dataset["TEMP_SENSOR"]
        rows = []
        for upper in (20.0, 21.0):
            rows.append(
                {
                    "parameter": "TEMP",
                    "variable": "TEMP_SENSOR",
                    "emso_site": "TEST-SITE",
                    "instrument": "TEST-INSTRUMENT",
                    "month": 1,
                    "depth_min": np.nan,
                    "depth_max": np.nan,
                    "depth_units": np.nan,
                    "units": "degree_Celsius",
                    "climatology_min": 0.0,
                    "climatology_max": upper,
                    "source": "Test",
                    "scientific_justification": "Test overlap handling",
                }
            )
        with self.assertRaisesRegex(ValueError, "Conflicting climatology upper bounds"):
            main_L2.climatology_bounds(
                data, "TEMP", pd.DataFrame(rows), self.metadata
            )

    def test_output_bundle_rejects_duplicate_audit_record(self):
        anomaly = {
            "anomaly_number": "A-DUPLICATE",
            "variable": "TEMP_SENSOR",
            "indices": [0],
            "evidence": ["visual_inspection"],
            "description": "One documented decision",
            "correction_type": "none",
            "no_correction_reason": "natural_variability",
            "qc_action": "no_update",
            "scientific_justification": "Confirmed as natural variability",
        }
        result, audit = self._run([anomaly])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output.nc"
            log = Path(tmp) / "audit.csv"
            main_L2.write_output_bundle(result, audit, output, log)
            with xr.open_dataset(output) as reopened:
                self.assertEqual(reopened.attrs["L2_run_id"], audit.loc[0, "run_id"])
                self.assertEqual(reopened["TEMP_SENSOR_QC_L2"].dtype, np.dtype("float32"))
                self.assertEqual(
                    reopened["TEMP_SENSOR_QC_L2"].encoding["_FillValue"], np.int8(-128)
                )
            persisted_audit = pd.read_csv(log)
            self.assertEqual(persisted_audit.loc[0, "run_id"], audit.loc[0, "run_id"])
            with self.assertRaisesRegex(ValueError, "already exist"):
                main_L2.write_output_bundle(result, audit, output, log)

    def test_output_bundle_restores_previous_pair_when_second_replace_fails(self):
        result, audit = self._run([])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output.nc"
            log = Path(tmp) / "audit.csv"
            output.write_bytes(b"previous-netcdf")
            pd.DataFrame(columns=main_L2.LOG_COLUMNS).to_csv(log, index=False)
            previous_output = output.read_bytes()
            previous_log = log.read_bytes()
            original_replace = Path.replace

            def fail_log_install(path, target):
                if path.name.endswith(".tmp") and Path(target) == log:
                    raise OSError("simulated audit-log replacement failure")
                return original_replace(path, target)

            with mock.patch.object(Path, "replace", autospec=True, side_effect=fail_log_install):
                with self.assertRaisesRegex(OSError, "simulated"):
                    main_L2.write_output_bundle(result, audit, output, log)

            self.assertEqual(output.read_bytes(), previous_output)
            self.assertEqual(log.read_bytes(), previous_log)

    def test_starter_config_is_populated_from_netcdf_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = root / "Data_L1" / "station_L1_QC.nc"
            input_file.parent.mkdir()
            self.dataset.to_netcdf(input_file)
            config_file = root / "l2_config.json"

            document = main_L2.generate_starter_config(input_file, config_file)

            self.assertEqual(document["metadata"]["emso_site"], "TEST-SITE")
            self.assertEqual(
                document["metadata"]["variable_units"]["TEMP_SENSOR"],
                "degree_Celsius",
            )
            self.assertEqual(document["metadata"]["data_operator"], "")
            self.assertEqual(document["metadata"]["qc_date"], "")
            self.assertTrue(config_file.is_file())
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                main_L2.generate_starter_config(input_file, config_file)

    def test_json_config_resolves_paths_relative_to_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_file = root / "l2_config.json"
            config_file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "input_file": "Data_L1/input.nc",
                        "output_file": "products/output.nc",
                        "correction_log": "logs/audit.csv",
                        "metadata": self.metadata,
                        "anomalies": [],
                        "climatology": {"enabled": False},
                    }
                ),
                encoding="utf-8",
            )
            config = main_L2.load_l2_config(config_file)
            self.assertEqual(config["input_file"], root / "Data_L1" / "input.nc")
            self.assertEqual(config["output_file"], root / "products" / "output.nc")
            self.assertEqual(config["correction_log"], root / "logs" / "audit.csv")

    def test_preflight_rejects_colliding_input_and_output_paths(self):
        config = {
            "input_file": Path("same.nc"),
            "output_file": Path("same.nc"),
            "correction_log": Path("audit.csv"),
            "metadata": self.metadata,
            "anomalies": [],
            "climatology": {"enabled": False},
        }
        with self.assertRaisesRegex(ValueError, "must be different paths"):
            main_L2.preflight_l2_run(config)

    def test_validate_only_cli_prints_preview_and_writes_no_products(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = root / "input_L1_QC.nc"
            output_file = root / "output.nc"
            audit_file = root / "audit.csv"
            config_file = root / "l2_config.json"
            self.dataset.to_netcdf(input_file)
            config_file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "input_file": input_file.name,
                        "output_file": output_file.name,
                        "correction_log": audit_file.name,
                        "metadata": self.metadata,
                        "anomalies": [],
                        "climatology": {"enabled": False},
                    }
                ),
                encoding="utf-8",
            )

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                status = main_L2.main(["--config", str(config_file), "--validate-only"])

            self.assertEqual(status, 0)
            self.assertIn("L2 validation successful", stdout.getvalue())
            self.assertIn("no files were written", stdout.getvalue())
            self.assertFalse(output_file.exists())
            self.assertFalse(audit_file.exists())

    def test_persisted_run_id_and_audit_records_are_verified(self):
        anomaly = {
            "anomaly_number": "A-VERIFY",
            "variable": "TEMP_SENSOR",
            "indices": [0],
            "evidence": ["visual_inspection"],
            "description": "Documented verification sample",
            "correction_type": "none",
            "no_correction_reason": "natural_variability",
            "qc_action": "no_update",
            "scientific_justification": "Used to verify bundle linkage",
        }
        result, audit = self._run([anomaly])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output.nc"
            log = Path(tmp) / "audit.csv"
            main_L2.write_output_bundle(result, audit, output, log)
            verification = main_L2.verify_output_bundle(
                output, log, result.attrs["L2_run_id"], audit
            )
        self.assertEqual(verification["run_id"], result.attrs["L2_run_id"])
        self.assertEqual(verification["records_verified"], 1)


if __name__ == "__main__":
    unittest.main()

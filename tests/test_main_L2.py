import tempfile
import unittest
from pathlib import Path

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
        self.assertEqual(audit.loc[0, "anomaly_number"], "A-001")
        self.assertEqual(audit.loc[0, "n_selected"], 2)
        self.assertEqual(audit.loc[0, "n_corrected"], 2)
        self.assertEqual(audit.loc[0, "n_flags_changed"], 2)
        self.assertIn("CR-01.pdf", audit.loc[0, "supporting_documents"])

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
            "no_correction_reason": "not_applicable",
            "qc_action": "no_update",
            "scientific_justification": "Response time established by laboratory test",
        }
        result, audit = self._run([anomaly])

        self.assertEqual(result["DOX_SENSOR_L2"].values[0], 200.0)
        self.assertGreater(result["DOX_SENSOR_L2"].values[2], 203.0)
        self.assertEqual(result["DOX_SENSOR_L2"].values[5], 215.0)
        self.assertIn("adaptation_time_seconds", audit.loc[0, "correction_parameters"])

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
            "no_correction_reason": "not_applicable",
            "qc_action": "no_update",
            "scientific_justification": "Clock comparison confirmed the offset",
        }
        result, audit = self._run([anomaly])

        self.assertEqual(result["DOX_SENSOR_L2"].values[1], 200.0)
        self.assertEqual(result["DOX_SENSOR_L2"].values[5], 210.0)
        self.assertIn("added to source timestamps", audit.loc[0, "correction_parameters"])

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
                        "month": 1,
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
        self.assertEqual(result["TEMP_SENSOR_L2_climatology_check"].values.sum(), 2)


if __name__ == "__main__":
    unittest.main()

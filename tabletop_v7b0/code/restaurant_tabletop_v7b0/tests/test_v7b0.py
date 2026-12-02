import json
import tempfile
import unittest
from pathlib import Path
from integration_v7b0 import (
    ReadSource, generate_audit, rows_for_export, validate_measured_transform,
    transform_preview, is_xyz
)
HERE=Path(__file__).resolve().parent.parent
SOURCE=ReadSource(HERE/"validation_data"/"v7a48")

class IntegrationHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit=generate_audit(SOURCE)
    def test_reference_challenge_pass(self):
        self.assertTrue(self.audit["v7a48_challenge_pass"])
        self.assertFalse(self.audit["robot_arm_safe"])
        self.assertFalse(self.audit["robot_transform_known"])
    def test_expected_counts(self):
        runs=self.audit["runs"]
        self.assertEqual((runs["empty"]["probe_accepted"],runs["empty"]["probe_rejected"]),(33,1))
        self.assertEqual((runs["opaque-on-point"]["probe_rejected"],runs["opaque-on-point"]["probe_not_evaluated"]),(33,1))
        self.assertEqual(runs["transparent-on-point"]["probe_rejected"],34)
        self.assertEqual(runs["restored"]["probe_accepted"],34)
    def test_no_robot_coordinates_exported(self):
        rows=rows_for_export(SOURCE)
        self.assertEqual(len(rows),136)
        self.assertTrue(all(r["robot_x_m"]==r["robot_y_m"]==r["robot_z_m"]=="" for r in rows))
        self.assertTrue(all(not r["placement_ready"] and not r["arm_safe"] for r in rows))
    def test_optical_frame_consistency(self):
        self.assertEqual(self.audit["camera_frame_ids"],["camera_color_optical_frame"])
    def test_manifest_present(self):
        self.assertTrue(all(len(v)==64 for v in self.audit["calibration_sha256"].values()))
    def test_missing_transform_verification_is_rejected(self):
        obj={"operator_verified":False}
        with self.assertRaisesRegex(ValueError,"operator_verified"):
            validate_measured_transform(obj,"camera_color_optical_frame")
    def test_bad_rotation_is_rejected(self):
        obj={"operator_verified":True,"camera_frame_id":"camera_color_optical_frame",
             "robot_base_frame_id":"base_link","measurement_method":"physical_measurement",
             "mounting_configuration_id":"fixed_v1",
             "T_robot_base_from_camera_optical":[[2,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}
        with self.assertRaisesRegex(ValueError,"orthonormal"):
            validate_measured_transform(obj,"camera_color_optical_frame")
    def test_unit_matrix_only_allowed_with_explicit_measurement(self):
        obj={"operator_verified":True,"camera_frame_id":"camera_color_optical_frame",
             "robot_base_frame_id":"base_link","measurement_method":"measured_with_target",
             "mounting_configuration_id":"example_fixture_v1",
             "T_robot_base_from_camera_optical":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}
        self.assertEqual(validate_measured_transform(obj,"camera_color_optical_frame")[3],[0,0,0,1])
        preview=transform_preview(SOURCE,obj)
        self.assertFalse(preview["points"][0]["arm_safe"])
        self.assertFalse(preview["points"][0]["pose_verified"])
    def test_nonfinite_rejected(self):
        self.assertFalse(is_xyz([1,2,float("nan")]))
        self.assertFalse(is_xyz([1,2]))
if __name__=="__main__":
    unittest.main()

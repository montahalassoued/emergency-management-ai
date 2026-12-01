import unittest

from emergency_management import (
    Assignment,
    Environment,
    Patient,
    PatientStatus,
    Resource,
    ResourceKind,
    ResourceStatus,
    VitalSigns,
)


class EnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = Environment(
            patients={"P1": Patient(id="P1", age=72)},
            resources={
                "ICU1": Resource(id="ICU1", kind=ResourceKind.ICU_BED),
                "D1": Resource(id="D1", kind=ResourceKind.DOCTOR),
            },
        )

    def test_assignment_updates_patient_and_resource_state(self) -> None:
        self.environment.assign_resource("P1", "ICU1")

        self.assertEqual(self.environment.patients["P1"].status, PatientStatus.ICU)
        self.assertEqual(self.environment.resources["ICU1"].status, ResourceStatus.ASSIGNED)
        self.assertIn(Assignment("P1", "ICU1"), self.environment.assignments)

    def test_resource_cannot_be_assigned_to_two_patients(self) -> None:
        self.environment.add_patient(Patient(id="P2", age=45))
        self.environment.assign_resource("P1", "D1")

        with self.assertRaisesRegex(ValueError, "resource is not available"):
            self.environment.assign_resource("P2", "D1")

    def test_update_rejects_invalid_vitals_without_partial_update(self) -> None:
        with self.assertRaisesRegex(ValueError, "oxygen_saturation_pct"):
            self.environment.update_patient(
                "P1",
                age=73,
                vital_updates={"oxygen_saturation_pct": 101},
            )

        self.assertEqual(self.environment.patients["P1"].age, 72)
        self.assertIsNone(self.environment.patients["P1"].vitals.oxygen_saturation_pct)

    def test_release_returns_unassigned_patient_to_waiting(self) -> None:
        self.environment.assign_resource("P1", "D1")
        self.environment.release_resource("D1")

        self.assertEqual(self.environment.patients["P1"].status, PatientStatus.WAITING)
        self.assertEqual(self.environment.resources["D1"].status, ResourceStatus.AVAILABLE)

    def test_releasing_icu_bed_preserves_other_assignments(self) -> None:
        self.environment.assign_resource("P1", "D1")
        self.environment.assign_resource("P1", "ICU1")
        self.environment.release_resource("ICU1")

        self.assertEqual(self.environment.patients["P1"].status, PatientStatus.UNDER_TREATMENT)
        self.assertEqual(self.environment.resources["D1"].status, ResourceStatus.ASSIGNED)

    def test_round_trip_preserves_assignments_and_symbolic_facts(self) -> None:
        self.environment.assign_resource("P1", "D1")
        restored = Environment.from_dict(self.environment.to_dict())

        self.assertEqual(restored.to_dict(), self.environment.to_dict())
        self.assertIn(
            {"predicate": "AssignedTo", "arguments": ["P1", "D1"]},
            restored.to_facts(),
        )

    def test_resource_status_must_match_assignments(self) -> None:
        with self.assertRaisesRegex(ValueError, "status and assignments disagree"):
            Environment(
                patients={"P1": Patient(id="P1", age=72)},
                resources={
                    "D1": Resource(
                        id="D1",
                        kind=ResourceKind.DOCTOR,
                        status=ResourceStatus.ASSIGNED,
                    )
                },
            )

    def test_vitals_reject_out_of_range_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "heart_rate_bpm"):
            VitalSigns(heart_rate_bpm=0)


if __name__ == "__main__":
    unittest.main()

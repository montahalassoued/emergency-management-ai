"""Core state model for the emergency-management simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class PatientStatus(str, Enum):
    WAITING = "waiting"
    UNDER_TREATMENT = "under_treatment"
    ICU = "icu"
    DISCHARGED = "discharged"


class ResourceKind(str, Enum):
    DOCTOR = "doctor"
    NURSE = "nurse"
    EMERGENCY_BED = "emergency_bed"
    ICU_BED = "icu_bed"
    EQUIPMENT = "equipment"
    EXAM_ROOM = "exam_room"


class ResourceStatus(str, Enum):
    AVAILABLE = "available"
    ASSIGNED = "assigned"
    UNAVAILABLE = "unavailable"


@dataclass
class VitalSigns:
    heart_rate_bpm: int | None = None
    systolic_bp_mmhg: int | None = None
    diastolic_bp_mmhg: int | None = None
    oxygen_saturation_pct: float | None = None
    temperature_c: float | None = None
    respiratory_rate_bpm: int | None = None

    def __post_init__(self) -> None:
        self._check_range("heart_rate_bpm", self.heart_rate_bpm, 20, 250)
        self._check_range("systolic_bp_mmhg", self.systolic_bp_mmhg, 40, 300)
        self._check_range("diastolic_bp_mmhg", self.diastolic_bp_mmhg, 20, 200)
        self._check_range("oxygen_saturation_pct", self.oxygen_saturation_pct, 0, 100)
        self._check_range("temperature_c", self.temperature_c, 25, 45)
        self._check_range("respiratory_rate_bpm", self.respiratory_rate_bpm, 1, 80)

    @staticmethod
    def _check_range(name: str, value: int | float | None, minimum: int, maximum: int) -> None:
        if value is not None and not minimum <= value <= maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}")


@dataclass
class Patient:
    id: str
    age: int
    symptoms: list[str] = field(default_factory=list)
    vitals: VitalSigns = field(default_factory=VitalSigns)
    status: PatientStatus = PatientStatus.WAITING

    def __post_init__(self) -> None:
        _require_text("patient id", self.id)
        if not 0 <= self.age <= 130:
            raise ValueError("patient age must be between 0 and 130")
        self.symptoms = [_require_text("symptom", symptom) for symptom in self.symptoms]
        if len(set(self.symptoms)) != len(self.symptoms):
            raise ValueError("patient symptoms must be unique")
        if self.status == PatientStatus.DISCHARGED:
            raise ValueError("new patients cannot start as discharged")


@dataclass
class Resource:
    id: str
    kind: ResourceKind
    status: ResourceStatus = ResourceStatus.AVAILABLE
    specialty: str | None = None

    def __post_init__(self) -> None:
        _require_text("resource id", self.id)
        if self.specialty is not None:
            self.specialty = _require_text("specialty", self.specialty)


@dataclass
class Assignment:
    patient_id: str
    resource_id: str

    def __post_init__(self) -> None:
        _require_text("patient id", self.patient_id)
        _require_text("resource id", self.resource_id)


@dataclass
class Environment:
    patients: dict[str, Patient] = field(default_factory=dict)
    resources: dict[str, Resource] = field(default_factory=dict)
    assignments: list[Assignment] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Environment:
        patients = {
            entry["id"]: Patient(
                id=entry["id"],
                age=entry["age"],
                symptoms=entry.get("symptoms", []),
                vitals=VitalSigns(**entry.get("vitals", {})),
                status=PatientStatus(entry.get("status", PatientStatus.WAITING.value)),
            )
            for entry in data.get("patients", [])
        }
        resources = {
            entry["id"]: Resource(
                id=entry["id"],
                kind=ResourceKind(entry["kind"]),
                status=ResourceStatus(entry.get("status", ResourceStatus.AVAILABLE.value)),
                specialty=entry.get("specialty"),
            )
            for entry in data.get("resources", [])
        }
        assignments = [
            Assignment(patient_id=entry["patient_id"], resource_id=entry["resource_id"])
            for entry in data.get("assignments", [])
        ]
        return cls(patients=patients, resources=resources, assignments=assignments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "patients": [
                {
                    "id": patient.id,
                    "age": patient.age,
                    "symptoms": list(patient.symptoms),
                    "vitals": asdict(patient.vitals),
                    "status": patient.status.value,
                }
                for patient in self.patients.values()
            ],
            "resources": [
                {
                    "id": resource.id,
                    "kind": resource.kind.value,
                    "status": resource.status.value,
                    "specialty": resource.specialty,
                }
                for resource in self.resources.values()
            ],
            "assignments": [asdict(assignment) for assignment in self.assignments],
        }

    def validate(self) -> None:
        for key, patient in self.patients.items():
            if key != patient.id:
                raise ValueError(f"patient map key {key!r} does not match patient id {patient.id!r}")
        for key, resource in self.resources.items():
            if key != resource.id:
                raise ValueError(f"resource map key {key!r} does not match resource id {resource.id!r}")

        assigned_resource_ids: set[str] = set()
        assigned_patient_ids: set[str] = set()
        for assignment in self.assignments:
            if assignment.patient_id not in self.patients:
                raise ValueError(f"unknown patient in assignment: {assignment.patient_id}")
            if assignment.resource_id not in self.resources:
                raise ValueError(f"unknown resource in assignment: {assignment.resource_id}")
            if assignment.resource_id in assigned_resource_ids:
                raise ValueError(f"resource is assigned more than once: {assignment.resource_id}")
            assigned_resource_ids.add(assignment.resource_id)
            assigned_patient_ids.add(assignment.patient_id)

        for resource_id, resource in self.resources.items():
            has_assignment = resource_id in assigned_resource_ids
            if has_assignment != (resource.status == ResourceStatus.ASSIGNED):
                raise ValueError(f"resource status and assignments disagree for {resource_id}")

        for patient_id, patient in self.patients.items():
            if patient.status == PatientStatus.DISCHARGED and patient_id in assigned_patient_ids:
                raise ValueError(f"discharged patient still has assigned resources: {patient_id}")

    def add_patient(self, patient: Patient) -> None:
        if patient.id in self.patients:
            raise ValueError(f"patient already exists: {patient.id}")
        self.patients[patient.id] = patient

    def add_resource(self, resource: Resource) -> None:
        if resource.id in self.resources:
            raise ValueError(f"resource already exists: {resource.id}")
        self.resources[resource.id] = resource

    def update_patient(
        self,
        patient_id: str,
        *,
        age: int | None = None,
        symptom_additions: list[str] | None = None,
        symptom_removals: list[str] | None = None,
        vital_updates: dict[str, int | float | None] | None = None,
    ) -> None:
        patient = self._patient(patient_id)
        if patient.status == PatientStatus.DISCHARGED:
            raise ValueError(f"cannot update discharged patient: {patient_id}")
        updated_age = patient.age
        if age is not None:
            if not 0 <= age <= 130:
                raise ValueError("patient age must be between 0 and 130")
            updated_age = age

        updated_symptoms = list(patient.symptoms)
        for symptom in symptom_removals or []:
            symptom = _require_text("symptom", symptom)
            if symptom not in updated_symptoms:
                raise ValueError(f"patient does not have symptom: {symptom}")
            updated_symptoms.remove(symptom)
        for symptom in symptom_additions or []:
            symptom = _require_text("symptom", symptom)
            if symptom in updated_symptoms:
                raise ValueError(f"patient already has symptom: {symptom}")
            updated_symptoms.append(symptom)

        updated_vitals = patient.vitals
        if vital_updates:
            valid_fields = set(VitalSigns.__dataclass_fields__)
            unknown_fields = set(vital_updates) - valid_fields
            if unknown_fields:
                raise ValueError(f"unknown vital sign field(s): {', '.join(sorted(unknown_fields))}")
            vital_values = asdict(patient.vitals)
            vital_values.update(vital_updates)
            updated_vitals = VitalSigns(**vital_values)

        patient.age = updated_age
        patient.symptoms = updated_symptoms
        patient.vitals = updated_vitals

    def set_resource_availability(self, resource_id: str, available: bool) -> None:
        resource = self._resource(resource_id)
        if resource.status == ResourceStatus.ASSIGNED:
            raise ValueError(f"cannot change availability while resource is assigned: {resource_id}")
        resource.status = ResourceStatus.AVAILABLE if available else ResourceStatus.UNAVAILABLE

    def assign_resource(self, patient_id: str, resource_id: str) -> None:
        patient = self._patient(patient_id)
        resource = self._resource(resource_id)
        if patient.status == PatientStatus.DISCHARGED:
            raise ValueError(f"cannot assign a resource to a discharged patient: {patient_id}")
        if resource.status != ResourceStatus.AVAILABLE:
            raise ValueError(f"resource is not available: {resource_id}")

        self.assignments.append(Assignment(patient_id=patient_id, resource_id=resource_id))
        resource.status = ResourceStatus.ASSIGNED
        if resource.kind == ResourceKind.ICU_BED:
            patient.status = PatientStatus.ICU
        elif patient.status == PatientStatus.WAITING:
            patient.status = PatientStatus.UNDER_TREATMENT
        self.validate()

    def release_resource(self, resource_id: str) -> None:
        resource = self._resource(resource_id)
        assignment = next(
            (item for item in self.assignments if item.resource_id == resource_id),
            None,
        )
        if assignment is None:
            raise ValueError(f"resource is not assigned: {resource_id}")

        self.assignments.remove(assignment)
        resource.status = ResourceStatus.AVAILABLE
        patient = self._patient(assignment.patient_id)
        remaining_resources = [
            self.resources[item.resource_id]
            for item in self.assignments
            if item.patient_id == patient.id
        ]
        if any(item.kind == ResourceKind.ICU_BED for item in remaining_resources):
            patient.status = PatientStatus.ICU
        elif remaining_resources:
            patient.status = PatientStatus.UNDER_TREATMENT
        else:
            patient.status = PatientStatus.WAITING
        self.validate()

    def discharge_patient(self, patient_id: str) -> None:
        patient = self._patient(patient_id)
        if any(item.patient_id == patient_id for item in self.assignments):
            raise ValueError("release all assigned resources before discharging the patient")
        patient.status = PatientStatus.DISCHARGED

    def to_facts(self) -> list[dict[str, Any]]:
        """Return Block 1 facts in a simple predicate-and-arguments representation."""
        facts: list[dict[str, Any]] = []

        def add(predicate: str, *arguments: str | int | float) -> None:
            facts.append({"predicate": predicate, "arguments": list(arguments)})

        for patient in self.patients.values():
            add("Patient", patient.id)
            add("Age", patient.id, patient.age)
            add("PatientStatus", patient.id, patient.status.value)
            if patient.status == PatientStatus.WAITING:
                add("WaitingPatient", patient.id)
            elif patient.status in (PatientStatus.UNDER_TREATMENT, PatientStatus.ICU):
                add("PatientUnderTreatment", patient.id)
            for symptom in patient.symptoms:
                add("HasSymptom", patient.id, symptom)
            for name, value in asdict(patient.vitals).items():
                if value is not None:
                    add(name, patient.id, value)

        for resource in self.resources.values():
            add("Resource", resource.id)
            add("ResourceType", resource.id, resource.kind.value)
            add("ResourceStatus", resource.id, resource.status.value)
            if resource.specialty:
                add("Specialty", resource.id, resource.specialty)
            if resource.status == ResourceStatus.AVAILABLE:
                add("Available", resource.id)

        for assignment in self.assignments:
            add("AssignedTo", assignment.patient_id, assignment.resource_id)
        return facts

    def summary(self) -> dict[str, int]:
        return {
            "patients": len(self.patients),
            "waiting_patients": sum(
                patient.status == PatientStatus.WAITING for patient in self.patients.values()
            ),
            "resources": len(self.resources),
            "available_resources": sum(
                resource.status == ResourceStatus.AVAILABLE for resource in self.resources.values()
            ),
            "assignments": len(self.assignments),
        }

    def _patient(self, patient_id: str) -> Patient:
        try:
            return self.patients[patient_id]
        except KeyError as error:
            raise ValueError(f"unknown patient: {patient_id}") from error

    def _resource(self, resource_id: str) -> Resource:
        try:
            return self.resources[resource_id]
        except KeyError as error:
            raise ValueError(f"unknown resource: {resource_id}") from error


def _require_text(label: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()

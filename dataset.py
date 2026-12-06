"""Block 3: synthetic patient dataset for risk prediction.

No real patient data is used. Each synthetic patient gets a risk class
(Low, Medium, High, Critical) and then a short time series of vital signs
(``SEQUENCE_LENGTH`` readings) whose severity depends on that class:

* the *current state* (last reading + age + symptoms) is what the Machine
  Learning models see;
* the *whole sequence* is what the Deep Learning model (GRU) sees.

The classes overlap on purpose in the current state. A Critical patient can
look like a High one at the last reading but be getting worse quickly, and a
High patient can look severe but be recovering. Only the trend separates those
cases, which is why the temporal model has something to add.

The numbers are simplified teaching values for a simulation, not medical
knowledge.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
PATIENTS_CSV = DATA_DIR / "patients.csv"
SERIES_CSV = DATA_DIR / "vital_series.csv"

RISK_LEVELS = ("Low", "Medium", "High", "Critical")
SEQUENCE_LENGTH = 5

# Block 1 field names, so a Patient from the environment maps directly onto a row.
VITAL_FIELDS = (
    "heart_rate_bpm",
    "systolic_bp_mmhg",
    "oxygen_saturation_pct",
    "respiratory_rate_bpm",
    "temperature_c",
)
SYMPTOMS = ("ChestPain", "ShortnessOfBreath", "Fever", "AbdominalPain", "Confusion")
SYMPTOM_COLUMNS = ("chest_pain", "shortness_of_breath", "fever", "abdominal_pain", "confusion")
FEATURES = ("age", *VITAL_FIELDS, *SYMPTOM_COLUMNS)

CLASS_SHARE = (0.40, 0.30, 0.20, 0.10)  # imbalanced, as in a real emergency department


def _severity_paths(rng: np.random.Generator, label: int) -> np.ndarray:
    """Severity in [0, 1] at each time step, shaped by the class."""
    t = np.arange(SEQUENCE_LENGTH)
    if label == 0:  # Low: mild and stable
        start, trend = rng.normal(0.08, 0.06), rng.normal(0.0, 0.015)
    elif label == 1:  # Medium: moderate, slowly drifting
        start, trend = rng.normal(0.25, 0.09), rng.normal(0.015, 0.02)
    elif label == 2:
        if rng.random() < 0.3:  # High but recovering: severe start, improving
            start, trend = rng.normal(0.75, 0.08), rng.normal(-0.06, 0.02)
        else:  # High: serious, getting slightly worse
            start, trend = rng.normal(0.48, 0.09), rng.normal(0.025, 0.02)
    else:
        if rng.random() < 0.6:  # Critical by deterioration: looks like High now, but declining fast
            start, trend = rng.normal(0.22, 0.08), rng.normal(0.11, 0.025)
        else:  # Critical and already severe
            start, trend = rng.normal(0.80, 0.08), rng.normal(0.01, 0.02)
    return np.clip(start + trend * t, 0.0, 1.0)


def _vitals(rng: np.random.Generator, severity: np.ndarray, has_fever: bool) -> np.ndarray:
    """Vital-sign series (time, channel) for one patient, in VITAL_FIELDS order."""
    # Patients deteriorate in different ways: some mostly in SpO2, others in BP...
    weight = rng.uniform(0.8, 1.2, size=4)
    s = np.clip(severity[:, None] * weight[None, :], 0.0, 1.0)
    n = len(severity)
    heart_rate = 75 + 70 * s[:, 0] + rng.normal(0, 5, n)
    systolic = 125 - 55 * s[:, 1] + rng.normal(0, 6, n)
    spo2 = np.minimum(100, 98 - 14 * s[:, 2] + rng.normal(0, 1.0, n))
    respiratory = 14 + 16 * s[:, 3] + rng.normal(0, 1.5, n)
    fever_level = rng.uniform(1.0, 2.5) if has_fever else 0.0
    temperature = 36.8 + fever_level + rng.normal(0, 0.25, n)
    series = np.stack([heart_rate, systolic, spo2, respiratory, temperature], axis=1)
    return np.round(series, 1)


def generate(n_patients: int = 3000, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """Return (snapshot rows, series rows) for ``n_patients`` synthetic patients."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(RISK_LEVELS), size=n_patients, p=CLASS_SHARE)
    snapshots: list[dict] = []
    series_rows: list[dict] = []
    for index, label in enumerate(labels):
        patient_id = f"S{index + 1:04d}"
        age = int(np.clip(rng.normal((40, 50, 60, 66)[label], 17), 18, 95))
        has_fever = rng.random() < (0.15, 0.30, 0.35, 0.40)[label]
        severity = _severity_paths(rng, label)
        series = _vitals(rng, severity, has_fever)
        for t, reading in enumerate(series):
            series_rows.append({"patient_id": patient_id, "t": t + 1, **dict(zip(VITAL_FIELDS, reading.tolist()))})

        current = dict(zip(VITAL_FIELDS, series[-1].tolist()))
        hypoxic = (98 - current["oxygen_saturation_pct"]) / 14
        symptoms = {
            "chest_pain": rng.random() < (0.05, 0.15, 0.30, 0.40)[label],
            "shortness_of_breath": rng.random() < 0.1 + 0.7 * np.clip(hypoxic, 0, 1),
            "fever": has_fever,
            "abdominal_pain": rng.random() < (0.20, 0.20, 0.10, 0.08)[label],
            "confusion": rng.random() < (0.01, 0.03, 0.08, 0.20)[label],
        }
        # Real records are incomplete: some measurements were never taken.
        if rng.random() < 0.05:
            current["respiratory_rate_bpm"] = None
        if rng.random() < 0.03:
            current["temperature_c"] = None
        snapshots.append(
            {
                "patient_id": patient_id,
                "age": age,
                **current,
                **{name: int(value) for name, value in symptoms.items()},
                "risk": RISK_LEVELS[label],
            }
        )
    return snapshots, series_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})


def load_snapshots(path: Path = PATIENTS_CSV) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (patient ids, feature matrix with NaN for missing values, label indices)."""
    ids, rows, labels = [], [], []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            ids.append(row["patient_id"])
            rows.append([float(row[name]) if row[name] != "" else np.nan for name in FEATURES])
            labels.append(RISK_LEVELS.index(row["risk"]))
    return ids, np.array(rows, dtype=float), np.array(labels, dtype=int)


def load_series(ids: list[str], path: Path = SERIES_CSV) -> np.ndarray:
    """Return an array (patients, SEQUENCE_LENGTH, channels) in the order of ``ids``."""
    by_patient: dict[str, list[tuple[int, list[float]]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            by_patient.setdefault(row["patient_id"], []).append(
                (int(row["t"]), [float(row[name]) for name in VITAL_FIELDS])
            )
    return np.array([[reading for _, reading in sorted(by_patient[pid])] for pid in ids], dtype=float)


def main() -> None:
    snapshots, series = generate()
    write_csv(PATIENTS_CSV, snapshots)
    write_csv(SERIES_CSV, series)
    counts = {level: sum(row["risk"] == level for row in snapshots) for level in RISK_LEVELS}
    print(f"Wrote {len(snapshots)} patients to {PATIENTS_CSV} and {len(series)} readings to {SERIES_CSV}")
    print("Class counts:", counts)


if __name__ == "__main__":
    main()

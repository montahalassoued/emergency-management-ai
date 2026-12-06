# Block 1 – Intelligent agent, environment and knowledge representation

**Question addressed:** what does the intelligent agent know about its
environment, and how can this environment be represented computationally?

Code: `emergency_management.py` (model), `main.py` (command-line interface),
`data/initial_state.json` (starting scenario), tests in
`tests/test_emergency_management.py`.

## 1. The agent and its environment

| Property | Our emergency department |
|---|---|
| Agent | a decision-support agent for the department (not a robot): it perceives the state, decides on allocations and plans, and acts by reserving resources |
| Percepts | patient arrivals, symptoms, vital-sign readings, resource availability |
| Actions | assign / release a resource, reserve a bed, evaluate, transfer, monitor (Block 5) |
| Observable | fully observable in the simulation: the agent reads the complete state |
| Deterministic | actions are deterministic, but the environment changes on its own (new patients, failures, deterioration) |
| Dynamic | yes: the state can change while a plan is executed (Block 6) |
| Discrete | yes: one action per time step, finite sets of patients and resources |
| Single agent | yes |

The agent's objectives, which Block 4 turns into a cost function:

1. serve the most urgent patients first and keep critical patients from waiting;
2. give each patient the care they require (ICU, specialist, monitoring) rather than a substitute;
3. use scarce resources (ICU beds, specialists) only where they are needed.

## 2. Representation

The state is an `Environment` made of typed Python dataclasses. Every value is
checked when it is created, so an invalid state cannot be built.

| Entity | Attributes | Constraints |
|---|---|---|
| `Patient` | id, age, symptoms, vitals, status | age 0–130, unique symptoms, cannot start as discharged |
| `VitalSigns` | heart rate, systolic / diastolic pressure, SpO2, temperature, respiratory rate (each optional) | plausible physiological ranges (e.g. SpO2 0–100, temperature 25–45 °C) |
| `Resource` | id, kind, status, specialty | kind ∈ doctor, nurse, emergency_bed, icu_bed, equipment, exam_room |
| `Assignment` | patient id, resource id | a resource is assigned to at most one patient |
| `PatientStatus` | waiting, under_treatment, icu, discharged | |
| `ResourceStatus` | available, assigned, unavailable | status and assignments must agree |

`Environment.validate()` checks the whole state together: every assignment
refers to a known patient and resource, a resource marked `assigned` has
exactly one assignment, and an `available` or `unavailable` resource has none.

### Operations (the transition model used by the other blocks)

| Operation | Effect |
|---|---|
| `add_patient`, `add_resource` | a new patient arrives / a new resource is added |
| `update_patient` | new symptoms or a new vital-sign reading |
| `assign_resource(P, R)` | R must be available; R becomes assigned to P and P goes under treatment (or to the ICU for an ICU bed) |
| `release_resource(R)` | R becomes available again |
| `set_resource_availability(R, available)` | a resource goes out of service or comes back |
| `discharge_patient(P)` | only once P holds no resource |

## 3. From the representation to symbolic facts

`Environment.to_facts()` exports the state as predicate/arguments facts, which
Block 2 loads into its Knowledge Base:

```
Patient(P1)              Age(P1, 72)               WaitingPatient(P1)
HasSymptom(P1, ChestPain)                          HasSymptom(P1, ShortnessOfBreath)
SystolicBP(P1, 90)       OxygenSaturation(P1, 88)  HeartRate(P1, 125)
Resource(ICU1)           ResourceType(ICU1, icu_bed)                 Available(ICU1)
Resource(D1)             ResourceType(D1, doctor)  Specialty(D1, cardiology)
AssignedTo(P1, D1)       PatientUnderTreatment(P1)
```

The same state therefore has two views. The object model keeps the
constraints and is changed by actions. The facts are what the reasoning
engine works on.

## 4. Structured interface

The project uses no LLM, so information enters through a command-line
interface (`main.py`) or JSON files. Each command checks its input, updates
the environment, and saves it:

```text
python main.py --state data/initial_state.json show
python main.py --state data/initial_state.json facts
python main.py --state data/initial_state.json add-patient --id P3 --age 30 --symptom AbdominalPain
python main.py --state data/initial_state.json update-patient --id P1 --heart-rate-bpm 132 --oxygen-saturation-pct 87
python main.py --state data/initial_state.json assign --patient P1 --resource ICU1
python main.py --state data/initial_state.json release --resource ICU1
python main.py --state data/initial_state.json resource-availability --id ICU1 --unavailable
```

Block 6 scenarios use the same JSON format (`environment`, plus `events` that
call these operations), so a new patient or a broken ICU bed goes through
the same validated path as manual input.

## 5. Limitations

* Time is not represented in the state itself. Vital-sign histories are kept
  separately (`data/vitals_history.json`) for the Deep Learning component.
* Nurses are represented, but no rule in Block 2 requires one yet.
* Symptoms are free names. A controlled vocabulary would prevent spelling
  variants (`Fever` vs `fever`) from being treated as different symptoms.

# GL4 Integrated Intelligent Agent for Emergency Management

This project is an educational prototype for a simulated emergency department.
Its goal is to bring several Artificial Intelligence techniques together in
one agent that represents the environment, reasons about its state, learns from
patient data, allocates limited resources, generates plans, and adapts when the
environment changes.

The project is being developed in six blocks:

1. **Intelligent agent, environment, and knowledge representation** — model
   patients, symptoms, vital measurements, staff, beds, equipment, availability,
   assignments, and patient states. Provide a structured interface for creating
   and updating the environment.
2. **Logical reasoning** — use facts and rules to derive conclusions, and
   demonstrate deduction, unification, and resolution with inference traces.
3. **Machine learning and deep learning** — estimate risk from structured
   patient data and analyze temporal measurements. Add model outputs to the
   knowledge base as evidence for subsequent reasoning.
4. **Search and resource allocation** — explore valid allocations under
   resource constraints, compare at least two search strategies, and evaluate
   their results.
5. **Planning and decision-making** — generate an ordered sequence of actions
   with explicit preconditions and effects to achieve the selected allocation.
6. **Integration and dynamic adaptation** — connect the components into one
   agent and demonstrate how it revises its reasoning, allocation, and plan
   after a change in the environment.

## Current implementation

**Block 1 is implemented; Blocks 2–6 are planned.** The current Python
command-line prototype stores the environment as JSON and can add or update
patients and resources, track availability and assignments, and export the
state as predicate/arguments facts for the reasoning component.

This is an educational simulation and decision-support prototype only. It must
not be used for real medical diagnosis or treatment recommendations.

## Requirements

Python 3.10 or later; no third-party packages are required.

## Run the current Block 1 prototype

From the project directory:

```text
python main.py --state data\initial_state.json show
python main.py --state data\initial_state.json facts
python main.py --state data\initial_state.json add-patient --id P3 --age 30 --symptom AbdominalPain
python main.py --state data\initial_state.json update-patient --id P1 --heart-rate-bpm 132 --oxygen-saturation-pct 87
python main.py --state data\initial_state.json assign --patient P1 --resource ICU1
python main.py --state data\initial_state.json release --resource ICU1
python main.py --state data\initial_state.json resource-availability --id ICU1 --unavailable
```

Each modifying command saves the updated environment to the selected JSON
file. Use `--state path\to\file.json` to work with a separate scenario. For
example, `data\initial_state.json` is the supplied starting scenario. A
resource may be assigned to at most one patient; availability and assignment
status are validated together.

## Run tests

```text
python -m unittest discover -s tests -v
```

## Intended end-to-end workflow

The completed agent is intended to:

1. Receive or update structured emergency-environment data.
2. Produce risk evidence from the ML and temporal DL components.
3. Add that evidence to the knowledge base and derive requirements using
   logical rules.
4. Search for a valid allocation of available resources.
5. Plan a valid ordered sequence of actions for that allocation.
6. Re-run the relevant steps when a patient or resource state changes.

This workflow describes the project objective; only the Block 1 environment
model and CLI are implemented so far.

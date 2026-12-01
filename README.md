# Emergency Management AI Simulation — Block 1

This starter implements Block 1 of the GL4 project: an editable representation
of a simulated emergency department and a JSON-based command-line interface.
It models patients, symptoms, vital measurements, staff, beds, equipment,
availability, assignments, and patient status. The `facts` command exports a
simple predicate/arguments representation that later reasoning components can
consume.

This is an educational simulation and is not a medical diagnostic or treatment
system.

## Requirements

Python 3.10 or later; no third-party packages are required.

## Try it

From the project directory:

```text
python main.py --state data/initial_state.json show
python main.py --state data/initial_state.json facts
python main.py --state data/initial_state.json add-patient --id P3 --age 30 --symptom AbdominalPain
python main.py --state data/initial_state.json update-patient --id P1 --heart-rate-bpm 132 --oxygen-saturation-pct 87
python main.py --state data/initial_state.json assign --patient P1 --resource ICU1
python main.py --state data/initial_state.json release --resource ICU1
python main.py --state data/initial_state.json resource-availability --id ICU1 --unavailable
```

Each modifying command saves the updated environment to the selected JSON
file. Use `--state path\to\file.json` to work with a separate scenario. A
resource may be assigned to at most one patient; availability and assignment
status are validated together.

Run the focused tests with:

```text
python -m unittest discover -s tests -v
```

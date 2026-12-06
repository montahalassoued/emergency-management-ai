# Integrated Intelligent Agent for Emergency Management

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

**All six blocks are implemented** (Block 5 in a minimal form used by the agent). The current Python
command-line prototype stores the environment as JSON and can add or update
patients and resources, track availability and assignments, and export the
state as predicate/arguments facts for the reasoning component.

Block 2 (`reasoning.py`, `reason.py`, `data/rules.txt`) builds a Knowledge Base
from those facts and the rule file, accepts ML/DL predictions as evidence
(`ML_Risk(P1, High, 0.87)`, `DL_Risk(P1, Critical, 0.91)`), and provides:

- **unification** (Robinson's algorithm with occurs check) with a step trace;
- **deduction** by forward chaining, with an inference trace and a derivation
  tree for every conclusion;
- **resolution** refutation: the negated query is resolved against the given
  facts and rule clauses until the empty clause □ is derived; every step shows
  the clause, the unifier θ and the resolvent; failed queries list their dead ends;
- **requirements** for Search: per-patient priority and resource needs
  (`NeedsResource(patient, kind, specialty)`), returned as JSON.

Block 3 (`dataset.py`, `learning.py`, `learn.py`) learns risk from a synthetic
dataset of 3000 patients (`data/patients.csv`, `data/vital_series.csv`):

- **Machine Learning** on the current state (age, latest vitals, symptoms):
  Logistic Regression, Decision Tree and Random Forest tuned by cross-validation;
  the best one (Random Forest) produces `ML_Risk(P, Level, p)`;
- **Deep Learning** on the evolution of the vitals: a GRU recurrent network
  (numpy, backpropagation through time) produces `DL_Risk(P, Level, p)`;
- evaluation with accuracy, precision, recall, F1 and confusion matrices, and
  a discussion of limitations in [`docs/block3_learning.md`](docs/block3_learning.md);
- `RiskPredictor.add_evidence(kb, environment, histories)` inserts the
  predictions into the Block 2 Knowledge Base, where rules L1–L4 interpret them.

This is an educational simulation and decision-support prototype only. It must
not be used for real medical diagnosis or treatment recommendations.

## Documentation

* Full report: [`report/report.md`](report/report.md) and [`report/report.pdf`](report/report.pdf)
  (rebuild the PDF with `python report/build_pdf.py`)
* One document per block: [Block 1](docs/block1_environment.md),
  [Block 2](docs/block2_reasoning.md), [Block 3](docs/block3_learning.md),
  [Block 4](docs/block4_search.md), [Block 5](docs/block5_planning.md),
  [Block 6](docs/block6_agent.md)
* Demonstration script: [`docs/demo.md`](docs/demo.md)

## Requirements

Python 3.10 or later. Blocks 1 and 2 use only the standard library; Block 3
needs numpy and scikit-learn:

```text
pip install -r requirements.txt
```

Block 4 (`search.py`, `allocate.py`) formulates resource allocation as a
state-space search over the needs derived by the KB, with a cost that
penalises waiting by priority and degraded care. It implements Uniform Cost
Search, A* with an admissible heuristic, and greedy search for comparison
(see [`docs/block4_search.md`](docs/block4_search.md)).

Block 5 (`planning.py`) is a STRIPS planner: actions with preconditions and
effects, a forward A* that orders them, and a plan validator.

Block 6 (`agent.py`, `data/scenarios/`) chains everything into one agent that
executes its plan step by step, checks preconditions before each action, and
deliberates again when the environment changes (ICU bed lost, new critical
patient, both at once, deterioration). See [`docs/block6_agent.md`](docs/block6_agent.md).

## Run the complete agent

```text
python agent.py demo                                         # complete scenario + 4 dynamic scenarios
python agent.py run data/scenarios/end_to_end.json
python agent.py run data/scenarios/dynamic_icu_unavailable.json
python agent.py --quiet run data/scenarios/dynamic_new_critical.json
python agent.py run data/scenarios/dynamic_new_critical_and_icu_lost.json
python agent.py list
```

## Run the Block 4 search component

```text
python allocate.py solve        # allocation for data/initial_state.json with UCS, A* and greedy
python allocate.py compare      # experiments: cost, explored states and time vs problem size
```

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

## Run the Block 2 reasoning component

```text
python reason.py demo
python reason.py rules
python reason.py infer --dl P1:Critical:0.91 --explain "RequiresICU(P1)"
python reason.py ask "RequiresICU(P1)" --dl P1:Critical:0.91
python reason.py ask "RequiresUrgentEvaluation(?who)"
python reason.py unify "RequiresSpecialist(?x, Cardiology)" "RequiresSpecialist(P1, Cardiology)"
python reason.py requirements --ml P1:High:0.87 --dl P1:Critical:0.91
```

Variables start with `?`. Rules live in `data/rules.txt`, one per line, as
`NAME: Condition1 & Condition2 -> Conclusion`. From Python, other blocks use:

```python
from reasoning import KnowledgeBase
kb = KnowledgeBase.from_environment(environment)       # Block 1 -> KB
kb.add_prediction("DL", "P1", "Critical", 0.91)         # Block 3 -> KB
kb.ask("RequiresICU(P1)").format()                      # resolution trace
kb.requirements()                                       # input for Block 4
kb.holds("CriticalRisk(P1)")                            # precondition check for Block 5
```

## Run the Block 3 learning component

```text
python learn.py train      # train the ML models and the GRU, print the evaluation
python learn.py report     # evaluation of the saved models (models/ is created on first use)
python learn.py predict    # risk predictions for data/initial_state.json
python learn.py demo       # predictions -> KB facts -> CriticalRisk / RequiresICU
```

The GRU reads the vital-sign history in `data/vitals_history.json`. From Python:

```python
from learning import RiskPredictor
predictor = RiskPredictor.load_or_train()
predictor.add_evidence(kb, environment, histories)       # ML_Risk / DL_Risk facts
```

When the environment changes (Block 6), rebuild the KB with
`KnowledgeBase.from_environment` and add the latest predictions again.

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

`python agent.py demo` runs this workflow on the scenarios in `data/scenarios/`.

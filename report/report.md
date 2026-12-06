# Integrated Intelligent Agent for Emergency Management

**GL4 Artificial Intelligence – Integrated AI Agent Project, 2026**

**Authors:** Montaha Lassoued, Rayen Laglag, Moetez Fradi, Tasnim Chaouch

| Member | Role | Blocks |
|---|---|---|
| Montaha Lassoued | M1 | Block 1 (environment, knowledge representation), Block 5 (planning) |
| Rayen Laglag | M2 | Block 2 (logical reasoning), report and demonstration |
| Moetez Fradi | M3 | Block 3 (Machine Learning and Deep Learning) |
| Tasnim Chaouch | M4 | Block 4 (search), Block 6 (integration, dynamic agent) |

Code: <https://github.com/montahalassoued/emergency-management-ai>

> This system is an educational simulation and decision-support prototype. The
> data are synthetic and the thresholds are teaching values. It does not
> provide real medical diagnosis or treatment recommendations.

---

## Introduction

An emergency department has more patients than doctors and beds, and its
situation changes all the time. The project builds **one intelligent agent**
that represents this environment, reasons about it, learns risk patterns,
allocates scarce resources, plans its actions and adapts when something
changes. The central question is not whether each technique works on its
own. It is whether they can **cooperate**, with no single component taking
the final decision.

The agent is written in Python (numpy and scikit-learn for learning; the rest
uses only the standard library). It contains 57 automated tests. Every
result in this report can be reproduced with the commands given in each
section.

### Architecture

```
 Environment (Block 1) --facts--> Knowledge Base (Block 2) <-- ML_Risk / DL_Risk (Block 3)
                                        |                     (current state + vital history)
                                        |  forward chaining: CriticalRisk, RequiresICU ...
                                        v
                          priorities + needs per patient
                                        |
                                        v
                 Search (Block 4): which free resource serves which need
                                        |
                                        v
                 Planning (Block 5): ordered actions with preconditions/effects
                                        |
                                        v
                 Agent (Block 6): execute, perceive changes, replan
```

| Component | Contribution to the decision |
|---|---|
| Machine Learning | evidence from the patient's current state |
| Deep Learning | evidence from the evolution of the vital signs |
| Knowledge Base | interprets the evidence with explicit rules, derives priorities and needs, proves them by resolution |
| Search | chooses the allocation that minimises waiting and degraded care |
| Planning | turns the allocation into a valid sequence of actions |
| Agent loop | executes, detects changes, decides when to reconsider |

---

## Block 1 – Intelligent agent, environment and knowledge representation

*What does the agent know about its environment, and how is it represented?*

**The agent and its environment.** The agent is a decision-support agent.
It perceives arrivals, symptoms, vital signs and resource availability. It
acts by reserving resources and ordering clinical actions. The simulated
environment is fully observable, discrete and single-agent. It is
**dynamic**: patients arrive, resources fail and patients deteriorate while
a plan is running. The agent has three objectives, which become the cost
function of Block 4:
1. serve the most urgent patients first;
2. give each patient the care they require rather than a substitute;
3. keep scarce resources for those who need them.

**Representation.** The state is an `Environment` of typed dataclasses,
validated when created and after every change:

| Entity | Attributes | Main constraints |
|---|---|---|
| Patient | id, age, symptoms, vital signs, status (waiting / under treatment / ICU / discharged) | plausible ranges (SpO2 0–100, temperature 25–45 °C …), unique symptoms |
| Resource | id, kind (doctor, nurse, emergency bed, ICU bed, equipment, exam room), status (available / assigned / unavailable), specialty | — |
| Assignment | patient, resource | a resource serves at most one patient; status and assignments must agree |

Operations (`add_patient`, `update_patient`, `assign_resource`,
`release_resource`, `set_resource_availability`, `discharge_patient`) form
the transition model used by the other blocks. `to_facts()` exports the
state as symbolic facts (`Patient(P1)`, `Age(P1, 72)`,
`HasSymptom(P1, ChestPain)`, `OxygenSaturation(P1, 88)`,
`ResourceType(ICU1, icu_bed)`, `Available(ICU1)`, `AssignedTo(P1, D1)` …).

**Structured interface.** No LLM is used. Information enters through a
command-line interface (`main.py add-patient`, `update-patient`, `assign`,
`resource-availability` …) or JSON files. Both go through the same
validated operations. The Block 6 scenarios use the same JSON format.

Details: `docs/block1_environment.md`.

---

## Block 2 – Logical reasoning, deduction, unification and resolution

*How does the agent derive new knowledge and explain its conclusions?*

**Knowledge Base.** It stores the facts from Block 1, the predictions from
Block 3, and 27 Horn-clause rules read from `data/rules.txt`:

| Group | Purpose | Example |
|---|---|---|
| S1–S7 | clinical signs from measurements | `SystolicBP(?x, ?v) & LessOrEqual(?v, 90) -> LowBloodPressure(?x)` |
| K1–K3 | risk from explicit knowledge | `HasSymptom(?x, ChestPain) & LowBloodPressure(?x) -> HighRisk(?x)` |
| L1–L4 | risk from learned evidence, with a confidence threshold | `DL_Risk(?x, Critical, ?p) & GreaterOrEqual(?p, 0.8) -> CriticalRisk(?x)` |
| D1–D6 | decisions | `CriticalRisk(?x) -> RequiresICU(?x)` |
| N1–N7 | resource needs for Search | `RequiresICU(?x) -> NeedsResource(?x, icu_bed, any)` |

**Unification.** Robinson's algorithm with occurs check computes the most
general unifier and prints each step. `RequiresSpecialist(?x, Cardiology)`
and `RequiresSpecialist(P1, Cardiology)` unify with θ = {?x/P1}.
`P(?x, f(?x))` and `P(?y, ?y)` fail the occurs check.

**Deduction (forward chaining).** The rules are applied until a fixpoint.
Every new fact records its rule, substitution and premises. With
`DL_Risk(P1, Critical, 0.91)`, iteration 1 derives `LowBloodPressure(P1)`,
`Hypoxemia(P1)` and `CriticalRisk(P1)`. Iteration 2 derives `HighRisk(P1)`,
`RequiresICU(P1)` and `RequiresMonitoring(P1)`. Iteration 3 derives
`RequiresUrgentEvaluation(P1)` and `NeedsResource(P1, icu_bed, any)`. Each
conclusion has a derivation tree:

```
RequiresICU(P1)  [by D3, θ = {?x/P1}]
└── CriticalRisk(P1)  [by L4, θ = {?x/P1, ?p/0.91}]
    ├── DL_Risk(P1, Critical, 0.91)  [DL model]
    └── GreaterOrEqual(0.91, 0.8)  [built-in: true]
```

**Resolution.** To prove a query, the negated query is resolved against the
facts and rule clauses (SLD resolution, complete for Horn clauses) until the
empty clause appears:

```
Step 1  ¬RequiresICU(P1)
        with rule D3: ¬CriticalRisk(?x1) ∨ RequiresICU(?x1)
        θ = {?x1/P1}   resolvent: ¬CriticalRisk(P1)
Step 2  with rule L4: ¬DL_Risk(?x3, Critical, ?p3) ∨ ¬GreaterOrEqual(?p3, 0.8) ∨ CriticalRisk(?x3)
        θ = {?x3/P1}   resolvent: ¬DL_Risk(P1, Critical, ?p3) ∨ ¬GreaterOrEqual(?p3, 0.8)
Step 3  with fact DL_Risk(P1, Critical, 0.91)
        θ = {?p3/0.91} resolvent: ¬GreaterOrEqual(0.91, 0.8)
Step 4  built-in GreaterOrEqual(0.91, 0.8) is true -> resolvent: □ (empty clause)
```

A failed query (`RequiresICU(P2)?`) lists its dead ends. Queries with
variables return their answers (`RequiresUrgentEvaluation(?who)` →
`?who = P1`). Forward chaining derives everything, which is needed to build
every patient's requirements. Resolution proves one specific conclusion,
which is used to justify a decision.

**Output.** `kb.requirements()` gives each patient a priority (critical /
high / normal) and a list of needs. For P1: critical, cardiology doctor,
monitor, ICU bed.

Details: `docs/block2_reasoning.md`.

---

## Block 3 – Machine Learning and Deep Learning

*What useful information can the agent learn from data, and how does it
enter the reasoning?*

**Dataset.** No public dataset combines triage features, short vital-sign
series and a four-level risk label, so we generated 3000 synthetic patients.
Each risk level is a *severity trajectory*: a starting severity plus a trend.
The classes are imbalanced: Low 1196, Medium 886, High 625, Critical 293.
There are 5 vital-sign readings per patient, and a few values are missing on
purpose. Two groups look alike at the last reading: critical patients who
are deteriorating, and high-risk patients who are recovering. Only the
evolution of the vitals separates them.

**Preprocessing.** Stratified 75/25 split shared by all models, median
imputation, standardisation, and class weighting against imbalance.

**Machine Learning (current state → risk).** 5-fold grid search on macro-F1:

| Model | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Logistic Regression | 0.707 | 0.767 | 0.725 |
| Decision Tree (depth 8) | 0.666 | 0.699 | 0.643 |
| **Random Forest** (selected on CV) | **0.715** | 0.747 | 0.701 |

The most important features are heart rate (0.28), SpO2 (0.26) and systolic
pressure (0.17). Errors fall between neighbouring levels, mostly High ↔
Critical, which a single snapshot cannot separate.

**Deep Learning (evolution → risk).** A GRU recurrent network (24 hidden
units) written in numpy, trained by backpropagation through time with Adam
and early stopping. Its gradients are checked numerically in the tests. Test
accuracy is **0.837** and macro-F1 **0.824**.

| | ML (Random Forest) | DL (GRU) |
|---|---|---|
| Input | age, last vitals, symptoms | last 5 vital-sign readings |
| Sees | how sick the patient is now | where the patient is heading |
| Recall on Critical | 0.71 | **0.92** |
| Accuracy when SpO2 fell ≥ 4 points | 0.58 | **0.83** |

**Integration.** `RiskPredictor.add_evidence` inserts `ML_Risk` and
`DL_Risk` facts into the KB. For P1 the Random Forest says
`ML_Risk(P1, High, 0.58)`, which is below the 0.7 threshold of rule L1, so
the rules ignore it. The GRU sees SpO2 fall from 95 to 88 and says
`DL_Risk(P1, Critical, 0.94)`, so rule L4 derives `CriticalRisk(P1)`.
Learning provides evidence; the rules decide.

**Limitations.** The models learn the generator's assumptions, so the scores
say nothing about real patients. Class weighting raises Critical recall at
the cost of precision (0.55 ML, 0.71 DL); missing a critical patient is
worse than a false alarm. A single tree overfits, and the GRU needs early
stopping. The probabilities are not calibrated, so the thresholds are design
choices. A patient with only one reading gives the GRU no trend. The models
cannot explain individual predictions, which is why their output goes
through explicit rules.

Details: `docs/block3_learning.md`.

---

## Block 4 – Search and intelligent resource allocation

*Which valid allocation should the agent select?*

**Formulation.** The needs from the KB are sorted by priority.

| Element | Definition |
|---|---|
| State | (index of the next need to decide, set of resources already used) |
| Initial state | (0, ∅); resources already held are not free, and the needs they cover are removed |
| Actions | `Assign(need, r)` for each compatible free resource r, or `Defer(need)` |
| Constraint | a critical need may be deferred only if no compatible resource is free |
| Goal | every need decided; no resource used twice |

**Cost function.**

| Step | Cost |
|---|---|
| use a compatible resource | 1 |
| general doctor for a specialist need | +6 |
| specialist for a generic need | +2 |
| emergency bed for an ICU need | +20 |
| emergency bed as exam room | +2 |
| defer a need (critical / high / normal) | 100 / 40 / 10 |

It combines the Block 1 objectives: waiting weighted by urgency, care
quality, and use of scarce resources. An ICU bed can never go to a patient
who does not require it.

**Strategies.** Uniform Cost Search (f = g), A* (f = g + h) and Greedy
(f = h, for comparison). The A* heuristic adds, for each remaining need, its
cheapest option ignoring the other needs. It then adds the unavoidable
shortage in each pool of interchangeable resources, charged at the smallest
extra cost. Both parts are lower bounds, so h is **admissible** and A* is
optimal. The tests check this against exhaustive enumeration on 12 random
problems.

**Result on the complete scenario.** UCS and A* both find cost 18. UCS
expands 15 states, A* expands 7. P1 gets ICU1, D1 (cardiologist) and MON1.
P2 gets D2 and EB1. P3 gets EB2 as an exam room and waits for a doctor,
since there are only two.

**Experiments** (random departments where demand exceeds supply):

| Needs | UCS cost | UCS expanded | A* cost | A* expanded | Greedy cost |
|---|---|---|---|---|---|
| 6 | 47 | 38 | 47 | 6 | 47 |
| 10 | 55 | 122 | 55 | 62 | 124 |
| 15 | 84 | 506 | 84 | 79 | 200 |
| 19 | 106 | 3 301 | 106 | 497 | 320 |
| 25 | 253 | 28 418 | 253 | 25 | 469 |
| 29 | 210 | 166 313 | 210 | 3 718 | 446 |
| 35 | 245 | 2 463 378 | 245 | 192 441 | 581 |

UCS and A* always reach the same optimal cost. A* expands 5 to 1000 times
fewer states, and the gain is largest when the shortage is severe. At 35
needs, UCS takes about a minute and A* about 6 seconds. Greedy is
instantaneous but costs up to 2.6 times more: it leaves critical patients
waiting.

**Limitations.** Needs are decided in a fixed order. The cost weights are
design choices that should be discussed with users. Time is not modelled.

Details: `docs/block4_search.md`.

---

## Block 5 – Planning and intelligent decision making

*Once a solution is selected, which sequence of actions achieves it?*

**Search versus Planning.** Search chooses a *configuration* among
alternatives using a cost (P1 ← ICU1, D1, MON1). Planning finds the
*sequence of actions* that reaches it while respecting preconditions. ICU1
cannot be used before it is reserved, and P1 cannot be transferred before
being evaluated. The planner never chooses resources; it only uses those
chosen by Search.

**STRIPS representation.** A state is a set of ground atoms. The initial
state is built from the outputs of the previous blocks:
- `Available(R)` and existing assignments from Block 1;
- `Allocated(P, R)` from Search;
- `CriticalRisk(P)` and `RequiresUrgentEvaluation(P)` from the KB.

| Action | Preconditions | Effects |
|---|---|---|
| AssignDoctor(P, D) | Available(D), Allocated(P, D) | +DoctorAssigned(P, D), −Available(D) |
| ReserveICUBed(P, B) | **CriticalRisk(P)**, Available(B), Allocated(P, B) | +ICUReserved(P, B), −Available(B) |
| ReserveBed(P, B) | Available(B), Allocated(P, B) | +BedReserved(P, B), −Available(B) |
| UrgentEvaluation(P, D) | DoctorAssigned(P, D), RequiresUrgentEvaluation(P) | +Evaluated(P) |
| TransferToICU(P, B) | ICUReserved(P, B), Evaluated(P) | +Placed(P), +InBed(P, B) |
| AttachMonitor(P, M) | Available(M), Allocated(P, M), Placed(P) | +Monitoring(P, M), −Available(M) |
| Reevaluate(P, D) | Evaluated(P), Placed(P), Monitoring(P, M) | +Reevaluated(P) |

The planner also has Evaluate, TransferToBed, ReserveExamRoom and Examine.
The goals follow from the allocation: every resource is reserved, and every
patient with a doctor is evaluated, placed if they have a bed, and
re-evaluated if critical.

**Algorithm.** Forward A* with unit action cost and
h = number of unsatisfied goals. h is admissible, so the plan is the
shortest. Ties favour the most urgent patient. `validate_plan` replays every
plan and reports any unsatisfied precondition. Putting the transfer first
is rejected:
`step 1 TransferToICU(P1, ICU1): precondition(s) not satisfied: Evaluated(P1), ICUReserved(P1, ICU1)`.

**Plan for the complete scenario** (11 actions, 11 states expanded, valid):

```
 1. ReserveICUBed(P1, ICU1)    5. AttachMonitor(P1, MON1)    9. Evaluate(P2, D2)
 2. AssignDoctor(P1, D1)       6. Reevaluate(P1, D1)        10. TransferToBed(P2, EB1)
 3. UrgentEvaluation(P1, D1)   7. AssignDoctor(P2, D2)      11. ReserveBed(P3, EB2)
 4. TransferToICU(P1, ICU1)    8. ReserveBed(P2, EB1)
```

**Limitations.** Actions have no duration, and resources are not released
when a treatment ends. The domain is written in Python rather than PDDL,
although its structure (predicates, actions with pre/add/delete) maps
directly to PDDL.

Details: `docs/block5_planning.md`.

---

## Block 6 – Complete integration, dynamic environment and intelligent agent

*Can all the techniques cooperate to produce one adaptive agent?*

**The loop.** The agent **deliberates**: perception → ML/DL evidence → KB →
forward chaining and resolution → requirements → Search → Planning → plan
validation. It then **executes** one action at a time, checking that the
action's preconditions hold *now*. Reservation actions change the Block 1
environment. When an **event** occurs (new patient, new vital-sign reading,
resource lost or added), it updates the environment and checks the rest of
the plan. The plan must be reconsidered if:
- a precondition no longer holds,
- a patient is not covered, or
- a priority has changed.

Otherwise the plan is kept, so the agent does not replan for every small
reading. When it does replan, it starts from the current state and keeps
what has already been done.

### Complete scenario (`end_to_end.json`)

Three patients, two doctors, two emergency beds, one ICU bed, one monitor
(the example of the project statement):
- Learning: `ML_Risk(P1, High, 0.58)`, ignored by the rules; `DL_Risk(P1, Critical, 0.94)`.
- Reasoning: `CriticalRisk(P1)` and `RequiresICU(P1)`, proved by resolution in 4 steps.
- Search: A*, cost 18, as in Block 4.
- Planning: the 11 actions shown in Block 5. All of them are executed.

### Dynamic scenarios

| Scenario | Change | What the agent does |
|---|---|---|
| `dynamic_icu_unavailable` | after step 1, ICU1 goes out of service | detects that `TransferToICU(P1, ICU1)` is no longer possible; replans: P1 gets emergency bed EB1 as degraded care (cost 21, better than waiting), P2 keeps a bed, P3 waits |
| `dynamic_new_critical` | after step 2, P4 arrives (80, SpO2 94 → 86) | the plan does not cover P4. ML says Critical 0.87 and DL says Critical 0.99. D2, planned for P2, goes to P4 with a bed; P2 waits. P1's remaining actions are kept |
| `dynamic_new_critical_and_icu_lost` | after step 2, P4 arrives **and** ICU1 fails | the situation of the project statement: two reasons to replan. Both critical patients get an emergency bed (P1 with D1 and the monitor, P4 with D2); P2 and P3 wait. The new 10-action plan is valid and fully executed |
| `dynamic_deterioration` | after steps 3 and 4, new readings for P2 | first reading: models and rules still say "not critical", so the plan is kept. Second reading: the GRU sees the decline (`DL_Risk(P2, Critical, 0.99)`), P2's priority changes, and the agent replans to serve P2 before P3 |

In every scenario, every plan passes validation, and UCS and A* agree on
the optimal cost. The tests check both.

**The decision comes from all the components together.** In the
deterioration scenario, the explicit rules alone only reach `HighRisk(P2)`
(tachycardia, tachypnea and fever, rule K3). The Random Forest says Critical
with only 0.6, below the threshold. It is the GRU, seeing the trend, that
gives `DL_Risk(P2, Critical, 0.99)`. The KB turns that evidence into
`CriticalRisk(P2)` and `RequiresICU(P2)`. Search gives P2 the doctor and a
bed ahead of P3, and Planning orders the actions. Each component adds
something the others cannot provide.

**Limitations.** Time is discrete and staff are not freed after a
treatment, so a deferred patient waits until an event frees a resource.
There is no pre-emption: a reservation that has already been executed is
never taken back. The KB and the models are recomputed from scratch at each
deliberation.

Details: `docs/block6_agent.md`.

---

## Conclusion

The project produces one operational agent in which every AI technique has
a distinct role:
- **representation** gives the world a precise, validated form;
- **learning** turns data into evidence, the GRU adding what a snapshot cannot see;
- **logic** interprets that evidence with explicit, explainable rules and proves its conclusions;
- **search** chooses the best use of scarce resources;
- **planning** turns that choice into actions that respect their preconditions;
- the **agent loop** keeps all of this up to date as the environment changes.

The main limits are the synthetic data and the simplified model of time.
Natural next steps are real (anonymised) data with calibrated probabilities,
action durations and the release of resources, and pre-emption of
low-priority reservations.

## How to reproduce

```text
pip install -r requirements.txt
python -m unittest discover -s tests      # 57 tests
python main.py --state data/initial_state.json facts     # Block 1
python reason.py demo                                     # Block 2
python learn.py train && python learn.py demo             # Block 3
python allocate.py solve && python allocate.py compare    # Block 4
python agent.py demo                                      # Blocks 5 and 6
```

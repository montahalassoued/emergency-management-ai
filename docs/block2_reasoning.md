# Block 2 – Logical reasoning, deduction, unification and resolution

**Question addressed:** how can the agent derive new knowledge from what it
knows, and explain how each conclusion was obtained?

Code: `reasoning.py` (knowledge base, unification, forward chaining,
resolution), `reason.py` (command-line interface), `data/rules.txt` (rule
base), tests in `tests/test_reasoning.py`.

## 1. Knowledge Base

The KB holds first-order **facts** (ground atoms) and **rules**. Each fact
records where it comes from:

| Source | Examples |
|---|---|
| Block 1 environment (`KnowledgeBase.from_environment`) | `Patient(P1)`, `Age(P1, 72)`, `HasSymptom(P1, ChestPain)`, `SystolicBP(P1, 90)`, `OxygenSaturation(P1, 88)`, `Available(ICU1)` |
| Block 3 models (`add_prediction`) | `ML_Risk(P1, High, 0.87)`, `DL_Risk(P1, Critical, 0.91)` |
| derived by the rules | `Hypoxemia(P1)`, `CriticalRisk(P1)`, `RequiresICU(P1)` |

Terms are constants, variables (`?x`) and compound terms. Rules are definite
Horn clauses `B1 ∧ … ∧ Bn → H`, i.e. `¬B1 ∨ … ∨ ¬Bn ∨ H` in clause form. They
are kept in a text file, so they can be read and changed without touching the
code:

```
S1: SystolicBP(?x, ?v) & LessOrEqual(?v, 90) -> LowBloodPressure(?x)
L4: DL_Risk(?x, Critical, ?p) & GreaterOrEqual(?p, 0.8) -> CriticalRisk(?x)
D3: CriticalRisk(?x) -> RequiresICU(?x)
N3: RequiresICU(?x) -> NeedsResource(?x, icu_bed, any)
```

Built-in comparisons (`LessThan`, `GreaterOrEqual`, …) are evaluated rather
than looked up, once their arguments are bound.

### The rule base (`data/rules.txt`, 27 rules)

| Group | Rules | Role |
|---|---|---|
| S1–S7 | clinical signs | measurements → LowBloodPressure, Hypoxemia, Tachycardia, Fever, Elderly, Tachypnea |
| K1–K3 | explicit knowledge | combinations of signs → HighRisk |
| L1–L4 | learned evidence | `ML_Risk` / `DL_Risk` with a confidence threshold (0.7 for High, 0.8 for Critical) → HighRisk / CriticalRisk |
| D1–D6 | decisions | CriticalRisk → RequiresICU; HighRisk → RequiresUrgentEvaluation; chest pain → cardiologist; hypoxemia → monitoring |
| N1–N7 | resource needs | requirements → `NeedsResource(patient, kind, specialty)` for Search |

Rules L1–L4 are how learned evidence enters the reasoning. A prediction is
used only if the model is confident enough. A prediction below the threshold
stays in the KB but derives nothing. For example, `ML_Risk(P1, High, 0.58)`
in Block 6 is below 0.7, so it is ignored.

## 2. Unification

Robinson's algorithm with occurs check computes the most general unifier
(MGU) and prints every step:

```
Unify RequiresSpecialist(?x, Cardiology) with RequiresSpecialist(P1, Cardiology):
  1. RequiresSpecialist/2 on both sides: unify the arguments pairwise
  2. bind ?x/P1
  3. Cardiology and Cardiology are identical
  Result: most general unifier θ = {?x/P1}
```

```
Unify P(?x, f(?x)) with P(?y, ?y):
  2. bind ?y/?x
  3. ?x occurs in f(?x): occurs check fails, no unifier
```

Both inference procedures below rely on it: forward chaining to match rule
conditions against facts, and resolution to resolve a goal literal with a
clause.

## 3. Deduction by forward chaining

The rules are applied to the facts, one iteration after another, until no new
fact can be derived (fixpoint). Each new fact records the rule, the
substitution and the premises that produced it. Complete scenario with
`DL_Risk(P1, Critical, 0.91)` (`python reason.py infer --dl P1:Critical:0.91`):

```
Iteration 1:
  S1 with θ = {?x/P1, ?v/90}: SystolicBP(P1, 90) ∧ LessOrEqual(90, 90) ⊢ LowBloodPressure(P1)
  S2 with θ = {?x/P1, ?v/88}: OxygenSaturation(P1, 88) ∧ LessThan(88, 90) ⊢ Hypoxemia(P1)
  L4 with θ = {?x/P1, ?p/0.91}: DL_Risk(P1, Critical, 0.91) ∧ GreaterOrEqual(0.91, 0.8) ⊢ CriticalRisk(P1)
  D4 with θ = {?x/P1}: HasSymptom(P1, ChestPain) ⊢ RequiresSpecialist(P1, cardiology)
  …
Iteration 2:
  K1 with θ = {?x/P1}: HasSymptom(P1, ChestPain) ∧ LowBloodPressure(P1) ⊢ HighRisk(P1)
  D3 with θ = {?x/P1}: CriticalRisk(P1) ⊢ RequiresICU(P1)
  D5 with θ = {?x/P1}: Hypoxemia(P1) ⊢ RequiresMonitoring(P1)
  …
Iteration 3:
  D2 with θ = {?x/P1}: HighRisk(P1) ⊢ RequiresUrgentEvaluation(P1)
  N3 with θ = {?x/P1}: RequiresICU(P1) ⊢ NeedsResource(P1, icu_bed, any)
Iteration 4: nothing new, fixpoint reached.
```

`kb.explain(fact)` prints the derivation tree of any conclusion:

```
RequiresICU(P1)  [by D3, θ = {?x/P1}]
└── CriticalRisk(P1)  [by L4, θ = {?x/P1, ?p/0.91}]
    ├── DL_Risk(P1, Critical, 0.91)  [DL model]
    └── GreaterOrEqual(0.91, 0.8)  [built-in: true]
```

## 4. Resolution

To prove a query Q, the KB adds `¬Q` and resolves it against the facts and
rule clauses until the empty clause □ is derived. This is linear input (SLD)
resolution, which is complete for Horn clauses. Each step shows the clause,
the clause it is resolved with, the unifier and the resolvent:

```
Query: RequiresICU(P1)?
  Step 1  clause      ¬RequiresICU(P1)
          resolve with rule D3: ¬CriticalRisk(?x1) ∨ RequiresICU(?x1)
          unifier     θ = {?x1/P1}
          resolvent   ¬CriticalRisk(P1)
  Step 2  clause      ¬CriticalRisk(P1)
          resolve with rule L4: ¬DL_Risk(?x3, Critical, ?p3) ∨ ¬GreaterOrEqual(?p3, 0.8) ∨ CriticalRisk(?x3)
          unifier     θ = {?x3/P1}
          resolvent   ¬DL_Risk(P1, Critical, ?p3) ∨ ¬GreaterOrEqual(?p3, 0.8)
  Step 3  resolve with fact DL_Risk(P1, Critical, 0.91), θ = {?p3/0.91}
          resolvent   ¬GreaterOrEqual(0.91, 0.8)
  Step 4  built-in    GreaterOrEqual(0.91, 0.8) is true → literal removed
          resolvent   □ (empty clause)
Result: □ derived, so RequiresICU(P1) follows from the knowledge base.
```

Rule variables are renamed apart at each use (`?x1`, `?x3`). A failed proof
lists its dead ends:

```
Query: RequiresICU(P2)?
  - ¬ML_Risk(P2, Critical, ?p2) ∨ …: no fact or rule conclusion unifies with ML_Risk(P2, Critical, ?p2)
  - ¬DL_Risk(P2, Critical, ?p3) ∨ …: no fact or rule conclusion unifies with DL_Risk(P2, Critical, ?p3)
Result: RequiresICU(P2) cannot be proved from the current knowledge base.
```

Queries with variables return their answers, for example
`RequiresUrgentEvaluation(?who)` gives `?who = P1`.

**Deduction versus resolution.** Forward chaining is data-driven: it derives
*everything* that follows, which the agent needs to build the requirements
of all patients. Resolution is goal-driven: it proves *one* query by
refutation, which is used to justify a specific decision such as "P1
requires an ICU bed". The resolution prover works from the given facts
and rules only, not from facts already derived by forward chaining, so the
two methods are independent checks of the same conclusion.

## 5. Output for the next blocks

`kb.requirements()` turns the derived facts into the input of Search
(Block 4):

* priority: `critical` if `CriticalRisk(P)`, `high` if `HighRisk(P)`, otherwise `normal`;
* needs: from `NeedsResource(P, kind, specialty)`, where an ICU bed replaces
  an emergency bed and a specialist replaces a generic doctor.

```json
"P1": {"priority": "critical",
       "needs": [{"kind": "doctor", "specialty": "cardiology"},
                 {"kind": "equipment", "specialty": "monitor"},
                 {"kind": "icu_bed", "specialty": null}],
       "evidence": ["ML_Risk(P1, High, 0.87)", "DL_Risk(P1, Critical, 0.91)"]}
```

`kb.holds("CriticalRisk(P1)")` is also used by the planner (Block 5) as the
precondition of `ReserveICUBed`.

## 6. Limitations

* Horn clauses only: no negation as failure, no disjunctive conclusions
  ("P1 needs an ICU bed *or* a monitored bed" cannot be written as one rule).
* Thresholds and rules are simplified teaching values, not medical knowledge.
* Probabilities are compared to thresholds. They are not combined, so two
  weak signals are not added up into a strong one.
* The KB is rebuilt at every deliberation (Block 6). Incremental updates (truth
  maintenance) would scale better.

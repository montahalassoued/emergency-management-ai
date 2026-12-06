# Demonstration guide

About 12 minutes, one terminal, run from the project directory. Before
the session:

```text
pip install -r requirements.txt
python learn.py train          # creates models/ (about 10 s), so the demo does not train live
python -m unittest discover -s tests    # 57 tests, all OK
```

Use a large font and a wide terminal. Each command prints its steps in the
order of the blocks, so the screen follows the order of the explanation.

## 1. The environment and its facts (Block 1, 1 min)

```text
python main.py --state data/initial_state.json show
python main.py --state data/initial_state.json facts
```

Say: the state is validated typed data. The same state is exported as
symbolic facts for the Knowledge Base. New information arrives through the
same interface (`add-patient`, `update-patient`, `resource-availability`).

## 2. Reasoning (Block 2, 2 min)

```text
python reason.py unify "RequiresSpecialist(?x, Cardiology)" "RequiresSpecialist(P1, Cardiology)"
python reason.py infer --dl P1:Critical:0.91 --explain "RequiresICU(P1)"
python reason.py ask "RequiresICU(P1)" --dl P1:Critical:0.91
python reason.py ask "RequiresICU(P2)"
```

Show the forward-chaining iterations, the derivation tree, the resolution
proof that ends in □, and the failed proof for P2 with its dead ends.

## 3. Learning (Block 3, 2 min)

```text
python learn.py report
python learn.py demo
```

Point at: Random Forest macro-F1 0.70 vs GRU 0.82, and Critical recall 0.71
vs 0.92. For P1, ML says High with 0.58, below the 0.7 threshold, so it is
ignored. DL says Critical with 0.94, so rule L4 fires. Learning provides
evidence; the rules decide.

## 4. Search (Block 4, 1.5 min)

```text
python allocate.py solve
python allocate.py compare     # takes about a minute at the largest size; show the table from the report instead if time is short
```

Say: UCS and A* find the same optimal cost, A* expands far fewer states, and
Greedy is fast but leaves critical patients waiting.

## 5. Complete scenario (Blocks 1–6, 3 min)

```text
python agent.py run data/scenarios/end_to_end.json
```

Scroll through one deliberation in order: perception, ML/DL evidence,
conclusions and resolution, requirements, Search (UCS vs A*), the 11-action
plan and its validity check, then the execution.

## 6. Dynamic scenario (Block 6, 2.5 min)

The example from the project statement: a second critical patient arrives
*and* the ICU bed fails.

```text
python agent.py run data/scenarios/dynamic_new_critical_and_icu_lost.json
```

Point at the `!!` lines: the event, the two reasons the plan is no longer
adequate, and the second deliberation. Both critical patients get an
emergency bed, the monitor stays with P1, and P2 and P3 wait. Actions
already done for P1 are kept.

If there is time, show deterioration. The first reading does not change the
plan ("still valid"). The second does, because the GRU sees the trend:

```text
python agent.py --quiet run data/scenarios/dynamic_deterioration.json
```

## Questions to prepare

* **Why not let the ML model decide directly?** Its probabilities are not
  calibrated and it cannot explain a prediction. The rules apply an explicit
  confidence threshold and every conclusion has a proof.
* **Why is the heuristic admissible?** Each remaining need is charged its
  cheapest option, plus only the shortages that cannot be avoided, each at
  its minimum extra cost. That is never more than the real remaining cost.
* **Search vs Planning?** Search chooses *which* resource goes to *which*
  patient. Planning chooses *in which order* to act, respecting
  preconditions.
* **What if nothing is free?** Critical needs are deferred only when no
  compatible resource is free. Their penalty (100) makes Search prefer
  degraded care (an emergency bed instead of the ICU costs 21).
* **Limits?** Synthetic data, discrete time, no release of resources after
  treatment, no pre-emption.

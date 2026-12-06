# Block 6 – Complete integration, dynamic environment and intelligent agent

**Question addressed:** can all the techniques cooperate to produce one agent
that reasons, learns, decides, plans and adapts to a changing environment?

Code: `agent.py` (agent loop, scenarios, CLI), `planning.py` (the planner used
by the agent), scenarios in `data/scenarios/`, tests in `tests/test_agent.py`.

## 1. Architecture

The agent is a deliberative agent with execution monitoring. One
*deliberation* chains every block, and no block decides alone:

```
 environment (Block 1) ── facts ──► Knowledge Base (Block 2)
        │                                  ▲
        └─ current state + vital history ──┤  ML_Risk / DL_Risk  (Block 3)
                                           │
                      forward chaining: CriticalRisk, RequiresICU, NeedsResource
                                           │
                               kb.requirements()  priorities + needs
                                           ▼
                     Search (Block 4): which free resource serves which need
                                           ▼
                     Planning (Block 5): ordered actions with pre/effects
                                           ▼
                     Execution: one action at a time, preconditions re-checked
```

| Component | Role in the decision |
|---|---|
| ML (Random Forest) | evidence from the current state |
| DL (GRU) | evidence from the evolution of the vitals |
| Knowledge Base | interprets the evidence with explicit rules (confidence thresholds), derives priorities and needs, proves `RequiresICU(P)` by resolution |
| Search | chooses the allocation that minimises waiting and degraded care |
| Planning | turns the allocation into a valid sequence of actions |
| Agent loop | executes, perceives changes, decides when to reconsider |

## 2. The loop (`EmergencyAgent.run`)

1. **Deliberate** on the initial situation.
2. Repeat:
   * **Perceive** any event (new patient, new vital-sign reading, resource
     unavailable or available, new resource) and update the environment and
     the vital history.
   * After a change, **check the remaining plan**: replay it from the
     current state (`validate_plan`), rebuild the KB with fresh predictions,
     and compare priorities. The plan must be reconsidered if an action's
     precondition no longer holds, a patient is not covered, or a priority
     changed. Otherwise the agent keeps the plan, so it does not replan for
     every small reading.
   * If it must be reconsidered, **deliberate again** from the current state.
     Actions already executed are kept (resources already assigned count as
     held; facts such as `Evaluated(P1)` are remembered).
   * **Execute** the next action only if its preconditions hold *now*.
     Reservation actions change the Block 1 environment (`assign_resource`).
3. Stop when the plan is finished and no event is pending, then report the
   final state and who is still waiting.

## 3. Planning (Block 5 component used by the agent)

STRIPS actions with explicit preconditions and effects, grounded only for
the resources chosen by Search:

| Action | Preconditions | Effects |
|---|---|---|
| AssignDoctor(P, D) | Available(D), Allocated(P, D) | +DoctorAssigned(P, D), −Available(D) |
| ReserveICUBed(P, B) | CriticalRisk(P), Available(B), Allocated(P, B) | +ICUReserved(P, B), −Available(B) |
| ReserveBed(P, B) | Available(B), Allocated(P, B) | +BedReserved(P, B), −Available(B) |
| UrgentEvaluation(P, D) | DoctorAssigned(P, D), RequiresUrgentEvaluation(P) | +Evaluated(P) |
| TransferToICU(P, B) | ICUReserved(P, B), Evaluated(P) | +Placed(P), +InBed(P, B) |
| AttachMonitor(P, M) | Available(M), Allocated(P, M), Placed(P) | +Monitoring(P, M), −Available(M) |
| Reevaluate(P, D) | Evaluated(P), Placed(P), Monitoring(P, M) | +Reevaluated(P) |

(plus Evaluate, TransferToBed, ReserveExamRoom, Examine). The goals follow
from the allocation: each resource reserved, each patient with a doctor
evaluated, placed if they have a bed, re-evaluated if critical. The planner
is a forward A* over sets of atoms with h = number of unsatisfied goals, and
it puts the most urgent patient's actions first. Every plan is checked by
`validate_plan` before execution.

**Search vs Planning.** Search chooses a *configuration* (ICU1, D1 and MON1
go to P1) among alternatives, using a cost. Planning finds the *sequence of
actions* that reaches it (ICU1 cannot be used before it is reserved, P1
cannot be transferred before being evaluated, the monitor is attached once
the patient is in place).

> This planner is a minimal version so that the agent can run end to end.
> Block 5 belongs to M1 in the work split; it can be replaced by the full
> Block 5 planner as long as it provides the same interface
> (`build_planning_problem`, `plan`, `validate_plan`).

## 4. Scenarios (`python agent.py demo`)

### 4.1 Complete scenario (`end_to_end.json`)

The example of the project statement: P1 (72, chest pain, shortness of breath,
SBP 90, SpO2 88), P2 (45, moderate fever), P3 (30, abdominal pain); two
doctors, two emergency beds, one ICU bed, one monitor.

* Learning: `ML_Risk(P1, High, 0.58)` (below the 0.7 threshold, so ignored by
  the rules) and `DL_Risk(P1, Critical, 0.94)` (the GRU sees the decline from
  SpO2 95 to 88).
* Reasoning: L4 gives `CriticalRisk(P1)`, D3 gives `RequiresICU(P1)` (proved by
  resolution in 4 steps); the rules also derive the cardiology and monitoring
  needs.
* Search (A*, cost 18, 7 states vs 15 for UCS): P1 ← ICU1, D1, MON1; P2 ← D2, EB1;
  P3 ← EB2 as exam room, waiting for a doctor.
* Plan (11 actions): ReserveICUBed(P1, ICU1), AssignDoctor(P1, D1),
  UrgentEvaluation(P1, D1), TransferToICU(P1, ICU1), AttachMonitor(P1, MON1),
  Reevaluate(P1, D1), AssignDoctor(P2, D2), ReserveBed(P2, EB1), Evaluate(P2, D2),
  TransferToBed(P2, EB1), ReserveBed(P3, EB2).

### 4.2 ICU bed becomes unavailable (`dynamic_icu_unavailable.json`)

After step 1 (ICU1 reserved for P1), ICU1 goes out of service. P1 loses it,
and the agent detects that `TransferToICU(P1, ICU1)` can no longer be executed.
New deliberation: P1 is still critical, but no ICU bed exists. Search puts P1
in EB1 (degraded care, cost 21, better than letting a critical patient wait),
P2 keeps a bed, and P3 now waits for both a doctor and a room. New plan:
ReserveBed(P1, EB1), AssignDoctor(P1, D1), UrgentEvaluation, TransferToBed,
AttachMonitor, Reevaluate, then P2.

### 4.3 A second critical patient arrives (`dynamic_new_critical.json`)

After step 2 (P1 holds ICU1 and D1), P4 arrives (80, shortness of breath,
confusion, SpO2 falling from 94 to 86). The old plan is still executable but
does not cover P4, so the agent deliberates again. ML says Critical 0.87 and
DL says Critical 0.99. The only free doctor D2, planned for P2, now goes to P4,
along with an emergency bed. P2 waits for a doctor. P1's remaining actions
(evaluation, transfer, monitoring) are kept.

### 4.4 A patient deteriorates (`dynamic_deterioration.json`)

* After step 3, a new reading for P2 (HR 104, SpO2 93). P2 is still not
  critical according to the models and rules, so the plan is **still valid**
  and the agent continues without replanning.
* After step 4, a second reading (HR 122, SBP 92, SpO2 89, RR 27). The GRU now
  sees a deteriorating trajectory: `DL_Risk(P2, Critical, 0.99)`. P2's priority
  changes from normal to critical and the agent replans. P2 now receives D2
  and an emergency bed before P3.

### 4.5 New critical patient and ICU loss together (`dynamic_new_critical_and_icu_lost.json`)

The situation of the project statement's end-to-end example. After step 2 (P1
holds ICU1 and D1), P4 arrives *and* ICU1 goes out of service. The agent finds
two reasons to reconsider: `TransferToICU(P1, ICU1)` can no longer be executed,
and P4 is not covered. Both patients are critical (ML Critical 0.87 and DL
Critical 0.99 for P4) and there is no ICU bed left, so Search (cost 184) gives
each of them an emergency bed as degraded care: P1 keeps D1 and gets EB1 and
the monitor, P4 gets D2 and EB2. The only monitor stays with P1, P4's monitor
need is deferred, and P2 and P3 wait for the resources to be freed. The new
plan (10 actions) is valid and fully executed.

## 5. Running

```text
python agent.py list                                         # bundled scenarios
python agent.py run data/scenarios/end_to_end.json           # complete trace
python agent.py run data/scenarios/dynamic_icu_unavailable.json
python agent.py --quiet run data/scenarios/dynamic_new_critical.json
python agent.py run data/scenarios/dynamic_new_critical_and_icu_lost.json
python agent.py --strategy ucs demo                          # all scenarios, decisions by UCS
```

A scenario is a JSON file with `environment` (Block 1 format), `histories`
(vital-sign readings per patient) and `events`. Each event has `after_step`,
`type` (`resource_unavailable`, `resource_available`, `new_resource`,
`new_patient`, `vitals_update`) and an optional `note`. `"base": "other.json"`
reuses another scenario's environment.

## 6. Limitations

* Time is discrete (one action = one step). Durations, and staff becoming free
  again after treating a patient, are not simulated, so a deferred patient
  stays deferred unless an event frees a resource.
* An executed reservation is never taken back from a patient to give it to a
  more urgent one (no pre-emption). A real system might move a stable patient
  out of the ICU.
* Every deliberation rebuilds the KB and re-runs the models from scratch. This
  is simple and fast at this size, but an incremental update would scale better.

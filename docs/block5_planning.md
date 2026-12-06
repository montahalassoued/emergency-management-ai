# Block 5 – Planning and intelligent decision making

**Question addressed:** once the agent has selected a solution, what sequence
of actions should it perform to achieve that solution?

Code: `planning.py` (STRIPS actions, planner, validator). It is called by the
agent in `agent.py`, and tested in `tests/test_agent.py`.

## 1. Search versus Planning

| | Search (Block 4) | Planning (Block 5) |
|---|---|---|
| Decides | *which* resource goes to *which* patient | *in which order* to act to get there |
| State | (next need to decide, resources already used) | set of ground atoms describing the world |
| Result | a configuration: P1 ← ICU1, D1, MON1 … | a sequence: reserve ICU1, assign D1, evaluate P1, transfer … |
| Optimises | waiting and degraded care (cost function) | number of actions, with urgent patients first |

Search answers "what should the department look like?". Planning answers
"how do we get there without breaking any rule?". The planner never chooses
resources. It only uses those chosen by Search, plus those a patient already
holds.

## 2. Representation (STRIPS)

A state is a set of ground atoms. An action has preconditions (atoms that
must hold), an add list and a delete list:

```
apply(state, a) = (state − del(a)) ∪ add(a)     if pre(a) ⊆ state
```

### Initial state

Built by `build_planning_problem` from the outputs of the previous blocks:

| Atom | Comes from |
|---|---|
| `Available(R)` | Block 1: resource status |
| `DoctorAssigned(P, D)`, `ICUReserved(P, B)` … | Block 1: assignments already made |
| `Allocated(P, R)` | Block 4: allocation chosen by Search |
| `CriticalRisk(P)`, `RequiresUrgentEvaluation(P)` | Block 2: derived by the Knowledge Base, from the Block 3 evidence |
| `Evaluated(P)`, `Placed(P)` … | actions already executed (Block 6 keeps them after replanning) |

### Actions

| Action | Preconditions | Add | Delete |
|---|---|---|---|
| AssignDoctor(P, D) | Available(D), Allocated(P, D) | DoctorAssigned(P, D) | Available(D) |
| ReserveICUBed(P, B) | **CriticalRisk(P)**, Available(B), Allocated(P, B) | ICUReserved(P, B) | Available(B) |
| ReserveBed(P, B) | Available(B), Allocated(P, B) | BedReserved(P, B) | Available(B) |
| ReserveExamRoom(P, R) | Available(R), Allocated(P, R) | RoomReserved(P, R) | Available(R) |
| UrgentEvaluation(P, D) | DoctorAssigned(P, D), RequiresUrgentEvaluation(P) | Evaluated(P) | |
| Evaluate(P, D) | DoctorAssigned(P, D) | Evaluated(P) | |
| TransferToICU(P, B) | ICUReserved(P, B), Evaluated(P) | Placed(P), InBed(P, B) | |
| TransferToBed(P, B) | BedReserved(P, B), Evaluated(P) | Placed(P), InBed(P, B) | |
| AttachMonitor(P, M) | Available(M), Allocated(P, M), Placed(P) | Monitoring(P, M) | Available(M) |
| Examine(P, R) | RoomReserved(P, R), Evaluated(P) | Examined(P) | |
| Reevaluate(P, D) | Evaluated(P), Placed(P), Monitoring(P, M) | Reevaluated(P) | |

The reservation actions are the only ones that change the Block 1
environment: when the agent executes them it calls `assign_resource`. The
`CriticalRisk(P)` precondition links the planner to the logical reasoning.
The ICU bed can only be reserved for a patient the Knowledge Base has proved
critical.

### Goals

They follow from the allocation: every allocated resource reserved; every
patient with a doctor evaluated; placed if they have a bed; examined if they
have an exam room; re-evaluated if critical.

## 3. Algorithm

Forward state-space A*: from the initial state, apply every applicable
action, with cost 1 per action and
`h(s) = number of goal atoms not yet true in s`. Each action makes at most
one new goal atom true, so h never overestimates and the plan has the
minimum number of actions. Actions are grounded only for the resources of
the allocation (11 actions for the complete scenario), so the search space
stays small: 11 states are expanded for an 11-action plan.

When two actions are equally good, the one belonging to the most urgent
patient is tried first, so a critical patient's actions come first in the
plan.

## 4. Plan validation

`validate_plan(initial, plan, goals)` replays a plan from the current state
and lists every action whose preconditions do not hold, and every goal not
reached. The agent validates each new plan before executing it. Before each
step, and after every change in the environment, it checks the rest of the
plan against the current state. For example, putting the transfer first:

```
step 1 TransferToICU(P1, ICU1): precondition(s) not satisfied: Evaluated(P1), ICUReserved(P1, ICU1)
```

## 5. Result on the complete scenario

Search chose P1 ← ICU1, D1, MON1; P2 ← D2, EB1; P3 ← EB2 (waiting for a
doctor). The planner returns:

```
 1. ReserveICUBed(P1, ICU1)     pre: Allocated(P1, ICU1), Available(ICU1), CriticalRisk(P1)
 2. AssignDoctor(P1, D1)        pre: Allocated(P1, D1), Available(D1)
 3. UrgentEvaluation(P1, D1)    pre: DoctorAssigned(P1, D1), RequiresUrgentEvaluation(P1)
 4. TransferToICU(P1, ICU1)     pre: Evaluated(P1), ICUReserved(P1, ICU1)
 5. AttachMonitor(P1, MON1)     pre: Allocated(P1, MON1), Available(MON1), Placed(P1)
 6. Reevaluate(P1, D1)          pre: Evaluated(P1), Monitoring(P1, MON1), Placed(P1)
 7. AssignDoctor(P2, D2)
 8. ReserveBed(P2, EB1)
 9. Evaluate(P2, D2)
10. TransferToBed(P2, EB1)
11. ReserveBed(P3, EB2)
plan check: valid — every precondition holds when its action runs, all goals reached
```

The order satisfies the constraints of the project statement. ICU1 is
reserved before P1 is transferred. P1 is evaluated before the transfer.
Monitoring starts once P1 is in place, and the re-evaluation comes last. D1
is never given to two patients, because `AssignDoctor` deletes `Available(D1)`.

When the environment changes, Block 6 calls the planner again from the
current state. Facts such as `Evaluated(P1)` are kept, so actions already
done are not repeated (see `docs/block6_agent.md`).

## 6. Limitations

* Actions have no duration and resources are never released by the plan:
  staff becoming free after treating a patient is not modelled.
* Unit cost per action: the plan is the shortest one, not the fastest in
  real time. Durations would need temporal planning.
* The domain is written in Python, not PDDL. The structure is the same
  (objects, predicates, actions with pre/add/delete), so it could be
  exported to PDDL and solved with an external planner.

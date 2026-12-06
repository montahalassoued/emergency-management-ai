# Block 4 – Search and intelligent resource allocation

**Question addressed:** given the current knowledge, patient priorities,
constraints and available resources, which valid resource allocation should
the agent select?

Code: `search.py` (formulation and algorithms), `allocate.py` (CLI), tests in
`tests/test_search.py`.

## 1. Input: requirements derived by reasoning

Search does not decide what patients need. The Knowledge Base derives it
(`kb.requirements()`), using the explicit rules and the ML/DL evidence. For
the complete scenario of the project statement:

| Patient | Priority | Needs | Why (rules) |
|---|---|---|---|
| P1 | critical | cardiology doctor, monitor, ICU bed | `DL_Risk(P1, Critical, 0.94)` → L4 → CriticalRisk → D3 RequiresICU; chest pain → D4; hypoxemia → D5 |
| P2 | normal | doctor, emergency bed | fever → N5 |
| P3 | normal | doctor, exam room | abdominal pain → N6 |

Resources: D1 (cardiology), D2 (general), EB1, EB2, ICU1, MON1. There are 7
needs and only 2 doctors, so someone has to wait.

## 2. Formulation

| Element | Definition |
|---|---|
| Needs | sorted by priority (critical, high, normal), then patient, then resource kind |
| State | (index i of the next need to decide, set of resources already used) |
| Initial state | (0, ∅). Resources already assigned in the environment are not free, and needs they cover are removed |
| Actions | `Assign(need_i, r)` for each free resource r compatible with need i, or `Defer(need_i)` (the patient waits) |
| Constraint | a critical need may be deferred only if no compatible resource is free |
| Transition | i → i+1; r is added to the used set |
| Goal test | i = number of needs: every need decided, no resource used twice (by construction) |
| Path cost | sum of the step costs below |

Two different paths that reach the same (i, used) have the same possible
futures, so the search is a graph search with duplicate detection.

### Cost function

| Step | Cost | Meaning |
|---|---|---|
| use a compatible resource | 1 | resource usage |
| general doctor for a specialist need | +6 | care below what was required |
| specialist for a generic need | +2 | specialists are scarce |
| emergency bed for an ICU need | +20 | degraded care while waiting for ICU |
| emergency bed used as exam room | +2 | bed blocked for a minor case |
| defer a need | 100 / 40 / 10 | waiting penalty for critical / high / normal |

The cost combines the objectives defined in Block 1. **Waiting** is penalised
by urgency (one critical patient waiting costs as much as ten normal ones).
**Care quality** is penalised when a substitute resource is used. **Resource
efficiency** is penalised when a scarce resource is spent on a minor need.
An ICU bed can never go to a patient who does not require it, which matches
the precondition `CriticalRisk(P)` of `ReserveICUBed` in Block 5.

## 3. Strategies

* **Uniform Cost Search**: f(n) = g(n).
* **A\***: f(n) = g(n) + h(n).
* **Greedy best-first**: f(n) = h(n). Included only to show what is lost
  without g.

All three share the same state space and cost. Ties go to the deeper node. A
state is expanded again only if a cheaper path to it is found (reopening).

### Heuristic

For every undecided need, take the cheapest option it could get if it did not
have to share resources with the other remaining needs: its cheapest
compatible free resource, or its waiting penalty if none is free. Then, for
each *pool* of interchangeable resources (staff; beds and rooms; equipment), if
the remaining needs outnumber the free resources of the pool, at least
`demand − supply` of them cannot be served. Add the smallest `penalty − cheapest`
differences for that many needs.

**Admissible:** both parts are lower bounds. The first ignores conflicts
between needs. The second only counts shortages that are unavoidable, and
charges each at the smallest possible extra cost. So h never overestimates
and A* returns an optimal allocation. The tests check this against an
exhaustive enumeration of all allocations on 12 random problems.

## 4. Result on the complete scenario

```
UCS  cost 18, expanded 15 states
A*   cost 18, expanded 7 states
  Assign(P1:icu_bed, ICU1)               1
  Assign(P1:doctor[cardiology], D1)      1
  Assign(P1:equipment[monitor], MON1)    1
  Assign(P2:doctor, D2)                  1
  Assign(P2:emergency_bed, EB1)          1
  Defer(P3:doctor)                       10
  Assign(P3:exam_room, EB2)              3
```

The critical patient gets everything. One normal patient waits for a doctor,
since there are only two. Giving D1 to P2 or P3 instead would leave P1 without
a cardiologist, which costs more.

## 5. Experiments (`python allocate.py compare`)

Random emergency departments where demand exceeds supply (seed = number of patients):

| Patients | Needs | Resources | UCS cost | UCS expanded | UCS ms | A* cost | A* expanded | A* ms | Greedy cost |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 6 | 7 | 47 | 38 | 0.3 | 47 | 6 | 0.1 | 47 |
| 5 | 10 | 7 | 55 | 122 | 0.6 | 55 | 62 | 0.4 | 124 |
| 7 | 15 | 10 | 84 | 506 | 4.4 | 84 | 79 | 0.7 | 200 |
| 9 | 19 | 13 | 106 | 3 301 | 39 | 106 | 497 | 7.5 | 320 |
| 11 | 25 | 13 | 253 | 28 418 | 390 | 253 | 25 | 0.7 | 469 |
| 13 | 29 | 17 | 210 | 166 313 | 2 858 | 210 | 3 718 | 114 | 446 |
| 15 | 35 | 20 | 245 | 2 463 378 | 58 300 | 245 | 192 441 | 5 900 | 581 |

(Times depend on the machine; expanded states and costs are deterministic.)

* **Solution cost / quality.** UCS and A* always find the same optimal cost.
  Greedy finds a solution after expanding only one node per need, but costs
  up to 2.6× more: it gives resources to whoever looks cheapest now and
  leaves critical patients waiting later.
* **Explored states.** A* expands 5× to 1000× fewer states than UCS. The gain
  is largest when resources are clearly short (11 patients: 25 vs 28 418),
  because the shortage term of h then sees the unavoidable waiting penalties
  from the start.
* **Time.** UCS grows exponentially with the number of needs (about a minute
  at 35 needs). A* stays well under a second up to about 30 needs. For a real
  emergency department of this size, A* is usable and UCS is not.

## 6. Limitations

* Needs are decided in a fixed priority order. This keeps the state space
  finite and small, but it is a modelling choice.
* The cost weights (100/40/10, +20 …) are design choices. Different weights
  give different "optimal" allocations, so they should be discussed with the
  users of such a system.
* Time is not modelled: a deferred patient simply waits for the next
  deliberation, when resources may have been freed (Block 6 replans on every
  change).

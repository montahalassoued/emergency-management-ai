"""Block 5 (minimal version used by the agent): STRIPS planning.

Search (Block 4) chooses a *configuration*: which resource goes to which
patient. Planning finds the *ordered sequence of actions* that reaches it,
where every action has explicit preconditions and effects, for example:

    ReserveICUBed(P1, ICU1)
        pre:  CriticalRisk(P1), Available(ICU1), Allocated(P1, ICU1)
        add:  ICUReserved(P1, ICU1)
        del:  Available(ICU1)

The state is a set of ground atoms. The planner is a forward A* search in that
state space with h = number of goal atoms not yet true. Each action adds at
most one goal atom, so h is admissible and the plan is as short as possible.
Ties are broken in favour of the most urgent patient, so critical patients'
actions come first in the plan. ``validate_plan`` replays a plan and reports
any action whose preconditions do not hold.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Any, Iterable

from search import PRIORITY_RANK

BED_KINDS = ("icu_bed", "emergency_bed")


@dataclass(frozen=True)
class Action:
    name: str
    args: tuple[str, ...]
    pre: frozenset[str]
    add: frozenset[str]
    delete: frozenset[str] = frozenset()
    changes_environment: bool = False  # assigns the resource args[1] to the patient args[0]

    def __str__(self) -> str:
        return f"{self.name}({', '.join(self.args)})"

    def describe(self) -> str:
        parts = [str(self), f"    pre: {', '.join(sorted(self.pre))}", f"    add: {', '.join(sorted(self.add))}"]
        if self.delete:
            parts.append(f"    del: {', '.join(sorted(self.delete))}")
        return "\n".join(parts)


def applicable(state: frozenset[str], action: Action) -> bool:
    return action.pre <= state


def apply(state: frozenset[str], action: Action) -> frozenset[str]:
    return (state - action.delete) | action.add


@dataclass
class PlanningProblem:
    initial: frozenset[str]
    goals: frozenset[str]
    actions: list[Action]


def build_planning_problem(
    allocation: dict[str, list[str]],
    environment: Any,
    knowledge_base: Any,
    priorities: dict[str, str],
    progress: Iterable[str] = (),
) -> PlanningProblem:
    """Ground the actions and goals for a Search allocation.

    ``allocation`` holds the resources Search chose ({patient: [resource ids]}).
    Resources the patient already holds in the environment count as already
    reserved. ``progress`` holds the procedural facts achieved so far
    (Evaluated(P1), Placed(P1)...), which the environment does not store.
    """
    state: set[str] = set(progress)
    for resource in environment.resources.values():
        if resource.status.value == "available":
            state.add(f"Available({resource.id})")
    held: dict[str, list[str]] = {}
    for assignment in environment.assignments:
        held.setdefault(assignment.patient_id, []).append(assignment.resource_id)
        state.add(_reserved_atom(assignment.patient_id, environment.resources[assignment.resource_id]))
    for patient, resources in allocation.items():
        for resource_id in resources:
            state.add(f"Allocated({patient}, {resource_id})")
    for patient in set(allocation) | set(held):
        for predicate in ("CriticalRisk", "RequiresUrgentEvaluation"):
            if knowledge_base.holds(f"{predicate}({patient})"):
                state.add(f"{predicate}({patient})")

    actions: list[Action] = []
    goals: set[str] = set()
    order = sorted(set(allocation) | set(held), key=lambda p: (PRIORITY_RANK.get(priorities.get(p, "normal"), 2), p))
    for patient in order:
        mine = [environment.resources[r] for r in held.get(patient, []) + allocation.get(patient, [])]
        new = set(allocation.get(patient, []))
        doctor = next((r for r in mine if r.kind.value == "doctor"), None)
        bed = next((r for r in mine if r.kind.value in BED_KINDS), None)
        room = next((r for r in mine if r.kind.value == "exam_room"), None)
        monitor = next((r for r in mine if r.kind.value == "equipment"), None)
        p = patient

        # Reservations: the only actions that change the Block 1 environment.
        for resource in mine:
            atom = _reserved_atom(p, resource)
            goals.add(atom)
            if resource.id not in new:
                continue
            r = resource.id
            pre = {f"Available({r})", f"Allocated({p}, {r})"}
            kind = resource.kind.value
            if kind == "doctor":
                name = "AssignDoctor"
            elif kind == "icu_bed":
                name, pre = "ReserveICUBed", pre | {f"CriticalRisk({p})"}
            elif kind == "emergency_bed":
                name = "ReserveBed"
            elif kind == "exam_room":
                name = "ReserveExamRoom"
            elif kind == "equipment":
                # a monitor is attached once the patient is in place
                name, pre = "AttachMonitor", pre | ({f"Placed({p})"} if bed and doctor else set())
            else:
                name = f"Assign{kind.title().replace('_', '')}"
            actions.append(Action(name, (p, r), frozenset(pre), frozenset({atom}), frozenset({f"Available({r})"}), True))

        if doctor:
            d = doctor.id
            urgent = f"RequiresUrgentEvaluation({p})" in state
            actions.append(
                Action(
                    "UrgentEvaluation" if urgent else "Evaluate", (p, d),
                    frozenset({f"DoctorAssigned({p}, {d})"} | ({f"RequiresUrgentEvaluation({p})"} if urgent else set())),
                    frozenset({f"Evaluated({p})"}),
                )
            )
            goals.add(f"Evaluated({p})")
            if bed:
                b = bed.id
                icu = bed.kind.value == "icu_bed"
                reserved = f"ICUReserved({p}, {b})" if icu else f"BedReserved({p}, {b})"
                actions.append(
                    Action(
                        "TransferToICU" if icu else "TransferToBed", (p, b),
                        frozenset({reserved, f"Evaluated({p})"}),
                        frozenset({f"Placed({p})", f"InBed({p}, {b})"}),
                    )
                )
                goals.add(f"Placed({p})")
            if room:
                actions.append(
                    Action(
                        "Examine", (p, room.id),
                        frozenset({f"RoomReserved({p}, {room.id})", f"Evaluated({p})"}),
                        frozenset({f"Examined({p})"}),
                    )
                )
                goals.add(f"Examined({p})")
            if f"CriticalRisk({p})" in state:
                pre = {f"Evaluated({p})"}
                if bed:
                    pre.add(f"Placed({p})")
                if monitor:
                    pre.add(f"Monitoring({p}, {monitor.id})")
                actions.append(Action("Reevaluate", (p, d), frozenset(pre), frozenset({f"Reevaluated({p})"})))
                goals.add(f"Reevaluated({p})")
    return PlanningProblem(frozenset(state), frozenset(goals), actions)


def _reserved_atom(patient: str, resource: Any) -> str:
    kind = resource.kind.value
    if kind == "doctor":
        return f"DoctorAssigned({patient}, {resource.id})"
    if kind == "icu_bed":
        return f"ICUReserved({patient}, {resource.id})"
    if kind == "emergency_bed":
        return f"BedReserved({patient}, {resource.id})"
    if kind == "exam_room":
        return f"RoomReserved({patient}, {resource.id})"
    if kind == "equipment":
        return f"Monitoring({patient}, {resource.id})"
    return f"Assigned({patient}, {resource.id})"


@dataclass
class PlanResult:
    plan: list[Action] | None
    expanded: int

    @property
    def found(self) -> bool:
        return self.plan is not None


def plan(problem: PlanningProblem, max_expansions: int = 200_000) -> PlanResult:
    """Forward A* over STRIPS states (unit action cost, h = unsatisfied goals)."""
    counter = itertools.count()
    start = problem.initial

    def h(state: frozenset[str]) -> int:
        return len(problem.goals - state)

    frontier = [(h(start), h(start), next(counter), start, ())]
    best = {start: 0}
    expanded = 0
    while frontier and expanded < max_expansions:
        _, _, _, state, path = heapq.heappop(frontier)
        if problem.goals <= state:
            return PlanResult(list(path), expanded)
        if len(path) > best.get(state, len(path)):
            continue
        expanded += 1
        for action in problem.actions:  # already ordered by patient urgency
            if not applicable(state, action):
                continue
            child = apply(state, action)
            g = len(path) + 1
            if g >= best.get(child, g + 1):
                continue
            best[child] = g
            heapq.heappush(frontier, (g + h(child), h(child), next(counter), child, path + (action,)))
    return PlanResult(None, expanded)


def validate_plan(initial: frozenset[str], steps: list[Action], goals: frozenset[str] = frozenset()) -> list[str]:
    """Replay the plan; return the problems found (empty list = valid plan)."""
    issues = []
    state = initial
    for number, action in enumerate(steps, 1):
        missing = action.pre - state
        if missing:
            issues.append(f"step {number} {action}: precondition(s) not satisfied: {', '.join(sorted(missing))}")
        state = apply(state, action)
    unreached = goals - state
    if unreached:
        issues.append(f"goal(s) not reached: {', '.join(sorted(unreached))}")
    return issues

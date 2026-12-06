"""Block 4: resource allocation as a state-space search problem.

The Knowledge Base (Block 2) says *what* each patient needs
(``kb.requirements()``: a priority and a list of resource needs). Search
decides *which* available resource serves which need when there are not
enough resources for everyone.

Formulation
-----------
* **Needs** are sorted by priority (critical, then high, then normal) and the
  search decides them one at a time in that order.
* **State**: (index of the next need to decide, set of resources already
  used). The choices made so far are kept on the search node to rebuild the
  allocation, but they do not affect the future, so two paths that reach the
  same state are interchangeable. This is what makes graph search with
  duplicate detection valid.
* **Initial state**: (0, ∅). Resources already assigned in the environment are
  not available, and needs they already cover are not part of the problem.
* **Actions** for need i: ``Assign(need_i, r)`` for every free resource r
  compatible with the need, or ``Defer(need_i)``, meaning the patient waits
  for that resource. Hard constraint: a *critical* need may be deferred only
  if no compatible resource is free.
* **Transition**: i → i + 1, and r is added to the used set if assigned.
* **Goal test**: every need is decided (i = number of needs). By construction
  no resource is used twice and no critical patient is left waiting while a
  suitable resource is idle.
* **Step cost** (see ``assignment_cost`` and ``DEFER_PENALTY``):
  - using a resource costs 1 (resource usage);
  - an imperfect match costs extra: a general doctor for a specialist need
    (+6), a specialist for a generic need (+2, specialists are scarce), an
    emergency bed for a patient who needs the ICU (+20, degraded care while
    waiting for an ICU bed), an emergency bed used as an exam room (+2);
  - deferring a need costs the waiting penalty of the patient's priority:
    critical 100, high 40, normal 10.
  The cost therefore measures *who waits, how urgent they are, and how far the
  care received is from the care required*. Minimising it serves critical
  patients first and avoids wasting scarce resources.

Strategies: Uniform Cost Search (f = g), A* (f = g + h) and greedy best-first
(f = h, for comparison only, since it is not optimal).

Heuristic h(n): for each need still undecided, the cheapest option it could
take *if it did not have to share resources with the other remaining needs*
(cheapest compatible free resource, or its deferral penalty when none is
free). Relaxing the "a resource serves one need" constraint can only lower the
cost, so h never overestimates (admissible). Using a resource can only raise
the other needs' minima, so h(n) ≤ c(n, n') + h(n') (consistent), and A* with
a closed set returns an optimal allocation.
"""

from __future__ import annotations

import heapq
import itertools
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

PRIORITY_RANK = {"critical": 0, "high": 1, "normal": 2}
DEFER_PENALTY = {"critical": 100, "high": 40, "normal": 10}
KIND_ORDER = {"icu_bed": 0, "doctor": 1, "emergency_bed": 2, "exam_room": 3, "equipment": 4, "nurse": 5}
USE_COST = 1
# Resources that can stand in for each other form a pool: a need is only ever served from its pool.
POOL = {"doctor": "staff", "nurse": "nurses", "icu_bed": "places", "emergency_bed": "places", "exam_room": "places", "equipment": "equipment"}


@dataclass(frozen=True)
class Need:
    patient: str
    kind: str
    specialty: str | None
    priority: str

    def __str__(self) -> str:
        what = self.kind if self.specialty is None else f"{self.kind}[{self.specialty}]"
        return f"{self.patient}:{what}"


@dataclass(frozen=True)
class ResourceInfo:
    id: str
    kind: str
    specialty: str | None


def assignment_cost(need: Need, resource: ResourceInfo) -> int | None:
    """Cost of serving ``need`` with ``resource``, or None if they are incompatible."""
    if need.kind == "doctor" and resource.kind == "doctor":
        if need.specialty is None:
            return USE_COST + (2 if resource.specialty not in (None, "general") else 0)
        return USE_COST + (0 if resource.specialty == need.specialty else 6)
    if need.kind == "icu_bed":
        if resource.kind == "icu_bed":
            return USE_COST
        if resource.kind == "emergency_bed":
            return USE_COST + 20
        return None
    if need.kind == "exam_room":
        if resource.kind == "exam_room":
            return USE_COST
        if resource.kind == "emergency_bed":
            return USE_COST + 2
        return None
    if need.kind == resource.kind and (need.specialty is None or need.specialty == resource.specialty):
        return USE_COST
    return None


@dataclass
class AllocationProblem:
    needs: tuple[Need, ...]
    resources: tuple[ResourceInfo, ...]
    options: list[list[tuple[ResourceInfo, int]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.needs = tuple(
            sorted(
                self.needs,
                key=lambda n: (PRIORITY_RANK[n.priority], n.patient, KIND_ORDER.get(n.kind, 9), n.specialty or ""),
            )
        )
        self.options = []
        for need in self.needs:
            compatible = [(r, c) for r in self.resources if (c := assignment_cost(need, r)) is not None]
            self.options.append(sorted(compatible, key=lambda item: (item[1], item[0].id)))

    # ---- the formal elements of the search problem

    def initial_state(self) -> tuple[int, frozenset[str]]:
        return 0, frozenset()

    def is_goal(self, state: tuple[int, frozenset[str]]) -> bool:
        return state[0] == len(self.needs)

    def actions(self, state: tuple[int, frozenset[str]]) -> list[tuple[str | None, int]]:
        """(resource id or None for Defer, step cost) for the next undecided need."""
        index, used = state
        need = self.needs[index]
        free = [(r.id, c) for r, c in self.options[index] if r.id not in used]
        actions: list[tuple[str | None, int]] = list(free)
        if need.priority != "critical" or not free:
            actions.append((None, DEFER_PENALTY[need.priority]))
        return actions

    def result(self, state: tuple[int, frozenset[str]], resource: str | None) -> tuple[int, frozenset[str]]:
        index, used = state
        return index + 1, used if resource is None else used | {resource}

    def heuristic(self, state: tuple[int, frozenset[str]]) -> int:
        """Admissible estimate of the remaining cost (see the module docstring)."""
        index, used = state
        total = 0
        shortage: dict[str, list[int]] = {}
        demand: dict[str, int] = {}
        for j in range(index, len(self.needs)):
            need = self.needs[j]
            penalty = DEFER_PENALTY[need.priority]
            free = [c for r, c in self.options[j] if r.id not in used]
            if not free:
                total += penalty
                continue
            cheapest = min(free)
            total += cheapest
            pool = POOL[need.kind]
            demand[pool] = demand.get(pool, 0) + 1
            # if this need cannot get a resource, the best it can do instead is defer
            shortage.setdefault(pool, []).append(penalty - cheapest)
        for pool, extras in shortage.items():
            supply = sum(1 for r in self.resources if POOL.get(r.kind) == pool and r.id not in used)
            missing = demand[pool] - supply
            if missing > 0:
                total += sum(sorted(extras)[:missing])
        return total


@dataclass
class SearchResult:
    algorithm: str
    found: bool
    cost: float
    choices: list[tuple[Need, str | None, int]]
    expanded: int
    generated: int
    max_frontier: int
    seconds: float

    def allocation(self) -> dict[str, list[str]]:
        """{patient: [resource ids]} for the needs that received a resource."""
        result: dict[str, list[str]] = {}
        for need, resource, _ in self.choices:
            if resource is not None:
                result.setdefault(need.patient, []).append(resource)
        return result

    def deferred(self) -> list[Need]:
        return [need for need, resource, _ in self.choices if resource is None]

    def format(self) -> str:
        lines = [
            f"{self.algorithm}: cost {self.cost:g} | expanded {self.expanded} | generated {self.generated}"
            f" | max frontier {self.max_frontier} | {self.seconds * 1000:.2f} ms"
        ]
        for need, resource, cost in self.choices:
            action = f"Assign({need}, {resource})" if resource else f"Defer({need})"
            lines.append(f"  {action:<44} cost {cost}")
        return "\n".join(lines)


def best_first_search(
    problem: AllocationProblem, f: Callable[[float, int], float], name: str
) -> SearchResult:
    """Graph search ordered by f(g, h); ties go to the deeper node, then FIFO.

    A state is expanded again only if it is reached later by a cheaper path
    (reopening), so A* stays optimal with any admissible heuristic.
    """
    started = time.perf_counter()
    counter = itertools.count()
    start = problem.initial_state()
    h0 = problem.heuristic(start)
    frontier: list[tuple[float, int, int, tuple, float, tuple]] = [(f(0, h0), -start[0], next(counter), start, 0.0, ())]
    best_g = {start: 0.0}
    expanded = generated = 0
    max_frontier = 1
    while frontier:
        _, _, _, state, g, path = heapq.heappop(frontier)
        if g > best_g[state]:
            continue  # stale entry: a cheaper path to this state was found later
        if problem.is_goal(state):
            choices = [(problem.needs[i], resource, cost) for i, (resource, cost) in enumerate(path)]
            return SearchResult(name, True, g, choices, expanded, generated, max_frontier, time.perf_counter() - started)
        expanded += 1
        for resource, cost in problem.actions(state):
            child = problem.result(state, resource)
            g2 = g + cost
            generated += 1
            if g2 >= best_g.get(child, float("inf")):
                continue
            best_g[child] = g2
            heapq.heappush(frontier, (f(g2, problem.heuristic(child)), -child[0], next(counter), child, g2, path + ((resource, cost),)))
        max_frontier = max(max_frontier, len(frontier))
    return SearchResult(name, False, float("inf"), [], expanded, generated, max_frontier, time.perf_counter() - started)


def uniform_cost_search(problem: AllocationProblem) -> SearchResult:
    return best_first_search(problem, lambda g, h: g, "UCS")


def a_star_search(problem: AllocationProblem) -> SearchResult:
    return best_first_search(problem, lambda g, h: g + h, "A*")


def greedy_search(problem: AllocationProblem) -> SearchResult:
    return best_first_search(problem, lambda g, h: h, "Greedy")


STRATEGIES = {"ucs": uniform_cost_search, "astar": a_star_search, "greedy": greedy_search}


# --------------------------------------------------------------------------- building the problem from Blocks 1-2


def _covered(need: Need, held: list[ResourceInfo]) -> ResourceInfo | None:
    for resource in held:
        if assignment_cost(need, resource) is not None:
            return resource
    return None


def build_problem(requirements: dict[str, dict[str, Any]], environment: Any) -> AllocationProblem:
    """Turn ``kb.requirements()`` and the environment's free resources into a search problem.

    Needs already covered by a resource the patient holds are left out, and so
    are resources that are not available.
    """
    resources = {
        r.id: ResourceInfo(r.id, r.kind.value, r.specialty) for r in environment.resources.values()
    }
    held: dict[str, list[ResourceInfo]] = {}
    for assignment in environment.assignments:
        held.setdefault(assignment.patient_id, []).append(resources[assignment.resource_id])
    needs = []
    for patient, info in requirements.items():
        mine = list(held.get(patient, []))
        for item in info["needs"]:
            need = Need(patient, item["kind"], item["specialty"], info["priority"])
            already = _covered(need, mine)
            if already is not None:
                mine.remove(already)
                continue
            needs.append(need)
    free = tuple(
        resources[r.id] for r in environment.resources.values() if r.status.value == "available"
    )
    return AllocationProblem(tuple(needs), free)


# --------------------------------------------------------------------------- experiments


def random_problem(n_patients: int, seed: int) -> AllocationProblem:
    """A random emergency department with more demand than supply."""
    rng = random.Random(seed)
    needs: list[Need] = []
    for p in range(n_patients):
        priority = rng.choices(["critical", "high", "normal"], weights=[2, 3, 5])[0]
        patient = f"P{p + 1}"
        needs.append(Need(patient, "doctor", "cardiology" if rng.random() < 0.3 else None, priority))
        if priority == "critical":
            needs.append(Need(patient, "icu_bed", None, priority))
        else:
            needs.append(Need(patient, rng.choice(["emergency_bed", "exam_room"]), None, priority))
        if priority != "normal" and rng.random() < 0.5:
            needs.append(Need(patient, "equipment", "monitor", priority))
    scale = max(1, n_patients // 3)
    resources = (
        [ResourceInfo(f"D{i + 1}", "doctor", "cardiology" if i == 0 else "general") for i in range(scale + 1)]
        + [ResourceInfo(f"EB{i + 1}", "emergency_bed", None) for i in range(scale + 1)]
        + [ResourceInfo(f"ICU{i + 1}", "icu_bed", None) for i in range(max(1, scale // 2))]
        + [ResourceInfo(f"MON{i + 1}", "equipment", "monitor") for i in range(scale)]
        + [ResourceInfo("ER1", "exam_room", None)]
    )
    return AllocationProblem(tuple(needs), tuple(resources))


def compare(problems: Iterable[tuple[str, AllocationProblem]]) -> list[dict[str, Any]]:
    rows = []
    for label, problem in problems:
        row: dict[str, Any] = {"problem": label, "needs": len(problem.needs), "resources": len(problem.resources)}
        for key, strategy in STRATEGIES.items():
            result = strategy(problem)
            row[key] = {
                "cost": result.cost,
                "expanded": result.expanded,
                "generated": result.generated,
                "max_frontier": result.max_frontier,
                "ms": round(result.seconds * 1000, 2),
            }
        rows.append(row)
    return rows


def format_comparison(rows: list[dict[str, Any]]) -> str:
    header = (
        f"{'problem':<14}{'needs':>6}{'res':>5} | {'UCS cost':>9}{'expanded':>10}{'ms':>9}"
        f" | {'A* cost':>8}{'expanded':>10}{'ms':>9} | {'Greedy cost':>12}{'expanded':>10}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        u, a, g = row["ucs"], row["astar"], row["greedy"]
        lines.append(
            f"{row['problem']:<14}{row['needs']:>6}{row['resources']:>5} | {u['cost']:>9g}{u['expanded']:>10}{u['ms']:>9.2f}"
            f" | {a['cost']:>8g}{a['expanded']:>10}{a['ms']:>9.2f} | {g['cost']:>12g}{g['expanded']:>10}"
        )
    return "\n".join(lines)

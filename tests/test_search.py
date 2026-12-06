import itertools
import unittest

from search import (
    DEFER_PENALTY,
    AllocationProblem,
    Need,
    ResourceInfo,
    a_star_search,
    assignment_cost,
    build_problem,
    greedy_search,
    random_problem,
    uniform_cost_search,
)
from emergency_management import Environment

DOCTOR_CARDIO = ResourceInfo("D1", "doctor", "cardiology")
DOCTOR_GENERAL = ResourceInfo("D2", "doctor", "general")
ICU = ResourceInfo("ICU1", "icu_bed", None)
BED = ResourceInfo("EB1", "emergency_bed", None)


def brute_force_cost(problem: AllocationProblem) -> float:
    """Cheapest valid allocation by enumerating every combination of choices."""
    best = float("inf")
    choices = [[(r.id, c) for r, c in options] + [(None, DEFER_PENALTY[n.priority])] for n, options in zip(problem.needs, problem.options)]
    for combination in itertools.product(*choices):
        used = [r for r, _ in combination if r is not None]
        if len(used) != len(set(used)):
            continue
        valid = True
        for i, (resource, _) in enumerate(combination):
            if resource is None and problem.needs[i].priority == "critical":
                taken_before = {r for r, _ in combination[:i] if r is not None}
                if any(r.id not in taken_before for r, _ in problem.options[i]):
                    valid = False
        if valid:
            best = min(best, sum(c for _, c in combination))
    return best


class CostTests(unittest.TestCase):
    def test_compatibility_and_costs(self) -> None:
        self.assertEqual(assignment_cost(Need("P1", "icu_bed", None, "critical"), ICU), 1)
        self.assertEqual(assignment_cost(Need("P1", "icu_bed", None, "critical"), BED), 21)
        self.assertIsNone(assignment_cost(Need("P1", "emergency_bed", None, "normal"), ICU))
        self.assertEqual(assignment_cost(Need("P1", "doctor", "cardiology", "high"), DOCTOR_CARDIO), 1)
        self.assertEqual(assignment_cost(Need("P1", "doctor", "cardiology", "high"), DOCTOR_GENERAL), 7)
        self.assertEqual(assignment_cost(Need("P1", "doctor", None, "normal"), DOCTOR_CARDIO), 3)
        self.assertIsNone(assignment_cost(Need("P1", "doctor", None, "normal"), BED))


class SearchTests(unittest.TestCase):
    def test_critical_patient_gets_the_only_icu_bed(self) -> None:
        problem = AllocationProblem(
            (Need("P2", "icu_bed", None, "high"), Need("P1", "icu_bed", None, "critical")),
            (ICU,),
        )
        result = a_star_search(problem)
        self.assertEqual(result.allocation(), {"P1": ["ICU1"]})
        self.assertEqual([str(n) for n in result.deferred()], ["P2:icu_bed"])

    def test_critical_need_is_never_deferred_while_a_compatible_resource_is_free(self) -> None:
        problem = AllocationProblem((Need("P1", "icu_bed", None, "critical"),), (BED,))
        result = uniform_cost_search(problem)
        self.assertEqual(result.allocation(), {"P1": ["EB1"]})  # 21 < 100, and deferring is forbidden anyway

    def test_ucs_and_a_star_are_optimal_and_a_star_expands_less(self) -> None:
        for seed in range(12):
            problem = random_problem(4, seed)
            ucs, astar, greedy = uniform_cost_search(problem), a_star_search(problem), greedy_search(problem)
            optimum = brute_force_cost(problem)
            self.assertEqual(ucs.cost, optimum, f"seed {seed}")
            self.assertEqual(astar.cost, optimum, f"seed {seed}")
            self.assertGreaterEqual(greedy.cost, optimum)
            self.assertLessEqual(astar.expanded, ucs.expanded)

    def test_heuristic_is_admissible_at_the_start(self) -> None:
        for seed in range(12):
            problem = random_problem(4, seed)
            self.assertLessEqual(problem.heuristic(problem.initial_state()), brute_force_cost(problem))

    def test_no_resource_is_used_twice(self) -> None:
        result = a_star_search(random_problem(9, 3))
        used = [r for _, r, _ in result.choices if r is not None]
        self.assertEqual(len(used), len(set(used)))


class BuildProblemTests(unittest.TestCase):
    def test_held_resources_cover_needs_and_are_not_free(self) -> None:
        environment = Environment.from_dict(
            {
                "patients": [{"id": "P1", "age": 70}],
                "resources": [
                    {"id": "D1", "kind": "doctor", "specialty": "cardiology", "status": "assigned"},
                    {"id": "ICU1", "kind": "icu_bed"},
                ],
                "assignments": [{"patient_id": "P1", "resource_id": "D1"}],
            }
        )
        requirements = {"P1": {"priority": "critical", "needs": [
            {"kind": "doctor", "specialty": "cardiology"}, {"kind": "icu_bed", "specialty": None}]}}
        problem = build_problem(requirements, environment)
        self.assertEqual([str(n) for n in problem.needs], ["P1:icu_bed"])
        self.assertEqual([r.id for r in problem.resources], ["ICU1"])


if __name__ == "__main__":
    unittest.main()

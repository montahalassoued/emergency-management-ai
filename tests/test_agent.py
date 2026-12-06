import unittest
from pathlib import Path

from agent import SCENARIO_DIR, EmergencyAgent, load_scenario
from learning import RiskPredictor
from planning import Action, validate_plan


class AgentScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = RiskPredictor.train()

    def run_scenario(self, name: str) -> tuple[EmergencyAgent, list[str]]:
        scenario = load_scenario(SCENARIO_DIR / f"{name}.json")
        lines: list[str] = []
        agent = EmergencyAgent(scenario.environment, scenario.histories, self.predictor, out=lines.append)
        agent.run(scenario.events)
        return agent, lines

    def test_end_to_end_gives_icu_to_the_critical_patient(self) -> None:
        agent, _ = self.run_scenario("end_to_end")
        first = agent.deliberations[0]
        self.assertEqual(first.requirements["P1"]["priority"], "critical")
        self.assertIn("ICU1", first.chosen.allocation()["P1"])
        self.assertEqual(first.plan_issues, [])
        names = [str(a) for a in first.plan]
        self.assertLess(names.index("ReserveICUBed(P1, ICU1)"), names.index("TransferToICU(P1, ICU1)"))
        self.assertLess(names.index("UrgentEvaluation(P1, D1)"), names.index("TransferToICU(P1, ICU1)"))
        self.assertEqual(len(agent.deliberations), 1)
        self.assertIn("Reevaluated(P1)", agent.progress)

    def test_icu_failure_triggers_a_new_plan_without_icu(self) -> None:
        agent, lines = self.run_scenario("dynamic_icu_unavailable")
        self.assertEqual(len(agent.deliberations), 2)
        self.assertTrue(any("no longer adequate" in line for line in lines))
        replanned = agent.deliberations[1]
        self.assertNotIn("ICU1", sum(replanned.chosen.allocation().values(), []))
        self.assertTrue(all("ICU1" not in str(a) for a in replanned.plan))
        self.assertIn("Placed(P1)", agent.progress)

    def test_new_critical_patient_is_served_before_normal_ones(self) -> None:
        agent, _ = self.run_scenario("dynamic_new_critical")
        replanned = agent.deliberations[1]
        self.assertEqual(replanned.requirements["P4"]["priority"], "critical")
        self.assertIn("D2", replanned.chosen.allocation()["P4"])
        self.assertIn("P2:doctor", [str(n) for n in replanned.chosen.deferred()])

    def test_deterioration_changes_the_priority(self) -> None:
        agent, lines = self.run_scenario("dynamic_deterioration")
        self.assertTrue(any("still valid" in line for line in lines))  # the first reading is not enough
        self.assertEqual(agent.deliberations[-1].requirements["P2"]["priority"], "critical")
        self.assertTrue(any("priority changed" in line for line in lines))

    def test_new_critical_patient_and_icu_loss_together(self) -> None:
        agent, lines = self.run_scenario("dynamic_new_critical_and_icu_lost")
        self.assertEqual(len(agent.deliberations), 2)
        self.assertTrue(any("P4 is not covered" in line for line in lines))
        replanned = agent.deliberations[1]
        allocation = replanned.chosen.allocation()
        self.assertEqual(replanned.requirements["P4"]["priority"], "critical")
        self.assertNotIn("ICU1", sum(allocation.values(), []))
        self.assertIn("D2", allocation["P4"])
        self.assertIn("Placed(P1)", agent.progress)
        self.assertIn("Placed(P4)", agent.progress)

    def test_every_executed_plan_is_valid(self) -> None:
        for name in ("end_to_end", "dynamic_icu_unavailable", "dynamic_new_critical", "dynamic_deterioration",
                     "dynamic_new_critical_and_icu_lost"):
            agent, _ = self.run_scenario(name)
            for deliberation in agent.deliberations:
                self.assertEqual(deliberation.plan_issues, [], name)
                self.assertEqual(deliberation.searches["ucs"].cost, deliberation.searches["astar"].cost, name)


class PlanValidationTests(unittest.TestCase):
    def test_detects_unsatisfied_precondition(self) -> None:
        transfer = Action("TransferToICU", ("P1", "ICU1"), frozenset({"ICUReserved(P1, ICU1)"}), frozenset({"Placed(P1)"}))
        reserve = Action("ReserveICUBed", ("P1", "ICU1"), frozenset({"Available(ICU1)"}), frozenset({"ICUReserved(P1, ICU1)"}), frozenset({"Available(ICU1)"}))
        start = frozenset({"Available(ICU1)"})
        self.assertEqual(validate_plan(start, [reserve, transfer], frozenset({"Placed(P1)"})), [])
        issues = validate_plan(start, [transfer, reserve])
        self.assertIn("ICUReserved(P1, ICU1)", issues[0])


if __name__ == "__main__":
    unittest.main()

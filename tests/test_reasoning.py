import unittest
from pathlib import Path

from emergency_management import Environment, Patient, Resource, ResourceKind, VitalSigns
from main import load_environment
from reasoning import (
    Atom,
    KnowledgeBase,
    Var,
    load_rules,
    parse_atom,
    parse_rule,
    substitute,
    unify,
)

INITIAL_STATE = Path(__file__).resolve().parent.parent / "data" / "initial_state.json"


class UnificationTests(unittest.TestCase):
    def test_binds_variable_to_constant(self) -> None:
        theta = unify(parse_atom("RequiresSpecialist(?x, Cardiology)"), parse_atom("RequiresSpecialist(P1, Cardiology)"))
        self.assertEqual(theta, {Var("x"): "P1"})

    def test_chains_variable_bindings(self) -> None:
        theta = unify(parse_atom("P(?x, ?y, ?y)"), parse_atom("P(?y, ?z, A)"))
        self.assertIsNotNone(theta)
        self.assertEqual(substitute(Var("x"), theta), "A")
        self.assertEqual(substitute(Var("z"), theta), "A")

    def test_constant_clash_fails(self) -> None:
        self.assertIsNone(unify(parse_atom("HighRisk(P1)"), parse_atom("HighRisk(P2)")))

    def test_different_predicate_or_arity_fails(self) -> None:
        self.assertIsNone(unify(parse_atom("HighRisk(?x)"), parse_atom("CriticalRisk(P1)")))
        self.assertIsNone(unify(parse_atom("Age(?x)"), parse_atom("Age(P1, 72)")))

    def test_occurs_check(self) -> None:
        self.assertIsNone(unify(parse_atom("Monitors(?x, ?x)"), parse_atom("Monitors(?y, NurseOf(?y))")))

    def test_trace_records_steps(self) -> None:
        trace: list[str] = []
        unify(parse_atom("AssignedTo(?p, ICU1)"), parse_atom("AssignedTo(P1, ICU1)"), trace=trace)
        self.assertIn("bind ?p/P1", trace)


class ParsingTests(unittest.TestCase):
    def test_parses_numbers_variables_and_names(self) -> None:
        self.assertEqual(parse_atom("DL_Risk(P1, Critical, 0.91)"), Atom("DL_Risk", ("P1", "Critical", 0.91)))
        self.assertEqual(parse_atom("Age(?x, 72)"), Atom("Age", (Var("x"), 72)))

    def test_rule_accepts_course_notation(self) -> None:
        rule = parse_rule("ChestPain(?x) AND LowBloodPressure(?x) → HighRisk(?x)")
        self.assertEqual(len(rule.body), 2)
        self.assertEqual(rule.clause(), "¬ChestPain(?x) ∨ ¬LowBloodPressure(?x) ∨ HighRisk(?x)")

    def test_rejects_unsafe_rules(self) -> None:
        with self.assertRaisesRegex(ValueError, "do not appear in the body"):
            parse_rule("R: Patient(?x) -> Requires(?x, ?y)")
        with self.assertRaisesRegex(ValueError, "before an earlier condition binds it"):
            parse_rule("R: LessThan(?v, 90) & OxygenSaturation(?x, ?v) -> Hypoxemia(?x)")

    def test_default_rule_file_loads(self) -> None:
        self.assertGreater(len(load_rules()), 10)


class KnowledgeBaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kb = KnowledgeBase.from_environment(load_environment(INITIAL_STATE))

    def test_environment_facts_use_predicate_names(self) -> None:
        self.assertIsNotNone(self.kb.support("OxygenSaturation(P1, 88)"))
        self.assertIsNotNone(self.kb.support("Specialty(D1, cardiology)"))

    def test_forward_chaining_derives_from_explicit_knowledge(self) -> None:
        conclusions = {step.conclusion for step in self.kb.forward_chain()}
        self.assertIn(parse_atom("HighRisk(P1)"), conclusions)
        self.assertIn(parse_atom("RequiresUrgentEvaluation(P1)"), conclusions)
        self.assertNotIn(parse_atom("RequiresICU(P1)"), conclusions)
        self.assertNotIn(parse_atom("HighRisk(P2)"), conclusions)

    def test_dl_evidence_leads_to_icu_requirement(self) -> None:
        self.kb.add_prediction("DL", "P1", "Critical", 0.91)
        self.assertTrue(self.kb.holds("RequiresICU(P1)"))
        tree = self.kb.explain("RequiresICU(P1)")
        self.assertIn("DL_Risk(P1, Critical, 0.91)", tree)
        self.assertIn("[DL model]", tree)

    def test_low_confidence_prediction_is_ignored(self) -> None:
        self.kb.add_prediction("DL", "P1", "Critical", 0.5)
        self.assertFalse(self.kb.holds("RequiresICU(P1)"))

    def test_new_prediction_replaces_the_previous_one(self) -> None:
        self.kb.add_prediction("DL", "P1", "Critical", 0.91)
        self.kb.add_prediction("DL", "P1", "Low", 0.8)
        self.assertEqual(self.kb.facts("DL_Risk"), [parse_atom("DL_Risk(P1, Low, 0.8)")])
        self.assertFalse(self.kb.holds("RequiresICU(P1)"))

    def test_rejects_invalid_predictions(self) -> None:
        with self.assertRaises(ValueError):
            self.kb.add_prediction("DL", "P1", "Severe", 0.9)
        with self.assertRaises(ValueError):
            self.kb.add_prediction("DL", "P1", "High", 1.5)

    def test_resolution_fails_without_evidence_and_reports_dead_ends(self) -> None:
        result = self.kb.ask("RequiresICU(P1)")
        self.assertFalse(result.proved)
        self.assertTrue(result.dead_ends)

    def test_resolution_proof_ends_with_empty_clause(self) -> None:
        self.kb.add_prediction("DL", "P1", "Critical", 0.91)
        result = self.kb.ask("RequiresICU(P1)")
        self.assertTrue(result.proved)
        proof = result.proofs[0]
        self.assertEqual(proof[-1].resolvent, ())
        self.assertEqual(proof[0].unifier, {Var("x1"): "P1"})
        self.assertIn("□", result.format())

    def test_resolution_does_not_rely_on_derived_facts(self) -> None:
        self.kb.add_prediction("DL", "P1", "Critical", 0.91)
        self.kb.forward_chain()
        result = self.kb.ask("RequiresICU(P1)")
        self.assertTrue(result.proved)
        self.assertGreater(len(result.proofs[0]), 1)
        self.assertNotIn("fact RequiresICU", result.format())

    def test_resolution_answers_variable_queries(self) -> None:
        result = self.kb.ask("RequiresUrgentEvaluation(?who)")
        self.assertEqual([answer[Var("who")] for answer in result.answers], ["P1"])

    def test_requirements_for_search(self) -> None:
        self.kb.add_prediction("DL", "P1", "Critical", 0.91)
        requirements = self.kb.requirements()
        self.assertEqual(requirements["P1"]["priority"], "critical")
        self.assertEqual(
            requirements["P1"]["needs"],
            [
                {"kind": "doctor", "specialty": "cardiology"},
                {"kind": "equipment", "specialty": "monitor"},
                {"kind": "icu_bed", "specialty": None},
            ],
        )
        self.assertEqual(requirements["P2"]["priority"], "normal")
        self.assertIn({"kind": "emergency_bed", "specialty": None}, requirements["P2"]["needs"])

    def test_kb_follows_environment_changes(self) -> None:
        environment = Environment(
            patients={"P3": Patient(id="P3", age=30, symptoms=["AbdominalPain"], vitals=VitalSigns(heart_rate_bpm=80))},
            resources={"ER1": Resource(id="ER1", kind=ResourceKind.EXAM_ROOM)},
        )
        kb = KnowledgeBase.from_environment(environment)
        self.assertIn({"kind": "exam_room", "specialty": None}, kb.requirements()["P3"]["needs"])
        environment.update_patient("P3", vital_updates={"systolic_bp_mmhg": 85}, symptom_additions=["ChestPain"])
        kb = KnowledgeBase.from_environment(environment)
        self.assertTrue(kb.holds("HighRisk(P3)"))


if __name__ == "__main__":
    unittest.main()

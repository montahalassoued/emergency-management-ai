"""Command-line interface for Block 2: knowledge base, unification, deduction and resolution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from main import load_environment
from reasoning import (
    DEFAULT_RULES_PATH,
    KnowledgeBase,
    format_forward_trace,
    format_unification,
    load_rules,
    parse_atom,
)


def parse_evidence(text: str) -> tuple[str, str, float]:
    """Parse PATIENT:LEVEL:PROBABILITY, e.g. P1:Critical:0.91."""
    parts = text.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("expected PATIENT:LEVEL:PROBABILITY, e.g. P1:High:0.87")
    patient, level, probability = parts
    try:
        return patient.strip(), level.strip(), float(probability)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid probability: {probability!r}") from error


def build_knowledge_base(args: argparse.Namespace) -> KnowledgeBase:
    knowledge_base = KnowledgeBase.from_environment(load_environment(args.state), load_rules(args.rules))
    for patient, level, probability in args.ml:
        knowledge_base.add_prediction("ML", patient, level, probability)
    for patient, level, probability in args.dl:
        knowledge_base.add_prediction("DL", patient, level, probability)
    return knowledge_base


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--state", type=Path, default=Path("data/initial_state.json"))
    common.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH)
    common.add_argument(
        "--ml", type=parse_evidence, action="append", default=[], metavar="P:LEVEL:PROB",
        help="add an ML prediction, e.g. --ml P1:High:0.87",
    )
    common.add_argument(
        "--dl", type=parse_evidence, action="append", default=[], metavar="P:LEVEL:PROB",
        help="add a DL prediction, e.g. --dl P1:Critical:0.91",
    )

    parser = argparse.ArgumentParser(description="Reason about the emergency department knowledge base.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("facts", parents=[common], help="list the facts given to the knowledge base")
    commands.add_parser("rules", parents=[common], help="list the rules and their clause form")
    infer = commands.add_parser("infer", parents=[common], help="forward chaining with an inference trace")
    infer.add_argument("--explain", action="append", default=[], metavar="FACT", help="show the derivation tree of FACT")
    ask = commands.add_parser("ask", parents=[common], help="prove a query by resolution, e.g. 'RequiresICU(P1)'")
    ask.add_argument("query")
    unify_parser = commands.add_parser("unify", help="unify two expressions and show each step")
    unify_parser.add_argument("left")
    unify_parser.add_argument("right")
    commands.add_parser("requirements", parents=[common], help="patient priorities and needs for Search, as JSON")
    commands.add_parser("demo", parents=[common], help="scripted Block 2 demonstration")
    return parser


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def run_demo(args: argparse.Namespace) -> None:
    knowledge_base = KnowledgeBase.from_environment(load_environment(args.state), load_rules(args.rules))

    heading("1. Facts about P1 coming from the Block 1 environment")
    for fact in knowledge_base.facts(derived=False):
        if fact.args and fact.args[0] == "P1":
            print(f"  {fact}")

    heading("2. Unification")
    print(format_unification(parse_atom("RequiresSpecialist(?x, Cardiology)"), parse_atom("RequiresSpecialist(P1, Cardiology)")))
    print()
    print(format_unification(parse_atom("AssignedTo(?p, ?r)"), parse_atom("AssignedTo(P1, ICU1)")))
    print()
    print(format_unification(parse_atom("HighRisk(P1)"), parse_atom("HighRisk(P2)")))
    print()
    print(format_unification(parse_atom("Monitors(?x, ?x)"), parse_atom("Monitors(?y, NurseOf(?y))")))

    heading("3. Deduction (forward chaining) with explicit knowledge only")
    print(format_forward_trace(knowledge_base.forward_chain()))

    heading("4. Resolution: RequiresICU(P1)? before any learned evidence")
    print(knowledge_base.ask("RequiresICU(P1)").format())

    heading("5. Block 3 evidence enters the KB: ML_Risk(P1, High, 0.87), DL_Risk(P1, Critical, 0.91)")
    before = set(knowledge_base.facts(derived=True))
    knowledge_base.add_prediction("ML", "P1", "High", 0.87)
    knowledge_base.add_prediction("DL", "P1", "Critical", 0.91)
    print("New conclusions after forward chaining again:")
    for step in knowledge_base.forward_chain():
        if step.conclusion not in before:
            print(f"  {step}")
    print("\nDerivation tree of RequiresICU(P1):")
    print(knowledge_base.explain("RequiresICU(P1)"))

    heading("6. Resolution: RequiresICU(P1)? after the DL evidence")
    print(knowledge_base.ask("RequiresICU(P1)").format())

    heading("7. Resolution with a variable: who requires urgent evaluation?")
    print(knowledge_base.ask("RequiresUrgentEvaluation(?who)").format())

    heading("8. Requirements handed to Search (Block 4)")
    print(json.dumps(knowledge_base.requirements(), indent=2))


def execute(args: argparse.Namespace) -> int:
    if args.command == "unify":
        print(format_unification(parse_atom(args.left), parse_atom(args.right)))
        return 0
    if args.command == "demo":
        run_demo(args)
        return 0

    knowledge_base = build_knowledge_base(args)
    if args.command == "facts":
        for fact in knowledge_base.facts(derived=False):
            print(f"{fact}  [{knowledge_base.support(fact).source}]")  # type: ignore[union-attr]
    elif args.command == "rules":
        for rule in knowledge_base.rules:
            print(f"{rule}\n    clause: {rule.clause()}")
    elif args.command == "infer":
        print(format_forward_trace(knowledge_base.forward_chain()))
        print("\nDerived facts:")
        for fact in knowledge_base.facts(derived=True):
            print(f"  {fact}")
        for fact in args.explain:
            print(f"\nDerivation tree of {fact}:")
            print(knowledge_base.explain(fact))
    elif args.command == "ask":
        result = knowledge_base.ask(args.query)
        print(result.format())
        return 0 if result.proved else 1
    elif args.command == "requirements":
        print(json.dumps(knowledge_base.requirements(), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        return execute(args)
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

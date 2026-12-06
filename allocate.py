"""Command-line interface for Block 4: search-based resource allocation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from learn import DEFAULT_HISTORY, load_histories
from learning import RiskPredictor
from main import load_environment
from reasoning import KnowledgeBase, load_rules
from search import STRATEGIES, build_problem, compare, format_comparison, random_problem


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Allocate emergency resources with UCS, A* and greedy search.")
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("solve", help="allocate the resources of an environment file")
    solve.add_argument("--state", type=Path, default=Path("data/initial_state.json"))
    solve.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    solve.add_argument("--no-learning", action="store_true", help="use the rules only, without ML/DL evidence")
    experiment = commands.add_parser("compare", help="compare the strategies on problems of growing size")
    experiment.add_argument("--max-patients", type=int, default=13, help="UCS takes about a minute at 15")
    experiment.add_argument("--json", action="store_true", help="print the raw measurements as JSON")
    return parser


def execute(args: argparse.Namespace) -> int:
    if args.command == "compare":
        sizes = range(3, args.max_patients + 1, 2)
        rows = compare((f"random-{n}", random_problem(n, seed=n)) for n in sizes)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(format_comparison(rows))
            print("\nexpanded = states taken out of the frontier; all three use the same cost function and state space.")
            print("UCS and A* always return the same (optimal) cost; Greedy is fast but not optimal.")
        return 0

    environment = load_environment(args.state)
    knowledge_base = KnowledgeBase.from_environment(environment, load_rules())
    if not args.no_learning:
        predictor = RiskPredictor.load_or_train(verbose=True)
        for fact in predictor.add_evidence(knowledge_base, environment, load_histories(args.history)):
            print(f"evidence: {fact}")
    requirements = knowledge_base.requirements()
    for patient, info in requirements.items():
        needs = ", ".join(n["kind"] + (f"[{n['specialty']}]" if n["specialty"] else "") for n in info["needs"])
        print(f"{patient}: priority {info['priority']}, needs {needs}")
    problem = build_problem(requirements, environment)
    print(f"\n{len(problem.needs)} open needs, {len(problem.resources)} free resources: {', '.join(r.id for r in problem.resources)}\n")
    for strategy in STRATEGIES.values():
        print(strategy(problem).format())
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        return execute(args)
    except (ValueError, KeyError, json.JSONDecodeError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface for Block 3: Machine Learning and Deep Learning risk prediction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import dataset
from learning import MODEL_DIR, RiskPredictor, format_metrics
from main import load_environment
from reasoning import KnowledgeBase, load_rules

DEFAULT_HISTORY = Path("data/vitals_history.json")


def load_histories(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Read {patient id: [reading, ...]}; keys starting with '_' are comments."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {key: value for key, value in data.items() if not key.startswith("_")}


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def print_report(report: dict[str, Any]) -> None:
    info = report["dataset"]
    heading("Dataset")
    print(f"{info['patients']} synthetic patients ({info['train']} train / {info['test']} test, stratified)")
    print("class counts:", info["class_counts"])
    print("missing values (imputed with the training median):", info["missing_values"])

    heading("Machine Learning on the current state (age, latest vitals, symptoms)")
    for name, metrics in report["ml"].items():
        print(f"\n[{name}] best hyper-parameters {metrics['best_params']}, CV macro-F1 {metrics['cv_macro_f1']:.3f}")
        print(format_metrics(f"{name} (test)", metrics))
    print(f"\nSelected ML model (best cross-validated macro-F1): {report['selected_ml']}")
    print("Feature importances:")
    for name, value in report["feature_importances"]:
        print(f"  {name:<24}{value:.3f}")

    heading("Deep Learning (GRU) on the vital-sign sequence")
    dl = report["dl"]
    print(f"trained for {dl['epochs']} epochs (early stopping on validation loss)")
    print(format_metrics("GRU (test)", dl))

    heading("ML vs DL")
    recall = report["critical_recall"]
    worse = report["deteriorating_patients"]
    print(f"Recall on Critical patients: ML {recall['ml']:.2f} | DL {recall['dl']:.2f}")
    print(
        f"Accuracy on the {worse['count']} test patients whose SpO2 fell by 4 points or more: "
        f"ML {worse['ml_accuracy']:.2f} | DL {worse['dl_accuracy']:.2f}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and use the Block 3 risk-prediction models.")
    parser.add_argument("--models", type=Path, default=MODEL_DIR, help="directory of the trained models")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="regenerate the synthetic dataset")
    generate.add_argument("--patients", type=int, default=3000)
    generate.add_argument("--seed", type=int, default=7)
    commands.add_parser("train", help="train the ML models and the GRU, then print the evaluation")
    commands.add_parser("report", help="print the evaluation of the saved models")
    predict = commands.add_parser("predict", help="predict risk for every patient of an environment file")
    predict.add_argument("--state", type=Path, default=Path("data/initial_state.json"))
    predict.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    demo = commands.add_parser("demo", help="Block 3 demonstration: predictions become KB evidence")
    demo.add_argument("--state", type=Path, default=Path("data/initial_state.json"))
    demo.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    return parser


def execute(args: argparse.Namespace) -> int:
    if args.command == "generate":
        snapshots, series = dataset.generate(args.patients, args.seed)
        dataset.write_csv(dataset.PATIENTS_CSV, snapshots)
        dataset.write_csv(dataset.SERIES_CSV, series)
        print(f"Wrote {len(snapshots)} patients and {len(series)} readings to {dataset.DATA_DIR}")
        return 0
    if args.command == "train":
        predictor = RiskPredictor.train(verbose=True)
        predictor.save(args.models)
        print_report(predictor.report)
        print(f"\nModels saved to {args.models}")
        return 0

    predictor = RiskPredictor.load_or_train(args.models, verbose=True)
    if args.command == "report":
        print_report(predictor.report)
        return 0

    environment = load_environment(args.state)
    histories = load_histories(args.history)
    if args.command == "predict":
        for patient in environment.patients.values():
            ml = predictor.predict_ml(patient)
            dl = predictor.predict_dl(histories.get(patient.id, []), patient)
            readings = len(histories.get(patient.id, []))
            print(f"{patient.id}: ML ({predictor.ml_name}) {ml[0]} {ml[1]:.2f} | DL (GRU, {readings} readings) {dl[0]} {dl[1]:.2f}")
        return 0

    # demo
    knowledge_base = KnowledgeBase.from_environment(environment, load_rules())
    heading("1. Current state of each patient (input of the ML model)")
    for patient in environment.patients.values():
        print(f"  {patient.id}: age {patient.age}, symptoms {patient.symptoms}, vitals {patient.vitals}")
    heading("2. Vital-sign history (input of the GRU)")
    for patient_id, history in histories.items():
        print(f"  {patient_id}:")
        for reading in history:
            print("    " + ", ".join(f"{key}={value}" for key, value in reading.items()))
    heading("3. Predictions inserted into the Knowledge Base")
    knowledge_base.forward_chain()
    before = set(knowledge_base.facts(derived=True))
    for fact in predictor.add_evidence(knowledge_base, environment, histories):
        print(f"  {fact}")
    heading("4. Conclusions that exist only because of the learned evidence")
    new = [step for step in knowledge_base.forward_chain() if step.conclusion not in before]
    for step in new:
        print(f"  {step}")
    if not new:
        print("  (none)")
    for query in ("CriticalRisk(P1)", "RequiresICU(P1)"):
        if knowledge_base.holds(query):
            print(f"\nDerivation tree of {query}:")
            print(knowledge_base.explain(query))
    heading("5. Resolution: RequiresICU(P1)?")
    print(knowledge_base.ask("RequiresICU(P1)").format())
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

"""Command-line interface for editing the emergency-management simulation state."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from emergency_management import (
    Environment,
    Patient,
    Resource,
    ResourceKind,
    VitalSigns,
)


def load_environment(path: Path) -> Environment:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"state file does not exist: {path}") from error
    if not isinstance(data, dict):
        raise ValueError("state JSON must contain an object at the top level")
    return Environment.from_dict(data)


def save_environment(path: Path, environment: Environment) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(environment.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage the emergency department simulation state.")
    parser.add_argument("--state", type=Path, default=Path("data/initial_state.json"))
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("show", help="display the current state and its summary")
    facts_parser = commands.add_parser("facts", help="display the current symbolic facts")
    facts_parser.add_argument("--output", type=Path, help="write facts as JSON to this file")

    add_patient = commands.add_parser("add-patient", help="add a waiting patient")
    add_patient.add_argument("--id", required=True)
    add_patient.add_argument("--age", required=True, type=int)
    add_patient.add_argument("--symptom", action="append", default=[])

    add_resource = commands.add_parser("add-resource", help="add a hospital resource")
    add_resource.add_argument("--id", required=True)
    add_resource.add_argument("--kind", required=True, choices=[kind.value for kind in ResourceKind])
    add_resource.add_argument("--specialty")

    update_patient = commands.add_parser("update-patient", help="update patient details or measurements")
    update_patient.add_argument("--id", required=True)
    update_patient.add_argument("--age", type=int)
    update_patient.add_argument("--add-symptom", action="append", default=[])
    update_patient.add_argument("--remove-symptom", action="append", default=[])
    update_patient.add_argument("--heart-rate-bpm", type=int)
    update_patient.add_argument("--systolic-bp-mmhg", type=int)
    update_patient.add_argument("--diastolic-bp-mmhg", type=int)
    update_patient.add_argument("--oxygen-saturation-pct", type=float)
    update_patient.add_argument("--temperature-c", type=float)
    update_patient.add_argument("--respiratory-rate-bpm", type=int)

    availability = commands.add_parser(
        "resource-availability",
        help="mark an unassigned resource available or unavailable",
    )
    availability.add_argument("--id", required=True)
    availability.add_argument("--available", action="store_true")
    availability.add_argument("--unavailable", action="store_true")

    assign = commands.add_parser("assign", help="assign an available resource to a patient")
    assign.add_argument("--patient", required=True)
    assign.add_argument("--resource", required=True)

    release = commands.add_parser("release", help="release a resource from its patient")
    release.add_argument("--resource", required=True)

    discharge = commands.add_parser("discharge", help="discharge a patient with no assigned resources")
    discharge.add_argument("--patient", required=True)
    return parser


def execute(args: argparse.Namespace) -> int:
    if args.command == "show" and not args.state.exists():
        environment = Environment()
    else:
        environment = load_environment(args.state)

    if args.command == "show":
        print(json.dumps({"summary": environment.summary(), "state": environment.to_dict()}, indent=2))
        return 0
    if args.command == "facts":
        facts = environment.to_facts()
        output = json.dumps(facts, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
        return 0
    if args.command == "add-patient":
        environment.add_patient(Patient(id=args.id, age=args.age, symptoms=args.symptom))
    elif args.command == "add-resource":
        environment.add_resource(
            Resource(
                id=args.id,
                kind=ResourceKind(args.kind),
                specialty=args.specialty,
            )
        )
    elif args.command == "update-patient":
        vital_names = {
            "heart_rate_bpm": args.heart_rate_bpm,
            "systolic_bp_mmhg": args.systolic_bp_mmhg,
            "diastolic_bp_mmhg": args.diastolic_bp_mmhg,
            "oxygen_saturation_pct": args.oxygen_saturation_pct,
            "temperature_c": args.temperature_c,
            "respiratory_rate_bpm": args.respiratory_rate_bpm,
        }
        vital_updates = {name: value for name, value in vital_names.items() if value is not None}
        environment.update_patient(
            args.id,
            age=args.age,
            symptom_additions=args.add_symptom,
            symptom_removals=args.remove_symptom,
            vital_updates=vital_updates,
        )
    elif args.command == "resource-availability":
        if args.available == args.unavailable:
            raise ValueError("specify exactly one of --available or --unavailable")
        environment.set_resource_availability(args.id, available=args.available)
    elif args.command == "assign":
        environment.assign_resource(args.patient, args.resource)
    elif args.command == "release":
        environment.release_resource(args.resource)
    elif args.command == "discharge":
        environment.discharge_patient(args.patient)

    save_environment(args.state, environment)
    print(json.dumps({"summary": environment.summary(), "state_file": str(args.state)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return execute(args)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

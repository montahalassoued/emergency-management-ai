"""Block 6: the integrated intelligent agent and its dynamic environment.

One deliberation chains every block, and no block decides alone:

    Block 1  environment  ─► facts
    Block 3  ML + DL      ─► ML_Risk / DL_Risk evidence          (learning)
    Block 2  KB + rules   ─► CriticalRisk, RequiresICU, needs    (reasoning)
    Block 4  search       ─► which resource serves which need    (allocation)
    Block 5  planning     ─► ordered actions with pre/effects    (how to get there)

Then the agent *acts*: it executes the plan one action at a time and, before
each action, checks the action's preconditions against the current state of
the environment (execution monitoring). When the environment changes (a
resource becomes unavailable, a new patient arrives, a patient's vitals
change), the agent perceives the change, checks whether its plan is still
valid and still covers every patient, and deliberates again: new
predictions, new reasoning, new search, new plan. Actions already executed
are kept; only the rest is reconsidered.

Usage:
    python agent.py run data/scenarios/end_to_end.json
    python agent.py run data/scenarios/dynamic_icu_unavailable.json
    python agent.py demo          # complete scenario, then the dynamic ones
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from emergency_management import Environment, Patient, PatientStatus, Resource, ResourceKind, ResourceStatus, VitalSigns
from learning import RiskPredictor
from planning import Action, apply, build_planning_problem, plan, validate_plan
from reasoning import KnowledgeBase, load_rules
from search import STRATEGIES, AllocationProblem, SearchResult, build_problem

SCENARIO_DIR = Path(__file__).resolve().parent / "data" / "scenarios"
KEY_CONCLUSIONS = (
    "HighRisk", "CriticalRisk", "RequiresUrgentEvaluation", "RequiresICU", "RequiresSpecialist", "RequiresMonitoring",
)
MAX_DELIBERATIONS = 20


# --------------------------------------------------------------------------- scenarios


@dataclass
class Event:
    after_step: int
    type: str
    data: dict[str, Any]
    note: str = ""

    def describe(self) -> str:
        if self.type in ("resource_unavailable", "resource_available"):
            what = f"{self.data['resource']} becomes {'unavailable' if self.type == 'resource_unavailable' else 'available'}"
        elif self.type == "new_patient":
            p = self.data["patient"]
            what = f"new patient {p['id']} arrives (age {p['age']}, {', '.join(p.get('symptoms', [])) or 'no symptoms'})"
        elif self.type == "vitals_update":
            what = f"new vital-sign reading for {self.data['patient']}: {self.data['vitals']}"
        elif self.type == "new_resource":
            what = f"new resource {self.data['resource']['id']} ({self.data['resource']['kind']})"
        else:
            what = self.type
        return f"{what}" + (f" — {self.note}" if self.note else "")


@dataclass
class Scenario:
    name: str
    description: str
    environment: Environment
    histories: dict[str, list[dict[str, Any]]]
    events: list[Event]


def _read_scenario_data(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "base" in data:
        base = _read_scenario_data(path.parent / data["base"])
        base.update({key: value for key, value in data.items() if key != "base"})
        data = base
    return data


def load_scenario(path: Path) -> Scenario:
    data = _read_scenario_data(path)
    events = [
        Event(entry["after_step"], entry["type"], {k: v for k, v in entry.items() if k not in ("after_step", "type", "note")}, entry.get("note", ""))
        for entry in data.get("events", [])
    ]
    return Scenario(
        name=path.stem,
        description=data.get("description", ""),
        environment=Environment.from_dict(data["environment"]),
        histories={k: list(v) for k, v in data.get("histories", {}).items()},
        events=sorted(events, key=lambda e: e.after_step),
    )


# --------------------------------------------------------------------------- the agent


@dataclass
class Deliberation:
    reason: str
    knowledge_base: KnowledgeBase
    requirements: dict[str, dict[str, Any]]
    problem: AllocationProblem
    searches: dict[str, SearchResult]
    chosen: SearchResult
    plan: list[Action]
    plan_issues: list[str]


@dataclass
class EmergencyAgent:
    environment: Environment
    histories: dict[str, list[dict[str, Any]]]
    predictor: RiskPredictor
    strategy: str = "astar"
    out: Callable[[str], None] = print
    verbose: bool = True
    progress: set[str] = field(default_factory=set)
    plan: list[Action] = field(default_factory=list)
    executed: list[Action] = field(default_factory=list)
    deliberations: list[Deliberation] = field(default_factory=list)
    allocation: dict[str, list[str]] = field(default_factory=dict)
    priorities: dict[str, str] = field(default_factory=dict)
    knowledge_base: KnowledgeBase | None = None

    # ---- output helpers

    def _heading(self, title: str) -> None:
        self.out(f"\n{'=' * 78}\n{title}\n{'=' * 78}")

    def _section(self, title: str) -> None:
        if self.verbose:
            self.out(f"\n--- {title}")

    def _say(self, text: str = "") -> None:
        if self.verbose:
            self.out(text)

    # ---- deliberation: learning -> reasoning -> search -> planning

    def deliberate(self, reason: str) -> Deliberation:
        if len(self.deliberations) >= MAX_DELIBERATIONS:
            raise RuntimeError("too many deliberations: the environment keeps invalidating the plan")
        self._heading(f"DELIBERATION {len(self.deliberations) + 1}: {reason}")
        env = self.environment

        self._section("Perception: current environment (Block 1)")
        for patient in env.patients.values():
            if patient.status != PatientStatus.DISCHARGED:
                vitals = ", ".join(f"{k}={v}" for k, v in vars(patient.vitals).items() if v is not None)
                held = [a.resource_id for a in env.assignments if a.patient_id == patient.id]
                self._say(
                    f"  {patient.id}: age {patient.age}, {patient.status.value}, symptoms {patient.symptoms}, {vitals}"
                    + (f", holds {held}" if held else "")
                )
        free = [r.id for r in env.resources.values() if r.status == ResourceStatus.AVAILABLE]
        busy = [f"{r.id}({r.status.value})" for r in env.resources.values() if r.status != ResourceStatus.AVAILABLE]
        self._say(f"  available resources: {', '.join(free) or 'none'}" + (f" | not available: {', '.join(busy)}" if busy else ""))

        kb = KnowledgeBase.from_environment(env, load_rules())
        kb.forward_chain()
        before = set(kb.facts(derived=True))

        self._section("Learning: ML (current state) and DL (vital-sign evolution) evidence (Block 3)")
        for fact in self.predictor.add_evidence(kb, env, self.histories):
            self._say(f"  {fact}")

        self._section("Reasoning: conclusions derived by forward chaining (Block 2)")
        kb.forward_chain()
        for patient in env.patients:
            conclusions = [str(f) for f in kb.facts(derived=True) if f.predicate in KEY_CONCLUSIONS and f.args[0] == patient]
            if conclusions:
                learned = [str(f) for f in kb.facts(derived=True) if f.predicate in KEY_CONCLUSIONS and f.args[0] == patient and f not in before]
                note = f"   (due to learned evidence: {', '.join(learned)})" if learned else ""
                self._say(f"  {patient}: {', '.join(conclusions)}{note}")
        for patient in env.patients:
            if kb.holds(f"RequiresICU({patient})"):
                proof = kb.ask(f"RequiresICU({patient})")
                steps = len(proof.proofs[0]) if proof.proofs else 0
                self._say(f"  resolution: RequiresICU({patient})? proved, empty clause in {steps} steps (`python reason.py ask` shows the trace)")

        requirements = kb.requirements()
        self._section("Requirements handed to Search")
        for patient, info in requirements.items():
            needs = ", ".join(n["kind"] + (f"[{n['specialty']}]" if n["specialty"] else "") for n in info["needs"])
            self._say(f"  {patient}: priority {info['priority']:<8} needs {needs}")

        problem = build_problem(requirements, env)
        self._section(f"Search: allocation of {len(problem.resources)} free resources to {len(problem.needs)} open needs (Block 4)")
        searches = {name: STRATEGIES[name](problem) for name in ("ucs", "astar")}
        for result in searches.values():
            self._say(
                f"  {result.algorithm:<4} cost {result.cost:g}, expanded {result.expanded} states, {result.seconds * 1000:.2f} ms"
            )
        chosen = searches[self.strategy]
        if chosen.cost != searches["ucs"].cost:
            raise AssertionError("A* and UCS disagree on the optimal cost")
        self._say(f"  selected allocation ({chosen.algorithm}):")
        for need, resource, cost in chosen.choices:
            self._say(f"    {('Assign(' + str(need) + ', ' + resource + ')') if resource else 'Defer(' + str(need) + ')':<44} cost {cost}")

        self.allocation = chosen.allocation()
        self.priorities = {p: info["priority"] for p, info in requirements.items()}
        self.knowledge_base = kb
        planning_problem = build_planning_problem(self.allocation, env, kb, self.priorities, self.progress)
        result = plan(planning_problem)
        self._section("Planning: ordered actions with preconditions and effects (Block 5)")
        if not result.found:
            raise RuntimeError("no plan reaches the selected allocation")
        steps = result.plan or []
        issues = validate_plan(planning_problem.initial, steps, planning_problem.goals)
        for number, action in enumerate(steps, 1):
            self._say(f"  {number:>2}. {action}")
            if self.verbose and len(self.deliberations) == 0:
                self._say("        pre " + ", ".join(sorted(action.pre)))
                self._say("        add " + ", ".join(sorted(action.add)) + (("  del " + ", ".join(sorted(action.delete))) if action.delete else ""))
        self._say(f"  plan check: {'valid — every precondition holds when its action runs, all goals reached' if not issues else issues}")
        deferred = chosen.deferred()
        if deferred:
            self._say("  waiting for a resource: " + ", ".join(str(n) for n in deferred))

        self.plan = list(steps)  # the working copy shrinks as actions execute; the record keeps the full plan
        record = Deliberation(reason, kb, requirements, problem, searches, chosen, list(steps), issues)
        self.deliberations.append(record)
        return record

    # ---- acting

    def current_state(self) -> frozenset[str]:
        """Planner view of the world now: environment facts + procedural progress."""
        assert self.knowledge_base is not None
        return build_planning_problem(self.allocation, self.environment, self.knowledge_base, self.priorities, self.progress).initial

    def execute_next(self) -> tuple[bool, str]:
        action = self.plan[0]
        state = self.current_state()
        missing = action.pre - state
        if missing:
            return False, f"{action}: precondition(s) no longer hold: {', '.join(sorted(missing))}"
        if action.changes_environment:
            self.environment.assign_resource(action.args[0], action.args[1])
        else:
            self.progress |= set(action.add)
        self.plan.pop(0)
        self.executed.append(action)
        return True, str(action)

    # ---- perceiving changes

    def apply_event(self, event: Event) -> None:
        env = self.environment
        if event.type == "resource_unavailable":
            resource_id = event.data["resource"]
            holder = next((a.patient_id for a in env.assignments if a.resource_id == resource_id), None)
            if holder is not None:
                env.release_resource(resource_id)
                self.progress = {atom for atom in self.progress if resource_id not in atom}
                if env.resources[resource_id].kind in (ResourceKind.ICU_BED, ResourceKind.EMERGENCY_BED):
                    self.progress.discard(f"Placed({holder})")
                self.out(f"  {holder} loses {resource_id}")
            env.set_resource_availability(resource_id, False)
        elif event.type == "resource_available":
            env.set_resource_availability(event.data["resource"], True)
        elif event.type == "new_resource":
            entry = event.data["resource"]
            env.add_resource(Resource(entry["id"], ResourceKind(entry["kind"]), specialty=entry.get("specialty")))
        elif event.type == "new_patient":
            entry = event.data["patient"]
            env.add_patient(Patient(entry["id"], entry["age"], entry.get("symptoms", []), VitalSigns(**entry.get("vitals", {}))))
            self.histories[entry["id"]] = list(event.data.get("history", []))
        elif event.type == "vitals_update":
            patient_id, vitals = event.data["patient"], event.data["vitals"]
            env.update_patient(patient_id, vital_updates=vitals)
            history = self.histories.setdefault(patient_id, [])
            reading = dict(history[-1]) if history else {}
            reading.update(vitals)
            reading["t"] = len(history) + 1
            history.append(reading)
        else:
            raise ValueError(f"unknown event type: {event.type}")

    def plan_still_adequate(self) -> list[str]:
        """Reasons why the remaining plan must be reconsidered (empty = still adequate)."""
        reasons = validate_plan(self.current_state(), self.plan)
        kb = KnowledgeBase.from_environment(self.environment, load_rules())
        self.predictor.add_evidence(kb, self.environment, self.histories)
        for patient, info in kb.requirements().items():
            old = self.priorities.get(patient)
            if old is None:
                reasons.append(f"{patient} is not covered by the current plan")
            elif old != info["priority"]:
                reasons.append(f"{patient}'s priority changed from {old} to {info['priority']}")
        return reasons

    # ---- main loop

    def run(self, events: list[Event] = ()) -> None:
        self.deliberate("initial situation")
        pending = list(events)
        step = 0
        self._heading("EXECUTION")
        while True:
            changed = False
            while pending and pending[0].after_step <= step:
                event = pending.pop(0)
                self.out(f"\n  !! change in the environment after step {step}: {event.describe()}")
                self.apply_event(event)
                changed = True
            if changed:
                reasons = self.plan_still_adequate()
                if reasons:
                    self.out("  !! the current plan is no longer adequate:")
                    for reason in reasons:
                        self.out(f"       - {reason}")
                    self.out(f"  !! abandoning the {len(self.plan)} remaining action(s) and deliberating again")
                    self.deliberate("environment changed")
                    self._heading("EXECUTION (continued)")
                else:
                    self.out("  the current plan is still valid and covers every patient: continuing")
            if not self.plan:
                if pending:
                    step = pending[0].after_step
                    continue
                break
            ok, message = self.execute_next()
            if not ok:
                self.out(f"  !! cannot execute {message}")
                self.deliberate("action precondition failed")
                self._heading("EXECUTION (continued)")
                continue
            step += 1
            self.out(f"  step {step:>2}: {message}")
        self.report()

    def report(self) -> None:
        self._heading("FINAL STATE")
        for patient in self.environment.patients.values():
            held = [a.resource_id for a in self.environment.assignments if a.patient_id == patient.id]
            done = sorted(atom.split("(")[0] for atom in self.progress if f"({patient.id}" in atom)
            self.out(f"  {patient.id}: {patient.status.value:<16} resources {held or '-'}  completed {done or '-'}")
        last = self.deliberations[-1].chosen.deferred() if self.deliberations else []
        if last:
            self.out("  still waiting for: " + ", ".join(str(n) for n in last))
        self.out(f"  {len(self.executed)} actions executed, {len(self.deliberations)} deliberation(s)")


# --------------------------------------------------------------------------- CLI


def run_scenario(path: Path, predictor: RiskPredictor, strategy: str, verbose: bool = True) -> EmergencyAgent:
    scenario = load_scenario(path)
    print(f"\n{'#' * 78}\n# SCENARIO {scenario.name}: {scenario.description}\n{'#' * 78}")
    agent = EmergencyAgent(scenario.environment, scenario.histories, predictor, strategy=strategy, verbose=verbose)
    agent.run(scenario.events)
    return agent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the integrated emergency-management agent.")
    parser.add_argument("--strategy", choices=("ucs", "astar"), default="astar", help="search strategy used for decisions")
    parser.add_argument("--quiet", action="store_true", help="show only events, actions and decisions")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one scenario file")
    run.add_argument("scenario", type=Path)
    commands.add_parser("demo", help="the complete scenario followed by the dynamic scenarios")
    commands.add_parser("list", help="list the bundled scenarios")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list":
            for path in sorted(SCENARIO_DIR.glob("*.json")):
                print(f"{path.name:<36} {load_scenario(path).description}")
            return 0
        predictor = RiskPredictor.load_or_train(verbose=True)
        if args.command == "run":
            run_scenario(args.scenario, predictor, args.strategy, not args.quiet)
        else:
            for name in ("end_to_end", "dynamic_icu_unavailable", "dynamic_new_critical", "dynamic_deterioration"):
                run_scenario(SCENARIO_DIR / f"{name}.json", predictor, args.strategy, not args.quiet)
        return 0
    except (ValueError, KeyError, json.JSONDecodeError, FileNotFoundError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

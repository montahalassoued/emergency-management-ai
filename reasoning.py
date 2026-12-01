"""Block 2: knowledge base, unification, forward chaining and resolution.

Terms are constants (str, int, float), variables (``Var``, written ``?x`` in
text) or compound terms (an ``Atom`` used as a function term, e.g.
``NurseOf(?y)``). Rules are definite (Horn) clauses ``B1 ∧ ... ∧ Bn → H``,
which in clause form are ``¬B1 ∨ ... ∨ ¬Bn ∨ H``.

Two inference procedures work on the same knowledge base:

* forward chaining (deduction) applies the rules to the facts until nothing
  new can be derived, and records which rule and substitution produced each
  new fact;
* resolution refutation negates a query and resolves it against the facts and
  rule clauses (linear input / SLD resolution, which is complete for Horn
  clauses) until the empty clause is reached, recording every resolvent.

Both rely on the same unification algorithm (Robinson, with occurs check).
"""

from __future__ import annotations

import itertools
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Union

DEFAULT_RULES_PATH = Path(__file__).resolve().parent / "data" / "rules.txt"
RISK_LEVELS = ("Low", "Medium", "High", "Critical")

# Block 1 exports vital signs with their field names; the KB uses predicate names.
ENVIRONMENT_PREDICATES = {
    "heart_rate_bpm": "HeartRate",
    "systolic_bp_mmhg": "SystolicBP",
    "diastolic_bp_mmhg": "DiastolicBP",
    "oxygen_saturation_pct": "OxygenSaturation",
    "temperature_c": "Temperature",
    "respiratory_rate_bpm": "RespiratoryRate",
}


# --------------------------------------------------------------------------- terms


@dataclass(frozen=True)
class Var:
    name: str

    def __str__(self) -> str:
        return f"?{self.name}"


@dataclass(frozen=True)
class Atom:
    predicate: str
    args: tuple["Term", ...] = ()

    @property
    def arity(self) -> int:
        return len(self.args)

    @property
    def key(self) -> tuple[str, int]:
        return (self.predicate, len(self.args))

    def __str__(self) -> str:
        if not self.args:
            return self.predicate
        return f"{self.predicate}({', '.join(str(arg) for arg in self.args)})"


Term = Union[Var, Atom, str, int, float]
Substitution = dict[Var, Term]


def substitute(term: Term, theta: Substitution) -> Term:
    """Apply a substitution, following chains of variable bindings."""
    while isinstance(term, Var) and term in theta:
        term = theta[term]
    if isinstance(term, Atom) and term.args:
        return Atom(term.predicate, tuple(substitute(arg, theta) for arg in term.args))
    return term


def ordered_variables(terms: Iterable[Term]) -> list[Var]:
    """Variables in order of first appearance."""
    found: dict[Var, None] = {}

    def visit(term: Term) -> None:
        if isinstance(term, Var):
            found.setdefault(term, None)
        elif isinstance(term, Atom):
            for arg in term.args:
                visit(arg)

    for term in terms:
        visit(term)
    return list(found)


def is_ground(term: Term) -> bool:
    return not ordered_variables([term])


def occurs(variable: Var, term: Term) -> bool:
    return variable in ordered_variables([term])


def format_substitution(theta: Substitution) -> str:
    if not theta:
        return "{}"
    return "{" + ", ".join(f"{var}/{value}" for var, value in theta.items()) + "}"


# --------------------------------------------------------------------------- unification


def unify(
    x: Term,
    y: Term,
    theta: Substitution | None = None,
    trace: list[str] | None = None,
) -> Substitution | None:
    """Return the most general unifier of x and y extending theta, or None.

    When ``trace`` is a list, one line is appended per unification step.
    """
    theta = dict(theta or {})
    pending: list[tuple[Term, Term]] = [(x, y)]

    def note(message: str) -> None:
        if trace is not None:
            trace.append(message)

    while pending:
        left, right = pending.pop(0)
        left, right = substitute(left, theta), substitute(right, theta)
        if left == right:
            note(f"{left} and {right} are identical")
            continue
        # Prefer binding the right-hand variable: in resolution the right side is
        # the renamed clause, so the unifier reads {?x1/P1} like in the course.
        if isinstance(right, Var):
            left, right = right, left
        if isinstance(left, Var):
            if occurs(left, right):
                note(f"{left} occurs in {right}: occurs check fails, no unifier")
                return None
            theta[left] = right
            note(f"bind {left}/{right}")
        elif isinstance(left, Atom) and isinstance(right, Atom):
            if left.key != right.key:
                note(
                    f"{left.predicate}/{left.arity} and {right.predicate}/{right.arity} "
                    "differ: clash, no unifier"
                )
                return None
            note(f"{left.predicate}/{left.arity} on both sides: unify the arguments pairwise")
            pending[0:0] = list(zip(left.args, right.args))
        else:
            note(f"{left} and {right} are different constants: clash, no unifier")
            return None
    return theta


# --------------------------------------------------------------------------- built-ins


def _numeric(compare: Callable[[Any, Any], bool]) -> Callable[[Term, Term], bool]:
    def check(a: Term, b: Term) -> bool:
        numbers = (int, float)
        return isinstance(a, numbers) and isinstance(b, numbers) and compare(a, b)

    return check


BUILTINS: dict[str, Callable[[Term, Term], bool]] = {
    "LessThan": _numeric(operator.lt),
    "LessOrEqual": _numeric(operator.le),
    "GreaterThan": _numeric(operator.gt),
    "GreaterOrEqual": _numeric(operator.ge),
    "NotEqual": operator.ne,
}


def is_builtin(atom: Atom) -> bool:
    return atom.predicate in BUILTINS and atom.arity == 2


def evaluate_builtin(atom: Atom) -> bool:
    if not is_ground(atom):
        raise ValueError(f"built-in {atom} can only be evaluated once its variables are bound")
    return bool(BUILTINS[atom.predicate](*atom.args))


# --------------------------------------------------------------------------- rules and parsing


@dataclass(frozen=True)
class Rule:
    """A definite clause body[0] ∧ ... ∧ body[n] → head."""

    name: str
    body: tuple[Atom, ...]
    head: Atom

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("rule name must be a non-empty string")
        if not self.body:
            raise ValueError(f"rule {self.name} has an empty body; add it as a fact instead")
        if is_builtin(self.head):
            raise ValueError(f"rule {self.name}: a built-in cannot be a rule conclusion")
        bound: set[Var] = set()
        for atom in self.body:
            if is_builtin(atom):
                unbound = [var for var in ordered_variables([atom]) if var not in bound]
                if unbound:
                    names = ", ".join(str(var) for var in unbound)
                    raise ValueError(
                        f"rule {self.name}: {atom} uses {names} before an earlier condition binds it"
                    )
            else:
                bound.update(ordered_variables([atom]))
        unbound = [var for var in ordered_variables([self.head]) if var not in bound]
        if unbound:
            names = ", ".join(str(var) for var in unbound)
            raise ValueError(f"rule {self.name}: conclusion variable(s) {names} do not appear in the body")

    @property
    def variables(self) -> list[Var]:
        return ordered_variables([*self.body, self.head])

    def rename(self, suffix: int) -> Rule:
        """Standardize apart: give the rule fresh variable names."""
        mapping: Substitution = {var: Var(f"{var.name}{suffix}") for var in self.variables}
        return Rule(
            self.name,
            tuple(substitute(atom, mapping) for atom in self.body),  # type: ignore[misc]
            substitute(self.head, mapping),  # type: ignore[arg-type]
        )

    def clause(self) -> str:
        return " ∨ ".join([f"¬{atom}" for atom in self.body] + [str(self.head)])

    def __str__(self) -> str:
        return f"{self.name}: {' ∧ '.join(str(atom) for atom in self.body)} → {self.head}"


_TOKEN_RE = re.compile(
    r"\s*(?:(?P<var>\?[A-Za-z_]\w*)|(?P<num>[-+]?\d+(?:\.\d+)?)"
    r"|(?P<name>[A-Za-z_]\w*)|(?P<sym>->|→|∧|[(),&]))"
)


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if not match or match.end() == position:
            raise ValueError(f"unexpected character {text[position:].strip()[:1]!r} in {text!r}")
        kind = match.lastgroup or ""
        value = match.group(kind)
        if kind == "name" and value == "AND":
            kind, value = "sym", "&"
        elif kind == "sym":
            value = {"→": "->", "∧": "&"}.get(value, value)
        tokens.append((kind, value))
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokenize(text)
        self.position = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def take(self, expected: tuple[str, str] | None = None) -> tuple[str, str]:
        token = self.peek()
        if token is None:
            raise ValueError(f"unexpected end of {self.text!r}")
        if expected is not None and token != expected:
            raise ValueError(f"expected {expected[1]!r} but found {token[1]!r} in {self.text!r}")
        self.position += 1
        return token

    def end(self) -> None:
        if self.peek() is not None:
            raise ValueError(f"unexpected {self.peek()[1]!r} in {self.text!r}")  # type: ignore[index]

    def term(self) -> Term:
        kind, value = self.take()
        if kind == "var":
            return Var(value[1:])
        if kind == "num":
            return float(value) if "." in value else int(value)
        if kind == "name":
            return self._arguments(value) if self.peek() == ("sym", "(") else value
        raise ValueError(f"expected a term but found {value!r} in {self.text!r}")

    def atom(self) -> Atom:
        kind, value = self.take()
        if kind != "name":
            raise ValueError(f"expected a predicate name but found {value!r} in {self.text!r}")
        return self._arguments(value) if self.peek() == ("sym", "(") else Atom(value)

    def _arguments(self, name: str) -> Atom:
        self.take(("sym", "("))
        args: list[Term] = []
        if self.peek() != ("sym", ")"):
            args.append(self.term())
            while self.peek() == ("sym", ","):
                self.take()
                args.append(self.term())
        self.take(("sym", ")"))
        return Atom(name, tuple(args))


def parse_atom(text: str) -> Atom:
    """Parse e.g. ``RequiresSpecialist(?x, Cardiology)``. Variables start with '?'."""
    parser = _Parser(text)
    atom = parser.atom()
    parser.end()
    return atom


def parse_rule(text: str, default_name: str = "R") -> Rule:
    """Parse ``NAME: A(?x) & B(?x) -> C(?x)`` (also accepts AND, ∧ and →)."""
    name, separator, rest = text.partition(":")
    if not separator:
        name, rest = default_name, text
    parser = _Parser(rest)
    body = [parser.atom()]
    while parser.peek() == ("sym", "&"):
        parser.take()
        body.append(parser.atom())
    parser.take(("sym", "->"))
    head = parser.atom()
    parser.end()
    return Rule(name.strip(), tuple(body), head)


def load_rules(path: Path = DEFAULT_RULES_PATH) -> list[Rule]:
    """Read one rule per line; '#' starts a comment."""
    rules: list[Rule] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            rules.append(parse_rule(line, default_name=f"R{len(rules) + 1}"))
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    names = [rule.name for rule in rules]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate rule name(s): {', '.join(duplicates)}")
    return rules


# --------------------------------------------------------------------------- traces


@dataclass(frozen=True)
class Support:
    """Why a fact is in the knowledge base."""

    source: str  # "environment", "ML model", "DL model", "user" or "rule"
    rule: Rule | None = None
    premises: tuple[Atom, ...] = ()
    substitution: tuple[tuple[Var, Term], ...] = ()


@dataclass(frozen=True)
class InferenceStep:
    """One forward-chaining step: rule + substitution + premises ⊢ conclusion."""

    iteration: int
    rule: Rule
    substitution: Substitution
    premises: tuple[Atom, ...]
    conclusion: Atom

    def __str__(self) -> str:
        premises = " ∧ ".join(str(atom) for atom in self.premises)
        return (
            f"{self.rule.name} with θ = {format_substitution(self.substitution)}: "
            f"{premises} ⊢ {self.conclusion}"
        )


def format_forward_trace(steps: list[InferenceStep]) -> str:
    if not steps:
        return "Forward chaining: no new fact can be derived."
    lines = ["Forward chaining (apply rules to known facts until a fixpoint is reached):"]
    for iteration, group in itertools.groupby(steps, key=lambda step: step.iteration):
        lines.append(f"  Iteration {iteration}:")
        lines.extend(f"    {step}" for step in group)
    lines.append(f"  Iteration {steps[-1].iteration + 1}: nothing new, fixpoint reached.")
    return "\n".join(lines)


def format_goal_clause(atoms: tuple[Atom, ...]) -> str:
    if not atoms:
        return "□ (empty clause)"
    return " ∨ ".join(f"¬{atom}" for atom in atoms)


@dataclass(frozen=True)
class ResolutionStep:
    goal_clause: tuple[Atom, ...]  # negative literals before the step
    selected: Atom  # literal resolved upon
    kind: str  # "fact", "rule" or "built-in"
    used: str  # the clause resolved with, as text
    unifier: Substitution
    resolvent: tuple[Atom, ...]


@dataclass
class ResolutionResult:
    query: Atom
    answers: list[Substitution] = field(default_factory=list)
    proofs: list[list[ResolutionStep]] = field(default_factory=list)
    attempts: int = 0
    depth_limited: bool = False
    dead_ends: list[str] = field(default_factory=list)

    @property
    def proved(self) -> bool:
        return bool(self.answers)

    def format(self) -> str:
        lines = [
            f"Query: {self.query}?",
            f"Resolution refutation: add the negated query {format_goal_clause((self.query,))} "
            "to the KB and try to derive the empty clause □.",
        ]
        for number, (answer, proof) in enumerate(zip(self.answers, self.proofs), start=1):
            lines.append("")
            title = f"Proof {number}" if len(self.answers) > 1 else "Proof"
            if answer:
                title += " (answer: " + ", ".join(f"{var} = {value}" for var, value in answer.items()) + ")"
            lines.append(title + ":")
            for index, step in enumerate(proof, start=1):
                lines.append(f"  Step {index}  clause      {format_goal_clause(step.goal_clause)}")
                if step.kind == "built-in":
                    lines.append(f"          built-in    {step.used} → literal removed")
                else:
                    label = "fact" if step.kind == "fact" else "rule"
                    lines.append(f"          resolve with {label} {step.used}")
                    lines.append(f"          unifier     θ = {format_substitution(step.unifier)}")
                lines.append(f"          resolvent   {format_goal_clause(step.resolvent)}")
        lines.append("")
        if self.proved:
            if self.answers[0]:
                found = "; ".join(
                    ", ".join(f"{var} = {value}" for var, value in answer.items()) for answer in self.answers
                )
                lines.append(f"Result: □ derived. Answers: {found}.")
            else:
                lines.append(f"Result: □ derived, so {self.query} follows from the knowledge base.")
        else:
            if self.dead_ends:
                lines.append("Every branch ends in a literal that cannot be resolved:")
                lines.extend(f"  - {dead_end}" for dead_end in self.dead_ends[:12])
                if len(self.dead_ends) > 12:
                    lines.append(f"  - ... and {len(self.dead_ends) - 12} more")
            lines.append(
                f"Result: every branch failed after {self.attempts} resolution attempt(s); "
                f"{self.query} cannot be proved from the current knowledge base."
            )
        if self.depth_limited:
            lines.append("Note: some branches were cut by the depth limit.")
        return "\n".join(lines)


def format_unification(x: Term, y: Term) -> str:
    trace: list[str] = []
    theta = unify(x, y, {}, trace)
    lines = [f"Unify {x} with {y}:"]
    lines.extend(f"  {number}. {line}" for number, line in enumerate(trace, start=1))
    if theta is None:
        lines.append("  Result: not unifiable.")
    else:
        resolved = {var: substitute(var, theta) for var in theta}
        lines.append(f"  Result: most general unifier θ = {format_substitution(resolved)}")
        lines.append(f"  Both become: {substitute(x, theta)}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- knowledge base


class KnowledgeBase:
    def __init__(self, rules: Iterable[Rule | str] = (), max_depth: int = 60) -> None:
        self.rules: list[Rule] = []
        self.max_depth = max_depth
        self.saturated = False
        self._facts: dict[Atom, Support] = {}
        self._index: dict[tuple[str, int], list[Atom]] = {}
        for rule in rules:
            self.add_rule(rule)

    # ---- building the KB

    @classmethod
    def from_environment(cls, environment: Any, rules: Iterable[Rule | str] | None = None) -> KnowledgeBase:
        """Build a KB from a Block 1 ``Environment`` (anything with ``to_facts()``)."""
        knowledge_base = cls(load_rules() if rules is None else rules)
        for fact in environment.to_facts():
            predicate = ENVIRONMENT_PREDICATES.get(fact["predicate"], fact["predicate"])
            knowledge_base.tell(Atom(predicate, tuple(fact["arguments"])), source="environment")
        return knowledge_base

    def add_rule(self, rule: Rule | str) -> Rule:
        if isinstance(rule, str):
            rule = parse_rule(rule, default_name=f"R{len(self.rules) + 1}")
        if any(existing.name == rule.name for existing in self.rules):
            raise ValueError(f"rule name already used: {rule.name}")
        self.rules.append(rule)
        self.reset_derived()
        return rule

    def tell(self, fact: Atom | str, source: str = "user") -> bool:
        """Add a ground fact. Returns False when it was already known."""
        if isinstance(fact, str):
            fact = parse_atom(fact)
        if not is_ground(fact):
            raise ValueError(f"facts must not contain variables: {fact}")
        if is_builtin(fact):
            raise ValueError(f"{fact.predicate} is a built-in and cannot be stored as a fact")
        if fact in self._facts:
            return False
        self.reset_derived()
        self._add(fact, Support(source))
        return True

    def retract(self, fact: Atom | str) -> None:
        if isinstance(fact, str):
            fact = parse_atom(fact)
        support = self._facts.get(fact)
        if support is None or support.source == "rule":
            raise ValueError(f"not a stored fact (derived facts cannot be retracted): {fact}")
        self._remove(fact)
        self.reset_derived()

    def add_prediction(self, model: str, patient_id: str, label: str, probability: float) -> Atom:
        """Insert ML/DL evidence, e.g. DL_Risk(P1, Critical, 0.91).

        A new prediction from the same model replaces the previous one for that patient.
        """
        model = model.upper()
        if model not in ("ML", "DL"):
            raise ValueError("model must be 'ML' or 'DL'")
        label = label.strip().capitalize()
        if label not in RISK_LEVELS:
            raise ValueError(f"risk level must be one of {', '.join(RISK_LEVELS)}")
        probability = float(probability)
        if not 0 <= probability <= 1:
            raise ValueError("probability must be between 0 and 1")
        predicate = f"{model}_Risk"
        for old in [fact for fact in self._index.get((predicate, 3), []) if fact.args[0] == patient_id]:
            self._remove(old)
        fact = Atom(predicate, (patient_id, label, probability))
        self.reset_derived()
        self._add(fact, Support(f"{model} model"))
        return fact

    def reset_derived(self) -> None:
        for fact in [fact for fact, support in self._facts.items() if support.source == "rule"]:
            self._remove(fact)
        self.saturated = False

    # ---- reading the KB

    def facts(self, predicate: str | None = None, *, derived: bool | None = None) -> list[Atom]:
        """Stored facts; ``derived=True`` keeps only conclusions, ``False`` only given facts."""
        result = []
        for fact, support in self._facts.items():
            if predicate is not None and fact.predicate != predicate:
                continue
            if derived is not None and (support.source == "rule") != derived:
                continue
            result.append(fact)
        return result

    def support(self, fact: Atom | str) -> Support | None:
        if isinstance(fact, str):
            fact = parse_atom(fact)
        return self._facts.get(fact)

    def holds(self, fact: Atom | str) -> bool:
        """Membership after forward chaining (no trace). Use ``ask`` for a proof."""
        if not self.saturated:
            self.forward_chain()
        return self.support(fact) is not None

    def match(self, pattern: Atom | str) -> list[Substitution]:
        """All substitutions making ``pattern`` equal to a stored fact."""
        if isinstance(pattern, str):
            pattern = parse_atom(pattern)
        if not self.saturated:
            self.forward_chain()
        variables = ordered_variables([pattern])
        matches = []
        for fact in self._index.get(pattern.key, []):
            theta = unify(pattern, fact)
            if theta is not None:
                matches.append({var: substitute(var, theta) for var in variables})
        return matches

    # ---- forward chaining

    def forward_chain(self) -> list[InferenceStep]:
        """Derive every consequence of the rules (naive forward chaining) and return the trace."""
        self.reset_derived()
        steps: list[InferenceStep] = []
        iteration = 0
        while True:
            iteration += 1
            new: dict[Atom, InferenceStep] = {}
            for rule in self.rules:
                for theta, premises in self._satisfy(rule.body, {}):
                    conclusion = substitute(rule.head, theta)
                    assert isinstance(conclusion, Atom)
                    if conclusion in self._facts or conclusion in new:
                        continue
                    bindings = {var: substitute(var, theta) for var in rule.variables}
                    new[conclusion] = InferenceStep(iteration, rule, bindings, premises, conclusion)
            if not new:
                break
            for conclusion, step in new.items():
                support = Support("rule", step.rule, step.premises, tuple(step.substitution.items()))
                self._add(conclusion, support)
                steps.append(step)
        self.saturated = True
        return steps

    def explain(self, fact: Atom | str) -> str:
        """Derivation tree of a fact obtained by forward chaining."""
        if isinstance(fact, str):
            fact = parse_atom(fact)
        if not self.saturated:
            self.forward_chain()
        if fact not in self._facts:
            return f"{fact} is not in the knowledge base and cannot be derived by forward chaining."

        def label(atom: Atom) -> str:
            if is_builtin(atom):
                return "[built-in: true]"
            support = self._facts[atom]
            if support.rule is None:
                return f"[{support.source}]"
            return f"[by {support.rule.name}, θ = {format_substitution(dict(support.substitution))}]"

        lines: list[str] = []

        def walk(atom: Atom, prefix: str, connector: str, child_prefix: str) -> None:
            lines.append(f"{prefix}{connector}{atom}  {label(atom)}")
            children = () if is_builtin(atom) else self._facts[atom].premises
            for index, child in enumerate(children):
                last = index == len(children) - 1
                walk(child, child_prefix, "└── " if last else "├── ", child_prefix + ("    " if last else "│   "))

        walk(fact, "", "", "")
        return "\n".join(lines)

    # ---- resolution

    def ask(self, query: Atom | str, max_solutions: int = 10) -> ResolutionResult:
        """Prove ``query`` by resolution refutation from the given facts and the rules.

        Derived facts are not used, so the proof always goes back to the
        evidence. Variables in the query (e.g. ``RequiresICU(?who)``) are answered.
        """
        if isinstance(query, str):
            query = parse_atom(query)
        if is_builtin(query):
            raise ValueError("cannot query a built-in")
        query_variables = ordered_variables([query])
        result = ResolutionResult(query)
        stats: dict[str, Any] = {"attempts": 0, "depth_limited": False, "dead_ends": []}
        seen: set[tuple[tuple[Var, Term], ...]] = set()
        for theta, steps in self._resolve((query,), {}, (), itertools.count(1), stats):
            answer = {var: substitute(var, theta) for var in query_variables}
            key = tuple(answer.items())
            if key in seen:
                continue
            seen.add(key)
            result.answers.append(answer)
            result.proofs.append(list(steps))
            if not query_variables or len(result.answers) >= max_solutions:
                break
        result.attempts = int(stats["attempts"])
        result.depth_limited = bool(stats["depth_limited"])
        if not result.proved:
            result.dead_ends = list(dict.fromkeys(stats["dead_ends"]))
        return result

    # ---- interface with Search (Block 4)

    def requirements(self) -> dict[str, dict[str, Any]]:
        """Per-patient priority and resource needs derived by the rules.

        Needs come from NeedsResource(patient, kind, specialty) facts, where the
        specialty ``any`` means no particular specialty. An ICU bed replaces an
        emergency bed and a specialist doctor replaces a generic one.
        """
        if not self.saturated:
            self.forward_chain()
        result: dict[str, dict[str, Any]] = {}
        for fact in self.facts("Patient"):
            patient = fact.args[0]
            if Atom("PatientStatus", (patient, "discharged")) in self._facts:
                continue
            if Atom("CriticalRisk", (patient,)) in self._facts:
                priority = "critical"
            elif Atom("HighRisk", (patient,)) in self._facts:
                priority = "high"
            else:
                priority = "normal"
            needs = {
                (need.args[1], need.args[2])
                for need in self.facts("NeedsResource")
                if need.arity == 3 and need.args[0] == patient
            }
            if ("icu_bed", "any") in needs:
                needs.discard(("emergency_bed", "any"))
            if any(kind == "doctor" and specialty != "any" for kind, specialty in needs):
                needs.discard(("doctor", "any"))
            result[str(patient)] = {
                "priority": priority,
                "needs": [
                    {"kind": kind, "specialty": None if specialty == "any" else specialty}
                    for kind, specialty in sorted(needs, key=lambda item: (str(item[0]), str(item[1])))
                ],
                "assigned": [str(fact.args[1]) for fact in self.facts("AssignedTo") if fact.args[0] == patient],
                "evidence": [str(fact) for fact in self.facts() if fact.predicate in ("ML_Risk", "DL_Risk") and fact.args[0] == patient],
            }
        return result

    # ---- internals

    def _add(self, fact: Atom, support: Support) -> None:
        self._facts[fact] = support
        self._index.setdefault(fact.key, []).append(fact)

    def _remove(self, fact: Atom) -> None:
        del self._facts[fact]
        self._index[fact.key].remove(fact)

    def _satisfy(self, body: tuple[Atom, ...], theta: Substitution) -> Iterator[tuple[Substitution, tuple[Atom, ...]]]:
        if not body:
            yield theta, ()
            return
        first, rest = body[0], body[1:]
        if is_builtin(first):
            ground = substitute(first, theta)
            assert isinstance(ground, Atom)
            if evaluate_builtin(ground):
                for result, premises in self._satisfy(rest, theta):
                    yield result, (ground, *premises)
            return
        for fact in list(self._index.get(first.key, [])):
            extended = unify(first, fact, theta)
            if extended is not None:
                for result, premises in self._satisfy(rest, extended):
                    yield result, (fact, *premises)

    def _resolve(
        self,
        goals: tuple[Atom, ...],
        theta: Substitution,
        steps: tuple[ResolutionStep, ...],
        counter: Iterator[int],
        stats: dict[str, Any],
    ) -> Iterator[tuple[Substitution, tuple[ResolutionStep, ...]]]:
        if not goals:
            yield theta, steps
            return
        if len(steps) >= self.max_depth:
            stats["depth_limited"] = True
            return
        index = _select_literal(goals, theta)
        if index is None:
            return
        selected = goals[index]
        rest = goals[:index] + goals[index + 1 :]
        clause = _apply(goals, theta)
        current = substitute(selected, theta)
        assert isinstance(current, Atom)

        if is_builtin(selected):
            stats["attempts"] += 1
            if evaluate_builtin(current):
                step = ResolutionStep(clause, current, "built-in", f"{current} is true", {}, _apply(rest, theta))
                yield from self._resolve(rest, theta, steps + (step,), counter, stats)
            else:
                stats["dead_ends"].append(f"{format_goal_clause(clause)}: {current} is false")
            return

        resolved = False
        for fact in list(self._index.get(selected.key, [])):
            if self._facts[fact].source == "rule":
                continue
            stats["attempts"] += 1
            extended = unify(selected, fact, theta)
            if extended is None:
                continue
            resolved = True
            step = ResolutionStep(clause, current, "fact", str(fact), _new_bindings(theta, extended), _apply(rest, extended))
            yield from self._resolve(rest, extended, steps + (step,), counter, stats)

        for rule in self.rules:
            if rule.head.key != selected.key:
                continue
            renamed = rule.rename(next(counter))
            stats["attempts"] += 1
            extended = unify(selected, renamed.head, theta)
            if extended is None:
                continue
            resolved = True
            new_goals = renamed.body + rest
            step = ResolutionStep(
                clause,
                current,
                "rule",
                f"{rule.name}: {renamed.clause()}",
                _new_bindings(theta, extended),
                _apply(new_goals, extended),
            )
            yield from self._resolve(new_goals, extended, steps + (step,), counter, stats)

        if not resolved:
            stats["dead_ends"].append(
                f"{format_goal_clause(clause)}: no fact or rule conclusion unifies with {current}"
            )


def _apply(atoms: tuple[Atom, ...], theta: Substitution) -> tuple[Atom, ...]:
    return tuple(substitute(atom, theta) for atom in atoms)  # type: ignore[misc]


def _new_bindings(old: Substitution, new: Substitution) -> Substitution:
    return {var: substitute(var, new) for var in new if var not in old}


def _select_literal(goals: tuple[Atom, ...], theta: Substitution) -> int | None:
    """Leftmost literal that can be resolved: any non-built-in, or a ground built-in."""
    for index, goal in enumerate(goals):
        if not is_builtin(goal) or is_ground(substitute(goal, theta)):
            return index
    return None

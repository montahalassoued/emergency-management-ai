"""Block 3: Machine Learning and Deep Learning risk prediction.

Two models with two different roles:

* **Machine Learning** (Decision Tree, Random Forest, Logistic Regression as a
  baseline; the best one by cross-validated macro-F1 is kept) predicts the risk
  level from the patient's *current* structured state: age, latest vitals and
  symptoms. Its output enters the Knowledge Base as ``ML_Risk(P, Level, p)``.
* **Deep Learning** (a GRU recurrent network written with numpy, trained by
  backpropagation through time) predicts the risk level from the *evolution* of
  the vitals over the last readings. Its output enters the Knowledge Base as
  ``DL_Risk(P, Level, p)``.

The Block 2 rules (L1–L4 in ``data/rules.txt``) then turn this evidence into
``HighRisk`` / ``CriticalRisk``, so learning feeds reasoning instead of
deciding on its own.
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from dataset import (
    FEATURES,
    PATIENTS_CSV,
    RISK_LEVELS,
    SEQUENCE_LENGTH,
    SERIES_CSV,
    SYMPTOM_COLUMNS,
    SYMPTOMS,
    VITAL_FIELDS,
    load_series,
    load_snapshots,
)

MODEL_DIR = Path(__file__).resolve().parent / "models"
SEED = 7


# --------------------------------------------------------------------------- features


def patient_features(patient: Any) -> np.ndarray:
    """Feature vector (FEATURES order) of a Block 1 ``Patient``; missing vitals become NaN."""
    vitals = patient.vitals
    values: list[float] = [float(patient.age)]
    for name in VITAL_FIELDS:
        value = getattr(vitals, name)
        values.append(np.nan if value is None else float(value))
    symptoms = set(patient.symptoms)
    values.extend(1.0 if symptom in symptoms else 0.0 for symptom in SYMPTOMS)
    return np.array(values, dtype=float)


def history_matrix(history: Iterable[Mapping[str, Any]], current: Any = None) -> np.ndarray:
    """Turn a list of readings into a (SEQUENCE_LENGTH, channels) matrix for the GRU.

    A missing channel is carried forward from the previous reading, else taken
    from the patient's current vitals, else left NaN (the scaler replaces it by
    the training mean). Fewer than SEQUENCE_LENGTH readings are front-padded
    with the first one (the patient is assumed stable before the first
    measurement); more readings keep only the most recent ones.
    """
    rows: list[list[float]] = []
    previous = [np.nan] * len(VITAL_FIELDS)
    for reading in history:
        row = []
        for index, name in enumerate(VITAL_FIELDS):
            value = reading.get(name)
            if value is None and not np.isnan(previous[index]):
                value = previous[index]
            if value is None and current is not None:
                value = getattr(current.vitals, name)
            row.append(np.nan if value is None else float(value))
        rows.append(row)
        previous = row
    if not rows:
        if current is None:
            raise ValueError("a vital-sign history or the current patient is required")
        rows = [[np.nan if getattr(current.vitals, n) is None else float(getattr(current.vitals, n)) for n in VITAL_FIELDS]]
    rows = rows[-SEQUENCE_LENGTH:]
    rows = [rows[0]] * (SEQUENCE_LENGTH - len(rows)) + rows
    return np.array(rows, dtype=float)


class SeriesScaler:
    """Per-channel standardisation for sequences; NaN becomes 0 (the training mean)."""

    def fit(self, series: np.ndarray) -> SeriesScaler:
        flat = series.reshape(-1, series.shape[-1])
        self.mean_ = np.nanmean(flat, axis=0)
        self.std_ = np.nanstd(flat, axis=0) + 1e-8
        return self

    def transform(self, series: np.ndarray) -> np.ndarray:
        scaled = (series - self.mean_) / self.std_
        return np.nan_to_num(scaled, nan=0.0)


# --------------------------------------------------------------------------- GRU


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class GRUClassifier:
    """Single-layer GRU + softmax output, trained with Adam and BPTT.

    For each time step t, with input x_t and previous hidden state h:
        z = σ(x Wz + h Uz + bz)            update gate
        r = σ(x Wr + h Ur + br)            reset gate
        n = tanh(x Wn + (r ⊙ h) Un + bn)   candidate state
        h' = (1 − z) ⊙ n + z ⊙ h
    The class probabilities are softmax(h_T Wo + bo).
    """

    GATES = ("z", "r", "n")

    def __init__(self, n_inputs: int, n_hidden: int = 24, n_classes: int = 4, seed: int = SEED) -> None:
        rng = np.random.default_rng(seed)
        scale_x, scale_h = 1 / np.sqrt(n_inputs), 1 / np.sqrt(n_hidden)
        self.params: dict[str, np.ndarray] = {}
        for gate in self.GATES:
            self.params[f"W{gate}"] = rng.normal(0, scale_x, (n_inputs, n_hidden))
            self.params[f"U{gate}"] = rng.normal(0, scale_h, (n_hidden, n_hidden))
            self.params[f"b{gate}"] = np.zeros(n_hidden)
        self.params["Wo"] = rng.normal(0, scale_h, (n_hidden, n_classes))
        self.params["bo"] = np.zeros(n_classes)
        self.history: list[dict[str, float]] = []

    # ---- forward / backward

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        p = self.params
        h = np.zeros((x.shape[0], p["Uz"].shape[0]))
        cache = []
        for t in range(x.shape[1]):
            xt = x[:, t, :]
            z = _sigmoid(xt @ p["Wz"] + h @ p["Uz"] + p["bz"])
            r = _sigmoid(xt @ p["Wr"] + h @ p["Ur"] + p["br"])
            n = np.tanh(xt @ p["Wn"] + (r * h) @ p["Un"] + p["bn"])
            h_new = (1 - z) * n + z * h
            cache.append({"x": xt, "h": h, "z": z, "r": r, "n": n})
            h = h_new
        logits = h @ p["Wo"] + p["bo"]
        return logits, cache + [{"h": h}]

    def loss_and_gradients(
        self, x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Weighted cross-entropy and its gradient with respect to every parameter."""
        p = self.params
        logits, cache = self._forward(x)
        probs = _softmax(logits)
        sample_weight = np.ones(len(y)) if weights is None else weights[y]
        total = sample_weight.sum()
        loss = float(-(sample_weight * np.log(probs[np.arange(len(y)), y] + 1e-12)).sum() / total)

        grads = {name: np.zeros_like(value) for name, value in p.items()}
        dlogits = probs.copy()
        dlogits[np.arange(len(y)), y] -= 1
        dlogits *= (sample_weight / total)[:, None]
        h_last = cache[-1]["h"]
        grads["Wo"] = h_last.T @ dlogits
        grads["bo"] = dlogits.sum(axis=0)
        dh = dlogits @ p["Wo"].T
        for step in reversed(cache[:-1]):
            xt, h, z, r, n = step["x"], step["h"], step["z"], step["r"], step["n"]
            dn = dh * (1 - z)
            dz = dh * (h - n)
            dh_prev = dh * z
            dn_pre = dn * (1 - n**2)
            grads["Wn"] += xt.T @ dn_pre
            grads["Un"] += (r * h).T @ dn_pre
            grads["bn"] += dn_pre.sum(axis=0)
            drh = dn_pre @ p["Un"].T
            dr = drh * h
            dh_prev += drh * r
            dr_pre = dr * r * (1 - r)
            dz_pre = dz * z * (1 - z)
            grads["Wr"] += xt.T @ dr_pre
            grads["Ur"] += h.T @ dr_pre
            grads["br"] += dr_pre.sum(axis=0)
            grads["Wz"] += xt.T @ dz_pre
            grads["Uz"] += h.T @ dz_pre
            grads["bz"] += dz_pre.sum(axis=0)
            dh = dh_prev + dr_pre @ p["Ur"].T + dz_pre @ p["Uz"].T
        return loss, grads

    # ---- training / prediction

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        *,
        epochs: int = 80,
        batch_size: int = 64,
        learning_rate: float = 0.005,
        patience: int = 12,
        class_weights: np.ndarray | None = None,
        seed: int = SEED,
    ) -> GRUClassifier:
        """Mini-batch Adam with gradient clipping and early stopping on validation loss."""
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(val) for k, val in self.params.items()}
        beta1, beta2, step = 0.9, 0.999, 0
        best_loss, best_params, waited = np.inf, None, 0
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(y))
            train_losses = []
            for start in range(0, len(y), batch_size):
                batch = order[start : start + batch_size]
                loss, grads = self.loss_and_gradients(x[batch], y[batch], class_weights)
                train_losses.append(loss)
                norm = np.sqrt(sum((g**2).sum() for g in grads.values()))
                if norm > 5.0:
                    grads = {k: g * 5.0 / norm for k, g in grads.items()}
                step += 1
                for k, g in grads.items():
                    m[k] = beta1 * m[k] + (1 - beta1) * g
                    v[k] = beta2 * v[k] + (1 - beta2) * g**2
                    m_hat = m[k] / (1 - beta1**step)
                    v_hat = v[k] / (1 - beta2**step)
                    self.params[k] -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
            val_loss, _ = self.loss_and_gradients(x_val, y_val, class_weights)
            val_acc = float((self.predict(x_val) == y_val).mean())
            self.history.append(
                {"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss, "val_accuracy": val_acc}
            )
            if val_loss < best_loss - 1e-4:
                best_loss, best_params, waited = val_loss, {k: p.copy() for k, p in self.params.items()}, 0
            else:
                waited += 1
                if waited >= patience:
                    break
        if best_params is not None:
            self.params = best_params
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits, _ = self._forward(x)
        return _softmax(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


# --------------------------------------------------------------------------- evaluation


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(RISK_LEVELS)), zero_division=0
    )
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "per_class": {
            level: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, level in enumerate(RISK_LEVELS)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(RISK_LEVELS))).tolist(),
    }


def format_metrics(name: str, metrics: Mapping[str, Any]) -> str:
    lines = [
        f"{name}: accuracy {metrics['accuracy']:.3f} | macro precision {metrics['macro_precision']:.3f}"
        f" | macro recall {metrics['macro_recall']:.3f} | macro F1 {metrics['macro_f1']:.3f}",
        f"  {'class':<9}{'precision':>10}{'recall':>8}{'F1':>7}{'n':>6}",
    ]
    for level, row in metrics["per_class"].items():
        lines.append(f"  {level:<9}{row['precision']:>10.2f}{row['recall']:>8.2f}{row['f1']:>7.2f}{row['support']:>6}")
    lines.append("  confusion matrix (rows = true, columns = predicted: " + ", ".join(RISK_LEVELS) + ")")
    for level, row in zip(RISK_LEVELS, metrics["confusion_matrix"]):
        lines.append(f"  {level:<9}" + "".join(f"{value:>6}" for value in row))
    return "\n".join(lines)


# --------------------------------------------------------------------------- ML models


def _ml_candidates(seed: int) -> dict[str, tuple[Pipeline, dict[str, list]]]:
    impute = ("impute", SimpleImputer(strategy="median"))
    return {
        "logistic_regression": (
            Pipeline([impute, ("scale", StandardScaler()), ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "decision_tree": (
            Pipeline([impute, ("model", DecisionTreeClassifier(class_weight="balanced", random_state=seed))]),
            {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 5, 20]},
        ),
        "random_forest": (
            Pipeline([impute, ("model", RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1))]),
            {"model__n_estimators": [100, 300], "model__max_depth": [6, 12, None], "model__min_samples_leaf": [1, 5]},
        ),
    }


def feature_importances(model: Pipeline) -> list[tuple[str, float]]:
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    else:
        values = np.abs(estimator.coef_).mean(axis=0)
        values = values / values.sum()
    return sorted(zip(FEATURES, map(float, values)), key=lambda item: -item[1])


# --------------------------------------------------------------------------- the predictor used by the agent


@dataclass
class RiskPredictor:
    ml_name: str
    ml_model: Pipeline
    gru: GRUClassifier
    scaler: SeriesScaler
    report: dict[str, Any] = field(default_factory=dict)

    # ---- training

    @classmethod
    def train(
        cls,
        patients_csv: Path = PATIENTS_CSV,
        series_csv: Path = SERIES_CSV,
        seed: int = SEED,
        verbose: bool = False,
    ) -> RiskPredictor:
        ids, x, y = load_snapshots(patients_csv)
        series = load_series(ids, series_csv)
        index = np.arange(len(y))
        train_idx, test_idx = train_test_split(index, test_size=0.25, stratify=y, random_state=seed)
        report: dict[str, Any] = {
            "dataset": {
                "patients": int(len(y)),
                "train": int(len(train_idx)),
                "test": int(len(test_idx)),
                "class_counts": {level: int((y == i).sum()) for i, level in enumerate(RISK_LEVELS)},
                "missing_values": {name: int(np.isnan(x[:, j]).sum()) for j, name in enumerate(FEATURES) if np.isnan(x[:, j]).any()},
            },
            "ml": {},
        }

        # Machine Learning on the current state
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        best_name, best_model, best_cv = "", None, -1.0
        for name, (pipeline, grid) in _ml_candidates(seed).items():
            started = time.perf_counter()
            search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=folds, n_jobs=-1)
            search.fit(x[train_idx], y[train_idx])
            metrics = evaluate(y[test_idx], search.predict(x[test_idx]))
            metrics["cv_macro_f1"] = float(search.best_score_)
            metrics["best_params"] = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
            metrics["train_seconds"] = round(time.perf_counter() - started, 2)
            report["ml"][name] = metrics
            if verbose:
                print(f"  trained {name}: CV macro-F1 {search.best_score_:.3f}, best {metrics['best_params']}")
            if search.best_score_ > best_cv:
                best_name, best_model, best_cv = name, search.best_estimator_, search.best_score_
        assert best_model is not None
        report["selected_ml"] = best_name
        report["feature_importances"] = feature_importances(best_model)

        # Deep Learning on the sequence (validation split taken from the training part)
        fit_idx, val_idx = train_test_split(train_idx, test_size=0.15, stratify=y[train_idx], random_state=seed)
        scaler = SeriesScaler().fit(series[fit_idx])
        counts = np.bincount(y[fit_idx], minlength=len(RISK_LEVELS))
        class_weights = len(fit_idx) / (len(RISK_LEVELS) * counts)
        started = time.perf_counter()
        gru = GRUClassifier(n_inputs=series.shape[-1], seed=seed).fit(
            scaler.transform(series[fit_idx]), y[fit_idx], scaler.transform(series[val_idx]), y[val_idx],
            class_weights=class_weights, seed=seed,
        )
        dl_metrics = evaluate(y[test_idx], gru.predict(scaler.transform(series[test_idx])))
        dl_metrics["epochs"] = len(gru.history)
        dl_metrics["train_seconds"] = round(time.perf_counter() - started, 2)
        dl_metrics["learning_curve"] = gru.history
        report["dl"] = dl_metrics
        if verbose:
            print(f"  trained GRU: {len(gru.history)} epochs, test macro-F1 {dl_metrics['macro_f1']:.3f}")

        # Where the two models disagree: the deteriorating patients
        ml_pred = best_model.predict(x[test_idx])
        dl_pred = gru.predict(scaler.transform(series[test_idx]))
        trend = series[test_idx, -1, 2] - series[test_idx, 0, 2]  # change in SpO2 over the window
        deteriorating = trend <= -4
        critical = y[test_idx] == RISK_LEVELS.index("Critical")
        report["critical_recall"] = {
            "ml": float((ml_pred[critical] == y[test_idx][critical]).mean()),
            "dl": float((dl_pred[critical] == y[test_idx][critical]).mean()),
        }
        report["deteriorating_patients"] = {
            "count": int(deteriorating.sum()),
            "ml_accuracy": float((ml_pred[deteriorating] == y[test_idx][deteriorating]).mean()) if deteriorating.any() else None,
            "dl_accuracy": float((dl_pred[deteriorating] == y[test_idx][deteriorating]).mean()) if deteriorating.any() else None,
        }
        return cls(best_name, best_model, gru, scaler, report)

    # ---- prediction

    def predict_ml(self, patient: Any) -> tuple[str, float]:
        probs = self.ml_model.predict_proba(patient_features(patient)[None, :])[0]
        best = int(probs.argmax())
        return RISK_LEVELS[best], round(float(probs[best]), 2)

    def predict_dl(self, history: Iterable[Mapping[str, Any]], current: Any = None) -> tuple[str, float]:
        matrix = history_matrix(history, current)
        probs = self.gru.predict_proba(self.scaler.transform(matrix[None, :, :]))[0]
        best = int(probs.argmax())
        return RISK_LEVELS[best], round(float(probs[best]), 2)

    def add_evidence(
        self,
        knowledge_base: Any,
        environment: Any,
        histories: Mapping[str, list[Mapping[str, Any]]] | None = None,
    ) -> list[Any]:
        """Predict for every active patient and insert ML_Risk / DL_Risk facts into the KB."""
        histories = histories or {}
        facts = []
        for patient in environment.patients.values():
            if patient.status.value == "discharged":
                continue
            facts.append(knowledge_base.add_prediction("ML", patient.id, *self.predict_ml(patient)))
            history = histories.get(patient.id, [])
            facts.append(knowledge_base.add_prediction("DL", patient.id, *self.predict_dl(history, patient)))
        return facts

    # ---- persistence

    def save(self, directory: Path = MODEL_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "ml_model.pkl").open("wb") as handle:
            pickle.dump({"name": self.ml_name, "model": self.ml_model}, handle)
        np.savez(
            directory / "gru.npz",
            scaler_mean=self.scaler.mean_,
            scaler_std=self.scaler.std_,
            **{f"param_{k}": v for k, v in self.gru.params.items()},
        )
        (directory / "report.json").write_text(json.dumps(self.report, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path = MODEL_DIR) -> RiskPredictor:
        # The pickle is produced locally by ``save``; never load model files from an untrusted source.
        with (directory / "ml_model.pkl").open("rb") as handle:
            saved = pickle.load(handle)
        arrays = np.load(directory / "gru.npz")
        params = {key.removeprefix("param_"): arrays[key] for key in arrays.files if key.startswith("param_")}
        gru = GRUClassifier(n_inputs=params["Wz"].shape[0], n_hidden=params["Wz"].shape[1], n_classes=params["Wo"].shape[1])
        gru.params = params
        scaler = SeriesScaler()
        scaler.mean_, scaler.std_ = arrays["scaler_mean"], arrays["scaler_std"]
        report_path = directory / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        return cls(saved["name"], saved["model"], gru, scaler, report)

    @classmethod
    def load_or_train(cls, directory: Path = MODEL_DIR, verbose: bool = False) -> RiskPredictor:
        if (directory / "ml_model.pkl").exists() and (directory / "gru.npz").exists():
            return cls.load(directory)
        if verbose:
            print(f"No trained models in {directory}; training them now (about 10 seconds)...")
        predictor = cls.train(verbose=verbose)
        predictor.save(directory)
        return predictor


# Re-exported for convenience: column names used in the dataset CSV.
__all__ = [
    "FEATURES",
    "GRUClassifier",
    "RiskPredictor",
    "SYMPTOM_COLUMNS",
    "SeriesScaler",
    "evaluate",
    "history_matrix",
    "patient_features",
]

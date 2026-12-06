import tempfile
import unittest
from pathlib import Path

import numpy as np

import dataset
from emergency_management import Patient, VitalSigns
from learning import GRUClassifier, RiskPredictor, SeriesScaler, history_matrix, patient_features
from main import load_environment
from reasoning import KnowledgeBase

ROOT = Path(__file__).resolve().parent.parent
INITIAL_STATE = ROOT / "data" / "initial_state.json"

# The deteriorating patient of the project statement (t1..t5).
P1_SERIES = [
    {"heart_rate_bpm": 105, "systolic_bp_mmhg": 110, "oxygen_saturation_pct": 95},
    {"heart_rate_bpm": 112, "systolic_bp_mmhg": 105, "oxygen_saturation_pct": 93},
    {"heart_rate_bpm": 118, "systolic_bp_mmhg": 98, "oxygen_saturation_pct": 91},
    {"heart_rate_bpm": 125, "systolic_bp_mmhg": 90, "oxygen_saturation_pct": 89},
    {"heart_rate_bpm": 132, "systolic_bp_mmhg": 84, "oxygen_saturation_pct": 87},
]


class DatasetTests(unittest.TestCase):
    def test_generation_is_reproducible_and_complete(self) -> None:
        first, series = dataset.generate(200, seed=3)
        second, _ = dataset.generate(200, seed=3)
        self.assertEqual(first, second)
        self.assertEqual(len(series), 200 * dataset.SEQUENCE_LENGTH)
        self.assertEqual({row["risk"] for row in first}, set(dataset.RISK_LEVELS))

    def test_classes_are_imbalanced(self) -> None:
        rows, _ = dataset.generate(2000, seed=1)
        counts = [sum(row["risk"] == level for row in rows) for level in dataset.RISK_LEVELS]
        self.assertGreater(counts[0], counts[3] * 2)

    def test_csv_round_trip(self) -> None:
        rows, series = dataset.generate(50, seed=2)
        with tempfile.TemporaryDirectory() as folder:
            dataset.write_csv(Path(folder) / "p.csv", rows)
            dataset.write_csv(Path(folder) / "s.csv", series)
            ids, x, y = dataset.load_snapshots(Path(folder) / "p.csv")
            sequences = dataset.load_series(ids, Path(folder) / "s.csv")
        self.assertEqual(x.shape, (50, len(dataset.FEATURES)))
        self.assertEqual(sequences.shape, (50, dataset.SEQUENCE_LENGTH, len(dataset.VITAL_FIELDS)))
        self.assertEqual(len(y), 50)


class FeatureTests(unittest.TestCase):
    def test_patient_features_mark_missing_vitals_as_nan(self) -> None:
        patient = Patient("P9", 70, ["ChestPain"], VitalSigns(heart_rate_bpm=120, oxygen_saturation_pct=90))
        features = dict(zip(dataset.FEATURES, patient_features(patient)))
        self.assertEqual(features["age"], 70)
        self.assertEqual(features["chest_pain"], 1)
        self.assertEqual(features["fever"], 0)
        self.assertTrue(np.isnan(features["systolic_bp_mmhg"]))

    def test_history_is_padded_and_forward_filled(self) -> None:
        patient = Patient("P9", 70, [], VitalSigns(temperature_c=39))
        matrix = history_matrix(P1_SERIES[:2], patient)
        self.assertEqual(matrix.shape, (dataset.SEQUENCE_LENGTH, len(dataset.VITAL_FIELDS)))
        np.testing.assert_array_equal(matrix[0], matrix[2])  # padded with the first reading
        self.assertEqual(matrix[-1, dataset.VITAL_FIELDS.index("temperature_c")], 39)

    def test_scaler_replaces_missing_by_mean(self) -> None:
        series = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
        scaler = SeriesScaler().fit(series)
        np.testing.assert_allclose(scaler.transform(np.array([[[np.nan, 3.0]]])), [[[0.0, 0.0]]], atol=1e-6)


class GRUTests(unittest.TestCase):
    def test_backpropagation_matches_numerical_gradient(self) -> None:
        rng = np.random.default_rng(0)
        model = GRUClassifier(n_inputs=3, n_hidden=4, n_classes=4, seed=1)
        x, y, weights = rng.normal(size=(5, 4, 3)), rng.integers(0, 4, 5), np.array([1.0, 2.0, 0.5, 3.0])
        _, grads = model.loss_and_gradients(x, y, weights)
        for name, param in model.params.items():
            index = tuple(rng.integers(0, size) for size in param.shape)
            original = param[index]
            param[index] = original + 1e-5
            plus, _ = model.loss_and_gradients(x, y, weights)
            param[index] = original - 1e-5
            minus, _ = model.loss_and_gradients(x, y, weights)
            param[index] = original
            self.assertAlmostEqual(grads[name][index], (plus - minus) / 2e-5, places=6, msg=name)

    def test_learns_a_trend_that_the_last_value_cannot_show(self) -> None:
        rng = np.random.default_rng(4)
        start = rng.normal(0, 1, 400)
        slope = rng.choice([-1.0, 1.0], 400)
        end = rng.normal(0, 0.3, 400)  # same final value distribution for both classes
        t = np.linspace(-1, 0, 5)
        x = (end[:, None] - slope[:, None] * t[None, :] + 0.05 * start[:, None])[:, :, None]
        y = (slope > 0).astype(int)
        model = GRUClassifier(n_inputs=1, n_hidden=8, n_classes=2, seed=0)
        model.fit(x[:300], y[:300], x[300:], y[300:], epochs=60, learning_rate=0.02)
        self.assertGreater((model.predict(x[300:]) == y[300:]).mean(), 0.9)


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = RiskPredictor.train()

    def test_models_beat_chance_and_dl_helps_on_critical_patients(self) -> None:
        report = self.predictor.report
        self.assertGreater(report["ml"][report["selected_ml"]]["macro_f1"], 0.6)
        self.assertGreater(report["dl"]["macro_f1"], 0.7)
        self.assertGreaterEqual(report["critical_recall"]["dl"], report["critical_recall"]["ml"])

    def test_deteriorating_patient_is_critical_for_the_gru(self) -> None:
        patient = load_environment(INITIAL_STATE).patients["P1"]
        label, probability = self.predictor.predict_dl(P1_SERIES, patient)
        self.assertEqual(label, "Critical")
        self.assertGreaterEqual(probability, 0.8)

    def test_stable_patient_is_low_risk(self) -> None:
        patient = load_environment(INITIAL_STATE).patients["P2"]
        self.assertIn(self.predictor.predict_ml(patient)[0], ("Low", "Medium"))

    def test_predictions_reach_the_knowledge_base(self) -> None:
        environment = load_environment(INITIAL_STATE)
        knowledge_base = KnowledgeBase.from_environment(environment)
        self.assertFalse(knowledge_base.holds("RequiresICU(P1)"))
        facts = self.predictor.add_evidence(knowledge_base, environment, {"P1": P1_SERIES})
        self.assertEqual({fact.predicate for fact in facts}, {"ML_Risk", "DL_Risk"})
        self.assertTrue(knowledge_base.holds("CriticalRisk(P1)"))
        self.assertTrue(knowledge_base.ask("RequiresICU(P1)").proved)

    def test_save_and_load_give_the_same_predictions(self) -> None:
        patient = load_environment(INITIAL_STATE).patients["P1"]
        with tempfile.TemporaryDirectory() as folder:
            self.predictor.save(Path(folder))
            loaded = RiskPredictor.load(Path(folder))
        self.assertEqual(loaded.predict_ml(patient), self.predictor.predict_ml(patient))
        self.assertEqual(loaded.predict_dl(P1_SERIES, patient), self.predictor.predict_dl(P1_SERIES, patient))


if __name__ == "__main__":
    unittest.main()

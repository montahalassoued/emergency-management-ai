# Block 3 – Machine Learning and Deep Learning for risk prediction

**Question addressed:** what useful information can the agent learn automatically
from patient data, and how does it become part of its reasoning?

All numbers below come from `python learn.py train` (seed 7). This is a
simulation; the data are synthetic and the models must not be used for real
medical decisions.

## 1. Dataset (`dataset.py`)

No public dataset provides both structured triage features *and* short vital-sign
time series with a four-level risk label, so the group generated one.

* **3000 synthetic patients**, labelled Low / Medium / High / Critical with an
  imbalanced distribution like a real emergency department:
  Low 1196, Medium 886, High 625, Critical 293.
* **Current state** (`data/patients.csv`): age, heart rate, systolic BP, SpO2,
  respiratory rate, temperature, and five binary symptoms (chest pain,
  shortness of breath, fever, abdominal pain, confusion). Columns use the same
  names as the Block 1 `Patient`, so an environment patient maps directly to a row.
* **Time series** (`data/vital_series.csv`): 5 readings (t1..t5) of the five vitals.
* **Missing values**: 5% of respiratory rates and 3% of temperatures are
  removed from the current state, as in real incomplete records.

Each class is a *severity trajectory*: a starting severity plus a trend, turned
into vitals with noise and a per-patient weighting (some patients deteriorate
mostly in SpO2, others mostly in blood pressure). Two sub-populations are
deliberately ambiguous at the last reading:

* *Critical by deterioration*: currently looks like High, but declining fast;
* *High but recovering*: currently looks severe, but improving.

Only the evolution separates them. This is what makes the ML/DL distinction
meaningful.

## 2. Preprocessing

* Stratified 75/25 train/test split (2250 / 750); the same split is used for the
  ML and DL models, so they are compared on the same patients.
* ML: median imputation of missing values (fitted on training data only);
  standardisation for Logistic Regression; no scaling for the trees.
* DL: per-channel standardisation fitted on the training sequences; a missing
  channel is carried forward from the previous reading, then taken from the
  current vitals, then set to the training mean. Short histories are
  front-padded with the first reading; long ones keep the last 5 readings.
* Class imbalance: `class_weight="balanced"` for the ML models and inverse-
  frequency weights in the GRU loss, so Critical patients are not ignored.

## 3. Machine Learning: current state → risk (`learning.py`)

Three models, tuned by 5-fold stratified grid search on macro-F1 (macro-F1 gives
each class the same weight, which matters with imbalance):

| Model | Why | Best hyper-parameters | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|---|
| Logistic Regression | linear baseline | C = 10 | 0.707 | 0.767 | 0.725 |
| Decision Tree | interpretable rules, close to the KB rules | depth 8 | 0.666 | 0.699 | 0.643 |
| **Random Forest** | handles non-linear thresholds and noisy features, robust to overfitting | 100 trees, depth 12, min leaf 5 | **0.715** | 0.747 | 0.701 |

The Random Forest has the best cross-validated score and is the model the
agent uses. Logistic Regression has a slightly higher test score. Since the
model is selected on cross-validation and not on the test set, the gap is
within noise. The single Decision Tree overfits even at depth 8.

Feature importances (Random Forest): heart rate 0.28, SpO2 0.26, systolic BP
0.17, respiratory rate 0.13, age 0.08, temperature 0.04, symptoms ≤ 0.02 each.
The vitals carry the signal. The symptoms add little because in the generator
they are only weakly linked to the class.

Random Forest confusion matrix (test; rows = true, columns = predicted):

| | Low | Medium | High | Critical |
|---|---|---|---|---|
| **Low** | 264 | 35 | 0 | 0 |
| **Medium** | 34 | 158 | 30 | 0 |
| **High** | 0 | 27 | 86 | 43 |
| **Critical** | 0 | 0 | 21 | 52 |

Errors are almost always between *neighbouring* levels. The weak point is
High ↔ Critical: from one snapshot, a deteriorating patient and a stable
serious one look the same.

## 4. Deep Learning: vital-sign evolution → risk

A **GRU** recurrent network (5 inputs per time step, 24 hidden units, softmax
over 4 classes). It is written in numpy and trained with backpropagation
through time, so the whole computation is visible and needs no extra
library. The gradients are checked numerically in the tests. Training uses
Adam (lr 0.005), mini-batches of 64, gradient clipping, and early stopping on a
validation split (15% of training data). It stopped after 23 epochs.

GRU test results: **accuracy 0.837, macro-F1 0.824**.

| | Low | Medium | High | Critical |
|---|---|---|---|---|
| **Low** | 273 | 26 | 0 | 0 |
| **Medium** | 35 | 173 | 10 | 4 |
| **High** | 0 | 18 | 115 | 23 |
| **Critical** | 0 | 3 | 3 | 67 |

## 5. Different roles of ML and DL

| | ML (Random Forest) | DL (GRU) |
|---|---|---|
| Input | current state: age, last vitals, symptoms | last 5 readings of the vitals |
| Sees | *how sick the patient is now* | *where the patient is heading* |
| Recall on Critical | 0.71 | **0.92** |
| Accuracy on patients whose SpO2 fell ≥ 4 points | 0.58 | **0.83** |
| Uses symptoms and age | yes | no |

The models are complementary. The GRU catches deterioration the snapshot cannot
show. The Random Forest uses information the GRU never sees (age, symptoms) and
works with a single measurement when no history exists.

Example from the project statement: P1 (72 years, chest pain, shortness of
breath, HR 125, SBP 90, SpO2 88, T 39 °C).

* ML: `ML_Risk(P1, High, 0.58)`. The model is unsure, and 0.58 is below the
  0.7 threshold of rule L1, so this evidence alone derives nothing.
* DL on readings t1..t4: `DL_Risk(P1, Critical, 0.94)`. Rule L4 fires.

## 6. Integration with the Knowledge Base

`RiskPredictor.add_evidence(kb, environment, histories)` predicts for every active
patient and inserts the results with `kb.add_prediction(...)`. The Block 2 rules
then decide what the evidence means:

```
L4: DL_Risk(?x, Critical, ?p) & GreaterOrEqual(?p, 0.8) -> CriticalRisk(?x)
D3: CriticalRisk(?x) -> RequiresICU(?x)
N3: RequiresICU(?x) -> NeedsResource(?x, icu_bed, any)
```

`python learn.py demo` shows this chain, the derivation tree and the resolution
proof of `RequiresICU(P1)`, which ends at the fact `DL_Risk(P1, Critical, 0.94)`
produced by the GRU. Learning provides evidence. The rules decide, with a
threshold on confidence, so a hesitant prediction has no effect.

## 7. Limitations

* **Synthetic data.** The labels come from the generator, so the models learn
  *our* assumptions. The scores say nothing about real patients, and the real
  difficulty (label noise from clinicians, rare events) is absent.
* **Class imbalance.** Critical is 10% of the data. Class weighting improves
  Critical recall at the cost of precision (0.55 for ML, 0.71 for DL). For an
  emergency agent, missing a critical patient is worse than a false alarm, so
  we accept this trade-off.
* **Overfitting.** A single deep tree overfits, and the GRU's validation loss
  starts rising after about 10 epochs. Cross-validation, early stopping and the
  ensemble limit this. With 3000 patients, larger networks would overfit more.
* **Uncertainty.** The probabilities are not calibrated: a forest's 0.58 is
  not a 58% chance. The KB thresholds (0.7, 0.8) are design choices.
  Calibration (Platt or isotonic) would be the next step.
* **Short histories.** The GRU expects 5 readings. A patient with one reading
  is padded and the trend is lost, so the DL evidence is then weaker than the ML.
* **Model complexity vs explainability.** The Random Forest and the GRU cannot
  explain a single prediction the way a KB rule can. This is one reason why the
  agent passes their output through explicit rules instead of acting on it directly.

## How to run

```text
pip install -r requirements.txt
python learn.py train      # train + evaluation (about 10 s)
python learn.py report     # evaluation of the saved models
python learn.py predict    # predictions for data/initial_state.json + data/vitals_history.json
python learn.py demo       # predictions -> KB facts -> reasoning
python learn.py generate   # regenerate the synthetic dataset
```

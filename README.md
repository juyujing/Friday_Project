# AKI Early Prediction with Incremental Feature Sets

Acute Kidney Injury (AKI) prediction using XGBoost on MIMIC-IV clinical data. The project builds five models with incrementally richer feature sets, culminating in a Large Language Model (LLM) augmented pipeline, to study how structured EHR data and unstructured clinical notes affect prediction performance.

## Data Source

[MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/) — a de-identified electronic health records database from Beth Israel Deaconess Medical Center.

**Modules used:**

| Module | Tables | Purpose |
|--------|--------|---------|
| `hosp` | `patients`, `admissions`, `labevents`, `diagnoses_icd`, `prescriptions` | Demographics, lab results, diagnoses, medications |
| `icu` | `icustays`, `chartevents`, `outputevents`, `inputevents` | Vital signs, urine output, patient weight |
| `MIMIC-IV-Note` | `discharge` | Clinical notes (truncated to admission to prevent leakage) |

## Cohort Definition

The unified cohort merges hospital and ICU records at the admission level (`hadm_id`).

**Inclusion criteria:**
- Age >= 18 at admission
- Valid baseline serum creatinine (SCr) available (0.2-30.0 mg/dL)
  - Priority: lowest SCr within 7 days before admission; fallback: first SCr after admission

**Exclusion criteria:**
- End-stage renal disease (ESRD): ICD-9 `5855`/`5856`, ICD-10 `N185`/`N186`

**Cohort size:** 503,649 admissions from 208,091 patients (87,144 with ICU stays).

## AKI Definition

AKI events follow the **KDIGO criteria** using two complementary definitions:

1. **Creatinine criterion** — SCr increase >= 0.3 mg/dL within 48 hours, or SCr >= 1.5x baseline
2. **Urine output criterion** (ICU patients only) — 6-hour average urine rate < 0.5 mL/kg/h

Either criterion triggers an AKI event. The prediction target (`future_aki_label`) is binary: whether AKI occurs at any point **after the 24-hour observation window** until discharge.

## Five Incremental Models

Each model adds a new data modality while keeping the same cohort and labels.

### Model 1 — Laboratory Values (20 features)

Baseline model using only lab results and demographics.

| Feature | Description |
|---------|-------------|
| `creatinine`, `potassium`, `sodium`, `bicarbonate`, `bun`, `hematocrit`, `hemoglobin`, `glucose`, `magnesium`, `calcium`, `platelet`, `wbc` | Most recent value before the observation time |
| `scr_24h_mean`, `scr_24h_std`, `scr_24h_max` | 24-hour rolling window statistics for creatinine |
| `scr_ratio`, `scr_delta` | Current SCr / baseline SCr, current SCr - baseline SCr |
| `age`, `gender`, `baseline_scr` | Patient demographics |

### Model 2 — + Vital Signs (26 features)

Adds 6 vital sign features from ICU chart events. Non-ICU patients have `NaN` for these fields (handled natively by XGBoost as a learned missing-data pattern).

### Model 3 — + Chronic Disease Diagnoses (38 features)

Adds 12 binary comorbidity flags derived from ICD-9/ICD-10 diagnosis codes. Codes are grouped by traversing the ICD ontological tree to clinically meaningful parent categories. Only diagnoses from admissions **strictly prior to the current admission** are included.

### Model 4 — + Medications by Drug Class (53 features)

Adds 15 binary medication flags. Prescriptions are matched to drug classes via case-insensitive keyword matching on drug names. Only medications administered **from admission up to 24 hours before the observation time** are included.

### Model 5 — + LLM-Extracted Clinical Notes (65 features)

Adds 12 binary features extracted from unstructured admission notes using a locally deployed LLM. These capture clinical nuance absent from structured tables.

| Feature | Description |
|---------|-------------|
| `llm_symptom_oliguria`, `llm_symptom_edema`, `llm_symptom_ams` | Presenting symptoms (Oliguria, Edema, Altered Mental Status) |
| `llm_exam_jvd` | Physical exam findings (Jugular Venous Distension) |
| `llm_acuity_sepsis`, `llm_acuity_shock`, `llm_acuity_icu_level` | Clinical acuity indicators |
| `llm_med_nephrotoxic`, `llm_med_herbal` | Unstructured medication history |
| `llm_risk_contrast`, `llm_surg_cardiac`, `llm_risk_fluid_overload` | Risk factors and procedural history |

## Missing Value Handling

Missing values are **not imputed**. XGBoost natively learns optimal split directions for missing data, effectively treating missingness as an informative signal (e.g., a lab test not ordered may indicate the clinician judged it unnecessary).

## Data Leakage Prevention

**Fixed Observation Point** — Instead of a sliding window, we fix the prediction time at exactly **24 hours after admission**. All input features are restricted to data timestamped within these first 24 hours. Patients who develop AKI *within* this first 24-hour window are excluded from the cohort to prevent looking at the "answer" (Data Leakage).

Additional safeguards:
- Lab values and vital signs: most recent observation before the prediction time point
- Medications: cumulative drug exposure from admission to the observation time
- Clinical Notes: Truncated to the first 24 hours (excluding "Hospital Course" and post-hoc summaries)
- Train/tune/test split by `subject_id` (GroupShuffleSplit): no patient appears in more than one split

## Training

XGBoost with GPU acceleration (`tree_method=hist`, `device=cuda`). Hyperparameter tuning via Optuna (100 trials, AUCPR objective). Final training uses up to 1,500 boosting rounds with early stopping (patience=50).

**Data split:** 70% train / 15% tune / 15% test (by patient).

## Results

Results reflect a **Fixed 24-hour Observation Window** (1 row per admission). 
**Test set stats:** 75,173 admissions, 9,861 AKI positive cases (13.1% prevalence).

### Cross-Model Comparison (Test Set)

| Model | Features | AUROC | AUPRC | dAUROC | dAUPRC |
|-------|----------|--------|--------|--------|--------|
| Model 1 (Lab) | 20 | 0.8105 | 0.4070 | -- | -- |
| Model 2 (+Vitals) | 26 | 0.8264 | 0.4411 | +0.0159 | +0.0342 |
| Model 3 (+Diagnoses) | 38 | 0.8354 | 0.4527 | +0.0090 | +0.0116 |
| Model 4 (+Medications) | 53 | 0.8443 | 0.4677 | +0.0089 | +0.0150 |
| Model 5 (+LLM Notes) | 65 | 0.8595 | 0.4925 | +0.0152 | +0.0248 |

Model 5 achieves the best overall performance. The integration of LLM-extracted clinical notes provided the largest incremental gain in AUPRC since the introduction of vital signs, proving the predictive value of unstructured clinical text.

### Train / Tune / Test Split (Fixed Window for Models 1-5)

| Split | N (Admissions) | AKI | No-AKI | AKI Rate |
|-------|---|-----|--------|----------|
| Train | 347,253 | 43,566 | 303,687 | 12.5% |
| Tune  | 73,935  | 9,594  | 64,341  | 13.0% |
| Test  | 75,173  | 9,861  | 65,312  | 13.1% |

### Classification Performance (Test Set @ Optimal Max F1 Threshold)

| Metric | Model 1 | Model 2 | Model 3 | Model 4 | Model 5 |
|--------|---------|---------|---------|---------|---------|
| Accuracy | 0.81 | 0.83 | 0.83 | 0.83 | 0.84 |
| AKI Precision | 0.35 | 0.40 | 0.40 | 0.40 | 0.43 |
| AKI Recall | 0.57 | 0.57 | 0.58 | 0.61 | 0.65 |
| AKI F1 | 0.44 | 0.47 | 0.47 | 0.49 | 0.52 |

### Top Feature Importance (Gain)

Across the baseline models, creatinine-derived features naturally dominated. However, in Model 5, LLM-extracted features successfully disrupted the top rankings, proving their immense information gain:

| Rank | Model 1 | Model 2 | Model 3 | Model 4 | Model 5 |
|------|---------|---------|---------|---------|----------|
| 1 | scr_24h_max | scr_24h_max | scr_24h_max | scr_24h_max | scr_24h_max |
| 2 | scr_24h_std | scr_24h_mean | scr_24h_mean | scr_24h_std | llm_symptom_oliguria |
| 3 | scr_24h_mean | scr_24h_std | scr_24h_std | scr_24h_mean | scr_24h_std |
| 4 | bun | vital_spo2 | vital_spo2 | med_vasopressor | scr_24h_mean |
| 5 | creatinine | bun | bun | dx_heart_failure | llm_med_nephrotoxic |
| 6 | age | vital_dbp | dx_heart_failure | med_beta_blocker | med_vasopressor |
| 7 | magnesium | vital_rr | vital_rr | med_diuretic | vital_spo2 |
| 8 | gender | age | vital_sbp | bun | llm_risk_contrast |
| 9 | wbc | vital_sbp | age | med_insulin | med_beta_blocker |
| 10 | scr_ratio | hematocrit | creatinine | vital_rr | bun |

The presence of `llm_symptom_oliguria`, `llm_med_nephrotoxic`, and `llm_risk_contrast` among the top predictors validates the LLM's ability to extract highly relevant, early-warning signals from clinical notes.

## Project Structure

```text
ML/
├── build_cohort.py              # Unified cohort + M1-M4 feature sets
├── extract_note_features.py     # LLM parsing pipeline for discharge summaries
├── train.py                     # XGBoost training with Optuna
├── test.py                      # Model evaluation + log export
├── mimic-iv/3.1/                # MIMIC-IV source data
│   ├── hosp/
│   └── icu/
├── mimic-iv-note/               # MIMIC-IV-Note source data
├── processed_data/              # Generated parquet files
│   ├── model{1-5}_train.parquet
│   ├── model{1-5}_tune.parquet
│   ├── model{1-5}_test.parquet
│   └── note_features.parquet
├── best_params_model{1-5}.json  # Optuna best hyperparameters
├── xgboost_model{1-5}_*.json    # Trained XGBoost models
├── logs/                        # Evaluation logs
└── README.md
```

## Usage

```bash
uv venv python=3.14
source .venv/bin/activate
uv pip install polars xgboost optuna scikit-learn pandas pyarrow

# Step 1: Build unified cohort and generate 4 feature sets
python build_cohort.py

# Step 2: Train models (requires GPU)
python train.py model1
python train.py model2
python train.py model3
python train.py model4

# Step 3: Evaluate all models and save log
python test.py
# or evaluate specific models:
python test.py model1 model4
```

## Environment

- Python 3.14 with Polars, XGBoost (GPU), Optuna, scikit-learn, Pandas, and PyArrow

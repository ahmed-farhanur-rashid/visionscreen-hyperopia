# Future Plan — VisionScreen Hyperopia ML Pipeline

What's left to build, what's left to write, and the specs for each.

---

## Current State (Implemented)

- Near acuity + RT test (Test 1) — working
- CTGAN synthetic generation — working
- Feature engineering (latency_slope, acc_reserve_ratio) — working
- Real-only + combined training modes — working
- Domain alignment + calibrated XGBoost — 91.4% accuracy
- Presbyopia disambiguator — working
- 10 visualization figures — generated

---

## 1. Remaining Features

### 1.1 NPA Push-Up Test (Test 2)

From the locked spec — this is the second test that complements near acuity for myopia detection.

**Protocol:**
- Display a single small line of text (2mm or 1.5mm from Test 1)
- Participant holds phone at arm's length, reads aloud
- Participant slowly brings phone toward face
- Moment text becomes blurry/unreadable → participant presses button
- Tester measures phone-to-eye distance in cm

**Derived features:**
```
A_max          = 25 - 0.4 * age          (Hofstetter)
NPA_diopters   = 100 / NPA_cm
sphere_estimate = A_max - NPA_diopters
```

- `sphere_estimate` positive → leans hyperopia
- `sphere_estimate` negative → leans myopia
- `sphere_estimate` near zero → leans normal

**Why it matters:** Near-only acuity can't catch myopia (myopes read near fine). NPA push-up fills this gap.

### 1.2 `blur_on_error_rate` Feature

When a participant gets a letter wrong, show a one-tap "Blurry? Y/N" prompt before advancing.

```
blur_on_error_rate = (# incorrect AND blurry) / (# incorrect)
```

Hyperopes report blurriness; normals guess wrong for other reasons.

### 1.3 3-Class Classification

Current: binary (myopia/normal). Target:

```
sphere ≤ -0.50D  → myopia
-0.50D < sphere < +0.50D → normal
sphere ≥ +0.50D  → hyperopia
```

Requires hyperopia data collection (currently only myopia/normal exist).

### 1.4 SHAP Explainability

Per-prediction feature attribution. Standard for clinical ML in 2024.

- SHAP beeswarm summary plot
- SHAP dependence plot for `latency_slope`
- Mean absolute SHAP values per feature → `results/shap_feature_importance.csv`

Uses `shap.TreeExplainer` on the trained model.

### 1.5 Uncertainty Quantification

Per-prediction confidence intervals using RF tree variance.

- 90% prediction intervals from tree predictions
- Snap mean to nearest 0.25 D
- Flag high-uncertainty predictions (interval > 1.50 D) → refer to optometrist
- Output: `results/uncertainty_predictions.csv`

### 1.6 Age-Stratified Subgroup Analysis

Split test results into age bands to reveal where the model fails:

| Age Band | Risk |
|---|---|
| 15–39 | Low presbyopia risk |
| 40–54 | Presbyopia confusion zone |
| 55–70 | High presbyopia, low accommodation |

Output: `results/age_stratified_results.csv`

### 1.7 TFLite Conversion

Convert best model to TensorFlow Lite for on-device inference.

- INT8 post-training quantization
- Benchmark: 100 inferences, report mean + p95 latency
- Target: < 50 ms on mid-range Android
- Output: `models/hyperopia_model.tflite`

---

## 2. Data Collection Requirements

The pipeline currently only has myopia/normal data (291 rows). To complete the project:

- Recruit participants with **hyperopia** (sphere ≥ +0.50D)
- Target: 20–25 hyperopes, 20–25 normals/mild
- Include 10–15 aged 40–65 for presbyopia disambiguation
- **Protocol:** near test at ~30cm (or 33cm per config.py), glasses OFF
- Record: `rt_size_1..6`, `correct_size_1..6`, age, gender, sphere_od, sphere_os

CSV format:
```
participant_id, age, gender, sphere_od, sphere_os,
near_accuracy, near_response_time_ms, near_min_font_px,
rt_size_1..rt_size_6, correct_size_1..correct_size_6, notes
```

---

## 3. Novel Contributions (Paper)

These map to the four gaps in the literature:

| # | Contribution | Why Novel | Status |
|---|---|---|---|
| 1 | `latency_slope` as temporal biomarker | No smartphone screener uses RT slope across font sizes | ✅ Implemented |
| 2 | Presbyopia disambiguation module | No tool formally separates structural hyperopia from presbyopia | ✅ Implemented |
| 3 | CTGAN data augmentation | Published methodology for sparse clinical data | ✅ Implemented |
| 4 | SHAP explainability | Per-prediction feature attribution for clinical interpretability | ❌ Not yet |
| 5 | Uncertainty quantification | Per-prediction confidence intervals + referral flag | ❌ Not yet |
| 6 | Age-stratified analysis | Reveals performance in the clinically hardest subgroup | ❌ Not yet |

---

## 4. Paper Structure

**Title:** *Smartphone-Based Hyperopia Detection Using Adaptive Font Testing, Response-Time Latency, and Explainable Supervised Machine Learning*

| Section | Content |
|---|---|
| Abstract | Problem, 4 contributions, 3 key results, conclusion (~250 words) |
| 1. Introduction | Why distance-VA fails hyperopia; gap in presbyopia disambiguation; 4 contributions |
| 2. Background | AdaptiFont; Easee/EyeNetra; Hofstetter; SHAP in clinical ML; GAN augmentation |
| 3. Methodology | Features + latency slope; presbyopia disambiguation; CTGAN; models; SHAP; uncertainty |
| 4. Results | Tables 1–7 + Figures 1–7 |
| 5. Discussion | Latency slope as biomarker; age-stratified performance; uncertainty referral; limitations |
| 6. Conclusion | One paragraph |
| References | 12–16 citations |

---

## 5. Results Tables (Fill After Running Code)

### Table 1: Regression Performance

| Model | MAE (D) | R² | Notes |
|---|---|---|---|
| Linear Regression | — | — | Baseline |
| Random Forest | — | — | + 5-fold CV MAE: — ± — |
| Neural Network | — | — | Huber loss, early stopping |
| Clinical benchmark (Wisse 2019) | 0.13 ± 1.22 | — | Reference |

### Table 2: Classification Performance

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | — | — | — | — |
| XGBoost (best) | 91.4% | — | — | — |

### Table 3: SHAP Feature Ranking

| Feature | Mean |SHAP| (D) | Interpretation |
|---|---|---|
| latency_slope | — | Temporal strain signal |
| accuracy_gap | — | Classic near-far differential |
| age_weighted_gap | — | Age-corrected version |
| near_accuracy | — | Direct near performance |
| near_min_font | — | Minimum readable size |
| acc_reserve_ratio | — | Remaining accommodation |
| age | — | Presbyopia risk factor |
| cs_factor | — | Contrast sensitivity |
| A_max | — | Max accommodation |

### Table 4: Presbyopia Disambiguation

| True Label | NORMAL | HYPEROPIA | PRESBYOPIA | HYPEROPIA_PRESBYOPIA |
|---|---|---|---|---|
| Normal | — | — | — | — |
| Hyperopia | — | — | — | — |
| Presbyopia | — | — | — | — |

### Table 5: Uncertainty Quantification

| Metric | Value |
|---|---|
| Mean 90% interval width (D) | — |
| 90% interval empirical coverage | — |
| High-uncertainty referral rate | — |
| MAE (high confidence only) | — |
| MAE (low confidence / refer) | — |

### Table 6: Age-Stratified MAE

| Age Band | N | MAE (D) | R² |
|---|---|---|---|
| Young 15–39 | — | — | — |
| Mid-age 40–54 | — | — | — |
| Older 55–70 | — | — | — |

### Table 7: On-Device Performance (TFLite)

| Metric | Value |
|---|---|
| Model size (KB) | — |
| Mean inference latency (ms) | — |
| 95th percentile latency (ms) | — |
| Target threshold | < 50 ms |

---

## 6. References

1. Hofstetter, H.W. (1950). A useful age-amplitude formula. *Optom World*, 38, 42–45.
2. Wisse, R.P.L. et al. (2019). Validation of a smartphone-based refraction tool. *JAMA Ophthalmol*.
3. Tousignant, B. et al. (2020). EyeNetra smartphone refraction. *Clin Exp Optom*.
4. ISO 8596:2017. Ophthalmic optics — Visual acuity testing.
5. Williams, C. et al. (2013). Visual acuity measures do not reliably detect childhood refractive error. *PLOS ONE*.
6. Mavi, S. et al. (2024). Hyperopia: a practical introduction. *PMC11141126*.
7. Kaliugavaradhan, A. & Ramamurthy, D. (2023). Accommodative facility and response time. *Biomed. Opt. Express*.
8. Lundberg, S.M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
9. Chen, J.-W. et al. (2024). SHAP and machine learning for myopic treatment. *Medicina*, 61(1):16.
10. Xu, L. et al. (2019). Modeling tabular data using Conditional GAN. *NeurIPS*.
11. PMC11655107 (2025). Synthetic data generation via GANs in healthcare: systematic review.
12. Owsley, C. et al. (1983). Contrast sensitivity throughout adulthood. *Vision Res*.
13. Abramov, I. et al. (2012). Sex and vision II: colour appearance of monochromatic lights. *Biol. Sex. Differ*.
14. Alnahedh, T. et al. (2024). ML and AI in diagnosis of refractive errors. *PMC11071623*.

---

## 7. Execution Checklist

- [ ] Implement NPA push-up test (Test 2) + `npa_cm` column
- [ ] Implement `blur_on_error_rate` feature
- [ ] Switch to 3-class labeling (myopia/normal/hyperopia)
- [ ] Collect hyperopia participants (≥20 with sphere ≥ +0.50D)
- [ ] Add SHAP explainability to `train_models.py`
- [ ] Add uncertainty quantification to `train_models.py`
- [ ] Add age-stratified subgroup analysis
- [ ] Convert best model to TFLite + benchmark latency
- [ ] Fill Tables 1–7 from console output
- [ ] Write paper Sections 3 (Methodology) and 4 (Results)
- [ ] Write Sections 1, 2, 5, 6, Abstract
- [ ] Proofread figure captions and table labels
- [ ] Push final code to GitHub

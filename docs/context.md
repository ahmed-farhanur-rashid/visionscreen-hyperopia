# Project Context — VisionScreen Hyperopia ML Pipeline

This document captures design decisions, technical architecture, and current state. Read this before making changes.

---

## What This Project Does

A machine learning pipeline that estimates eye refractive error (myopia/hyperopia) from smartphone font test data. Participants read letters at near distance (~33 cm) while the system records accuracy and response times across font sizes.

**Dataset:** 291 real participant rows, 2 classes (myopia/normal). No hyperopia data available yet.

---

## Key Design Decisions

### 1. Near-range dual-feature protocol (alt_plan.md)
- Far-distance tests (3–5 m) are impractical on a phone
- Two complementary near-range tests replace it:
  - **Near acuity + RT + blur** — sensitive to hyperopia
  - **NPA push-up** — sensitive to myopia
- Test distance: 33 cm (not 40 cm — see config.py)
- Both normalized against age via Hofstetter's `A_max = 25 - 0.4 × age`

### 2. Train-on-real vs combined mode (config.py)
- `train_on_real = True` — trains and tests on real data only (91.5% accuracy)
- `combine_real_and_synthetic = False` — when True, trains on CTGAN synthetic, tests on real (91.4% accuracy)
- CTGAN synthetic data (930 rows) is generated from physics-based simulation

### 3. Domain alignment is critical
- Synthetic and real data have different distributions (e.g., `far_latency_slope` reverses sign)
- Per-feature moment matching (matching mean/std of train to real) is the most effective fix
- Feature selection drops `far_latency_slope` and `near_min_font` — worst domain-shifted features

### 4. Ultra-tuned XGBoost over ensemble methods
- Conservative hyperparameters (max_depth=3, lr=0.01) generalize better across domains
- Ensembles (RF, stacking) overfit to synthetic patterns
- Isotonic calibration handles non-linear miscalibration from domain shift
- Threshold 0.575 compensates for class imbalance (68:32 myopia:normal)

### 5. Best model configuration
- **Model:** Calibrated XGBoost (isotonic calibration)
- **Preprocessing:** Domain alignment → StandardScaler
- **Features:** 9 of 11 (drops `far_latency_slope`, `near_min_font`)
- **Threshold:** 0.575 (default 0.5)
- **Accuracy:** 91.4% combined, 91.5% real-only

---

## Architecture

### Core Pipeline
```
config/config.yaml          → Pipeline mode flags
src/config.py               → Central constants (features, distances, flags)
src/load_real_data.py       → Real participant CSV ingestion + feature engineering
src/ctgan_generator.py      → CTGAN synthetic data generation
src/feature_engineering.py  → latency_slope, acc_reserve_ratio computation
src/preprocess.py           → Real-only and combined modes
src/train_models.py         → Training + evaluation + best model section
src/visualise_results.py    → 10 figure types
src/presbyopia_disambiguator.py → Myopia/hyperopia/presbyopia classification
```

### Model Files
- `models/best_xgb_calibrated.pkl` — Calibrated XGBoost (91.4%)
- `models/best_xgb_meta.pkl` — Threshold, feature indices, scaler
- `models/xgboost_regressor.pkl` — Sphere value regressor
- `models/xgboost_classifier.pkl` — Standard classifier

---

## Current State (as of 2026-08-01)

### Implemented
- [x] Full pipeline: config → load → generate → preprocess → train → evaluate → visualise
- [x] Real-only mode (91.5% accuracy)
- [x] Combined mode with domain alignment (91.4% accuracy)
- [x] Best model: calibrated XGBoost + DA + feature selection + threshold
- [x] 10 visualisation figures
- [x] All improvements ported to git-tracked repo

### Not Yet Done
See `future_plan.md` for full specs and checklist. Key items:
- [ ] Collect hyperopia data (currently only myopia/normal)
- [ ] NPA push-up test implementation
- [ ] SHAP explainability, uncertainty quantification, age-stratified analysis
- [ ] TFLite conversion for on-device inference
- [ ] 3-class classification (myopia/normal/hyperopia)

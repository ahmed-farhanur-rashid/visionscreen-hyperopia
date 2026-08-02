# Changelog

## [2026-08-02] feat: 3-class classification, dual-distance protocol, XGBoost models

### What changed

**Classification overhaul — 3-class labels:**
- Binary (hyperopia vs normal) replaced with 3-class: **myopia**, **normal**, **hyperopia**
- `LabelEncoder` fit on full dataset, saved to `models/label_encoder.pkl` for inference
- `preprocess.py` now returns `label_encoder_classes` in splits dict
- RF/XGBoost classifiers use `class_weight='balanced'` and report 3-class metrics
- Confusion matrices now show all 3 classes

**Dual-distance protocol:**
- `load_real_data.py` now computes both **near** and **far** latency slopes from `near_rt_*` / `far_rt_*` columns
- Falls back to unprefixed `rt_size_*` columns if prefixed format absent
- Outlier clipping: ±3σ from median on both latency slope features
- `presbyopia_disambiguator.py` extended with myopia detection (poor far + good near), `MIXED_REFER` label, and dual-distance decision tree

**XGBoost models:**
- `train_models.py` adds XGBoost regressor and classifier (`xgboost` dependency)
- CV adapts to mode: `real_only` → 5-fold stratified CV, `combined` → LOO-CV, `synthetic_only` → 5-fold

**Best model pipeline (ultra-tuned XGBoost):**
- Feature selection: drops `far_latency_slope` and `near_min_font` (worst domain-shifted features)
- Per-feature moment matching domain alignment (test → train distribution)
- CalibratedClassifierCV with isotonic regression (5-fold)
- Optimal threshold search over [0.3, 0.7] for best accuracy
- Saves `models/best_xgb_calibrated.pkl` + `models/best_xgb_meta.pkl`

**Preprocessing:**
- New `TRAIN_ON_REAL` mode (set in `config.yaml`): train and test on real data only with stratified 80/20 split
- Falls back to combined/synthetic-only when `TRAIN_ON_REAL=False`

**Visualisation:**
- Added XGBoost predicted-vs-actual scatter and confusion matrix figures
- Model comparison bar chart updated for 5 models (LR, RF, NN, XGBoost, Wisse 2019)

**Config:**
- `train_on_real: true` added to `config.yaml`
- `use_real_for_ctgan: true` (was false)
- Config comments removed (YAML simplified)

**Data pipeline:**
- CTGAN generator and data generator refactored for near-only protocol
- `src/build_real_dataset.py` added (new script)

### Files changed

`src/train_models.py`, `src/preprocess.py`, `src/load_real_data.py`, `src/presbyopia_disambiguator.py`, `src/visualise_results.py`, `src/config.py`, `src/data_generator.py`, `src/ctgan_generator.py`, `src/feature_engineering.py`, `config/config.yaml`, `.gitignore`, `requirements.txt`

---

## [2026-06-01] Fix: TFLite conversion — concrete function approach

### What went wrong (full history)

Three consecutive attempts to convert the Keras model to TFLite all failed:

**Attempt 1:** Direct `from_keras_model()` with Keras 3.x (default)
```
loc(fused["ReadVariableOp:"]): error: missing attribute 'value'
LLVM ERROR: Failed to infer result type(s).
Aborted (core dumped)
```

**Attempt 2:** `TF_USE_LEGACY_KERAS=1` to load via tf-keras (Keras 2.x)
```
WARNING: ... you do not have the tf_keras package installed
ImportError: Keras cannot be imported.
```

**Attempt 3:** Installed `tf-keras==2.16.0`, tried loading `.h5` file via tf-keras
```
TypeError: Unrecognized keyword arguments: ['batch_shape', 'optional']
```

### Root cause

TF 2.16.1 has a **bidirectional incompatibility** between Keras 2.x and 3.x:

| Path | Failure |
|---|---|
| Keras 3.x → TFLite `from_keras_model()` | MLIR crash: `ReadVariableOp` missing `.value` attribute |
| Keras 3.x `.keras` → tf-keras `load_model()` | Deserialization crash: `batch_shape`, `optional` unrecognized |
| Keras 3.x `.h5` → tf-keras `load_model()` | Same deserialization crash (Keras 3.x writes its own schema into HDF5) |

Keras 3.x changed both its variable storage format (breaking MLIR TFLite converter) and its serialization schema (breaking Keras 2.x deserialization). No file format bridges this gap.

### What changed

**File:** `src/convert_tflite.py` — rewritten conversion pipeline

1. Load `.keras` model with **Keras 3.x** (native `import keras`, unaffected by env var)
2. Extract all weights as **numpy arrays** (`w.numpy()` on each tensor) — format-agnostic
3. Rebuild identical architecture in **tf-keras** (Keras 2.x, via `TF_USE_LEGACY_KERAS=1`)
4. Load numpy weights via `model.set_weights(weights)` — no serialization involved
5. Convert using **`from_concrete_functions()`** instead of `from_keras_model()` — traces a raw TF function, bypassing Keras serialization entirely

**File:** `src/train_models.py` — removed `.h5` save (no longer needed)

**File:** `requirements.txt` — added `tf-keras==2.16.0`

### Why concrete function conversion works

`from_concrete_functions()` traces the model's forward pass as a concrete TF function with fixed input signatures. This produces a clean TF graph without Keras-specific variable ops. The MLIR converter then processes standard TF ops (`MatMul`, `BiasAdd`, `Relu`, `Dropout`) which it handles correctly. The Keras 3.x `ReadVariableOp` issue never appears because the graph is constructed at the TF level, not the Keras level.

### Verification

1. `python src/train_models.py` — NN trains, saves `models/nn_hyperopia.keras`
2. `python src/convert_tflite.py` — conversion succeeds, produces `models/hyperopia_model.tflite`
3. Benchmark outputs model size, mean latency, and 95th percentile latency for Table 7

---

## [2026-06-01] Fix: TFLite benchmark — scaled input + microsecond precision

### What went wrong

Two issues with the TFLite benchmark output:

1. **TFLite output was `123.66 D`** (should be 0–5 D). The test input used raw feature values (e.g., `near_accuracy=0.38`, `age=35`) but the model was trained on StandardScaler'd data. Unscaled input produces meaningless predictions.

2. **Latency showed `0.00 ms`** for all metrics. The quantized model (14.5 KB, 0.023M ops) completes inference in ~10 μs. Formatting with `:.2f` ms rounds sub-millisecond values to zero.

### What changed

**File:** `src/convert_tflite.py`, benchmark section

1. Added `import joblib` and loaded `models/scaler.pkl` (the StandardScaler fit during training)
2. Test input is now scaled: `scaler.transform(test_input_raw).astype(np.float32)`
3. Increased warm-up from 5 to 50 iterations, benchmark from 100 to 1000 iterations for stable timing
4. Latency now reported in **microseconds** (μs) instead of milliseconds (ms)
5. Target threshold displayed as `< 50,000 μs (50 ms)` for clarity

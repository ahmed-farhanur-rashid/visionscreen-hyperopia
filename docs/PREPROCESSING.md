# Preprocessing Pipeline — VisionScreen Pro

## Overview

This document details the step-by-step preprocessing pipeline for converting raw participant eye-tracking data into a machine-learning-ready dataset. The pipeline processes data from individual CSV files collected via the VisionScreen screening tool and combines them with clinical metadata from a separate label spreadsheet.

---

## Step 1: Data Collection

### Sources
- **Individual CSV files** (`data/raw/real_participant/{myopia,Normal,Hyperopia}/*.csv`): One CSV per eye per participant. Contains near (40 cm) and far (80 cm) visual acuity measurements including accuracy, response times per font size, and blur responses.
- **Label spreadsheet** (`data/raw/label.xlsx`): Clinical metadata collected during the screening session — participant ID, age, gender, sphere OD (right eye), sphere OS (left eye).

### File Naming Convention
After the renaming step (see `rename_datasets.ps1`), all files follow:
```
p(patient_number)_[left/right]_[mayo/normal/hype].csv
```
- `patient_number`: Integer identifier from the data collection form
- `left` / `right`: Eye tested
- `mayo` = myopia, `normal` = normal, `hype` = hyperopia (from folder)

### CSV Columns (45 total)
| Column Group | Columns | Description |
|-------------|---------|-------------|
| Demographics | `participant_id, age, gender, sphere_od, sphere_os` | **Empty in CSVs** — filled from label.xlsx |
| Test Config | `distance_order, letter_set_near, letter_set_far, notes` | Test protocol metadata |
| Near Accuracy | `near_accuracy` | Proportion correct at 40 cm (0.0–1.0) |
| Near RT | `near_response_time_ms` | Mean response time at near (ms) |
| Near Font | `near_min_font_mm` | Smallest font readable at near |
| Near Per-Size RT | `near_rt_8mm, near_rt_5mm, near_rt_3mm, near_rt_2mm, near_rt_1pt5mm` | RT per font size |
| Near Correct | `near_correct_8mm, ..., near_correct_1pt5mm` | Binary correct/incorrect per size |
| Near Blur | `near_blur_8mm, ..., near_blur_1pt5mm` | Binary blur reported per size |
| Far Accuracy | `far_accuracy` | Proportion correct at 80 cm (0.0–1.0) |
| Far RT | `far_response_time_ms` | Mean response time at far (ms) |
| Far Font | `far_min_font_mm` | Smallest font readable at far |
| Far Per-Size RT | `far_rt_16mm, far_rt_10mm, far_rt_6mm, far_rt_4mm, far_rt_3mm` | RT per font size |
| Far Correct | `far_correct_16mm, ..., far_correct_3mm` | Binary correct/incorrect per size |
| Far Blur | `far_blur_16mm, ..., far_blur_3mm` | Binary blur reported per size |

---

## Step 2: Build Combined Dataset (`src/build_real_dataset.py`)

### What It Does
1. **Parses `label.xlsx`** to extract participant demographics (age, gender, sphere values).
2. **Iterates all CSVs** in `real_participant/{myopia,Normal,Hyperopia}/`.
3. **Fills empty demographics** from the label lookup table.
4. **Outputs** `data/raw/real_participants.csv` — one row per eye per participant.

### Label Cleaning Rules
| Raw Value | Cleaned Value | Rule |
|-----------|--------------|------|
| `"Normal"`, `"normal"`, `"Normal "` | `0.0 D` | Normal vision = zero diopters |
| `"–2.15"` (EN DASH) | `-2.15` | Replace Unicode dashes with ASCII minus |
| `"–1.75"` | `-1.75` | Same encoding fix |
| Numeric (e.g., `-2.75`) | `float` | Direct conversion |
| `NaN` | `NaN` | Missing — row skipped |

### Sphere Target Selection
- **Right eye files** (`_right_`): Use `sphere_od` (primary), fallback to `sphere_os`.
- **Left eye files** (`_left_`): Use `sphere_os` (primary), fallback to `sphere_od`.
- If both are NaN → row is skipped.

### Dataset Statistics (after build)
| Metric | Value |
|--------|-------|
| Total rows | 163 |
| Unique participants | 82 |
| Myopia rows | 83 (sphere ≤ -0.50 D) |
| Normal rows | 80 (-0.25 < sphere < +0.25 D) |
| Hyperopia rows | 0 (none collected) |
| Age range | 19–28 years |
| Sphere range | -7.00 to 0.00 D |
| Gender split | 113 Male / 50 Female |

---

## Step 3: Feature Engineering (`src/load_real_data.py`)

### Column Normalization
| Original | Normalized |
|----------|-----------|
| `near_response_time_ms` | `near_response_time` |
| `near_min_font_mm` | `near_min_font` |
| `far_response_time_ms` | `far_response_time` |
| `far_min_font_mm` | `far_min_font` |

### Row Filtering
Drops rows with missing required fields:
- `sphere` (target)
- `near_accuracy`
- `near_response_time`
- `near_min_font`
- `age`

Result: 158 rows retained (5 dropped due to missing `near_min_font`).

### Label Assignment
Based on clinical sphere value (rounded to 0.25 D):
| Condition | Threshold |
|-----------|-----------|
| Myopia | sphere ≤ -0.50 D |
| Normal | -0.25 < sphere < +0.50 D |
| Hyperopia | sphere ≥ +0.50 D |

### Derived Features Computed

#### `latency_slope` (Near-side Temporal Biomarker)
- **Source**: `near_rt_8mm, near_rt_5mm, near_rt_3mm, near_rt_2mm, near_rt_1pt5mm`
- **Method**: Linear regression of response time vs. font size. Slope is negated so positive = hyperopia signal (strains to accommodate at near).
- **Interpretation**: Higher values indicate greater near-accommodation difficulty.

#### `far_latency_slope` (Far-side Temporal Biomarker)
- **Source**: `far_rt_16mm, far_rt_10mm, far_rt_6mm, far_rt_4mm, far_rt_3mm`
- **Method**: Same as near-side, but for far-distance test. Positive = myopia signal (strains to focus at far).
- **Interpretation**: Higher values indicate greater far-accommodation difficulty.

#### `A_max` (Maximum Accommodation)
- **Formula**: `max(0, 25 - 0.4 × age)`
- **Interpretation**: Hofstetter's formula for age-dependent maximum accommodation amplitude (diopters).

#### `cs_factor` (Contrast Sensitivity Factor)
- **Formula**: `max(0.60, 1.0 - 0.006 × max(0, age - 20))`
- **Interpretation**: Age-dependent contrast sensitivity decline factor (Owsley 1983).

#### `acc_reserve_ratio` (Accommodation Reserve)
- **Formula**: `A_max / 2.50`
- **Interpretation**: Ratio of maximum accommodation to the 2.50 D required at 40 cm. Values < 1.0 indicate insufficient accommodation for near tasks.

### Missing Value Handling
- `latency_slope`: Missing values filled with per-label median, then global median.
- `far_latency_slope`: Same imputation strategy.

---

## Step 4: Preprocessing (`src/preprocess.py`)

### Mode Selection
The pipeline supports two modes controlled by `config/config.yaml`:

| Mode | `combine_real_and_synthetic` | Behavior |
|------|------------------------------|----------|
| Synthetic-only | `false` | 80/20 stratified split on synthetic data |
| Combined | `true` | Synthetic → train, Real → test |

### Combined Mode (Current)
1. **Load synthetic data**: `data/hyperopia_dataset_ctgan.csv` (500 rows, generated by CTGAN).
2. **Load real data**: `data/real_participants_processed.csv` (158 rows).
3. **Drop NaN** in required columns (FEATURE_COLS + sphere + label).
4. **Split**: Synthetic = train, Real = test (no random mixing).
5. **Fit StandardScaler** on training data, transform both splits.
6. **Save**: `models/scaler.pkl`, `models/label_encoder.pkl`, `data/preprocessed_splits.pkl`.

### Feature Columns (12 total)
| # | Feature | Source | Description |
|---|---------|--------|-------------|
| 1 | `near_min_font` | CSV | Smallest font readable at near |
| 2 | `near_accuracy` | CSV | Proportion correct at near |
| 3 | `near_response_time` | CSV | Mean RT at near (ms) |
| 4 | `latency_slope` | Computed | Near-side temporal biomarker |
| 5 | `far_min_font` | CSV | Smallest font readable at far |
| 6 | `far_accuracy` | CSV | Proportion correct at far |
| 7 | `far_response_time` | CSV | Mean RT at far (ms) |
| 8 | `far_latency_slope` | Computed | Far-side temporal biomarker |
| 9 | `acc_reserve_ratio` | Computed | Accommodation reserve ratio |
| 10 | `age` | label.xlsx | Participant age |
| 11 | `cs_factor` | Computed | Contrast sensitivity factor |
| 12 | `A_max` | Computed | Maximum accommodation |

### StandardScaler
- Fit on training data (synthetic).
- Applied to both training and test data.
- Ensures all features have mean=0, std=1.

### Label Encoding
- 3 classes: `myopia` (0), `normal` (1), `hyperopia` (2).
- LabelEncoder fit on combined labels (train + test).

---

## Step 5: CTGAN Synthetic Data Generation (`src/ctgan_generator.py`)

### Phase 2 (Current — Real Data Available)
When `use_real_for_ctgan: true` in config:
1. Loads `data/real_participants_processed.csv` (158 rows).
2. Trains CTGAN on the 12 base features + label + gender.
3. Samples `max(500, 158 × 6) = 948` synthetic rows.
4. Applies post-hoc physics clips (accuracy 0.05–1.0, RT 100–4000 ms, etc.).
5. Re-computes engineered features (latency_slope, far_latency_slope, acc_reserve_ratio).
6. Saves to `data/hyperopia_dataset_ctgan.csv`.

### CTGAN Configuration
| Parameter | Value |
|-----------|-------|
| Epochs | 300 |
| Batch size | 50 |
| Discrete columns | `label`, `gender` |
| Base columns | `age, gender, A_max, cs_factor, near_min_font, near_accuracy, near_response_time, far_min_font, far_accuracy, far_response_time, sphere, label` |

### Engineered Features Excluded from CTGAN
The following features are **NOT** included in CTGAN training because they are derivatives:
- `latency_slope`
- `far_latency_slope`
- `acc_reserve_ratio`
- `disambig_label`, `structural_sphere`, `presbyopic_add`, `disambig_confidence`

These are re-computed after CTGAN sampling via `engineer_all_features()`.

---

## Step 6: Data Split Summary

### Final Train/Test Split
| Split | Source | Rows | Purpose |
|-------|--------|------|---------|
| Train | CTGAN synthetic | ~948 | Model training |
| Test | Real participants | 158 (after filtering) | Model evaluation |

### Class Distribution
| Class | Train (Synthetic) | Test (Real) |
|-------|-------------------|-------------|
| Myopia | ~30% | 78 |
| Normal | ~40% | 80 |
| Hyperopia | ~30% | 0 |

---

## Pipeline Execution Order

```bash
# Step 1: Rename CSVs to standardized format
powershell -ExecutionPolicy Bypass -File data/raw/rename_datasets.ps1

# Step 2: Build combined dataset (label.xlsx + CSVs → real_participants.csv)
python src/build_real_dataset.py

# Step 3: Process real data (compute features, assign labels)
python src/load_real_data.py

# Step 4: Generate CTGAN synthetic data
python src/ctgan_generator.py

# Step 5: Preprocess (StandardScaler, train/test split)
python src/preprocess.py

# Step 6: Train models
python src/train_models.py

# Step 7: Generate visualizations
python src/visualise_results.py
```

---

## Data Flow Diagram

```
data/raw/label.xlsx ──────────┐
                               ▼
data/raw/real_participant/  ┌──────────────────┐
  ├── myopia/*.csv  ──────► │ build_real_      │
  ├── Normal/*.csv  ──────► │ dataset.py       │
  └── Hyperopia/*.csv ────► │                  │
                             │ Output:          │
                             │ real_participants│
                             │ .csv             │
                             └────────┬─────────┘
                                      │
                                      ▼
                             ┌──────────────────┐
                             │ load_real_data.py │
                             │ • rename columns  │
                             │ • compute slopes  │
                             │ • feature eng.    │
                             │ • label assign    │
                             └────────┬─────────┘
                                      │
                                      ▼
                             data/real_participants_processed.csv
                                      │
                    ┌─────────────────┴─────────────────┐
                    │                                    │
                    ▼                                    ▼
           ┌──────────────────┐              ┌──────────────────┐
           │ ctgan_generator  │              │   preprocess.py  │
           │ (Phase 2: real)  │              │ (combined mode)  │
           └────────┬─────────┘              └────────┬─────────┘
                    │                                    │
                    ▼                                    ▼
          data/hyperopia_                         data/preprocessed_
          dataset_ctgan.csv                       splits.pkl
                    │                                    │
                    └──────────────┬─────────────────────┘
                                   │
                                   ▼
                          ┌──────────────────┐
                          │  train_models.py  │
                          │  • LR, RF, NN    │
                          │  • SHAP, CV      │
                          │  • Uncertainty   │
                          └────────┬─────────┘
                                   │
                    ┌──────────────┼──────────────┐
                    ▼              ▼              ▼
              results/*.csv   models/*.pkl   figures/*.png
```

---

## Known Issues & Edge Cases

| Issue | Resolution |
|-------|-----------|
| p(20), p(25) have EN DASH (`–`) in sphere values | Fixed: replace U+2013 with ASCII minus |
| p(34) missing left/right in original filename | Renamed to `p(34)_left_mayo.csv` (guessed left) |
| p(36) in myopia folder says "normal" | Renamed as `p(36)_left_mayo.csv` (trust folder) |
| p(43) labeled "Hyperopia" but sphere is -0.75 | Trust sphere value → classified as myopia |
| Duplicate files (p(38), p(43), p(44)) | Suffix `_1` added to second file |
| 5 rows missing `near_min_font` | Dropped in load_real_data.py |
| No hyperopia data collected | Hyperopia class absent from real test set |

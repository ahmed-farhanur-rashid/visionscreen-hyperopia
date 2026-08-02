# VisionScreen Pro — Hyperopia Component

Automated refractive error screening using consumer-grade cameras. Classifies participants as **myopic**, **normal**, or **hyperopic** and estimates spherical equivalent (D) from near (40 cm) and far (80 cm) visual acuity measurements.

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install --upgrade pip
pip install -r requirements.txt
```

## Pipeline

Run scripts from the project root in order. Edit `config/config.yaml` between runs to switch modes.

### 1. Data generation

```bash
python src/data_generator.py      # Physics-based synthetic dataset (N=500)
python src/ctgan_generator.py     # CTGAN augmentation
```

### 2. Real participant data (when available)

```bash
python src/build_real_dataset.py          # Combine individual CSVs + label.xlsx
python src/load_real_data.py              # Process raw CSV → engineered features
```

Expects `data/raw/real_participants.csv`. See `src/load_real_data.py` docstring for CSV column spec.

### 3. Preprocessing

```bash
python src/preprocess.py
```

Produces `data/preprocessed_splits.pkl` and `models/scaler.pkl`. Three modes controlled by `config/config.yaml`:

| `train_on_real` | `combine_real_and_synthetic` | Mode | Description |
|---|---|---|---|
| `true` | — | `real_only` | Train + test on real data (80/20 stratified) |
| `false` | `true` | `combined` | Train on synthetic, test on real |
| `false` | `false` | `synthetic_only` | Train + test on synthetic data |

### 4. Model training

```bash
python src/train_models.py
```

Trains: Linear Regression, Random Forest (regressor + classifier), XGBoost (regressor + classifier), Neural Network, and calibrated ultra-tuned XGBoost. Outputs to `models/` and `results/`.

### 5. Visualisation

```bash
python src/visualise_results.py
```

Generates all figures in `figures/`.

### 6. TFLite conversion (optional)

```bash
python src/convert_tflite.py
```

INT8 quantised model for Android deployment. Target: < 50 ms inference.

### 7. Sensitivity analysis (optional)

```bash
python src/sensitivity_analysis.py
```

Tests heuristic constants across parameter ranges. Output: `results/sensitivity_analysis.csv`.

## Configuration

Edit `config/config.yaml`:

```yaml
train_on_real: true              # train/test on real data only
combine_real_and_synthetic: true # train synthetic, test real (when train_on_real=false)
use_real_for_ctgan: true         # use real data as CTGAN seed
seed_n: 80                       # physics-based seed rows
target_n: 500                    # final synthetic dataset size
ctgan_epochs: 300
ctgan_batch: 50
random_state: 42
uncertainty_referral_threshold: 1.5  # D — refer if 90% interval exceeds this
```

## Project structure

```
├── config/config.yaml          # Pipeline variables (edit between runs)
├── data/
│   ├── raw/                    # Raw participant CSVs
│   ├── data_collector.html     # Data collection form (dual-distance)
│   └── (generated datasets)
├── src/
│   ├── config.py               # Constants + YAML loader
│   ├── data_generator.py       # Physics-based synthetic data
│   ├── ctgan_generator.py      # CTGAN augmentation
│   ├── build_real_dataset.py   # Combine raw CSVs
│   ├── load_real_data.py       # Process real data → features
│   ├── feature_engineering.py  # Feature computation
│   ├── presbyopia_disambiguator.py  # Myopia/hyperopia/presbyopia disambiguation
│   ├── preprocess.py           # Train/test split + scaling
│   ├── train_models.py         # All model training
│   ├── visualise_results.py    # Figure generation
│   ├── convert_tflite.py       # TFLite conversion + benchmark
│   └── sensitivity_analysis.py # Heuristic parameter sweep
├── models/                     # Trained model artifacts (git-ignored)
├── results/                    # CSVs with metrics
├── figures/                    # Publication figures (dpi=300)
└── requirements.txt
```

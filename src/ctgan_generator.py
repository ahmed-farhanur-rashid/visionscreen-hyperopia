"""
VisionScreen Pro — CTGAN Synthetic Data Generator
[NOVEL] Contribution 3: Uses CTGAN to learn the joint feature distribution,
breaking the circularity of pure NumPy simulation.

Key fix (plan.md Fix #4):
  Do NOT include engineered features (latency_slope, far_latency_slope,
  acc_reserve_ratio, disambig_*) in the CTGAN training seed. These are
  derivatives — including them corrupts the generative model. They are
  re-computed after sampling via engineer_all_features().

Phase 1 (current — no real data):
  Bootstrap with a small physics-based seed, then use CTGAN to expand to N=500.

Phase 2 (when real data is available):
  Detects data/raw/real_participants_processed.csv and trains CTGAN on real data.

Dual-distance protocol: near (40 cm) and far (80 cm) base features included.

⚠ LABEL LEAKAGE WARNING (known limitation — do not fix without full pipeline revalidation):
  far_latency_slope and latency_slope are computed POST-HOC from sphere via:
    far_latency_slope = abs(sphere) * 15.0 + age_penalty + noise  (feature_engineering.py:94)
    latency_slope     = sphere * 12.0 + age_penalty + noise       (feature_engineering.py:62)
  This means these features contain direct information about the regression target
  (sphere). If synthetic data is used for training, the model learns this deterministic
  mapping and achieves artificially low MAE on synthetic test sets, but fails on real
  data where the slopes are computed from actual RT measurements. This is the root cause
  of the negative R2 on real test data. Do NOT retrain on synthetic data without first
  fixing the compute_*_synthetic() functions to derive slopes from other base features.
"""

import sys
import os
import numpy as np
import pandas as pd
from ctgan import CTGAN

# Ensure src/ is on the path for sibling imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SEED_N, TARGET_N, CTGAN_EPOCHS, CTGAN_BATCH, RANDOM_STATE,
    REAL_DATA_PROCESSED_PATH, USE_REAL_FOR_CTGAN,
)
from feature_engineering import engineer_all_features
from presbyopia_disambiguator import disambiguate

DISCRETE_COLS = ['label', 'gender']

# Dual-distance protocol: near + far base features (NOT engineered features)
BASE_COLS = [
    'age', 'gender', 'A_max', 'cs_factor',
    'near_min_font', 'near_accuracy', 'near_response_time',
    'far_min_font', 'far_accuracy', 'far_response_time',
    'sphere', 'label',
]


def generate_seed(n: int = SEED_N) -> pd.DataFrame:
    """
    Generate a small but physically valid seed dataset for CTGAN training.
    Uses the same physics rules as data_generator.py but with fewer rows.
    3-class: myopia (30%), hyperopia (30%), normal (40%).
    """
    rng = np.random.RandomState(0)

    ages = rng.randint(15, 71, size=n)
    genders = rng.randint(0, 2, size=n)
    labels = rng.choice(['myopia', 'hyperopia', 'normal'], size=n, p=[0.30, 0.30, 0.40])
    is_myopia = labels == 'myopia'
    is_hyp = labels == 'hyperopia'

    sphere = np.where(
        is_myopia,
        rng.uniform(-5.00, -0.50, n),
        np.where(
            is_hyp,
            rng.uniform(0.50, 5.00, n),
            rng.uniform(-0.25, 0.25, n),
        )
    )

    A_max = np.maximum(0, 25 - 0.4 * ages)

    # Near features
    near_acc = np.where(
        is_myopia, rng.uniform(0.70, 0.99, n),
        np.where(is_hyp, rng.uniform(0.20, 0.55, n), rng.uniform(0.70, 0.99, n))
    )
    near_rt = np.where(
        is_myopia, rng.uniform(400, 900, n),
        np.where(is_hyp, rng.uniform(800, 2500, n), rng.uniform(400, 900, n))
    )
    near_font = np.where(
        is_myopia,
        np.clip(10 + rng.normal(0, 1.0, n), 7, 15),
        np.clip(14 - np.abs(sphere) * 1.5 + rng.normal(0, 1.5, n), 7, 22)
    )

    # Far features
    far_acc = np.where(
        is_myopia, rng.uniform(0.15, 0.50, n),
        np.where(is_hyp, rng.uniform(0.75, 0.99, n), rng.uniform(0.70, 0.99, n))
    )
    far_rt = np.where(
        is_myopia, rng.uniform(800, 2500, n),
        np.where(is_hyp, rng.uniform(400, 900, n), rng.uniform(400, 900, n))
    )
    far_font = np.where(
        is_myopia,
        np.clip(14 + np.abs(sphere) * 1.5 + rng.normal(0, 1.5, n), 7, 22),
        np.clip(10 + rng.normal(0, 1.0, n), 7, 15)
    )

    cs_factor = np.maximum(0.60, 1.0 - 0.006 * np.maximum(0, ages - 20))

    return pd.DataFrame({
        'age': ages, 'gender': genders, 'A_max': A_max,
        'cs_factor': cs_factor,
        'near_min_font': near_font, 'near_accuracy': near_acc,
        'near_response_time': near_rt,
        'far_min_font': far_font, 'far_accuracy': far_acc,
        'far_response_time': far_rt,
        'sphere': sphere, 'label': labels,
    })


def train_and_sample(seed_df: pd.DataFrame,
                     target_n: int = TARGET_N) -> pd.DataFrame:
    """
    Train CTGAN on base columns and sample synthetic rows.
    Post-hoc physics clips are applied after sampling.
    """
    # Ensure only base columns are passed to CTGAN
    train_df = seed_df[BASE_COLS].copy()

    model = CTGAN(epochs=CTGAN_EPOCHS, batch_size=CTGAN_BATCH, verbose=True)
    model.fit(train_df, discrete_columns=DISCRETE_COLS)
    synthetic = model.sample(target_n)

    # Post-hoc physics constraints — near side
    synthetic['near_response_time'] = synthetic['near_response_time'].clip(100, 4000)
    synthetic['near_accuracy'] = synthetic['near_accuracy'].clip(0.05, 1.0)
    synthetic['near_min_font'] = synthetic['near_min_font'].clip(7, 22)
    # Post-hoc physics constraints — far side
    synthetic['far_response_time'] = synthetic['far_response_time'].clip(100, 4000)
    synthetic['far_accuracy'] = synthetic['far_accuracy'].clip(0.05, 1.0)
    synthetic['far_min_font'] = synthetic['far_min_font'].clip(7, 22)
    # Common
    synthetic['A_max'] = synthetic['A_max'].clip(0, 20)
    synthetic['age'] = synthetic['age'].clip(15, 70).astype(int)
    synthetic['gender'] = pd.to_numeric(synthetic['gender'], errors='coerce').fillna(0).clip(0, 1).round().astype(int)

    return synthetic


if __name__ == '__main__':
    print("=" * 60)
    print("CTGAN Synthetic Data Generation")
    print("=" * 60)

    real_exists = os.path.exists(REAL_DATA_PROCESSED_PATH)

    if USE_REAL_FOR_CTGAN and real_exists:
        print(f"\n[Phase 2] Real data found at {REAL_DATA_PROCESSED_PATH}")
        print("CTGAN will train on real participants.")
        raw_for_ctgan = pd.read_csv(REAL_DATA_PROCESSED_PATH)
        seed = raw_for_ctgan[BASE_COLS].copy()
        n_synth = max(TARGET_N, len(seed) * 6)
        print(f"Real rows for CTGAN training: {len(seed)}")
        seed = seed.dropna()
        print(f"After dropping NaN rows: {len(seed)}")
        n_synth = max(TARGET_N, len(seed) * 6)
        print(f"Synthetic rows to generate:   {n_synth}")
    else:
        if USE_REAL_FOR_CTGAN and not real_exists:
            print(f"\n[Phase 1] USE_REAL_FOR_CTGAN=True but {REAL_DATA_PROCESSED_PATH} "
                  f"not found. Run load_real_data.py first. Falling back to physics seed.")
        else:
            print("\n[Phase 1] USE_REAL_FOR_CTGAN=False. Using physics seed.")
        seed = generate_seed()
        n_synth = TARGET_N

    print(f"\nTraining CTGAN ({CTGAN_EPOCHS} epochs, batch={CTGAN_BATCH})...")
    synthetic = train_and_sample(seed, target_n=n_synth)
    print(f"\nCTGAN sampling complete: {len(synthetic)} rows")

    # Add engineered features (synthetic_mode=True)
    synthetic = engineer_all_features(synthetic, synthetic_mode=True)

    # Clip outliers in engineered slopes (±3σ from median)
    for col in ['latency_slope', 'far_latency_slope']:
        if col in synthetic.columns:
            median = synthetic[col].median()
            std = synthetic[col].std()
            if std > 0:
                lower = median - 3 * std
                upper = median + 3 * std
                n_clipped = ((synthetic[col] < lower) | (synthetic[col] > upper)).sum()
                synthetic[col] = synthetic[col].clip(lower, upper)
                if n_clipped > 0:
                    print(f"Clipped {n_clipped} outliers in {col} to [{lower:.1f}, {upper:.1f}]")

    # Disambiguation — dual-distance protocol with far_accuracy
    disambiguation = synthetic.apply(
        lambda r: disambiguate(r['age'], r['near_accuracy'], r['sphere'],
                               far_clarity=r['far_accuracy']),
        axis=1,
    )
    synthetic['disambig_label'] = [d['label'] for d in disambiguation]
    synthetic['structural_sphere'] = [d['structural_sphere'] for d in disambiguation]
    synthetic['presbyopic_add'] = [d['add_power'] for d in disambiguation]
    synthetic['disambig_confidence'] = [d['confidence'] for d in disambiguation]
    synthetic['source'] = 'synthetic'

    os.makedirs('data', exist_ok=True)
    synthetic.to_csv('data/hyperopia_dataset_ctgan.csv', index=False)

    print(f"\nCTGAN dataset saved: data/hyperopia_dataset_ctgan.csv")
    print(f"  Rows: {len(synthetic)}")
    print(f"  Columns ({len(synthetic.columns)}): {list(synthetic.columns)}")
    print(f"\nLabel distribution:")
    print(synthetic['label'].value_counts().to_string())
    print(f"\nSphere summary:")
    print(synthetic['sphere'].describe().to_string())

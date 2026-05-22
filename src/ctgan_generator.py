"""
VisionScreen Pro — CTGAN Synthetic Data Generator
[NOVEL] Contribution 3: Uses CTGAN to learn the joint feature distribution,
breaking the circularity of pure NumPy simulation.

Key fix (plan.md Fix #4):
  Do NOT include engineered features (latency_slope, acc_reserve_ratio,
  age_weighted_gap, disambig_*) in the CTGAN training seed. These are
  derivatives — including them corrupts the generative model. They are
  re-computed after sampling via engineer_all_features().

Phase 1 (current — no real data):
  Bootstrap with a small physics-based seed, then use CTGAN to expand to N=500.

Phase 2 (when real data is available):
  Replace generate_seed() with:
    real_df = pd.read_csv('data/raw/real_participants.csv')
    augmented = train_and_sample(real_df, target_n=max(500, len(real_df) * 6))
"""

import sys
import os
import numpy as np
import pandas as pd
from ctgan import CTGAN

# Ensure src/ is on the path for sibling imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (SEED_N, TARGET_N, CTGAN_EPOCHS, CTGAN_BATCH, RANDOM_STATE)
from feature_engineering import engineer_all_features
from presbyopia_disambiguator import disambiguate

DISCRETE_COLS = ['label', 'gender']

# Base columns only — NO engineered features (they are derivatives)
BASE_COLS = [
    'age', 'gender', 'A_max', 'cs_factor', 'near_min_font',
    'near_accuracy', 'far_accuracy', 'near_response_time',
    'accuracy_gap', 'sphere', 'label',
]


def generate_seed(n: int = SEED_N) -> pd.DataFrame:
    """
    Generate a small but physically valid seed dataset for CTGAN training.
    Uses the same physics rules as data_generator.py but with fewer rows.
    """
    rng = np.random.RandomState(0)

    ages = rng.randint(15, 71, size=n)
    genders = rng.randint(0, 2, size=n)
    labels = rng.choice(['hyperopia', 'normal'], size=n, p=[0.4, 0.6])
    is_hyp = labels == 'hyperopia'

    sphere = np.where(
        is_hyp,
        rng.uniform(0.50, 5.00, n),
        rng.uniform(-0.25, 0.25, n),
    )

    A_max = np.maximum(0, 25 - 0.4 * ages)

    near_acc = np.where(
        is_hyp, rng.uniform(0.20, 0.55, n), rng.uniform(0.70, 0.99, n)
    )
    far_acc = np.where(
        is_hyp, rng.uniform(0.75, 0.99, n), rng.uniform(0.70, 0.99, n)
    )
    near_rt = np.where(
        is_hyp, rng.uniform(800, 2500, n), rng.uniform(400, 900, n)
    )
    near_font = np.clip(
        14 - sphere * 1.5 + rng.normal(0, 1.5, n), 7, 22
    )
    cs_factor = np.maximum(0.60, 1.0 - 0.006 * np.maximum(0, ages - 20))
    acc_gap = far_acc - near_acc

    return pd.DataFrame({
        'age': ages, 'gender': genders, 'A_max': A_max,
        'cs_factor': cs_factor, 'near_min_font': near_font,
        'near_accuracy': near_acc, 'far_accuracy': far_acc,
        'near_response_time': near_rt, 'accuracy_gap': acc_gap,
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

    # Post-hoc physics constraints
    synthetic['near_response_time'] = synthetic['near_response_time'].clip(100, 4000)
    synthetic['near_accuracy'] = synthetic['near_accuracy'].clip(0.05, 1.0)
    synthetic['far_accuracy'] = synthetic['far_accuracy'].clip(0.05, 1.0)
    synthetic['near_min_font'] = synthetic['near_min_font'].clip(7, 22)
    synthetic['A_max'] = synthetic['A_max'].clip(0, 20)
    synthetic['age'] = synthetic['age'].clip(15, 70).astype(int)
    synthetic['gender'] = synthetic['gender'].clip(0, 1).round().astype(int)

    # Recompute accuracy_gap after clipping
    synthetic['accuracy_gap'] = synthetic['far_accuracy'] - synthetic['near_accuracy']

    return synthetic


if __name__ == '__main__':
    print("=" * 60)
    print("CTGAN Synthetic Data Generation")
    print("=" * 60)

    # Step 1: Generate physics seed
    seed = generate_seed()
    print(f"\nSeed dataset: {len(seed)} rows, {len(seed.columns)} columns")

    # Step 2: Train CTGAN and sample
    print(f"\nTraining CTGAN ({CTGAN_EPOCHS} epochs, batch={CTGAN_BATCH})...")
    synthetic = train_and_sample(seed)
    print(f"\nCTGAN sampling complete: {len(synthetic)} rows")

    # Step 3: Add engineered features (plan.md Fix #4)
    synthetic = engineer_all_features(synthetic)

    # Step 4: Add disambiguation labels
    disambiguation = synthetic.apply(
        lambda r: disambiguate(
            r['age'], r['near_accuracy'], r['far_accuracy'], r['sphere']
        ),
        axis=1,
    )
    synthetic['disambig_label'] = [d['label'] for d in disambiguation]
    synthetic['structural_sphere'] = [d['structural_sphere'] for d in disambiguation]
    synthetic['presbyopic_add'] = [d['add_power'] for d in disambiguation]
    synthetic['disambig_confidence'] = [d['confidence'] for d in disambiguation]

    # Step 5: Save
    os.makedirs('data', exist_ok=True)
    synthetic.to_csv('data/hyperopia_dataset_ctgan.csv', index=False)

    print(f"\nCTGAN dataset saved: data/hyperopia_dataset_ctgan.csv")
    print(f"  Rows: {len(synthetic)}")
    print(f"  Columns ({len(synthetic.columns)}): {list(synthetic.columns)}")
    print(f"\nLabel distribution:")
    print(synthetic['label'].value_counts().to_string())
    print(f"\nSphere summary:")
    print(synthetic['sphere'].describe().to_string())

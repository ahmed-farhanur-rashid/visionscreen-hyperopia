"""
VisionScreen Pro — Physics-Based Synthetic Data Generator
Generates N=500 rows of synthetic refractive error screening data with clinically
plausible distributions and physics constraints.

Supports 3-class data: myopia, hyperopia, and normal.
Dual-distance protocol: near (40 cm) and far (80 cm) test features.

After generating base columns, calls:
  1. engineer_all_features() from feature_engineering.py
  2. disambiguate() from presbyopia_disambiguator.py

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

# Ensure src/ is on the path for sibling imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import RANDOM_STATE, TARGET_N
from feature_engineering import engineer_all_features
from presbyopia_disambiguator import disambiguate


def generate_dataset(n: int = TARGET_N, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Generate a physics-based synthetic dataset for refractive error screening.

    Physics rules (3-class):
      - age ~ Uniform(15, 70), integer
      - gender ~ Bernoulli(0.5), integer 0/1
      - 30% myopia, 30% hyperopia, 40% normal
      - Myopia: sphere ~ Uniform(-5.00, -0.50) — negative diopters
      - Hyperopia: sphere ~ Uniform(0.50, 5.00) — positive diopters
      - Normal: sphere ~ Uniform(-0.25, 0.25)
      - A_max = max(0, 25 - 0.4 * age)  (Hofstetter)

    Near test (40 cm):
      - near_accuracy: myopia U(0.70, 0.99); hyperopia U(0.20, 0.55); normal U(0.70, 0.99)
      - near_response_time: myopia U(400, 900); hyperopia U(800, 2500); normal U(400, 900)
      - near_min_font: myopia small (see near well); hyperopia large (struggle near)

    Far test (80 cm):
      - far_accuracy: myopia U(0.15, 0.50); hyperopia U(0.75, 0.99); normal U(0.70, 0.99)
      - far_response_time: myopia U(800, 2500); hyperopia U(400, 900); normal U(400, 900)
      - far_min_font: myopia large (need bigger font at far); normal/hyperopia smaller
    """
    rng = np.random.RandomState(seed)

    # Demographics
    ages = rng.randint(15, 71, size=n)
    genders = rng.randint(0, 2, size=n)

    # Label assignment: 30% myopia, 30% hyperopia, 40% normal
    labels_str = rng.choice(
        ['myopia', 'hyperopia', 'normal'], size=n, p=[0.30, 0.30, 0.40]
    )
    is_myopia = labels_str == 'myopia'
    is_hyperopia = labels_str == 'hyperopia'

    # Sphere values — myopia is negative, hyperopia is positive
    sphere = np.where(
        is_myopia,
        rng.uniform(-5.00, -0.50, n),       # myopia: negative diopters
        np.where(
            is_hyperopia,
            rng.uniform(0.50, 5.00, n),      # hyperopia: positive diopters
            rng.uniform(-0.25, 0.25, n),     # normal: near zero
        )
    )

    # Accommodation (Hofstetter formula)
    A_max = np.maximum(0, 25 - 0.4 * ages)

    # ── Near test features (40 cm) ──────────────────────────────────────────
    near_accuracy = np.where(
        is_myopia,
        rng.uniform(0.70, 0.99, n),         # myopia: good near
        np.where(
            is_hyperopia,
            rng.uniform(0.20, 0.55, n),      # hyperopia: poor near
            rng.uniform(0.70, 0.99, n),      # normal: good near
        )
    )

    near_response_time = np.where(
        is_myopia,
        rng.uniform(400, 900, n),            # myopia: fast at near
        np.where(
            is_hyperopia,
            rng.uniform(800, 2500, n),       # hyperopia: slow at near
            rng.uniform(400, 900, n),        # normal: fast at near
        )
    )

    # Near minimum font: myopia small (see near well), hyperopia large (struggle near)
    near_min_font = np.where(
        is_myopia,
        np.clip(10 + rng.normal(0, 1.0, n), 7, 15),       # myopia: small min font near
        np.clip(14 - np.abs(sphere) * 1.5 + rng.normal(0, 1.5, n), 7, 22)  # others
    )

    # ── Far test features (80 cm) ───────────────────────────────────────────
    far_accuracy = np.where(
        is_myopia,
        rng.uniform(0.15, 0.50, n),         # myopia: poor far
        np.where(
            is_hyperopia,
            rng.uniform(0.75, 0.99, n),      # hyperopia: good far
            rng.uniform(0.70, 0.99, n),      # normal: good far
        )
    )

    far_response_time = np.where(
        is_myopia,
        rng.uniform(800, 2500, n),           # myopia: slow at far
        np.where(
            is_hyperopia,
            rng.uniform(400, 900, n),        # hyperopia: fast at far
            rng.uniform(400, 900, n),        # normal: fast at far
        )
    )

    # Far minimum font: myopia large (need bigger font at far), others smaller
    far_min_font = np.where(
        is_myopia,
        np.clip(14 + np.abs(sphere) * 1.5 + rng.normal(0, 1.5, n), 7, 22),
        np.clip(10 + rng.normal(0, 1.0, n), 7, 15)
    )

    # Contrast sensitivity factor (Owsley 1983)
    cs_factor = np.maximum(0.60, 1.0 - 0.006 * np.maximum(0, ages - 20))

    # Build base DataFrame — dual-distance protocol with near and far features
    df = pd.DataFrame({
        'age': ages,
        'gender': genders,
        'A_max': A_max,
        'cs_factor': cs_factor,
        'near_min_font': near_min_font,
        'near_accuracy': near_accuracy,
        'near_response_time': near_response_time,
        'far_min_font': far_min_font,
        'far_accuracy': far_accuracy,
        'far_response_time': far_response_time,
        'sphere': sphere,
        'label': labels_str,
    })

    # ── Add engineered features (synthetic_mode=True) ─────────────────────────
    df = engineer_all_features(df, synthetic_mode=True)

    # ── Add disambiguation labels ─────────────────────────────────────────────
    disambiguation = df.apply(
        lambda r: disambiguate(
            r['age'], r['near_accuracy'], r['sphere'],
            far_clarity=r['far_accuracy'],
        ),
        axis=1,
    )
    df['disambig_label'] = [d['label'] for d in disambiguation]
    df['structural_sphere'] = [d['structural_sphere'] for d in disambiguation]
    df['presbyopic_add'] = [d['add_power'] for d in disambiguation]
    df['disambig_confidence'] = [d['confidence'] for d in disambiguation]

    return df


if __name__ == '__main__':
    print("Generating physics-based synthetic dataset (3-class)...")
    df = generate_dataset()

    os.makedirs('data', exist_ok=True)
    df.to_csv('data/hyperopia_dataset.csv', index=False)

    print(f"Dataset saved: data/hyperopia_dataset.csv")
    print(f"  Rows: {len(df)}")
    print(f"  Columns ({len(df.columns)}): {list(df.columns)}")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts().to_string())
    print(f"\nDisambiguation distribution:")
    print(df['disambig_label'].value_counts().to_string())
    print(f"\nSphere summary:")
    print(df['sphere'].describe().to_string())

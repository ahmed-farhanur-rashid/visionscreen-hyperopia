"""
VisionScreen Pro — Physics-Based Synthetic Data Generator
Generates N=500 rows of synthetic hyperopia screening data with clinically
plausible distributions and physics constraints.

After generating base columns, calls:
  1. engineer_all_features() from feature_engineering.py
  2. disambiguate() from presbyopia_disambiguator.py

Near-only protocol: far_accuracy and accuracy_gap are NOT stored in the DataFrame.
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
    Generate a physics-based synthetic dataset for hyperopia screening.

    Physics rules (from the guide):
      - age ~ Uniform(15, 70), integer
      - gender ~ Bernoulli(0.5), integer 0/1
      - 40% hyperopia, 60% normal
      - Hyperopia: sphere ~ Uniform(0.50, 5.00)
      - Normal: sphere ~ Uniform(-0.25, 0.25)
      - A_max = max(0, 25 - 0.4 * age)  (Hofstetter)
      - near_accuracy: hyperopia U(0.20, 0.55); normal U(0.70, 0.99)
      - far_accuracy: hyperopia U(0.75, 0.99); normal U(0.70, 0.99)
        (kept as local var for disambiguate() only, NOT stored in DataFrame)
      - near_response_time: hyperopia U(800, 2500) ms; normal U(400, 900) ms
      - near_min_font = clip(14 - sphere * 1.5 + N(0, 1.5), 7, 22)
      - cs_factor = max(0.60, 1.0 - 0.006 * max(0, age - 20))  (Owsley 1983)
    """
    rng = np.random.RandomState(seed)

    # Demographics
    ages = rng.randint(15, 71, size=n)
    genders = rng.randint(0, 2, size=n)

    # Label assignment: 40% hyperopia, 60% normal
    labels_str = rng.choice(['hyperopia', 'normal'], size=n, p=[0.4, 0.6])
    is_hyperopia = labels_str == 'hyperopia'

    # Sphere values
    sphere = np.where(
        is_hyperopia,
        rng.uniform(0.50, 5.00, n),
        rng.uniform(-0.25, 0.25, n),
    )

    # Accommodation (Hofstetter formula)
    A_max = np.maximum(0, 25 - 0.4 * ages)

    # Near accuracy
    near_accuracy = np.where(
        is_hyperopia,
        rng.uniform(0.20, 0.55, n),
        rng.uniform(0.70, 0.99, n),
    )

    # Far accuracy (kept as local variable for disambiguate() — NOT stored in DataFrame)
    far_accuracy = np.where(
        is_hyperopia,
        rng.uniform(0.75, 0.99, n),
        rng.uniform(0.70, 0.99, n),
    )

    # Near response time (ms)
    near_response_time = np.where(
        is_hyperopia,
        rng.uniform(800, 2500, n),
        rng.uniform(400, 900, n),
    )

    # Minimum readable font size
    near_min_font = np.clip(
        14 - sphere * 1.5 + rng.normal(0, 1.5, n), 7, 22
    )

    # Contrast sensitivity factor (Owsley 1983)
    cs_factor = np.maximum(0.60, 1.0 - 0.006 * np.maximum(0, ages - 20))

    # Build base DataFrame — near-only protocol: no far_accuracy, no accuracy_gap
    df = pd.DataFrame({
        'age': ages,
        'gender': genders,
        'A_max': A_max,
        'cs_factor': cs_factor,
        'near_min_font': near_min_font,
        'near_accuracy': near_accuracy,
        'near_response_time': near_response_time,
        'sphere': sphere,
        'label': labels_str,
    })

    # ── Add engineered features (synthetic_mode=True) ─────────────────────────
    df = engineer_all_features(df, synthetic_mode=True)

    # ── Add disambiguation labels ─────────────────────────────────────────────
    # far_accuracy kept as local var, passed as keyword argument
    disambiguation = df.apply(
        lambda r: disambiguate(
            r['age'], r['near_accuracy'], r['sphere'],
            far_clarity=far_accuracy[r.name],
        ),
        axis=1,
    )
    df['disambig_label'] = [d['label'] for d in disambiguation]
    df['structural_sphere'] = [d['structural_sphere'] for d in disambiguation]
    df['presbyopic_add'] = [d['add_power'] for d in disambiguation]
    df['disambig_confidence'] = [d['confidence'] for d in disambiguation]

    return df


if __name__ == '__main__':
    print("Generating physics-based synthetic dataset...")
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

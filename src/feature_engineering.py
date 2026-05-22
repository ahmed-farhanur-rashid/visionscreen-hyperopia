"""
VisionScreen Pro — Feature Engineering Module
[NOVEL] Implements latency_slope, acc_reserve_ratio, and age_weighted_gap.

Corrected latency_slope sign convention (plan.md Fix #1):
  Sizes sorted ascending. Slope of RT vs font_size is negative (RT falls as
  font grows). We negate so that a larger positive value = stronger hyperopia signal.
"""

import numpy as np
import pandas as pd

from config import REQUIRED_NEAR_POWER


# ── Real-data latency slope (for use with actual per-font RT measurements) ───

def compute_latency_slope(response_times_by_size: dict) -> float:
    """
    Compute slope of response_time vs font_size.

    Parameters
    ----------
    response_times_by_size : dict
        {font_size_px: mean_response_time_ms}

    Returns
    -------
    float
        Negated slope so that positive = hyperopia signal.
        Sizes sorted ascending → slope is negative (RT rises as font shrinks).
        We negate to make positive = stronger hyperopia signal.
    """
    sizes = np.array(sorted(response_times_by_size.keys()))  # ascending
    rts = np.array([response_times_by_size[s] for s in sizes])
    if len(sizes) < 2:
        return 0.0
    slope, _ = np.polyfit(sizes, rts, 1)  # negative: RT falls as font grows
    return -slope  # positive = hyperopia signal


# ── Synthetic latency slope (for simulation pipeline) ────────────────────────

def compute_latency_slope_synthetic(sphere_value: float, age: float,
                                     n_sizes: int = 5) -> float:
    """
    Simulate latency_slope for synthetic data pipeline.

    Returns a plausible slope given sphere and age.
    +1 D ≈ 18 ms/px increase (heuristic, not from published formula).
    """
    base_slope = max(0.0, sphere_value * 18.0)
    age_penalty = max(0.0, (age - 30) * 0.8)
    noise = np.random.normal(0, 5.0)
    return float(np.clip(base_slope + age_penalty + noise, 0, 120))


# ── Master feature engineering function ──────────────────────────────────────

def engineer_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all engineered features to dataframe.

    Features added:
      - accuracy_gap: far_accuracy - near_accuracy (original)
      - latency_slope: temporal biomarker [NOVEL]
      - acc_reserve_ratio: A_max / required_near_power [NOVEL]
      - age_weighted_gap: accuracy_gap × age_weight [NOVEL]
    """
    df = df.copy()

    # Feature 1: accuracy gap (original)
    if 'accuracy_gap' not in df.columns:
        df['accuracy_gap'] = df['far_accuracy'] - df['near_accuracy']

    # Feature 2: latency slope [NOVEL]
    if 'latency_slope' not in df.columns:
        df['latency_slope'] = df.apply(
            lambda r: compute_latency_slope_synthetic(r['sphere'], r['age']),
            axis=1,
        )

    # Feature 3: accommodation reserve ratio [NOVEL]
    # How much accommodation is left relative to required near power?
    df['acc_reserve_ratio'] = np.clip(df['A_max'] / REQUIRED_NEAR_POWER, 0, 3)

    # Feature 4: age-weighted accuracy gap [NOVEL]
    # Scales down the gap for young accommodators to reduce false positives
    age_weight = np.where(df['age'] < 35, 0.6, 1.0)
    df['age_weighted_gap'] = df['accuracy_gap'] * age_weight

    return df

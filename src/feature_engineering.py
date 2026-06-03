"""
VisionScreen Pro — Feature Engineering Module
[NOVEL] Implements latency_slope and acc_reserve_ratio.

Corrected latency_slope sign convention:
  Sizes sorted ascending. Slope of RT vs font_size is negative (RT falls as
  font grows). We negate so that a larger positive value = stronger hyperopia signal.

Noise is intentionally large (σ=15 ms/px) in synthetic mode to prevent the model
from trivially recovering sphere from this feature during synthetic evaluation.
In real data, this is computed from actual per-font RT measurements.
Expected R² between latency_slope and sphere in synthetic data: ~0.45–0.60.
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

    Noise is intentionally large (σ=15 ms/px) to prevent the model from
    trivially recovering sphere from this feature during synthetic evaluation.
    In real data, this is computed from actual per-font RT measurements.
    Expected R² between latency_slope and sphere in synthetic data: ~0.45–0.60.
    """
    base_slope  = max(0.0, sphere_value * 12.0)   # reduced from 18.0
    age_penalty = max(0.0, (age - 30) * 0.5)      # reduced from 0.8
    noise       = np.random.normal(0, 15.0)        # increased from 5.0
    confound    = np.random.normal(0, 6.0)         # individual variance
    return float(np.clip(base_slope + age_penalty + noise + confound, 0, 120))


# ── Master feature engineering function ──────────────────────────────────────

def engineer_all_features(df: pd.DataFrame,
                           synthetic_mode: bool = False) -> pd.DataFrame:
    """
    Add all engineered features to dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain: near_accuracy, near_response_time, near_min_font, age, A_max.
    synthetic_mode : bool
        If True, computes latency_slope from sphere value (synthetic pipeline).
        If False, expects latency_slope to already be present (real-data path).

    Features added:
      latency_slope     — temporal biomarker [NOVEL]; computed or expected present
      acc_reserve_ratio — A_max / REQUIRED_NEAR_POWER [NOVEL]

    Features REMOVED vs original:
      accuracy_gap      — required far_accuracy; not collected in near-only protocol
      age_weighted_gap  — derived from accuracy_gap; same reason
    """
    df = df.copy()

    # Feature: latency slope [NOVEL]
    if synthetic_mode:
        if 'latency_slope' not in df.columns:
            df['latency_slope'] = df.apply(
                lambda r: compute_latency_slope_synthetic(r['sphere'], r['age']),
                axis=1,
            )
    else:
        if 'latency_slope' not in df.columns:
            raise ValueError(
                "latency_slope column missing from real data. "
                "Run load_real_data.py first — it computes latency_slope "
                "from per-font response times recorded during testing."
            )

    # Feature: accommodation reserve ratio [NOVEL]
    df['acc_reserve_ratio'] = np.clip(df['A_max'] / REQUIRED_NEAR_POWER, 0, 3)

    return df

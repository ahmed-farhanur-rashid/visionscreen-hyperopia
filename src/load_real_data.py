"""
VisionScreen Pro — Real Participant Data Loader

Reads data/raw/real_participants.csv (format: sample_real.csv.csv),
computes latency_slope (near + far) from rt columns,
applies feature engineering (dual-distance path), and saves the processed file.

CSV column spec (dual-distance):
  participant_id, age, gender, sphere_od, sphere_os,
  near_accuracy, near_response_time_ms, near_min_font_mm,
  near_rt_8mm, near_rt_5mm, near_rt_3mm, near_rt_2mm, near_rt_1pt5mm,
  near_correct_8mm, ..., near_correct_1pt5mm,
  far_accuracy, far_response_time_ms, far_min_font_mm,
  far_rt_16mm, far_rt_10mm, far_rt_6mm, far_rt_4mm, far_rt_3mm,
  far_correct_16mm, ..., far_correct_3mm,
  notes

Supports both prefixed (near_rt_*, far_rt_*) and unprefixed (rt_size_*) formats.

Run this script whenever new participant rows are added to the CSV.
Output overwrites the previous processed file.
"""

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    REAL_DATA_RAW_PATH, REAL_DATA_PROCESSED_PATH, FEATURE_COLS,
)
from feature_engineering import (
    compute_latency_slope, compute_far_latency_slope, engineer_all_features,
)
from presbyopia_disambiguator import disambiguate


def _compute_slope_from_cols(df, rt_cols, prefix=None):
    """Compute latency_slope from rt columns, handling both prefixed and unprefixed formats."""
    def row_to_slope(row):
        rt_dict = {}
        for col in rt_cols:
            # Extract font size from column name
            size_str = col.replace(prefix, '').replace('rt_size_', '').replace('rt_', '')
            # Convert size label to numeric (e.g., '8mm' -> 8, '1pt5mm' -> 1.5)
            size_str = size_str.replace('mm', '').replace('pt', '.')
            try:
                size = float(size_str)
            except ValueError:
                continue
            val = row[col]
            if pd.notna(val) and val > 0:
                rt_dict[size] = float(val)
        if len(rt_dict) < 2:
            return np.nan
        return compute_latency_slope(rt_dict)

    result = df.apply(row_to_slope, axis=1)
    return result


def _compute_far_slope_from_cols(df, rt_cols, prefix=None):
    """Compute far-side latency_slope from far rt columns."""
    def row_to_slope(row):
        rt_dict = {}
        for col in rt_cols:
            size_str = col.replace(prefix, '').replace('rt_size_', '').replace('rt_', '')
            size_str = size_str.replace('mm', '').replace('pt', '.')
            try:
                size = float(size_str)
            except ValueError:
                continue
            val = row[col]
            if pd.notna(val) and val > 0:
                rt_dict[size] = float(val)
        if len(rt_dict) < 2:
            return np.nan
        return compute_far_latency_slope(rt_dict)

    result = df.apply(row_to_slope, axis=1)
    return result


def load_and_process(raw_path: str = REAL_DATA_RAW_PATH) -> pd.DataFrame:
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Real data not found at {raw_path}. "
            "Place your collected CSV there and re-run."
        )

    df = pd.read_csv(raw_path)
    print(f"Loaded {len(df)} raw participant rows from {raw_path}")

    # ── Column name normalisation ─────────────────────────────────────────────
    rename_map = {}
    if 'near_response_time_ms' in df.columns:
        rename_map['near_response_time_ms'] = 'near_response_time'
    if 'near_min_font_mm' in df.columns:
        rename_map['near_min_font_mm'] = 'near_min_font'
    if 'near_min_font_px' in df.columns:
        rename_map['near_min_font_px'] = 'near_min_font'
    if 'far_response_time_ms' in df.columns:
        rename_map['far_response_time_ms'] = 'far_response_time'
    if 'far_min_font_mm' in df.columns:
        rename_map['far_min_font_mm'] = 'far_min_font'
    if 'far_min_font_px' in df.columns:
        rename_map['far_min_font_px'] = 'far_min_font'
    df = df.rename(columns=rename_map)

    # ── Sphere: use right eye primary, fall back to left ─────────────────────
    if 'sphere_od' in df.columns and 'sphere_os' in df.columns:
        df['sphere'] = df['sphere_od'].fillna(df['sphere_os'])
    elif 'sphere_od' in df.columns:
        df['sphere'] = df['sphere_od']
    elif 'sphere' not in df.columns:
        raise ValueError(
            "No sphere column found. Need sphere_od, sphere_os, or sphere."
        )

    # ── Compute near_accuracy from correct columns if not already present ─────
    # Handle both prefixed (near_correct_*) and unprefixed (correct_size_*) formats
    near_correct_cols = sorted(
        [c for c in df.columns if c.startswith('near_correct_')],
        key=lambda c: float(c.replace('near_correct_', '').replace('mm', '').replace('pt', '.')),
    )
    if not near_correct_cols:
        near_correct_cols = sorted(
            [c for c in df.columns if c.startswith('correct_size_')],
            key=lambda c: int(c.replace('correct_size_', '')),
        )
    if near_correct_cols and 'near_accuracy' not in df.columns:
        df['near_accuracy'] = df[near_correct_cols].sum(axis=1) / len(near_correct_cols)
        print(f"Computed near_accuracy from {len(near_correct_cols)} correct columns.")

    # ── Compute far_accuracy from correct columns if not already present ──────
    far_correct_cols = sorted(
        [c for c in df.columns if c.startswith('far_correct_')],
        key=lambda c: float(c.replace('far_correct_', '').replace('mm', '').replace('pt', '.')),
    )
    if far_correct_cols and 'far_accuracy' not in df.columns:
        df['far_accuracy'] = df[far_correct_cols].sum(axis=1) / len(far_correct_cols)
        print(f"Computed far_accuracy from {len(far_correct_cols)} correct columns.")

    # ── Drop rows with missing required fields ────────────────────────────────
    required_fields = ['sphere', 'near_accuracy', 'near_response_time', 'near_min_font', 'age']
    optional_fields = ['far_accuracy', 'far_response_time', 'far_min_font']
    before = len(df)
    df = df.dropna(subset=required_fields)
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} rows with missing required fields.")

    # ── 3-class label ─────────────────────────────────────────────────────────
    def assign_label(sphere_val):
        if sphere_val <= -0.50:
            return 'myopia'
        elif sphere_val >= 0.50:
            return 'hyperopia'
        else:
            return 'normal'

    df['label'] = df['sphere'].apply(assign_label)

    # ── Accommodation + contrast sensitivity ──────────────────────────────────
    df['A_max']     = np.maximum(0, 25 - 0.4 * df['age'])
    df['cs_factor'] = np.maximum(0.60, 1.0 - 0.006 * np.maximum(0, df['age'] - 20))

    # ── Near-side latency_slope ───────────────────────────────────────────────
    # Try prefixed format first (near_rt_*), then unprefixed (rt_size_*)
    near_rt_cols = sorted(
        [c for c in df.columns if c.startswith('near_rt_')],
        key=lambda c: float(c.replace('near_rt_', '').replace('mm', '').replace('pt', '.')),
    )
    if not near_rt_cols:
        near_rt_cols = sorted(
            [c for c in df.columns if c.startswith('rt_size_')],
            key=lambda c: int(c.replace('rt_size_', '')),
        )
        near_prefix = 'rt_size_'
    else:
        near_prefix = 'near_rt_'

    print(f"Near RT columns: {near_rt_cols}")

    if len(near_rt_cols) >= 2:
        df['latency_slope'] = _compute_slope_from_cols(df, near_rt_cols, near_prefix)
        n_nan = df['latency_slope'].isna().sum()
        print(f"Near latency_slope computed. {n_nan} rows had < 2 valid RT points.")

        df['latency_slope'] = df.groupby('label')['latency_slope'].transform(
            lambda x: x.fillna(x.median())
        )
        global_median = df['latency_slope'].median()
        df['latency_slope'] = df['latency_slope'].fillna(global_median)
    else:
        raise ValueError(
            f"Need at least 2 near RT columns. Found: {near_rt_cols}."
        )

    # ── Far-side latency_slope ────────────────────────────────────────────────
    far_rt_cols = sorted(
        [c for c in df.columns if c.startswith('far_rt_')],
        key=lambda c: float(c.replace('far_rt_', '').replace('mm', '').replace('pt', '.')),
    )
    far_prefix = 'far_rt_'

    print(f"Far RT columns: {far_rt_cols}")

    if len(far_rt_cols) >= 2:
        df['far_latency_slope'] = _compute_far_slope_from_cols(df, far_rt_cols, far_prefix)
        n_nan = df['far_latency_slope'].isna().sum()
        print(f"Far latency_slope computed. {n_nan} rows had < 2 valid RT points.")

        df['far_latency_slope'] = df.groupby('label')['far_latency_slope'].transform(
            lambda x: x.fillna(x.median())
        )
        global_median = df['far_latency_slope'].median()
        df['far_latency_slope'] = df['far_latency_slope'].fillna(global_median)
    else:
        raise ValueError(
            f"Need at least 2 far RT columns. Found: {far_rt_cols}."
        )

    # ── Clip outliers in latency slopes (±3σ from median) ──────────────────────
    for col in ['latency_slope', 'far_latency_slope']:
        median = df[col].median()
        std = df[col].std()
        lower = median - 3 * std
        upper = median + 3 * std
        n_clipped = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower, upper)
        if n_clipped > 0:
            print(f"Clipped {n_clipped} outliers in {col} to [{lower:.1f}, {upper:.1f}]")

    # ── Feature engineering (dual-distance path) ─────────────────────────────
    df = engineer_all_features(df, synthetic_mode=False)

    # ── Presbyopia disambiguation (dual-distance) ────────────────────────────
    disambig = df.apply(
        lambda r: disambiguate(
            r['age'], r['near_accuracy'], r['sphere'],
            far_clarity=r.get('far_accuracy'),
        ),
        axis=1
    )
    df['disambig_label']      = [d['label']            for d in disambig]
    df['structural_sphere']   = [d['structural_sphere'] for d in disambig]
    df['presbyopic_add']      = [d['add_power']         for d in disambig]
    df['disambig_confidence'] = [d['confidence']        for d in disambig]

    # ── Validate all model features present ───────────────────────────────────
    missing = [f for f in FEATURE_COLS if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features after engineering: {missing}")

    print(f"\nProcessed real data summary:")
    print(f"  Total rows:   {len(df)}")
    print(f"  Myopia:       {(df['label'] == 'myopia').sum()}")
    print(f"  Hyperopia:    {(df['label'] == 'hyperopia').sum()}")
    print(f"  Normal:       {(df['label'] == 'normal').sum()}")
    print(f"  Age range:    {df['age'].min()}-{df['age'].max()}")
    print(f"  Sphere range: {df['sphere'].min():.2f} to {df['sphere'].max():.2f} D")
    print(f"  Near latency_slope: mean={df['latency_slope'].mean():.1f}, "
          f"std={df['latency_slope'].std():.1f}")
    print(f"  Far latency_slope:  mean={df['far_latency_slope'].mean():.1f}, "
          f"std={df['far_latency_slope'].std():.1f}")

    return df


if __name__ == '__main__':
    df = load_and_process()
    out_dir = os.path.dirname(REAL_DATA_PROCESSED_PATH)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(REAL_DATA_PROCESSED_PATH, index=False)
    print(f"\nSaved: {REAL_DATA_PROCESSED_PATH}")

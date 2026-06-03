"""
VisionScreen Pro — Real Participant Data Loader

Reads data/raw/real_participants.csv (format: data_collection_guide.md),
computes latency_slope from rt_size_X columns (independent of ground truth),
applies feature engineering (real-data path), and saves the processed file.

CSV column spec:
  participant_id, age, gender, sphere_od, sphere_os, near_accuracy,
  near_response_time_ms, near_min_font_px, rt_size_1, rt_size_2, rt_size_3,
  rt_size_4, rt_size_5, rt_size_6, correct_size_1, ..., correct_size_6, notes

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
from feature_engineering import compute_latency_slope, engineer_all_features
from presbyopia_disambiguator import disambiguate


def load_and_process(raw_path: str = REAL_DATA_RAW_PATH) -> pd.DataFrame:
    if not os.path.exists(raw_path):
        raise FileNotFoundError(
            f"Real data not found at {raw_path}. "
            "Place your collected CSV there and re-run."
        )

    df = pd.read_csv(raw_path)
    print(f"Loaded {len(df)} raw participant rows from {raw_path}")

    # ── Column name normalisation ─────────────────────────────────────────────
    df = df.rename(columns={
        'near_response_time_ms': 'near_response_time',
        'near_min_font_px':      'near_min_font',
    })

    # ── Sphere: use right eye primary, fall back to left ─────────────────────
    if 'sphere_od' in df.columns and 'sphere_os' in df.columns:
        df['sphere'] = df['sphere_od'].fillna(df['sphere_os'])
    elif 'sphere_od' in df.columns:
        df['sphere'] = df['sphere_od']
    elif 'sphere' not in df.columns:
        raise ValueError(
            "No sphere column found. Need sphere_od, sphere_os, or sphere."
        )

    # ── Compute near_accuracy from correct_size_X if not already present ──────
    correct_cols = sorted(
        [c for c in df.columns if c.startswith('correct_size_')],
        key=lambda c: int(c.replace('correct_size_', ''))
    )
    if correct_cols and 'near_accuracy' not in df.columns:
        df['near_accuracy'] = df[correct_cols].sum(axis=1) / len(correct_cols)
        print(f"Computed near_accuracy from {len(correct_cols)} correct_size columns.")

    # ── Drop rows with missing required fields ────────────────────────────────
    before = len(df)
    df = df.dropna(subset=['sphere', 'near_accuracy',
                            'near_response_time', 'near_min_font', 'age'])
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} rows with missing required fields.")

    # ── Binary label ──────────────────────────────────────────────────────────
    df['label'] = (df['sphere'] >= 0.50).map({True: 'hyperopia', False: 'normal'})

    # ── Accommodation + contrast sensitivity ──────────────────────────────────
    df['A_max']     = np.maximum(0, 25 - 0.4 * df['age'])
    df['cs_factor'] = np.maximum(0.60, 1.0 - 0.006 * np.maximum(0, df['age'] - 20))

    # ── Real latency_slope from rt_size_X columns ─────────────────────────────
    # KEY: slope is computed from actual measured response times, completely
    # independent of the ground truth prescription.
    rt_cols = sorted(
        [c for c in df.columns if c.startswith('rt_size_')],
        key=lambda c: int(c.replace('rt_size_', ''))
    )
    print(f"Found RT columns: {rt_cols}")

    if len(rt_cols) >= 2:
        def row_to_slope(row):
            rt_dict = {}
            for col in rt_cols:
                size = int(col.replace('rt_size_', ''))
                val  = row[col]
                if pd.notna(val) and val > 0:
                    rt_dict[size] = float(val)
            if len(rt_dict) < 2:
                return np.nan
            return compute_latency_slope(rt_dict)

        df['latency_slope'] = df.apply(row_to_slope, axis=1)
        n_nan = df['latency_slope'].isna().sum()
        print(f"latency_slope computed. {n_nan} rows had < 2 valid RT points "
              f"(will be imputed with group median).")

        # Impute NaN with group median, then global median
        df['latency_slope'] = df.groupby('label')['latency_slope'].transform(
            lambda x: x.fillna(x.median())
        )
        global_median = df['latency_slope'].median()
        df['latency_slope'] = df['latency_slope'].fillna(global_median)
    else:
        raise ValueError(
            f"Need at least 2 rt_size_X columns to compute latency_slope. "
            f"Found: {rt_cols}. Check your CSV matches the expected format."
        )

    # ── Feature engineering (real-data path — latency_slope already present) ──
    df = engineer_all_features(df, synthetic_mode=False)

    # ── Presbyopia disambiguation (no far_clarity in near-only protocol) ──────
    disambig = df.apply(
        lambda r: disambiguate(r['age'], r['near_accuracy'], r['sphere']),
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
    print(f"  Hyperopia:    {(df['label'] == 'hyperopia').sum()}")
    print(f"  Normal:       {(df['label'] == 'normal').sum()}")
    print(f"  Age range:    {df['age'].min()}–{df['age'].max()}")
    print(f"  Sphere range: {df['sphere'].min():.2f} to {df['sphere'].max():.2f} D")
    print(f"  latency_slope: mean={df['latency_slope'].mean():.1f}, "
          f"std={df['latency_slope'].std():.1f}")

    return df


if __name__ == '__main__':
    df = load_and_process()
    out_dir = os.path.dirname(REAL_DATA_PROCESSED_PATH)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(REAL_DATA_PROCESSED_PATH, index=False)
    print(f"\nSaved: {REAL_DATA_PROCESSED_PATH}")

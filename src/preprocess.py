"""
VisionScreen Pro — Preprocessing Pipeline

Behaviour controlled by src/config.py:

  COMBINE_REAL_AND_SYNTHETIC = False  (default)
    → loads synthetic dataset only; 80/20 stratified split

  COMBINE_REAL_AND_SYNTHETIC = True  (after real data is collected)
    → real participants → TEST SET ONLY
    → synthetic         → TRAIN SET ONLY
    → scaler fit on synthetic, applied to both sets
    → cleanest evaluation for paper: test set is always real humans
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    FEATURE_COLS, RANDOM_STATE,
    REAL_DATA_PROCESSED_PATH, SYNTHETIC_DATA_PATH, PHYSICS_DATA_PATH,
    COMBINE_REAL_AND_SYNTHETIC, MIN_REAL_FOR_COMBINE,
)


def load_synthetic() -> pd.DataFrame:
    for path in [SYNTHETIC_DATA_PATH, PHYSICS_DATA_PATH]:
        if os.path.exists(path):
            print(f"Loading synthetic: {path}")
            df = pd.read_csv(path)
            df['source'] = df.get('source', 'synthetic')
            return df
    raise FileNotFoundError(
        "No synthetic dataset found. Run data_generator.py or ctgan_generator.py first."
    )


def load_real() -> pd.DataFrame | None:
    if not os.path.exists(REAL_DATA_PROCESSED_PATH):
        return None
    df = pd.read_csv(REAL_DATA_PROCESSED_PATH)
    if len(df) < MIN_REAL_FOR_COMBINE:
        print(f"WARNING: Only {len(df)} real rows found (minimum {MIN_REAL_FOR_COMBINE}). "
              f"Falling back to synthetic-only mode.")
        return None
    df['source'] = 'real'
    return df


def preprocess(data_path: str = None):
    required_cols = FEATURE_COLS + ['sphere', 'label']

    if data_path:
        # Explicit path override (useful for one-off runs)
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Specified data path not found: {data_path}")
        print(f"Loading specified dataset: {data_path}")
        df = pd.read_csv(data_path).dropna(subset=required_cols)
        X     = df[FEATURE_COLS].values
        y_reg = df['sphere'].values
        y_cls = (df['label'] == 'hyperopia').astype(int).values
        (X_train, X_test, y_reg_train, y_reg_test,
         y_cls_train, y_cls_test) = train_test_split(
            X, y_reg, y_cls,
            test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls
        )
        scaler         = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)
        mode = 'explicit_path'

    else:
        real_df  = load_real() if COMBINE_REAL_AND_SYNTHETIC else None
        synth_df = load_synthetic()

        if real_df is not None:
            # Combined mode: synthetic=train, real=test
            print(f"\n[Combined mode]")
            print(f"  Synthetic rows (train): {len(synth_df)}")
            print(f"  Real rows (test):       {len(real_df)}")

            synth_df = synth_df.dropna(subset=required_cols)
            real_df  = real_df.dropna(subset=required_cols)

            X_train     = synth_df[FEATURE_COLS].values
            y_reg_train = synth_df['sphere'].values
            y_cls_train = (synth_df['label'] == 'hyperopia').astype(int).values
            X_test      = real_df[FEATURE_COLS].values
            y_reg_test  = real_df['sphere'].values
            y_cls_test  = (real_df['label'] == 'hyperopia').astype(int).values

            scaler         = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled  = scaler.transform(X_test)
            print(f"  Test hyperopia prevalence: {y_cls_test.mean():.1%}")
            mode = 'combined'

        else:
            # Synthetic-only mode (original behaviour)
            print(f"\n[Synthetic-only mode]")
            df = synth_df.dropna(subset=required_cols)
            print(f"  Loaded: {len(df)} rows")

            X     = df[FEATURE_COLS].values
            y_reg = df['sphere'].values
            y_cls = (df['label'] == 'hyperopia').astype(int).values

            (X_train, X_test, y_reg_train, y_reg_test,
             y_cls_train, y_cls_test) = train_test_split(
                X, y_reg, y_cls,
                test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls
            )
            scaler         = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled  = scaler.transform(X_test)
            print(f"  Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")
            mode = 'synthetic_only'

    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')

    splits = {
        'X_train': X_train, 'X_test': X_test,
        'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
        'y_reg_train': y_reg_train, 'y_reg_test': y_reg_test,
        'y_cls_train': y_cls_train, 'y_cls_test': y_cls_test,
        'feature_cols': FEATURE_COLS,
        'mode': mode,
    }
    joblib.dump(splits, 'data/preprocessed_splits.pkl')
    print("\nSaved: models/scaler.pkl, data/preprocessed_splits.pkl")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=None,
                        help='Explicit path to dataset CSV (overrides config-based loading)')
    args = parser.parse_args()
    preprocess(data_path=args.data)

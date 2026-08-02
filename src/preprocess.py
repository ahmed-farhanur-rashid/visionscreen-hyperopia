"""
VisionScreen Pro — Preprocessing Pipeline

Behaviour controlled by src/config.py:

  TRAIN_ON_REAL = True  (recommended when sufficient real data exists)
    → loads real processed data only
    → stratified 80/20 train/test split on real participants
    → scaler fit on train, applied to both sets
    → mode='real_only' for downstream scripts

  COMBINE_REAL_AND_SYNTHETIC = True  (fallback when TRAIN_ON_REAL=False)
    → real participants → TEST SET ONLY
    → synthetic         → TRAIN SET ONLY
    → scaler fit on synthetic, applied to both sets

  COMBINE_REAL_AND_SYNTHETIC = False  (default fallback)
    → loads synthetic dataset only; 80/20 stratified split

3-class labels: myopia (0), normal (1), hyperopia (2)
LabelEncoder is fit on the full dataset and saved for inference.
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    FEATURE_COLS, RANDOM_STATE,
    REAL_DATA_PROCESSED_PATH, SYNTHETIC_DATA_PATH, PHYSICS_DATA_PATH,
    COMBINE_REAL_AND_SYNTHETIC, MIN_REAL_FOR_COMBINE, TRAIN_ON_REAL,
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


def load_real():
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
        le = LabelEncoder()
        y_cls = le.fit_transform(df['label'])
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
        # ── Real-only mode (train and test on real data) ──────────────────────
        if TRAIN_ON_REAL:
            real_df = load_real()
            if real_df is None:
                raise FileNotFoundError(
                    f"TRAIN_ON_REAL=True but no real data found at "
                    f"{REAL_DATA_PROCESSED_PATH}. Run load_real_data.py first."
                )

            print(f"\n[Real-only mode]")
            print(f"  Real rows: {len(real_df)}")

            df = real_df.dropna(subset=required_cols)
            print(f"  After dropping NaN: {len(df)} rows")

            X     = df[FEATURE_COLS].values
            y_reg = df['sphere'].values

            le = LabelEncoder()
            y_cls = le.fit_transform(df['label'])

            (X_train, X_test, y_reg_train, y_reg_test,
             y_cls_train, y_cls_test) = train_test_split(
                X, y_reg, y_cls,
                test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls
            )

            scaler         = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled  = scaler.transform(X_test)

            print(f"  Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")
            print(f"  Classes: {list(le.classes_)}")
            print(f"  Train class distribution: {dict(zip(*np.unique(y_cls_train, return_counts=True)))}")
            print(f"  Test class distribution:  {dict(zip(*np.unique(y_cls_test, return_counts=True)))}")
            mode = 'real_only'

        # ── Combined or synthetic-only mode ───────────────────────────────────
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
                X_test      = real_df[FEATURE_COLS].values
                y_reg_test  = real_df['sphere'].values

                # Fit label encoder on combined labels (train + test)
                le = LabelEncoder()
                all_labels = pd.concat([synth_df['label'], real_df['label']])
                le.fit(all_labels)
                y_cls_train = le.transform(synth_df['label'])
                y_cls_test  = le.transform(real_df['label'])

                scaler         = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled  = scaler.transform(X_test)
                print(f"  Classes: {list(le.classes_)}")
                mode = 'combined'

            else:
                # Synthetic-only mode (original behaviour)
                print(f"\n[Synthetic-only mode]")
                df = synth_df.dropna(subset=required_cols)
                print(f"  Loaded: {len(df)} rows")

                X     = df[FEATURE_COLS].values
                y_reg = df['sphere'].values
                le = LabelEncoder()
                y_cls = le.fit_transform(df['label'])

                (X_train, X_test, y_reg_train, y_reg_test,
                 y_cls_train, y_cls_test) = train_test_split(
                    X, y_reg, y_cls,
                    test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls
                )
                scaler         = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled  = scaler.transform(X_test)
                print(f"  Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")
                print(f"  Classes: {list(le.classes_)}")
                mode = 'synthetic_only'

    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(le, 'models/label_encoder.pkl')

    splits = {
        'X_train': X_train, 'X_test': X_test,
        'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
        'y_reg_train': y_reg_train, 'y_reg_test': y_reg_test,
        'y_cls_train': y_cls_train, 'y_cls_test': y_cls_test,
        'feature_cols': FEATURE_COLS,
        'label_encoder_classes': le.classes_.tolist(),
        'mode': mode,
    }
    joblib.dump(splits, 'data/preprocessed_splits.pkl')
    print(f"\nSaved: models/scaler.pkl, models/label_encoder.pkl, data/preprocessed_splits.pkl")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=None,
                        help='Explicit path to dataset CSV (overrides config-based loading)')
    args = parser.parse_args()
    preprocess(data_path=args.data)

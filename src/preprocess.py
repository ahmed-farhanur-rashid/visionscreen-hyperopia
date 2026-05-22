"""
VisionScreen Pro — Preprocessing Pipeline
Loads the dataset, splits into train/test, scales features, and saves all
splits to disk for downstream model training.
"""

import sys, os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import FEATURE_COLS, RANDOM_STATE


def preprocess():
    ctgan_path = 'data/hyperopia_dataset_ctgan.csv'
    base_path = 'data/hyperopia_dataset.csv'

    if os.path.exists(ctgan_path):
        print(f"Loading CTGAN dataset: {ctgan_path}")
        df = pd.read_csv(ctgan_path)
    elif os.path.exists(base_path):
        print(f"Falling back to: {base_path}")
        df = pd.read_csv(base_path)
    else:
        raise FileNotFoundError("No dataset found. Run data_generator.py first.")

    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    required_cols = FEATURE_COLS + ['sphere', 'label']
    df = df.dropna(subset=required_cols)

    X = df[FEATURE_COLS].values
    y_reg = df['sphere'].values
    y_cls = (df['label'] == 'hyperopia').astype(int).values

    (X_train, X_test, y_reg_train, y_reg_test,
     y_cls_train, y_cls_test) = train_test_split(
        X, y_reg, y_cls, test_size=0.20,
        random_state=RANDOM_STATE, stratify=y_cls)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')

    splits = {
        'X_train': X_train, 'X_test': X_test,
        'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled,
        'y_reg_train': y_reg_train, 'y_reg_test': y_reg_test,
        'y_cls_train': y_cls_train, 'y_cls_test': y_cls_test,
        'feature_cols': FEATURE_COLS,
    }
    joblib.dump(splits, 'data/preprocessed_splits.pkl')
    print("Saved: models/scaler.pkl, data/preprocessed_splits.pkl")
    print(f"Features: {len(FEATURE_COLS)}, Train: {len(X_train)}, Test: {len(X_test)}")


if __name__ == '__main__':
    preprocess()

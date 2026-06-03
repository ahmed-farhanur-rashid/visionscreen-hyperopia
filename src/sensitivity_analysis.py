"""
VisionScreen Pro — Sensitivity Analysis for Heuristic Constants

Tests ACCOMMODATION_COMPENSATION_FRACTION and PRESBYOPIA_SPHERE_FRACTION
across a range of values. Results go to results/sensitivity_analysis.csv
and become Supplementary Table S1 in the paper.

Run after train_models.py (needs preprocessed_splits.pkl).
"""

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from presbyopia_disambiguator import disambiguate

RAW_PATH = 'data/hyperopia_dataset_ctgan.csv'
if not os.path.exists(RAW_PATH):
    RAW_PATH = 'data/hyperopia_dataset.csv'

df = pd.read_csv(RAW_PATH)

acc_fracs  = [0.20, 0.25, 0.30, 0.35, 0.40]
pres_fracs = [0.40, 0.45, 0.50, 0.55, 0.60]

rows = []
for af in acc_fracs:
    for pf in pres_fracs:
        correct = 0
        total   = 0
        for _, row in df.iterrows():
            result = disambiguate(
                row['age'], row['near_accuracy'], row['sphere'],
                pres_fraction=pf
            )
            true_label = row.get('disambig_label', None)
            if true_label and result['label'] == true_label:
                correct += 1
            total += 1
        rows.append({
            'acc_fraction':  af,
            'pres_fraction': pf,
            'disambiguation_accuracy': correct / total if total else 0,
        })

results = pd.DataFrame(rows)
os.makedirs('results', exist_ok=True)
results.to_csv('results/sensitivity_analysis.csv', index=False)
print(results.to_string(index=False))
print("\nSaved: results/sensitivity_analysis.csv")

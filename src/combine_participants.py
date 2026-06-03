"""
Combine individual participant CSVs into a single dataset.

Usage:
    python src/combine_participants.py

Expects individual CSVs in data/raw/individual/ (one per participant).
Each CSV should have the same columns as participant_results.csv from the
HTML tool, with participant_id, age, gender, sphere_od, sphere_os filled in.

Output: data/raw/real_participants.csv (used by load_real_data.py)
"""

import os
import sys
import glob
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REAL_DATA_RAW_PATH, REAL_DATA_PROCESSED_PATH

INDIVIDUAL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'raw', 'individual'
)

REQUIRED_COLS = [
    'participant_id', 'age', 'gender', 'sphere_od', 'sphere_os',
    'near_accuracy', 'near_response_time_ms', 'near_min_font_px',
    'rt_size_1', 'rt_size_2', 'rt_size_3', 'rt_size_4', 'rt_size_5', 'rt_size_6',
    'correct_size_1', 'correct_size_2', 'correct_size_3',
    'correct_size_4', 'correct_size_5', 'correct_size_6',
]


def combine():
    if not os.path.isdir(INDIVIDUAL_DIR):
        os.makedirs(INDIVIDUAL_DIR, exist_ok=True)
        print(f"Created {INDIVIDUAL_DIR}")
        print("Place individual participant CSVs there and re-run.")
        return

    csvs = sorted(glob.glob(os.path.join(INDIVIDUAL_DIR, '*.csv')))
    if not csvs:
        print(f"No CSV files found in {INDIVIDUAL_DIR}")
        print("Place individual participant CSVs there and re-run.")
        return

    frames = []
    for path in csvs:
        df = pd.read_csv(path)
        if len(df) != 1:
            print(f"  SKIP {os.path.basename(path)}: expected 1 row, got {len(df)}")
            continue

        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            print(f"  SKIP {os.path.basename(path)}: missing columns {missing}")
            continue

        # Validate required fields are filled
        row = df.iloc[0]
        empty = [c for c in ['participant_id', 'age', 'sphere_od', 'sphere_os']
                 if pd.isna(row.get(c)) or str(row.get(c, '')).strip() == '']
        if empty:
            print(f"  SKIP {os.path.basename(path)}: empty required fields {empty}")
            continue

        frames.append(df)
        print(f"  OK   {os.path.basename(path)}: {row['participant_id']}")

    if not frames:
        print("\nNo valid participant files found.")
        return

    combined = pd.concat(frames, ignore_index=True)

    # Save combined file
    combined.to_csv(REAL_DATA_RAW_PATH, index=False)
    print(f"\nCombined {len(combined)} participants → {REAL_DATA_RAW_PATH}")

    # Remove processed file so load_real_data.py re-runs
    if os.path.exists(REAL_DATA_PROCESSED_PATH):
        os.remove(REAL_DATA_PROCESSED_PATH)
        print(f"Removed stale {REAL_DATA_PROCESSED_PATH}")


if __name__ == '__main__':
    combine()

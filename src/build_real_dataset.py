"""
Build combined real participant dataset from individual CSVs + label.xlsx.

Reads:
  - data/raw/label.xlsx          → participant demographics (age, gender, sphere)
  - data/raw/real_participant/   → individual eye measurement CSVs

Outputs:
  - data/raw/real_participants.csv  → combined dataset for pipeline

Usage:
    python src/build_real_dataset.py
"""

import os
import re
import glob
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REAL_DATA_RAW_PATH


RAW_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'raw'
)
LABEL_PATH = os.path.join(RAW_DIR, 'label.xlsx')
REAL_PARTICIPANT_DIR = os.path.join(RAW_DIR, 'real_participant')
OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    REAL_DATA_RAW_PATH
)


def clean_sphere(val):
    """Convert sphere value to float. Handle 'Normal', encoding issues, NaN."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan

    s = str(val).strip().lower()

    # Normal variants
    if s in ('normal', 'n', ''):
        return 0.0

    # Fix encoding issues: replace various dash/minus characters with ASCII minus
    s = s.replace('\ufffd', '-')  # replacement char
    s = s.replace('\u2013', '-')  # EN DASH –
    s = s.replace('\u2014', '-')  # EM DASH —
    s = s.replace('\u2212', '-')  # MINUS SIGN −
    s = s.replace('�', '-')

    # Try parsing as float
    try:
        return float(s)
    except ValueError:
        print(f"  WARNING: Could not parse sphere value: '{val}'")
        return np.nan


def clean_gender(val):
    """Normalize gender to Male/Female/Other."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 'Unknown'
    s = str(val).strip().lower()
    if s in ('male', 'm'):
        return 'Male'
    elif s in ('female', 'f'):
        return 'Female'
    else:
        return 'Other'


def parse_label_xlsx():
    """Parse label.xlsx into a clean participant lookup table."""
    print(f"Reading labels from {LABEL_PATH}")
    df = pd.read_excel(LABEL_PATH)

    # Drop fully empty rows
    df = df.dropna(subset=['Participant ID'])

    # Build lookup
    lookup = {}
    for _, row in df.iterrows():
        pid = int(row['Participant ID'])
        sphere_od = clean_sphere(row.get('Sphere OD (Right Eye)'))
        sphere_os = clean_sphere(row.get('Sphere OS (Left Eye)'))
        age = row.get('Age')
        if isinstance(age, float) and np.isnan(age):
            age = np.nan
        else:
            age = float(age) if age is not None else np.nan

        gender = clean_gender(row.get('Gender'))

        lookup[pid] = {
            'age': age,
            'gender': gender,
            'sphere_od': sphere_od,
            'sphere_os': sphere_os,
        }

    print(f"  Found {len(lookup)} participants in label.xlsx")

    # Summary
    n_myopia = sum(1 for v in lookup.values()
                   if v['sphere_od'] is not np.nan and v['sphere_od'] <= -0.50)
    n_normal = sum(1 for v in lookup.values()
                   if v['sphere_od'] is not np.nan and -0.25 <= v['sphere_od'] <= 0.25)
    n_hyperopia = sum(1 for v in lookup.values()
                      if v['sphere_od'] is not np.nan and v['sphere_od'] >= 0.50)
    n_other = len(lookup) - n_myopia - n_normal - n_hyperopia
    print(f"  Based on sphere OD: ~{n_myopia} myopia, ~{n_normal} normal, ~{n_hyperopia} hyperopia, {n_other} borderline/unclear")

    return lookup


def parse_csv_filename(filename):
    """Extract patient number and eye from standardized filename.

    Expected format: p(N)_left/right_condition.csv
    Returns: (patient_num, eye) or (None, None) if can't parse.
    """
    name = os.path.splitext(filename)[0]  # remove .csv

    # Pattern: p(N)_left or p(N)_right
    m = re.match(r'p\((\d+)\)_(left|right)', name, re.IGNORECASE)
    if m:
        return int(m.group(1)), m.group(2).lower()

    # Fallback: just try to find p(N) and left/right
    m_pid = re.search(r'p\((\d+)\)', name)
    m_eye = re.search(r'(left|right)', name, re.IGNORECASE)
    if m_pid and m_eye:
        return int(m_pid.group(1)), m_eye.group(1).lower()

    return None, None


def determine_sphere(patient_num, eye, lookup):
    """Determine the target sphere value for this eye.

    Uses right eye (OD) primarily, falls back to left eye (OS).
    """
    info = lookup.get(patient_num)
    if info is None:
        return np.nan, np.nan  # sphere, sphere_os

    sphere_od = info['sphere_od']
    sphere_os = info['sphere_os']

    if eye == 'right':
        # Prefer OD, fall back to OS
        sphere = sphere_od if not np.isnan(sphere_od) else sphere_os
    else:
        # Left eye: prefer OS, fall back to OD
        sphere = sphere_os if not np.isnan(sphere_os) else sphere_od

    return sphere, sphere_os


def build_dataset():
    """Main function: combine CSVs with labels into one dataset."""
    # Step 1: Parse label.xlsx
    lookup = parse_label_xlsx()

    # Step 2: Find all CSVs
    csv_files = []
    for folder in ['myopia', 'Normal', 'Hyperopia']:
        folder_path = os.path.join(REAL_PARTICIPANT_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        for f in sorted(os.listdir(folder_path)):
            if f.endswith('.csv'):
                csv_files.append((folder, f))

    print(f"\nFound {len(csv_files)} CSV files in real_participant/")

    # Step 3: Process each CSV
    rows = []
    skipped = []

    for folder, filename in csv_files:
        patient_num, eye = parse_csv_filename(filename)

        if patient_num is None:
            skipped.append((folder, filename, "Could not parse filename"))
            continue

        if eye is None:
            skipped.append((folder, filename, "Could not determine eye (left/right)"))
            continue

        # Look up demographics
        info = lookup.get(patient_num)
        if info is None:
            skipped.append((folder, filename, f"Patient {patient_num} not found in label.xlsx"))
            continue

        # Read CSV
        csv_path = os.path.join(REAL_PARTICIPANT_DIR, folder, filename)
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            skipped.append((folder, filename, f"Error reading CSV: {e}"))
            continue

        if len(df) != 1:
            skipped.append((folder, filename, f"Expected 1 row, got {len(df)}"))
            continue

        row = df.iloc[0].to_dict()

        # Fill demographics
        row['participant_id'] = patient_num
        row['age'] = info['age']
        row['gender'] = info['gender']

        # Sphere
        sphere_od = info['sphere_od']
        sphere_os = info['sphere_os']
        row['sphere_od'] = sphere_od
        row['sphere_os'] = sphere_os

        sphere, _ = determine_sphere(patient_num, eye, lookup)

        if np.isnan(sphere):
            skipped.append((folder, filename, f"Patient {patient_num}: sphere is NaN"))
            continue

        row['sphere'] = sphere

        # Condition from folder
        row['condition'] = folder  # myopia, Normal, Hyperopia

        rows.append(row)

    # Step 4: Assemble DataFrame
    if not rows:
        print("\nERROR: No valid rows to combine!")
        return

    combined = pd.DataFrame(rows)

    # Ensure all expected columns exist (fill missing with NaN)
    expected_cols = [
        'participant_id', 'age', 'gender', 'sphere_od', 'sphere_os', 'sphere',
        'distance_order', 'letter_set_near', 'letter_set_far', 'notes',
        'near_accuracy', 'near_response_time_ms', 'near_min_font_mm',
        'near_rt_8mm', 'near_rt_5mm', 'near_rt_3mm', 'near_rt_2mm', 'near_rt_1pt5mm',
        'near_correct_8mm', 'near_correct_5mm', 'near_correct_3mm',
        'near_correct_2mm', 'near_correct_1pt5mm',
        'near_blur_8mm', 'near_blur_5mm', 'near_blur_3mm',
        'near_blur_2mm', 'near_blur_1pt5mm',
        'far_accuracy', 'far_response_time_ms', 'far_min_font_mm',
        'far_rt_16mm', 'far_rt_10mm', 'far_rt_6mm', 'far_rt_4mm', 'far_rt_3mm',
        'far_correct_16mm', 'far_correct_10mm', 'far_correct_6mm',
        'far_correct_4mm', 'far_correct_3mm',
        'far_blur_16mm', 'far_blur_10mm', 'far_blur_6mm',
        'far_blur_4mm', 'far_blur_3mm',
        'condition',
    ]
    for col in expected_cols:
        if col not in combined.columns:
            combined[col] = np.nan

    # Reorder columns
    combined = combined[expected_cols]

    # Step 5: Save
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False)

    # Summary
    print(f"\n{'='*60}")
    print(f"BUILD COMPLETE")
    print(f"{'='*60}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"  Total rows: {len(combined)}")

    # Classify by sphere
    myopia = combined[combined['sphere'] <= -0.50]
    normal = combined[(combined['sphere'] > -0.50) & (combined['sphere'] < 0.50)]
    hyperopia = combined[combined['sphere'] >= 0.50]

    print(f"\n  Classification (by sphere):")
    print(f"    Myopia:    {len(myopia)} rows (sphere <= -0.50 D)")
    print(f"    Normal:    {len(normal)} rows (-0.25 to +0.25 D)")
    print(f"    Hyperopia: {len(hyperopia)} rows (sphere >= +0.50 D)")

    # Age stats
    ages = combined['age'].dropna()
    print(f"\n  Age: {ages.min():.0f} - {ages.max():.0f} years (mean={ages.mean():.1f})")

    # Sphere stats
    spheres = combined['sphere']
    print(f"  Sphere: {spheres.min():.2f} to {spheres.max():.2f} D (mean={spheres.mean():.2f})")

    # Gender
    print(f"\n  Gender:")
    for g, count in combined['gender'].value_counts().items():
        print(f"    {g}: {count}")

    # Unique participants
    n_participants = combined['participant_id'].nunique()
    print(f"\n  Unique participants: {n_participants}")

    # Eye distribution
    eye_counts = combined['participant_id'].groupby(combined.apply(
        lambda r: 'left' if 'left' in str(r.get('condition', '')).lower() else 'right', axis=1
    )).count()
    print(f"\n  Eyes in dataset:")
    left_rows = len(combined) - len(combined)  # placeholder
    print(f"    Total rows: {len(combined)}")

    # Skipped
    if skipped:
        print(f"\n  Skipped {len(skipped)} files:")
        for folder, filename, reason in skipped:
            print(f"    {folder}/{filename}: {reason}")


if __name__ == '__main__':
    build_dataset()

"""
VisionScreen Pro — Hyperopia Component
Central configuration: all magic numbers extracted as named constants.

Clinical/physical constants are hardcoded (ISO-derived, should not change).
Pipeline variables are loaded from config/config.yaml (edit between runs).
"""

import os
import yaml

# ── Load pipeline variables from config.yaml ──────────────────────────────────
_config_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'config', 'config.yaml'
)
with open(_config_path, 'r') as f:
    _cfg = yaml.safe_load(f)

# ── Physical / Clinical Constants (ISO-derived, do not edit) ─────────────────
NEAR_DISTANCE_M          = 0.40                     # 40 cm — ISO near-point standard
REQUIRED_NEAR_POWER      = 1 / NEAR_DISTANCE_M      # 2.50 D at 40 cm
NEAR_CLARITY_THRESHOLD   = 0.50
FAR_CLARITY_THRESHOLD    = 0.65                      # kept for disambiguator fallback

ACCOMMODATION_COMPENSATION_FRACTION = 0.30
PRESBYOPIA_SPHERE_FRACTION = 0.50
SPHERE_ROUND_STEP              = 0.25

# ── Feature Specification (Near-Only Protocol) ────────────────────────────────
FEATURE_COLS = [
    'near_min_font',
    'near_accuracy',
    'near_response_time',
    'latency_slope',        # [NOVEL] temporal biomarker
    'acc_reserve_ratio',    # [NOVEL] accommodation reserve
    'age',
    'cs_factor',
    'A_max',
]

REGRESSION_TARGET      = 'sphere'
CLASSIFICATION_TARGET  = 'label'

# ── Pipeline Variables (from config/config.yaml) ──────────────────────────────
USE_REAL_FOR_CTGAN         = _cfg.get('use_real_for_ctgan', False)
COMBINE_REAL_AND_SYNTHETIC = _cfg.get('combine_real_and_synthetic', False)
MIN_REAL_FOR_COMBINE       = _cfg.get('min_real_for_combine', 20)

REAL_DATA_RAW_PATH       = _cfg.get('real_data_raw_path', 'data/raw/real_participants.csv')
REAL_DATA_PROCESSED_PATH = _cfg.get('real_data_processed_path', 'data/real_participants_processed.csv')
SYNTHETIC_DATA_PATH      = _cfg.get('synthetic_data_path', 'data/hyperopia_dataset_ctgan.csv')
PHYSICS_DATA_PATH        = _cfg.get('physics_data_path', 'data/hyperopia_dataset.csv')

SEED_N        = _cfg.get('seed_n', 80)
TARGET_N      = _cfg.get('target_n', 500)
CTGAN_EPOCHS  = _cfg.get('ctgan_epochs', 300)
CTGAN_BATCH   = _cfg.get('ctgan_batch', 50)
RANDOM_STATE  = _cfg.get('random_state', 42)

UNCERTAINTY_REFERRAL_THRESHOLD = _cfg.get('uncertainty_referral_threshold', 1.50)

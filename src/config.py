"""
VisionScreen Pro — Central Configuration
All magic numbers extracted as named constants.

Clinical/physical constants are hardcoded (ISO-derived, should not change).
Pipeline variables are loaded from config/config.yaml (edit between runs).

Supports both myopia and hyperopia detection via dual-distance protocol:
  Near test: 40 cm (0.40 m) — ISO near-point standard
  Far test:  80 cm (0.80 m) — functional far acuity screening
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
NEAR_CLARITY_THRESHOLD   = 0.50                     # below = near failure (hyperopia signal)

FAR_DISTANCE_M           = 0.80                     # 80 cm — functional far acuity screening
REQUIRED_FAR_POWER       = 1 / FAR_DISTANCE_M       # 1.25 D at 80 cm
FAR_CLARITY_THRESHOLD    = 0.50                     # below = far failure (myopia signal)

MYOPIA_CLARITY_THRESHOLD = 0.50                     # far clarity < this → myopia flag
HYPEROPIA_CLARITY_THRESHOLD = 0.50                  # near clarity < this → hyperopia flag

ACCOMMODATION_COMPENSATION_FRACTION = 0.30          # heuristic, not from published formula
PRESBYOPIA_SPHERE_FRACTION = 0.50                   # heuristic
SPHERE_ROUND_STEP              = 0.25               # round to nearest 0.25 D

# ── Feature Specification (Dual-Distance Protocol) ────────────────────────────
FEATURE_COLS = [
    'near_min_font',
    'near_accuracy',
    'near_response_time',
    'latency_slope',
    'far_min_font',
    'far_accuracy',
    'far_response_time',
    'far_latency_slope',
    'age',
    'cs_factor',
    'A_max',
]

REGRESSION_TARGET      = 'sphere'
CLASSIFICATION_TARGET  = 'label'

# ── Pipeline Variables (from config/config.yaml) ──────────────────────────────
USE_REAL_FOR_CTGAN         = _cfg.get('use_real_for_ctgan', False)
COMBINE_REAL_AND_SYNTHETIC = _cfg.get('combine_real_and_synthetic', False)
TRAIN_ON_REAL              = _cfg.get('train_on_real', False)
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

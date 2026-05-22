"""
VisionScreen Pro — Hyperopia Component
Central configuration: all magic numbers extracted as named constants.
"""

# ── Physical / Clinical Constants ─────────────────────────────────────────────
NEAR_DISTANCE_M = 0.33
REQUIRED_NEAR_POWER = 1 / NEAR_DISTANCE_M  # ≈ 3.03 D
NEAR_CLARITY_THRESHOLD = 0.50
FAR_CLARITY_THRESHOLD = 0.65

# Fraction of A_max actually used for accommodation compensation.
# This is a tunable heuristic parameter — NOT from a published formula.
ACCOMMODATION_COMPENSATION_FRACTION = 0.30

SPHERE_ROUND_STEP = 0.25  # round predictions to nearest 0.25 D

# Uncertainty-based referral: refer to optometrist if 90% interval > this
UNCERTAINTY_REFERRAL_THRESHOLD = 1.50  # D

# ── Data Generation ───────────────────────────────────────────────────────────
SEED_N = 80          # small physics-based seed for CTGAN
TARGET_N = 500       # final synthetic dataset size
CTGAN_EPOCHS = 300
CTGAN_BATCH = 50
RANDOM_STATE = 42

# ── Feature Specification ─────────────────────────────────────────────────────
FEATURE_COLS = [
    'near_min_font',
    'near_accuracy',
    'near_response_time',
    'accuracy_gap',
    'latency_slope',       # [NOVEL] temporal biomarker
    'acc_reserve_ratio',   # [NOVEL] accommodation reserve
    'age_weighted_gap',    # [NOVEL] age-corrected gap
    'age',
    'cs_factor',
    'A_max',
]

REGRESSION_TARGET = 'sphere'
CLASSIFICATION_TARGET = 'label'

"""
VisionScreen Pro — Refractive Error Disambiguation Module
[NOVEL] Separates myopia, hyperopia, and presbyopia with an age-indexed decision rule.

Detection logic (dual-distance protocol):
  - Myopia:      poor far clarity (< 0.50) + good near clarity (>= 0.50)
  - Hyperopia:   poor near clarity (< 0.50) + good far clarity (>= 0.50)
  - Presbyopia:  age >= 40 + poor near + good far (age-related, not structural)
  - Mixed:       both near and far fail → refer
  - Normal:      both near and far pass

IMPORTANT: This module uses heuristic approximations, NOT validated clinical
formulae. Clinical validation against wavefront aberrometry data is required
before any clinical deployment.

Near-only protocol: When far_clarity is None, only hyperopia can be detected.
Myopia requires a far measurement.
"""

import numpy as np

from config import (
    NEAR_CLARITY_THRESHOLD, FAR_CLARITY_THRESHOLD, PRESBYOPIA_SPHERE_FRACTION,
)

# Add power progression model (Duane, 1922; updated Hamasaki 1956)
ADD_POWER_TABLE = {
    40: 0.75, 45: 1.25, 50: 1.75, 55: 2.25, 60: 2.75, 65: 3.00
}


def interpolate_add_power(age: float) -> float:
    """Interpolate expected presbyopic add power from age table."""
    ages = np.array(sorted(ADD_POWER_TABLE.keys()))
    adds = np.array([ADD_POWER_TABLE[a] for a in ages])
    return float(np.interp(age, ages, adds))


def disambiguate(age: float, near_clarity: float,
                 raw_sphere_estimate: float,
                 far_clarity: float = None,
                 pres_fraction: float = PRESBYOPIA_SPHERE_FRACTION) -> dict:
    """
    Separate myopia, structural hyperopia, and presbyopia.

    Parameters
    ----------
    age : float
        Patient age in years.
    near_clarity : float
        Near clarity score (0.0-1.0).
    raw_sphere_estimate : float
        Raw estimated sphere power (D) before disambiguation.
        Negative for myopia, positive for hyperopia.
    far_clarity : float or None
        Far clarity score (0.0-1.0). If None (near-only protocol):
          - Only hyperopia can be detected; myopia is undetectable.
    pres_fraction : float
        Fraction of expected add power attributed to presbyopia.
        Default from config. Parameterised here for sensitivity analysis.

    Returns
    -------
    dict with keys:
        - label: 'NORMAL', 'MYOPIA', 'HYPEROPIA', 'PRESBYOPIA',
                 'HYPEROPIA_PRESBYOPIA', 'MIXED_REFER', or 'UNCERTAIN_REFER'
        - structural_sphere: estimated structural component (D)
        - add_power: recommended near addition (D) if presbyopic component present
        - confidence: 'HIGH' / 'MODERATE' / 'LOW'
    """
    near_fail = near_clarity < NEAR_CLARITY_THRESHOLD

    if far_clarity is not None:
        far_fail = far_clarity < FAR_CLARITY_THRESHOLD
        far_ok = not far_fail
    else:
        far_fail = None
        far_ok = None

    # ── Near-only protocol (far_clarity is None) ─────────────────────────────
    if far_clarity is None:
        if not near_fail:
            return {'label': 'NORMAL', 'structural_sphere': 0.0,
                    'add_power': 0.0, 'confidence': 'HIGH'}
        # Near failure without far measurement — could be hyperopia or presbyopia
        if age < 40:
            # Young patient failing near: structural hyperopia
            return {
                'label': 'HYPEROPIA',
                'structural_sphere': max(0.0, raw_sphere_estimate),
                'add_power': 0.0,
                'confidence': 'HIGH' if raw_sphere_estimate > 0.5 else 'MODERATE',
            }
        # Age >= 40: cannot separate presbyopia from hyperopia without far
        return {
            'label': 'UNCERTAIN_REFER',
            'structural_sphere': max(0.0, raw_sphere_estimate),
            'add_power': interpolate_add_power(age),
            'confidence': 'LOW',
        }

    # ── Dual-distance protocol (far_clarity is provided) ─────────────────────

    # Case 1: Both near and far pass → NORMAL
    if not near_fail and far_ok:
        return {'label': 'NORMAL', 'structural_sphere': 0.0,
                'add_power': 0.0, 'confidence': 'HIGH'}

    # Case 2: Both near and far fail → MIXED (refer to optometrist)
    if near_fail and not far_ok:
        return {
            'label': 'MIXED_REFER',
            'structural_sphere': raw_sphere_estimate,
            'add_power': interpolate_add_power(age) if age >= 40 else 0.0,
            'confidence': 'LOW',
        }

    # Case 3: Near passes, far fails → MYOPIA
    if not near_fail and not far_ok:
        return {
            'label': 'MYOPIA',
            'structural_sphere': raw_sphere_estimate,  # negative diopters
            'add_power': 0.0,
            'confidence': 'HIGH' if abs(raw_sphere_estimate) > 0.5 else 'MODERATE',
        }

    # Case 4: Near fails, far passes → HYPEROPIA (or PRESBYOPIA if age >= 40)
    # near_fail AND far_ok
    if age < 40:
        # Young patient failing near: structural hyperopia only
        return {
            'label': 'HYPEROPIA',
            'structural_sphere': raw_sphere_estimate,
            'add_power': 0.0,
            'confidence': 'HIGH' if raw_sphere_estimate > 0.5 else 'MODERATE',
        }

    # Age >= 40: separate presbyopic from structural component
    expected_add = interpolate_add_power(age)

    # Corrected formula (plan.md Fix #2):
    # Heuristic: presbyopia accounts for ~50% of the observed near deficit
    residual_sphere = max(0.0,
                          raw_sphere_estimate - pres_fraction * expected_add)
    residual_sphere = round(residual_sphere * 4) / 4  # snap to 0.25 D

    if residual_sphere < 0.50:
        label, confidence = 'PRESBYOPIA', 'HIGH'
    elif residual_sphere < 1.50:
        label, confidence = 'HYPEROPIA_PRESBYOPIA', 'MODERATE'
    else:
        label, confidence = 'HYPEROPIA_PRESBYOPIA', 'HIGH'

    return {
        'label': label,
        'structural_sphere': residual_sphere,
        'add_power': expected_add,
        'confidence': confidence,
    }


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    cases = [
        # (age, near_clarity, sphere, far_clarity)
        (25, 0.80, -2.10, 0.30),    # young myope (good near, poor far)
        (25, 0.35, 2.10, 0.90),     # young hyperope (poor near, good far)
        (50, 0.40, 1.60, 0.88),     # presbyope + hyperope
        (52, 0.45, 0.80, 0.85),     # presbyopia only
        (30, 0.80, 0.10, 0.90),     # normal
        (45, 0.30, -1.50, 0.25),    # mixed (both fail)
        (25, 0.35, 2.10),           # young hyperope (no far_clarity)
        (50, 0.40, 1.60),           # presbyope (no far_clarity → UNCERTAIN)
    ]
    for case in cases:
        if len(case) == 4:
            age, nc, sphere, fc = case
            result = disambiguate(age, nc, sphere, far_clarity=fc)
            print(f"Age={age}, near={nc:.0%}, far={fc:.0%}, "
                  f"raw={sphere:+.2f}D -> {result['label']}")
        else:
            age, nc, sphere = case
            result = disambiguate(age, nc, sphere)
            print(f"Age={age}, near={nc:.0%}, far=None, "
                  f"raw={sphere:+.2f}D -> {result['label']}")

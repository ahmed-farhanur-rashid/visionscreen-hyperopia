"""
VisionScreen Pro — Presbyopia–Hyperopia Disambiguation Module
[NOVEL] Contribution 2: Formally separates structural hyperopia from
presbyopia with an age-indexed decision rule.

IMPORTANT: This module uses heuristic approximations, NOT validated clinical
formulae. Clinical validation against wavefront aberrometry data is required
before any clinical deployment. The PRESBYOPIA_SPHERE_FRACTION = 0.50 is a
conservative approximation that presbyopia accounts for ~50% of the observed
near deficit when mixed with structural hyperopia.

Corrected formula (plan.md Fix #2):
  residual_sphere = max(0.0, raw_sphere_estimate - 0.5 * expected_add)
  instead of subtracting the full add power, which conflates presbyopic add
  with sphere offset.
"""

import numpy as np

# Add power progression model (Duane, 1922; updated Hamasaki 1956)
ADD_POWER_TABLE = {
    40: 0.75, 45: 1.25, 50: 1.75, 55: 2.25, 60: 2.75, 65: 3.00
}

# Heuristic: presbyopia accounts for ~50% of the observed near deficit.
# This is a conservative approximation; not from a validated formula.
PRESBYOPIA_SPHERE_FRACTION = 0.50


def interpolate_add_power(age: float) -> float:
    """Interpolate expected presbyopic add power from age table."""
    ages = np.array(sorted(ADD_POWER_TABLE.keys()))
    adds = np.array([ADD_POWER_TABLE[a] for a in ages])
    return float(np.interp(age, ages, adds))


def disambiguate(age: float, near_clarity: float, far_clarity: float,
                 raw_sphere_estimate: float) -> dict:
    """
    Separate structural hyperopia from presbyopia.

    Parameters
    ----------
    age : float
        Patient age in years.
    near_clarity : float
        Near clarity score (0.0–1.0).
    far_clarity : float
        Far clarity score (0.0–1.0).
    raw_sphere_estimate : float
        Raw estimated sphere power (D) before disambiguation.

    Returns
    -------
    dict with keys:
        - label: 'NORMAL', 'HYPEROPIA', 'PRESBYOPIA', 'HYPEROPIA_PRESBYOPIA'
        - structural_sphere: estimated structural hyperopia component (D)
        - add_power: recommended near addition (D) if presbyopic component
        - confidence: 'HIGH' / 'MODERATE' / 'LOW'
    """
    near_fail = near_clarity < 0.50
    far_ok = far_clarity >= 0.65

    if not (near_fail and far_ok):
        return {
            'label': 'NORMAL',
            'structural_sphere': 0.0,
            'add_power': 0.0,
            'confidence': 'HIGH',
        }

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
                          raw_sphere_estimate - PRESBYOPIA_SPHERE_FRACTION * expected_add)
    residual_sphere = round(residual_sphere * 4) / 4  # snap to 0.25 D

    if residual_sphere < 0.50:
        label = 'PRESBYOPIA'
        confidence = 'HIGH'
    elif residual_sphere < 1.50:
        label = 'HYPEROPIA_PRESBYOPIA'
        confidence = 'MODERATE'  # ambiguous zone — refer to optometrist
    else:
        label = 'HYPEROPIA_PRESBYOPIA'
        confidence = 'HIGH'

    return {
        'label': label,
        'structural_sphere': residual_sphere,
        'add_power': expected_add,
        'confidence': confidence,
    }


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    cases = [
        (25, 0.35, 0.90, 2.10),  # young hyperope
        (50, 0.40, 0.88, 1.60),  # presbyope + hyperope
        (52, 0.45, 0.85, 0.80),  # presbyopia only
        (30, 0.80, 0.85, 0.10),  # normal
    ]
    for age, nc, fc, sphere in cases:
        result = disambiguate(age, nc, fc, sphere)
        print(f"Age={age}, near={nc:.0%}, far={fc:.0%}, "
              f"raw={sphere:+.2f}D → {result}")

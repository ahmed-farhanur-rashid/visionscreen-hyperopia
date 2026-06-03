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

Near-only protocol: far_clarity is optional. When absent (age >= 40),
returns UNCERTAIN_REFER because presbyopia cannot be separated from
hyperopia without a far measurement.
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
    Separate structural hyperopia from presbyopia.

    Parameters
    ----------
    age : float
        Patient age in years.
    near_clarity : float
        Near clarity score (0.0–1.0).
    raw_sphere_estimate : float
        Raw estimated sphere power (D) before disambiguation.
    far_clarity : float or None
        Far clarity score (0.0–1.0). If None (near-only protocol):
          - Age < 40: far_ok assumed True (physiologically justified —
            young hyperopes characteristically preserve far acuity)
          - Age >= 40: result is UNCERTAIN_REFER (cannot separate
            presbyopia from hyperopia without a far measurement)
    pres_fraction : float
        Fraction of expected add power attributed to presbyopia.
        Default from config. Parameterised here for sensitivity analysis.

    Returns
    -------
    dict with keys:
        - label: 'NORMAL', 'HYPEROPIA', 'PRESBYOPIA', 'HYPEROPIA_PRESBYOPIA',
                 or 'UNCERTAIN_REFER'
        - structural_sphere: estimated structural hyperopia component (D)
        - add_power: recommended near addition (D) if presbyopic component present
        - confidence: 'HIGH' / 'MODERATE' / 'LOW'
    """
    near_fail = near_clarity < NEAR_CLARITY_THRESHOLD

    if far_clarity is not None:
        far_ok = far_clarity >= FAR_CLARITY_THRESHOLD
    elif age < 40:
        far_ok = True   # physiological assumption: young hyperopes pass far
    else:
        far_ok = None   # ambiguous: cannot distinguish without far measurement

    # Age >= 40, no far measurement
    if far_ok is None:
        if not near_fail:
            return {'label': 'NORMAL', 'structural_sphere': 0.0,
                    'add_power': 0.0, 'confidence': 'HIGH'}
        return {
            'label': 'UNCERTAIN_REFER',
            'structural_sphere': max(0.0, raw_sphere_estimate),
            'add_power': interpolate_add_power(age),
            'confidence': 'LOW',
        }

    if not (near_fail and far_ok):
        return {'label': 'NORMAL', 'structural_sphere': 0.0,
                'add_power': 0.0, 'confidence': 'HIGH'}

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
        (25, 0.35, 2.10),   # young hyperope (no far_clarity)
        (50, 0.40, 1.60),   # presbyope + hyperope (no far_clarity → UNCERTAIN_REFER)
        (52, 0.45, 0.80),   # presbyopia only (no far_clarity → UNCERTAIN_REFER)
        (30, 0.80, 0.10),   # normal
        (25, 0.35, 2.10, 0.90),  # young hyperope WITH far_clarity
        (50, 0.40, 1.60, 0.88),  # presbyope + hyperope WITH far_clarity
    ]
    for case in cases:
        if len(case) == 4:
            age, nc, sphere, fc = case
            result = disambiguate(age, nc, sphere, far_clarity=fc)
            print(f"Age={age}, near={nc:.0%}, far={fc:.0%}, "
                  f"raw={sphere:+.2f}D → {result}")
        else:
            age, nc, sphere = case
            result = disambiguate(age, nc, sphere)
            print(f"Age={age}, near={nc:.0%}, far=None, "
                  f"raw={sphere:+.2f}D → {result}")

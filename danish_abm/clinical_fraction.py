"""Age-varying clinical fraction, and the infectiousness it implies."""
from __future__ import annotations

import numpy as np

DAVIES_ANCHOR_AGES = (15.0, 45.0, 75.0)
DAVIES_ANCHOR_VALUES = (0.21, 0.50, 0.69)

AGE_BAND_MIDPOINTS = np.array([5., 15., 25., 35., 45., 55., 65., 75.])


def coss(a, x1, y1, x2, y2, x3, y3):
    """Davies' cosine-smoothing function, Supplementary Table 2."""
    a = np.asarray(a, dtype=float)
    out = np.full(a.shape, np.nan, dtype=float)
    out[a <= x1] = y1
    out[a >= x3] = y3
    out[a == x2] = y2
    for lo, hi, v_lo, v_hi in ((x1, x2, y1, y2), (x2, x3, y2, y3)):
        m = (a > lo) & (a < hi)
        t = (a[m] - lo) / (hi - lo)
        out[m] = v_lo + (v_hi - v_lo) * (1.0 - np.cos(np.pi * t)) / 2.0
    if np.isnan(out).any():
        raise ValueError(
            f"coss left {int(np.isnan(out).sum())} age(s) unassigned: "
            f"{a[np.isnan(out)]}. The branches must tile the whole line.")
    return out


DAVIES_CLINICAL_FRACTION = coss(AGE_BAND_MIDPOINTS,
                                DAVIES_ANCHOR_AGES[0], DAVIES_ANCHOR_VALUES[0],
                                DAVIES_ANCHOR_AGES[1], DAVIES_ANCHOR_VALUES[1],
                                DAVIES_ANCHOR_AGES[2], DAVIES_ANCHOR_VALUES[2])

DAVIES_PUBLISHED_ANCHORS = {1: (0.21, 0.12, 0.31), 7: (0.69, 0.57, 0.82)}

DAVIES_VERIFIED = True

SUBCLINICAL_INFECTIOUSNESS = 0.35


def clinical_fraction_by_age(pop_by_age, target_asymptomatic_fraction):
    """Davies' shape, rescaled to Sah's population level."""
    w = np.asarray(pop_by_age, dtype=float)
    if w.shape != DAVIES_CLINICAL_FRACTION.shape:
        raise ValueError(
            f"expected {DAVIES_CLINICAL_FRACTION.size} age bands to match the Davies "
            f"profile, got {w.shape[0]}. The age variable is eight ten-year bands; a "
            f"mismatch here is the same class of defect as the stale I_bar boundaries.")
    w = w / w.sum()
    target = 1.0 - float(target_asymptomatic_fraction)

    lo, hi = np.log(DAVIES_CLINICAL_FRACTION), np.log1p(-DAVIES_CLINICAL_FRACTION)
    logit = lo - hi

    def mean_at(delta):
        return float((w / (1.0 + np.exp(-(logit + delta)))).sum())

    a, b = -20.0, 20.0
    if not (mean_at(a) <= target <= mean_at(b)):
        raise ValueError(f"target clinical fraction {target} is unreachable from the "
                         f"Davies profile by any logit shift")
    for _ in range(200):
        mid = 0.5 * (a + b)
        if mean_at(mid) < target:
            a = mid
        else:
            b = mid
    return 1.0 / (1.0 + np.exp(-(logit + 0.5 * (a + b))))


def infectiousness_by_age(pop_by_age, target_asymptomatic_fraction,
                          f_sub=SUBCLINICAL_INFECTIOUSNESS, normalise=True):
    """y_a + (1 - y_a) * f_sub, optionally normalised to a population mean of 1."""
    y = clinical_fraction_by_age(pop_by_age, target_asymptomatic_fraction)
    inf = y + (1.0 - y) * float(f_sub)
    if normalise:
        w = np.asarray(pop_by_age, dtype=float)
        w = w / w.sum()
        inf = inf / float((w * inf).sum())
    return inf


def verify_davies_clinical_fraction():
    """Refuse to run unless the profile still matches the article's published anchors."""
    if not DAVIES_VERIFIED:
        raise SystemExit(
            "DAVIES_CLINICAL_FRACTION has not been checked against Davies et al. 2020.")
    for i, (val, _lo, _hi) in DAVIES_PUBLISHED_ANCHORS.items():
        if abs(DAVIES_CLINICAL_FRACTION[i] - val) > 1e-9:
            raise SystemExit(
                f"band index {i} is {DAVIES_CLINICAL_FRACTION[i]}, but Davies et al. "
                f"2020 states {val}. The profile has drifted from its citation.")
    return True


def intermediate_sensitivity(pop_by_age, target_asymptomatic_fraction, n=201):
    """How much do the six UNVERIFIED intermediate values matter?"""
    out = []
    for f in np.linspace(-1.0, 1.0, n):
        y = DAVIES_CLINICAL_FRACTION.copy()
        width = np.interp(np.arange(8), [1, 7], [0.45, 0.18]) * y
        idx = [0, 2, 3, 4, 5, 6]
        y[idx] = np.clip(y[idx] + f * width[idx], 1e-6, 1 - 1e-6)
        saved = DAVIES_CLINICAL_FRACTION.copy()
        try:
            globals()["DAVIES_CLINICAL_FRACTION"] = y
            inf = infectiousness_by_age(pop_by_age, target_asymptomatic_fraction)
        finally:
            globals()["DAVIES_CLINICAL_FRACTION"] = saved
        out.append(float(inf[:2].mean() / inf[2:6].mean()))
    point = out[n // 2]
    return min(out), point, max(out)

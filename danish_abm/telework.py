"""Occupation-weighted withdrawal from the workplace: the sensitivity the uniform colleague
multiplier cannot express."""
from __future__ import annotations

import json
import os

import numpy as np

TELEWORK_PUBLISHED = {
    "isco1_managers":              0.76,
    "isco2_professionals":         0.71,
    "isco3_associate":             0.54,
    "isco4_clerical":              0.84,
    "isco5_service_sales":         0.26,
    "isco6_agricultural":          0.00,
    "isco7_craft":                 0.02,
    "isco8_operators":             0.02,
    "isco9_elementary":            0.02,
    "self_employed":               0.32,
    "_all_dependent_employment":   0.37,
    "_top_job_wage_quintile":      0.74,
    "_bottom_job_wage_quintile":   0.03,
}

TELEWORK_DEFAULT = {
    "131": 0.76,
    "132": 0.71,
    "133": 0.54,
    "134": 0.25,
    "135": 0.02,
    "111": 0.32, "112": 0.32, "113": 0.32, "114": 0.32, "120": 0.32,
}

MODES = ("weighted", "literal")
SOURCES = ("socio13", "disco")

_HERE = os.path.dirname(os.path.abspath(__file__))
DISCO_TABLE_DEFAULT = os.path.join(os.path.dirname(_HERE), "wfh_trial",
                                   "data", "eligible_occupations_4digit.csv")
DISCO_MISSING = 999999


def load_disco_table(path=None):
    """{4-digit ISCO-08 code (str): tau (float, NaN = no index)} and the rule-2 set."""
    import csv
    path = path or os.environ.get("ABM_TELEWORK_DISCO_TABLE") or DISCO_TABLE_DEFAULT
    tau, rule2, elig = {}, set(), {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            k = str(r["isco08_4digit"]).zfill(4)
            v = r["telework_index_3digit"].strip()
            if str(r["reason"]).startswith("rule 2"):
                tau[k] = 0.0
                rule2.add(k)
            else:
                tau[k] = float(v) if v else float("nan")
            elig[k] = str(r["eligible"]).strip() in ("1", "True", "true")
    if not tau:
        raise ValueError(f"{path} has no rows")
    return {"tau": tau, "rule2": rule2, "eligible": elig, "path": path}


def disco_to_isco4(disco):
    """DISCO-08 (6 digits, integer; armed forces lose their leading zero) -> 4-digit ISCO-08
    string; '' for missing (NaN or 999999)."""
    d = np.asarray(disco, dtype=float)
    out = np.full(d.shape, "", dtype=object)
    ok = np.isfinite(d) & (d != DISCO_MISSING) & (d >= 0)
    out[ok] = [str(int(x)).zfill(6)[:4] for x in d[ok]]
    return out


def agent_teleworkability_disco(disco, exposure, table=None):
    """tau per agent from DISCO-08. Returns (tau, filled_mask, mean_tau, info)."""
    table = table or load_disco_table()
    isco4 = disco_to_isco4(disco)
    exposure = np.asarray(exposure, dtype=float)
    tau = np.array([table["tau"].get(k, np.nan) if k else np.nan for k in isco4], dtype=float)
    coded = np.isfinite(tau)
    w = exposure[coded]
    mean_tau = float(np.average(tau[coded], weights=w)) if coded.any() and w.sum() > 0 \
        else float(np.nanmean(tau)) if coded.any() else 0.0
    filled = ~coded
    tau[filled] = mean_tau
    present = isco4 != ""
    info = {"n_missing_code": int((~present).sum()),
            "n_code_not_in_table": int(sum(1 for k in isco4[present] if k not in table["tau"])),
            "n_no_index": int(sum(1 for k in isco4[present]
                                  if k in table["tau"] and not np.isfinite(table["tau"][k]))),
            "n_rule2_tau0": int(sum(1 for k in isco4[present] if k in table["rule2"])),
            "table": table["path"]}
    return tau, filled, mean_tau, info


def disco_eligible(disco, table=None, cutoff=None):
    """Trial eligibility by occupation: True when the 4-digit unit group is eligible in the
    table. Missing codes are not eligible."""
    table = table or load_disco_table()
    isco4 = disco_to_isco4(disco)
    if cutoff is None:
        return np.array([bool(table["eligible"].get(k, False)) if k else False for k in isco4])
    c = float(cutoff)
    ok = {k: (k not in table["rule2"]) and np.isfinite(v) and v >= c - 1e-9
          for k, v in table["tau"].items()}
    return np.array([bool(ok.get(k, False)) if k else False for k in isco4])


def load_weights(path=None):
    path = path or os.environ.get("ABM_TELEWORK_WEIGHTS")
    if not path:
        return dict(TELEWORK_DEFAULT)
    with open(path) as fh:
        raw = json.load(fh)
    out = {}
    for k, v in raw.items():
        if str(k).startswith("_"):
            continue
        out[str(int(float(k)))] = float(v)
    return out


def agent_teleworkability(codes, exposure, weights=None):
    """tau per agent. `codes` are SOCIO13 values (NaN allowed); `exposure` is each agent's
    colleague exposure (sum of B_n over colleague links), used to weight the mean that fills
    uncoded agents. Returns (tau, filled_mask, mean_tau)."""
    weights = weights or load_weights()
    codes = np.asarray(codes, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    tau = np.full(codes.shape, np.nan)
    ok = np.isfinite(codes)
    keys = np.where(ok, codes, -1).astype(np.int64).astype(str)
    for k, v in weights.items():
        tau[keys == k] = v
    coded = np.isfinite(tau)
    w = exposure[coded]
    mean_tau = float(np.average(tau[coded], weights=w)) if coded.any() and w.sum() > 0 \
        else float(np.nanmean(tau)) if coded.any() else 0.0
    filled = ~coded
    tau[filled] = mean_tau
    return tau, filled, mean_tau


def _iter_edges(edges, chunk):
    """Yield (src, dst, w) chunks from a (src, dst, w) triple or from a callable that returns
    an iterator of such chunks (the simulator passes a callable so the 201M colleague edges
    are never materialised as one long-typed copy on the GPU)."""
    if callable(edges):
        yield from edges()
        return
    src, dst, w = edges
    n = len(src)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        yield src[s:e], dst[s:e], w[s:e]


def weighted_mean_presence(p, edges, chunk=50_000_000):
    """sum(w p_i p_j) / sum(w) over the colleague edges. numpy or torch."""
    try:
        import torch
        is_t = isinstance(p, torch.Tensor)
    except ImportError:
        is_t = False
    num = 0.0
    den = 0.0
    for src, dst, w in _iter_edges(edges, chunk):
        if is_t:
            pp = p[src.long()].float() * p[dst.long()].float()
            ww = w.float()
            num += float((pp * ww).sum())
            den += float(ww.sum())
        else:
            pp = p[src] * p[dst]
            num += float((pp * w).sum())
            den += float(w.sum())
    return num / den if den > 0 else float("nan")


def presence_from_k(tau, k):
    p = 1.0 - k * tau
    return p.clip(0.0, 1.0) if hasattr(p, "clip") else p.clamp(0.0, 1.0)


def solve_presence(tau, edges, m_target, mode="weighted", tol=1e-4, max_iter=60):
    """Presence per agent such that the exposure-weighted mean of p_i p_j is m_target."""
    if not 0 < m_target <= 1:
        raise ValueError(f"m_target must be in (0, 1], got {m_target}")
    if mode == "literal":
        p = presence_from_k(tau, 1.0)
        return 1.0, p, weighted_mean_presence(p, edges)
    if mode != "weighted":
        raise ValueError(f"unknown mode {mode!r}; use one of {MODES}")
    tmax = float(tau.max())
    if tmax <= 0:
        raise ValueError("every tau is 0; nothing to distribute")
    k_lo, k_hi = 0.0, 1.0 / tmax
    p_hi = presence_from_k(tau, k_hi)
    m_hi = weighted_mean_presence(p_hi, edges)
    if m_hi > m_target + tol:
        raise ValueError(
            f"target colleague multiplier {m_target:.3f} is below what full withdrawal of "
            f"the teleworkable share can deliver ({m_hi:.3f}); the tau table cannot "
            f"express this reduction")
    for _ in range(max_iter):
        k = 0.5 * (k_lo + k_hi)
        p = presence_from_k(tau, k)
        m = weighted_mean_presence(p, edges)
        if abs(m - m_target) < tol:
            return k, p, m
        if m > m_target:
            k_lo = k
        else:
            k_hi = k
    return k, p, m


def report(tau, p, codes, k, m_target, achieved, mean_tau, filled, exposure, labels=None,
           code_name="socio13"):
    """Presence by code (SOCIO13, or DISCO major group), exposure-weighted."""
    codes = np.asarray(codes, dtype=float)
    p = np.asarray(p, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    rows = []
    for c in sorted(set(codes[np.isfinite(codes)].astype(int))):
        m = codes == c
        we = exposure[m]
        rows.append({code_name: int(c), "code": int(c), "label": (labels or {}).get(str(c), ""),
                     "n": int(m.sum()),
                     "n_with_colleagues": int((we > 0).sum()),
                     "tau": float(tau[m].mean()),
                     "presence": float(p[m].mean()),
                     "presence_exposure_weighted": float(np.average(p[m], weights=we))
                     if we.sum() > 0 else float("nan")})
    return {"mode_note": "presence p_i = clip(1 - k*tau_i, 0, 1); a colleague link carries p_i*p_j",
            "k": float(k), "m_target": float(m_target), "achieved_mean": float(achieved),
            "mean_tau_fill": float(mean_tau), "n_filled_with_mean": int(np.asarray(filled).sum()),
            "code_name": code_name, "by_socio13": rows}

"""The emulated two-stage randomised trial."""
from __future__ import annotations

import numpy as np

EFFECTS = ("direct", "indirect", "total", "overall")


def strata_of(muni_codes_unique, pop_by_muni, region_of=None):
    """Stratum per municipality: region x population tertile within region."""
    codes = np.asarray(muni_codes_unique)
    if region_of is None:
        from danish_abm.substeps.transmission.transition import municipality_region
        region_of = municipality_region
    reg = np.array([region_of(int(c)) for c in codes])
    st = np.zeros(len(codes), dtype=np.int64)
    for r in np.unique(reg):
        m = np.where(reg == r)[0]
        if len(m) >= 3:
            ranks = np.argsort(np.argsort(pop_by_muni[m], kind="stable"), kind="stable")
            tert = (3 * ranks) // len(m)
        else:
            tert = np.zeros(len(m), dtype=np.int64)
        st[m] = r * 3 + tert
    return st


def load_strata(path):
    """{municipality code: stratum} from a pre-specified strata file."""
    import csv
    with open(path, newline="") as fh:
        return {int(r["municipality_code"]): int(r["stratum"]) for r in csv.DictReader(fh)}


def assign(muni, eligible, seed, region_of=None, strata=None, exclude=()):
    """Two-stage assignment for one parameter draw."""
    muni = np.asarray(muni)
    eligible = np.asarray(eligible, dtype=bool)
    codes, inv = np.unique(muni, return_inverse=True)
    pop = np.bincount(inv).astype(float)
    if strata is not None:
        missing = [int(c) for c in codes if int(c) not in strata]
        if missing:
            raise ValueError(f"municipalities {missing} have no stratum in the strata file")
        st = np.array([strata[int(c)] for c in codes], dtype=np.int64)
    else:
        st = strata_of(codes, pop, region_of)
    excl_code = np.isin(codes.astype(np.int64), np.asarray(list(exclude), dtype=np.int64))
    unknown = set(int(x) for x in exclude) - set(int(c) for c in codes)
    if unknown:
        raise ValueError(f"excluded municipalities {sorted(unknown)} are not in the population")
    st = np.where(excl_code, -1, st)
    rng = np.random.default_rng(seed)
    interv_code = np.zeros(len(codes), dtype=bool)
    for s in np.unique(st[st >= 0]):
        m = rng.permutation(np.where(st == s)[0])
        k = len(m) // 2 + (int(rng.random() < 0.5) if len(m) % 2 else 0)
        interv_code[m[:k]] = True
    interv = interv_code[inv]
    u = np.full(len(muni), np.inf)
    sel = interv & eligible
    u[sel] = rng.random(int(sel.sum()))
    return {"codes": codes, "interv_muni": interv_code, "interv": interv, "u": u,
            "stratum": st, "cluster": inv, "eligible": eligible,
            "excluded": excl_code[inv]}


def _ht(y, mask, p, wstar):
    """Horvitz-Thompson total and Hajek mean of y over `mask`, selection probability p."""
    w = wstar[mask] / p
    s = float((w * y[mask]).sum())
    return s, (s / float(w.sum()) if w.sum() > 0 else np.nan)


def buchanan(y, cluster, interv, treated, eligible, alpha, weighting="person"):
    """The four effects among ELIGIBLE workers, per Buchanan et al. p.943."""
    y = np.asarray(y, float)
    e = np.asarray(eligible, bool)
    C = np.asarray(interv, bool)
    A = np.asarray(treated, bool)
    cl = np.asarray(cluster)
    n_cl = int(cl.max()) + 1
    clusters_c = np.zeros(n_cl, bool)
    clusters_c[cl[C]] = True
    pc = clusters_c[np.unique(cl[e])].mean()
    if weighting == "person":
        wstar = np.full(len(y), 1.0 / e.sum())
    else:
        n_i = np.bincount(cl[e], minlength=n_cl).astype(float)
        I = int((n_i > 0).sum())
        wstar = np.where(e, 1.0 / (I * np.maximum(n_i[cl], 1)), 0.0)
    t11 = e & C & A
    t10 = e & C & ~A
    t00 = e & ~C
    t1 = e & C
    ht11, hj11 = _ht(y, t11, pc * alpha, wstar)
    ht10, hj10 = _ht(y, t10, pc * (1 - alpha), wstar)
    ht00, hj00 = _ht(y, t00, 1 - pc, wstar)
    ht1, hj1 = _ht(y, t1, pc, wstar)
    out = {}
    for name, (a_ht, a_hj, b_ht, b_hj) in {
            "direct": (ht11, hj11, ht10, hj10), "indirect": (ht10, hj10, ht00, hj00),
            "total": (ht11, hj11, ht00, hj00), "overall": (ht1, hj1, ht00, hj00)}.items():
        out[name] = {"ht": a_ht - b_ht, "hajek": a_hj - b_hj,
                     "hajek_rr": a_hj / b_hj if b_hj > 0 else np.nan,
                     "risk_a": a_hj, "risk_b": b_hj}
    return out


def cluster_contrast(y, cluster, interv, mask, weighting="person"):
    """Y(1) - Y(0) for a group nobody in which is ever treated (e.g. non-workers): members of
    intervention clusters vs members of control clusters (Hajek)."""
    y = np.asarray(y, float)
    m = np.asarray(mask, bool)
    C = np.asarray(interv, bool)
    cl = np.asarray(cluster)
    if weighting == "person":
        a = y[m & C].mean() if (m & C).any() else np.nan
        b = y[m & ~C].mean() if (m & ~C).any() else np.nan
    else:
        def cmean(sel):
            if not sel.any():
                return np.nan
            s = np.bincount(cl[sel], weights=y[sel])
            k = np.bincount(cl[sel]).astype(float)
            ok = k > 0
            return float((s[ok] / k[ok]).mean())
        a, b = cmean(m & C), cmean(m & ~C)
    return {"rd": a - b, "rr": a / b if b > 0 else np.nan, "risk_a": a, "risk_b": b}


def paired(y_trial, y_none, mask, cluster=None, weighting="person"):
    """The model's estimand for a group: the same people, trial run vs run without the
    intervention."""
    m = np.asarray(mask, bool)
    if not m.any():
        return {"rd": np.nan, "rr": np.nan, "risk_a": np.nan, "risk_b": np.nan}
    yt, yn = np.asarray(y_trial, float), np.asarray(y_none, float)
    if weighting == "person" or cluster is None:
        a, b = yt[m].mean(), yn[m].mean()
    else:
        cl = np.asarray(cluster)[m]
        k = np.bincount(cl).astype(float)
        ok = k > 0
        a = float((np.bincount(cl, weights=yt[m])[ok] / k[ok]).mean())
        b = float((np.bincount(cl, weights=yn[m])[ok] / k[ok]).mean())
    return {"rd": a - b, "rr": a / b if b > 0 else np.nan, "risk_a": a, "risk_b": b}

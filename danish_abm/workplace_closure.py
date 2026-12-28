"""Closing a share of whole workplaces: the experiment of the indirect-protection paper."""
from __future__ import annotations

import json
import os

import numpy as np

MODES = ("random", "office", "even", "stayhome")
SIZE_BANDS = ((2, 15), (16, 63), (64, 10**9))


def env_config():
    mode = (os.environ.get("ABM_WP_MODE") or "").strip().lower()
    if not mode:
        return None
    if mode not in MODES:
        raise ValueError(f"ABM_WP_MODE={mode!r}; expected one of {MODES}")
    dose = float(os.environ.get("ABM_WP_DOSE", "0.4"))
    if not 0.0 <= dose <= 1.0:
        raise ValueError(f"ABM_WP_DOSE={dose} must be in [0, 1]")
    seed = int(os.environ.get("ABM_WP_SEED", "0"))
    cfg = {"mode": mode, "dose": dose, "seed": seed,
           "report": os.environ.get("ABM_WP_REPORT")}
    if mode == "stayhome":
        path = os.environ.get("ABM_WP_ASSIGN")
        if not path or not os.path.exists(path):
            raise ValueError(f"ABM_WP_MODE=stayhome needs ABM_WP_ASSIGN (got {path!r})")
        alpha = float(os.environ.get("ABM_WP_ALPHA", "nan"))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"ABM_WP_ALPHA={alpha} must be in [0, 1]")
        sd = (os.environ.get("ABM_WP_START_DATE") or "").strip() or None
        if sd is not None:
            from datetime import date
            date.fromisoformat(sd)
        cfg.update(assign=path, alpha=alpha, start_date=sd,
                   hh_mult=float(os.environ.get("ABM_WP_HH_MULT", "1")),
                   nb_mult=float(os.environ.get("ABM_WP_NB_MULT", "1")))
    return cfg


def stayhome_plan(cfg, src, dst, w, n):
    """Treated agents and a report for the stay-home arm. src/dst/w are colleague links."""
    u = np.load(cfg["assign"])["u"]
    if len(u) < n:
        raise ValueError(f"{cfg['assign']} has {len(u):,} agents, the run has {n:,}")
    treated = np.asarray(u[:n] < cfg["alpha"])
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    w = np.asarray(w, dtype=float)
    cut = treated[src] | treated[dst]
    eligible_in_interv = np.isfinite(u[:n])
    rep = {"mode": "stayhome", "alpha": cfg["alpha"], "assign": cfg["assign"],
           "hh_mult": cfg["hh_mult"], "nb_mult": cfg["nb_mult"],
           "n_treated": int(treated.sum()),
           "eligible_in_intervention": int(eligible_in_interv.sum()),
           "treated_share_of_eligible_in_intervention":
               float(treated[eligible_in_interv].mean()) if eligible_in_interv.any() else 0.0,
           "colleague_links_cut": int(cut.sum()),
           "removed_fraction": float(w[cut].sum() / w.sum()) if w.sum() > 0 else 0.0,
           "workers_closed_share": float(treated.mean())}
    return {"agent_closed": treated, "even_mult": 1.0, "report": rep}


def workplace_ids(src, dst, n, given=None):
    """Workplace id per agent (-1 = no colleague link). `given` overrides."""
    if given is not None:
        wp = np.asarray(given, dtype=np.int64).copy()
        wp[~np.isfinite(np.asarray(given, dtype=float))] = -1
        return wp
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    g = coo_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    has = np.zeros(n, dtype=bool)
    has[src] = True
    has[dst] = True
    wp = np.where(has, lab, -1).astype(np.int64)
    uniq, inv = np.unique(wp[has], return_inverse=True)
    wp[has] = inv
    return wp


def _sizes(wp):
    W = int(wp.max()) + 1 if (wp >= 0).any() else 0
    return np.bincount(wp[wp >= 0], minlength=W)


def draw_random(wp, dose, seed):
    """Closed flag per workplace: within each size band, workplaces in random order until the
    closed ones hold `dose` of the band's workers (the last workplace is included when that
    brings the share closer to the target)."""
    sizes = _sizes(wp)
    W = len(sizes)
    closed = np.zeros(W, dtype=bool)
    rng = np.random.default_rng(seed)
    for lo, hi in SIZE_BANDS:
        ids = np.where((sizes >= lo) & (sizes <= hi))[0]
        if len(ids) == 0 or dose <= 0:
            continue
        ids = rng.permutation(ids)
        target = dose * sizes[ids].sum()
        cum = np.cumsum(sizes[ids])
        k = int(np.searchsorted(cum, target))
        if k < len(ids):
            prev = cum[k - 1] if k > 0 else 0
            k = k + 1 if abs(cum[k] - target) < abs(prev - target) else k
        closed[ids[:k]] = True
    return closed


def edge_weight_by_workplace(wp, src, dst, w):
    """Total transmission weight of colleague links inside each workplace."""
    W = int(wp.max()) + 1 if (wp >= 0).any() else 0
    ws = wp[np.asarray(src, dtype=np.int64)]
    ok = ws >= 0
    return np.bincount(ws[ok], weights=np.asarray(w, dtype=float)[ok], minlength=W)


def removed_fraction(closed, wp, src, dst, w):
    wt = edge_weight_by_workplace(wp, src, dst, w)
    tot = wt.sum()
    return float(wt[closed].sum() / tot) if tot > 0 else 0.0


def draw_office(wp, tau_agent, target_removed, src, dst, w):
    """Close the most teleworkable workplaces until `target_removed` of the
    transmission-weighted colleague contact is gone."""
    sizes = _sizes(wp)
    W = len(sizes)
    has = wp >= 0
    tau_sum = np.bincount(wp[has], weights=np.asarray(tau_agent, float)[has], minlength=W)
    mean_tau = np.divide(tau_sum, sizes, out=np.zeros(W), where=sizes > 0)
    wt = edge_weight_by_workplace(wp, src, dst, w)
    tot = wt.sum()
    closed = np.zeros(W, dtype=bool)
    if tot <= 0 or target_removed <= 0:
        return closed, mean_tau
    order = np.argsort(-mean_tau, kind="stable")
    cum = np.cumsum(wt[order]) / tot
    k = int(np.searchsorted(cum, target_removed))
    if k < W:
        prev = cum[k - 1] if k > 0 else 0.0
        k = k + 1 if abs(cum[k] - target_removed) < abs(prev - target_removed) else k
    closed[order[:k]] = True
    return closed, mean_tau


def plan(cfg, src, dst, w, n, socio13=None, given_wp=None):
    """Everything the simulator needs, computed once: per-agent closed flag (random, office),
    the even-cut multiplier, and a report."""
    if cfg["mode"] == "stayhome":
        return stayhome_plan(cfg, src, dst, w, n)
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    w = np.asarray(w, dtype=float)
    if cfg["mode"] == "office" and socio13 is None:
        raise ValueError("workplace closure mode 'office' needs socio13 in agents.parquet")
    wp = workplace_ids(src, dst, n, given_wp)
    sizes = _sizes(wp)
    rand_closed = draw_random(wp, cfg["dose"], cfg["seed"])
    f_rand = removed_fraction(rand_closed, wp, src, dst, w)
    has = wp >= 0
    workers = int(has.sum())
    rep = {"mode": cfg["mode"], "dose": cfg["dose"], "seed": cfg["seed"],
           "n_workplaces": int(len(sizes)), "n_workers": workers,
           "random_removed_fraction": f_rand,
           "workplace_source": ("agents.parquet workplace_id" if given_wp is not None
                                else "colleague-graph components")}
    agent_closed = np.zeros(n, dtype=bool)
    even_mult = 1.0
    if cfg["mode"] == "random":
        closed = rand_closed
        agent_closed[has] = closed[wp[has]]
    elif cfg["mode"] == "office":
        from danish_abm import telework as TW
        codes = np.full(n, np.nan) if socio13 is None else np.asarray(socio13, float)
        expo = np.bincount(src, weights=w, minlength=n) + np.bincount(dst, weights=w, minlength=n)
        tau, _filled, _m = TW.agent_teleworkability(codes, expo)
        closed, mean_tau = draw_office(wp, tau, f_rand, src, dst, w)
        agent_closed[has] = closed[wp[has]]
        rep["office_mean_tau_closed"] = float(np.average(mean_tau[closed], weights=sizes[closed])) \
            if closed.any() else float("nan")
        rep["office_mean_tau_open"] = float(np.average(mean_tau[~closed], weights=sizes[~closed])) \
            if (~closed).any() else float("nan")
    else:
        closed = np.zeros(len(sizes), dtype=bool)
        even_mult = 1.0 - f_rand
    rep["removed_fraction"] = (removed_fraction(closed, wp, src, dst, w)
                               if cfg["mode"] != "even" else f_rand)
    rep["workers_closed_share"] = float(agent_closed[has].mean()) if workers else 0.0
    rep["even_multiplier"] = even_mult
    by_band = []
    for lo, hi in SIZE_BANDS:
        m = (sizes >= lo) & (sizes <= hi)
        nb = int(sizes[m].sum())
        by_band.append({"band": f"{lo}-{hi if hi < 10**9 else '+'}", "workers": nb,
                        "closed_share": float(sizes[m & closed].sum() / nb) if nb else 0.0})
    rep["by_size_band"] = by_band
    return {"wp": wp, "agent_closed": agent_closed, "even_mult": even_mult, "report": rep}


def write_report(rep, path):
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(rep, fh, indent=1)

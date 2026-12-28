#!/usr/bin/env python
"""Turn per-person run files into the numbers behind every figure."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

AGE3 = ["0-19", "20-69", "70+"]
LAYERS = ["family", "household", "neighbourhood", "workplace", "school", "community"]


def q(x):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    return float(np.median(x)), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)), len(x)


def summarise(rows, keys):
    df = pd.DataFrame(rows)
    out = []
    for k, g in df.groupby(keys, sort=False):
        for col in [c for c in df.columns if c not in keys + ["run"]]:
            m, lo, hi, n = q(g[col].to_numpy(dtype=float))
            out.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)),
                            metric=col, median=m, lo=lo, hi=hi, n_draws=n))
    return pd.DataFrame(out)


class Population:
    def __init__(self, pop_dir):
        ag = pd.read_parquet(os.path.join(pop_dir, "agents.parquet"))
        self.n = len(ag)
        self.age = ag["age_group"].to_numpy().astype(int)
        self.age3 = np.where(self.age <= 1, 0, np.where(self.age <= 6, 1, 2))
        inc = ag["income_level"].astype(str).str.extract(r"(\d)")[0]
        self.income = pd.to_numeric(inc, errors="coerce").fillna(0).to_numpy().astype(int)
        from wfh_trial import population as popio
        hh = np.column_stack(popio.layer_edges(pop_dir, "household"))
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        g = coo_matrix((np.ones(len(hh)), (hh[:, 0], hh[:, 1])), shape=(self.n, self.n))
        _, self.hh = connected_components(g, directed=False)
        self.hh_size = np.bincount(self.hh)[self.hh]
        stg = os.path.join(pop_dir, "disease_stages.csv")
        self.seed = (np.loadtxt(stg) != 0) if os.path.exists(stg) else np.zeros(self.n, bool)

    def hh_count(self, flag):
        """Number of OTHER household members with `flag`."""
        tot = np.bincount(self.hh, weights=flag.astype(float))[self.hh]
        return (tot - flag).astype(int)


def load(path, pop):
    d = np.load(path, allow_pickle=False)
    it = d["infected_time"]
    nd = int(d["n_days"])
    if "stage_t0" in d.files:
        d0 = int(d["snapshot_day"])
        risk = d["stage_t0"] == 0
        inf = risk & (it >= d0) & (it < nd)
    else:
        d0 = 0
        risk = ~pop.seed
        inf = (it >= 0) & (it < nd) & ~pop.seed
    r = {"inf": inf, "risk": risk, "day0": d0,
         "worker": d["colleague_degree"] > 0,
         "closed": d["wp_closed"] if "wp_closed" in d.files else np.zeros(pop.n, bool),
         "hosp": np.where(inf, d["exp_hosp"], 0.0) if "exp_hosp" in d.files else None,
         "death": np.where(inf, d["exp_death"], 0.0) if "exp_death" in d.files else None,
         "det": d["detected_day"] if "detected_day" in d.files else None,
         "gp": d["group_pressure"] if "group_pressure" in d.files else None,
         "n_imported": int(d["n_imported"]) if "n_imported" in d.files else 0,
         "nd": nd, "it": it,
         "daily": {k: d[k] for k in ("daily_hosp", "daily_deaths") if k in d.files}}
    if "wp_report" in d.files:
        r["wp_report"] = json.loads(str(d["wp_report"]))
    return r


def prot(arm_sum, base_sum):
    return 1.0 - arm_sum / base_sum if base_sum > 0 else np.nan


def per_draw(runs_dir, pop, arms):
    """All per-draw rows for every figure."""
    base_files = sorted(glob.glob(os.path.join(runs_dir, "baseline", "run_*.npz")))
    R = {k: [] for k in ("fig2a", "fig2b", "fig2c", "fig3", "supp_shuffle", "supp_office",
                         "supp_ladder", "supp_income", "fig1_sar", "fig1_hhrate",
                         "fig1_age", "fig1_curve", "headline", "checks")}
    for bf in base_files:
        run = int(os.path.basename(bf)[4:7])
        B = load(bf, pop)
        nonw = ~B["worker"]
        R["fig1_age"].append({"run": run, **{f"ar_age{a}": float(B["inf"][pop.age == a].mean())
                                             for a in range(8)}})
        R["fig1_curve"].extend(curve_rows(B, run))
        R["fig1_sar"].extend(sar_rows(B, pop, run))
        R["fig1_hhrate"].extend(hh_rate_rows(B, pop, run))
        R["checks"].append({"run": run, "arm": "baseline", "infections": int(B["inf"].sum()),
                            "imported": B["n_imported"],
                            "imported_share": B["n_imported"] / max(int(B["inf"].sum()), 1)})
        for arm in arms:
            f = os.path.join(runs_dir, arm, f"run_{run:03d}.npz")
            if arm == "baseline" or not os.path.exists(f):
                continue
            A = load(f, pop)
            rep = A.get("wp_report", {})
            R["checks"].append({"run": run, "arm": arm, "infections": int(A["inf"].sum()),
                                "imported": A["n_imported"],
                                "removed_fraction": rep.get("removed_fraction", np.nan),
                                "workers_closed_share": rep.get("workers_closed_share", np.nan)})
            if arm.startswith("shuffle_"):
                continue
            R["fig2a"].extend(fig2a_rows(A, B, pop, run, arm))
            if arm.startswith("random_"):
                R["fig2b"].extend(fig2b_rows(A, B, pop, run, arm))
                R["supp_ladder"].extend(ladder_rows(A, B, pop, run, arm))
                R["supp_income"].extend(income_rows(A, B, pop, run, arm))
            if B["gp"] is not None and A["gp"] is not None:
                R["fig2c"].extend(fig2c_rows(A, B, run, arm))
            if arm in ("random_40", "even_40"):
                R["fig3"].extend(nonworker_rows(A, B, pop, run, f"abm_{arm}"))
            if arm in ("random_40", "office_40"):
                R["supp_office"].extend(fig2a_rows(A, B, pop, run, arm))
                R["supp_office"].extend(income_rows(A, B, pop, run, arm))
            if arm == "random_40":
                R["headline"].append(headline_row(A, B, pop, run))
        sb = os.path.join(runs_dir, "shuffle_baseline", f"run_{run:03d}.npz")
        sa = os.path.join(runs_dir, "shuffle_random_40", f"run_{run:03d}.npz")
        if os.path.exists(sb) and os.path.exists(sa):
            SB, SA = load(sb, pop), load(sa, pop)
            R["supp_shuffle"].extend(nonworker_rows(SA, SB, pop, run, "shuffled"))
            R["supp_shuffle"].extend(one_worker_rows(SA, SB, pop, run, "shuffled"))
            R["supp_shuffle"].extend(nonworker_rows(load(os.path.join(runs_dir, "random_40",
                                     f"run_{run:03d}.npz"), pop), B, pop, run, "register"))
            R["supp_shuffle"].extend(one_worker_rows(load(os.path.join(runs_dir, "random_40",
                                     f"run_{run:03d}.npz"), pop), B, pop, run, "register"))
    return R


def _outcomes(X, m):
    out = {"infections": float(X["inf"][m].sum())}
    if X["hosp"] is not None:
        out["admissions"] = float(X["hosp"][m].sum())
        out["deaths"] = float(X["death"][m].sum())
    return out


def fig2a_rows(A, B, pop, run, arm):
    rows = []
    nonw = ~A["worker"]
    groups = {f"non-worker {AGE3[k]}": nonw & (pop.age3 == k) for k in range(3)}
    groups["worker, open workplace"] = A["worker"] & ~A["closed"]
    groups["worker, closed workplace"] = A["worker"] & A["closed"]
    for g, m in groups.items():
        if m.sum() == 0:
            continue
        oa, ob = _outcomes(A, m), _outcomes(B, m)
        rows.append({"run": run, "arm": arm, "group": g, "n": int(m.sum()),
                     **{f"protection_{k}": prot(oa[k], ob[k]) for k in oa},
                     "attack_baseline": ob["infections"] / m.sum()})
    c, o = A["worker"] & A["closed"], A["worker"] & ~A["closed"]
    if c.sum() and o.sum():
        ar_c, ar_o = A["inf"][c].mean(), A["inf"][o].mean()
        rows.append({"run": run, "arm": arm, "group": "direct (closed vs open workers)",
                     "n": int(c.sum()), "protection_infections": 1 - ar_c / ar_o if ar_o else np.nan})
    return rows


def fig2b_rows(A, B, pop, run, arm):
    """Non-workers by number of workers at home and how many of them were closed."""
    rows = []
    nonw = ~A["worker"]
    nw = pop.hh_count(A["worker"])
    nc = pop.hh_count(A["worker"] & A["closed"])
    for k in range(3):
        base = nonw & (pop.age3 == k)
        cells = {"0 workers": base & (nw == 0),
                 "1 worker, open": base & (nw == 1) & (nc == 0),
                 "1 worker, closed": base & (nw == 1) & (nc == 1),
                 "2 workers, 0 closed": base & (nw == 2) & (nc == 0),
                 "2 workers, 1 closed": base & (nw == 2) & (nc == 1),
                 "2 workers, 2 closed": base & (nw == 2) & (nc == 2)}
        for c, m in cells.items():
            if m.sum() == 0:
                continue
            ia, ib = A["inf"][m].sum(), B["inf"][m].sum()
            rows.append({"run": run, "arm": arm, "age": AGE3[k], "cell": c, "n": int(m.sum()),
                         "protection": prot(ia, ib), "averted_per_1000": 1000 * (ib - ia) / m.sum()})
    return rows


def one_worker_rows(A, B, pop, run, model):
    rows = []
    nonw = ~A["worker"]
    nw = pop.hh_count(A["worker"])
    nc = pop.hh_count(A["worker"] & A["closed"])
    for k in range(3):
        for lab, m in (("1 worker, open", nonw & (pop.age3 == k) & (nw == 1) & (nc == 0)),
                       ("1 worker, closed", nonw & (pop.age3 == k) & (nw == 1) & (nc == 1))):
            if m.sum():
                rows.append({"run": run, "model": model, "group": f"{lab} {AGE3[k]}",
                             "protection": prot(A["inf"][m].sum(), B["inf"][m].sum())})
    return rows


def nonworker_rows(A, B, pop, run, model):
    rows = []
    nonw = ~A["worker"]
    for k in range(3):
        m = nonw & (pop.age3 == k)
        rows.append({"run": run, "model": model, "group": f"non-worker {AGE3[k]}",
                     "protection": prot(A["inf"][m].sum(), B["inf"][m].sum())})
    m = nonw
    rows.append({"run": run, "model": model, "group": "all non-workers",
                 "protection": prot(A["inf"][m].sum(), B["inf"][m].sum())})
    return rows


def ladder_rows(A, B, pop, run, arm):
    nonw = ~A["worker"]
    nw = pop.hh_count(A["worker"])
    nc = pop.hh_count(A["worker"] & A["closed"])
    steps = {"lives with a worker whose workplace closed": nonw & (nc >= 1),
             "lives only with workers in open workplaces": nonw & (nw >= 1) & (nc == 0),
             "lives with no workers": nonw & (nw == 0)}
    w_ref = pd.crosstab(pop.age3[nonw], np.minimum(pop.hh_size[nonw], 5), normalize=True)
    rows = []
    for s, m in steps.items():
        num = den = 0.0
        for a in w_ref.index:
            for h in w_ref.columns:
                cell = m & (pop.age3 == a) & (np.minimum(pop.hh_size, 5) == h)
                ib = B["inf"][cell].sum()
                if ib > 0:
                    num += w_ref.loc[a, h] * (1 - A["inf"][cell].sum() / ib)
                    den += w_ref.loc[a, h]
        rows.append({"run": run, "arm": arm, "step": s, "n": int(m.sum()),
                     "protection_std": num / den if den else np.nan,
                     "protection_crude": prot(A["inf"][m].sum(), B["inf"][m].sum())})
    return rows


def income_rows(A, B, pop, run, arm):
    rows = []
    for qn in (1, 2, 3, 4):
        for lab, m in (("non-workers", ~A["worker"] & (pop.income == qn)),
                       ("everyone 20-69", (pop.age3 == 1) & (pop.income == qn))):
            if m.sum():
                rows.append({"run": run, "arm": arm, "income": f"Q{qn}", "who": lab,
                             "protection": prot(A["inf"][m].sum(), B["inf"][m].sum())})
    return rows


def fig2c_rows(A, B, run, arm):
    """Net change in expected infections by setting among non-workers (groups 0..2)."""
    rows = []
    for k in range(3):
        db = B["gp"][k] - A["gp"][k]
        tot = B["gp"][k].sum()
        for j, L in enumerate(LAYERS[: len(db)]):
            rows.append({"run": run, "arm": arm, "age": AGE3[k], "setting": L,
                         "net_change_share": float(db[j] / tot) if tot > 0 else np.nan})
    return rows


def headline_row(A, B, pop, run):
    out = {"run": run}
    nonw = ~A["worker"]
    for k in ("infections", "admissions", "deaths"):
        X = {"infections": "inf", "admissions": "hosp", "deaths": "death"}[k]
        if A[X] is None:
            continue
        av = B[X].astype(float) - A[X].astype(float)
        tot = av.sum()
        out[f"share_averted_{k}_nonworkers"] = float(av[nonw].sum() / tot) if tot > 0 else np.nan
        out[f"share_averted_{k}_age70plus"] = float(av[pop.age3 == 2].sum() / tot) if tot > 0 else np.nan
    nw = pop.hh_count(A["worker"])
    nc = pop.hh_count(A["worker"] & A["closed"])
    c = nonw & (nw == 1) & (nc == 1)
    o = nonw & (nw == 1) & (nc == 0)
    out["one_worker_protection_closed"] = prot(A["inf"][c].sum(), B["inf"][c].sum())
    out["one_worker_protection_open"] = prot(A["inf"][o].sum(), B["inf"][o].sum())
    out["one_worker_difference"] = out["one_worker_protection_closed"] - out["one_worker_protection_open"]
    out["share_of_population_nonworkers"] = float(nonw.mean())
    return out


def curve_rows(B, run):
    it, nd = B["it"], B["nd"]
    inf = B["inf"]
    days = np.bincount(it[inf].astype(int), minlength=nd)[:nd]
    det = np.zeros(nd)
    if B["det"] is not None:
        d = B["det"][B["det"] >= 0]
        det = np.bincount(d.astype(int), minlength=nd)[:nd]
    hosp = B["daily"].get("daily_hosp", np.full(nd, np.nan))
    dth = B["daily"].get("daily_deaths", np.full(nd, np.nan))
    return [{"run": run, "day": t, "infections": int(days[t]), "detected": int(det[t]),
             "admissions": float(hosp[t]), "deaths": float(dth[t])} for t in range(nd)]


def sar_rows(B, pop, run):
    """Confirmed-case household secondary attack rate by household size. Index = first person
    detected in a household (in the window); secondary = other members detected 1-14 days
    after the index's detection day."""
    det = B["det"]
    if det is None:
        return []
    rows = []
    d = np.where(det >= 0, det, 10**6).astype(np.int64)
    first = pd.Series(d).groupby(pop.hh).transform("min").to_numpy()
    has_index = first < 10**6
    idx_mask = has_index & (d == first)
    n_idx = pd.Series(idx_mask).groupby(pop.hh).transform("sum").to_numpy()
    single_index = n_idx == 1
    contacts = has_index & single_index & ~idx_mask
    sec = contacts & (d >= first + 1) & (d <= first + 14)
    it = B["it"].astype(np.int64)
    sec_inf = contacts & B["inf"] & (it >= first - 7) & (it <= first + 14)
    for hs in (2, 3, 4, 5):
        m = contacts & (np.minimum(pop.hh_size, 5) == hs)
        if m.sum():
            rows.append({"run": run, "household_size": f"{hs}{'+' if hs == 5 else ''}",
                         "sar_confirmed": float(sec[m].mean()),
                         "sar_infection": float(sec_inf[m].mean()), "n_contacts": int(m.sum())})
    return rows


def hh_rate_rows(B, pop, run):
    """Confirmed-case rate among non-workers by number of workers at home, within age."""
    det = B["det"]
    if det is None:
        return []
    nonw = ~B["worker"]
    nw = np.minimum(pop.hh_count(B["worker"]), 2)
    conf = det >= 0
    rows = []
    for k in range(3):
        for w in (0, 1, 2):
            m = nonw & (pop.age3 == k) & (nw == w)
            if m.sum():
                rows.append({"run": run, "age": AGE3[k], "workers_at_home": f"{w}{'+' if w == 2 else ''}",
                             "confirmed_per_1000": 1000 * float(conf[m].mean()), "n": int(m.sum())})
    return rows


def observed_series(meta, out):
    """Observed national daily series (SSI), already scaled to the model population by
    DataConfig.load_ground_truth, for Fig 1b."""
    from danish_abm.data_config import DataConfig
    w = meta["config"]
    dc = os.path.join(w, "data_config.yaml")
    if not os.path.exists(dc):
        dc = os.path.join(w, "config.yaml")
    try:
        gt = DataConfig.from_yaml(dc).load_ground_truth()
    except Exception as e:
        print(f"  observed series unavailable ({e})")
        return
    df = pd.DataFrame({"day": np.arange(int(gt["n_days"])),
                       "cases": np.asarray(gt["daily_cases"], float),
                       "admissions": np.asarray(gt["daily_hosp"], float),
                       "deaths": np.asarray(gt["daily_deaths"], float)})
    df.to_csv(os.path.join(out, "fig1_observed.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-seir", action="store_true")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.runs, "run_meta.json")))
    pop = Population(meta["population_dir"])
    R = per_draw(a.runs, pop, meta["arms"])
    os.makedirs(a.out, exist_ok=True)
    keys = {"fig2a": ["arm", "group"], "fig2b": ["arm", "age", "cell"],
            "fig2c": ["arm", "age", "setting"], "fig3": ["model", "group"],
            "supp_shuffle": ["model", "group"], "supp_ladder": ["arm", "step"],
            "supp_income": ["arm", "who", "income"], "fig1_sar": ["household_size"],
            "fig1_hhrate": ["age", "workers_at_home"], "fig1_age": [],
            "headline": [], "checks": ["arm"]}
    for name, rows in R.items():
        if not rows:
            continue
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"{name}_draws.csv"), index=False)
        if name == "fig1_curve":
            df = pd.DataFrame(rows).groupby("day")[["infections", "detected", "admissions", "deaths"]]
            s = df.median().join(df.quantile(0.025), rsuffix="_lo").join(
                df.quantile(0.975), rsuffix="_hi").reset_index()
            s.to_csv(os.path.join(a.out, "fig1_curve.csv"), index=False)
            continue
        if name == "supp_office":
            continue
        k = keys.get(name, [])
        df = pd.DataFrame(rows)
        if not k:
            df = df.assign(_all="all")
            k = ["_all"]
        summarise(df.to_dict("records"), k).to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    if R["supp_office"]:
        df = pd.DataFrame(R["supp_office"])
        g = df[df["group"].notna()] if "group" in df else df
        summarise(g.drop(columns=[c for c in ("income", "who") if c in g]).dropna(subset=["group"])
                  .to_dict("records"), ["arm", "group"]).to_csv(
            os.path.join(a.out, "supp_office.csv"), index=False)
        if "income" in df:
            gi = df[df["income"].notna()][["run", "arm", "income", "who", "protection"]]
            summarise(gi.to_dict("records"), ["arm", "who", "income"]).to_csv(
                os.path.join(a.out, "supp_office_income.csv"), index=False)
    observed_series(meta, a.out)
    print(f"wrote figure data to {a.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Figure and table data for the target-trial paper."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from wfh_trial import outcomes as RP
from wfh_trial import assignment as T
from wfh_trial import stratify as S

AGE3 = RP.AGE3
OUTCOMES = ("infection", "admission", "death")
LAYERS = RP.LAYERS


def outcome_arrays(X):
    y = {"infection": X["inf"].astype(float)}
    if X["hosp"] is not None:
        y["admission"] = np.asarray(X["hosp"], float)
        y["death"] = np.asarray(X["death"], float)
    return y


def summarise(rows, keys):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    val = [c for c in df.columns if c not in keys + ["run"]]
    out = []
    for k, g in df.groupby(keys, sort=False, dropna=False):
        for col in val:
            x = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            if len(x) == 0:
                continue
            out.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), "metric": col,
                        "mean": float(x.mean()), "lo": float(np.percentile(x, 2.5)),
                        "hi": float(np.percentile(x, 97.5)), "median": float(np.median(x)),
                        "mc_se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan,
                        "n_draws": int(len(x))})
    return pd.DataFrame(out)


MIX_DEFAULT = "commuting: 55.5% own municipality (DST PEND100)"
MIX_LOCAL = "within municipality: 100% own municipality"
MIX_NATIONAL = "nationwide: no geography"
MIX_WIDE = "33% own municipality (no source; not reported)"


def trial_alphas(arms):
    return sorted({int(m.group(1)) for a in arms for m in [re.fullmatch(r"trial_(\d+)", a)] if m})


def per_draw(runs, pop, arms, strata=None, min_n=1000):
    R = {k: [] for k in ("table1", "fig2", "fig3_leak", "fig3_bias", "fig4a",
                         "displacement", "modifier", "leak_setting", "checks",
                         "strata_effects", "strata_risks")}
    alphas = trial_alphas(arms)
    for af in sorted(glob.glob(os.path.join(runs, "assign", "draw_*.npz"))):
        i = int(os.path.basename(af)[5:8])
        bf = os.path.join(runs, "baseline", f"run_{i:03d}.npz")
        if not os.path.exists(bf):
            continue
        asg = np.load(af, allow_pickle=True)
        C = asg["interv"].astype(bool)
        el_all = asg["eligible"].astype(bool)
        codes, cl = np.unique(np.asarray(asg["muni"]).astype(str), return_inverse=True)
        B = RP.load(bf, pop)
        yB = outcome_arrays(B)
        excl = asg["excluded"].astype(bool) if "excluded" in asg.files else np.zeros(len(C), bool)
        keep = B["risk"] & ~excl
        el = el_all & keep
        nonw = ~el_all & keep
        nonwork = ~B["worker"].astype(bool) & keep
        size = np.bincount(cl).astype(float)
        tert = np.searchsorted(np.quantile(size, [1 / 3, 2 / 3]), size, side="right")[cl]
        R["checks"].append({"run": i, "arm": "baseline", "infections": int(B["inf"].sum()),
                            "attack_rate": float(B["inf"].mean()),
                            "n_interv_munis": int(asg["interv_muni"].sum()),
                            "n_munis": int(len(asg["codes"]))})
        MIX = {}
        for suf, lab in (("local", MIX_LOCAL), ("national", MIX_NATIONAL),
                         ("wide", MIX_WIDE)):
            bl = os.path.join(runs, f"baseline_{suf}", f"run_{i:03d}.npz")
            if os.path.exists(bl):
                MIX[suf] = (lab, RP.load(bl, pop))
                R["checks"].append({"run": i, "arm": f"baseline_{suf}",
                                    "infections": int(MIX[suf][1]["inf"].sum()),
                                    "attack_rate": float(MIX[suf][1]["inf"].mean())})
        for a in alphas:
            alpha = a / 100
            f = os.path.join(runs, f"trial_{a}", f"run_{i:03d}.npz")
            if not os.path.exists(f):
                continue
            X = RP.load(f, pop)
            if not np.array_equal(X["risk"], B["risk"]):
                raise RuntimeError(f"draw {i} trial_{a}: risk set at time zero differs from the "
                                   f"baseline's (arms must be identical before time zero)")
            A = X["closed"].astype(bool)
            exp = C & el_all & (asg["u"] < alpha)
            if not np.array_equal(A, exp):
                raise RuntimeError(f"draw {i} trial_{a}: treated set in the run differs from "
                                   f"the assignment file ({int(A.sum())} vs {int(exp.sum())})")
            yX = outcome_arrays(X)
            if strata:
                se, sr = S.rows_for_draw(i, a, yX, yB, cl, C, A, el_all, strata, min_n=min_n,
                                         keep=keep)
                R["strata_effects"].extend(se)
                R["strata_risks"].extend(sr)
            rep = X.get("wp_report", {})
            R["checks"].append({"run": i, "arm": f"trial_{a}", "infections": int(X["inf"].sum()),
                                "attack_rate": float(X["inf"].mean()),
                                "treated": int(A.sum()),
                                "realised_coverage": float(A[C & el_all].mean()) if (C & el_all).any() else np.nan,
                                "removed_fraction": rep.get("removed_fraction", np.nan)})
            groups = {"treated (eligible), intervention": el & C & A,
                      "untreated eligible, intervention": el & C & ~A,
                      "not eligible, intervention": nonw & C,
                      "eligible, control": el & ~C, "not eligible, control": nonw & ~C}
            for g, m in groups.items():
                R["table1"].append({"run": i, "alpha": a, "group": g, "n": int(m.sum()),
                                    "cases_trial": float(yX["infection"][m].sum()),
                                    "risk_trial": float(yX["infection"][m].mean()) if m.any() else np.nan,
                                    "risk_no_intervention": float(yB["infection"][m].mean()) if m.any() else np.nan})
            for out in yX:
                y, yb = yX[out], yB[out]
                for wt in ("person", "cluster"):
                    bu = T.buchanan(y, cl, C, A, el, alpha, weighting=wt)
                    model = {"direct": {"rd": bu["direct"]["hajek"], "rr": bu["direct"]["hajek_rr"]},
                             "indirect": T.paired(y, yb, el & C & ~A, cl, wt),
                             "total": T.paired(y, yb, el & C & A, cl, wt),
                             "overall": T.paired(y, yb, el & C, cl, wt)}
                    for e in T.EFFECTS:
                        base = {"run": i, "alpha": a, "outcome": out, "weighting": wt,
                                "effect": e, "group": "workers (eligible)"}
                        R["fig2"].append({**base, "estimand": "trial",
                                          "rd": bu[e]["hajek"], "rd_ht": bu[e]["ht"],
                                          "rr": bu[e]["hajek_rr"]})
                        R["fig2"].append({**base, "estimand": "model",
                                          "rd": model[e]["rd"], "rr": model[e]["rr"]})
                        if e != "direct":
                            R["fig3_bias"].append({"run": i, "alpha": a, "outcome": out,
                                                   "weighting": wt, "effect": e,
                                                   "group": "workers (eligible)",
                                                   "bias_rd": bu[e]["hajek"] - model[e]["rd"]})
                    for k in range(3):
                        m = nonw & (pop.age3 == k)
                        tr = T.cluster_contrast(y, cl, C, m, wt)
                        mo = T.paired(y, yb, m & C, cl, wt)
                        base = {"run": i, "alpha": a, "outcome": out, "weighting": wt,
                                "effect": "indirect", "group": f"not eligible {AGE3[k]}"}
                        R["fig2"].append({**base, "estimand": "trial", "rd": tr["rd"], "rr": tr["rr"]})
                        R["fig2"].append({**base, "estimand": "model", "rd": mo["rd"], "rr": mo["rr"]})
                        R["fig3_bias"].append({"run": i, "alpha": a, "outcome": out, "weighting": wt,
                                               "effect": "indirect", "group": f"not eligible {AGE3[k]}",
                                               "bias_rd": tr["rd"] - mo["rd"]})
            y, yb = yX["infection"], yB["infection"]
            ov = T.paired(y, yb, C & keep)
            lk = T.paired(y, yb, ~C & keep)
            R["fig3_leak"].append({"run": i, "alpha": a, "mixing": MIX_DEFAULT,
                                   "leak_rd": lk["rd"], "leak_rr": lk["rr"],
                                   "overall_interv_rd": ov["rd"],
                                   "leak_share": lk["rd"] / ov["rd"] if ov["rd"] else np.nan})
            for suf, (lab, BL) in MIX.items():
                fl = os.path.join(runs, f"trial_{a}_{suf}", f"run_{i:03d}.npz")
                if not os.path.exists(fl):
                    continue
                XL = RP.load(fl, pop)
                if not np.array_equal(XL["risk"], BL["risk"]):
                    raise RuntimeError(f"draw {i} trial_{a}_{suf}: risk set at time zero differs "
                                       f"from baseline_{suf}'s (arms must match before time zero)")
                keep_l = BL["risk"] & ~excl
                lkl = T.paired(XL["inf"].astype(float), BL["inf"].astype(float), ~C & keep_l)
                ovl = T.paired(XL["inf"].astype(float), BL["inf"].astype(float), C & keep_l)
                R["fig3_leak"].append({"run": i, "alpha": a, "mixing": lab,
                                       "leak_rd": lkl["rd"], "leak_rr": lkl["rr"],
                                       "overall_interv_rd": ovl["rd"],
                                       "leak_share": lkl["rd"] / ovl["rd"] if ovl["rd"] else np.nan})
            if X["gp"] is not None and B["gp"] is not None:
                gx, gb = np.asarray(X["gp"]), np.asarray(B["gp"])
                for li in range(min(gx.shape[1], len(LAYERS))):
                    R["leak_setting"].append({"run": i, "alpha": a, "setting": LAYERS[li],
                                              "pressure_change_controls": float(gx[:6, li].sum() - gb[:6, li].sum())})
            nw_el = pop.hh_count(el_all)
            nw_tr = pop.hh_count(A)
            for k in range(3):
                base_m = nonwork & C & (pop.age3 == k)
                for cell, m in {"1 worker, treated": base_m & (nw_el == 1) & (nw_tr == 1),
                                "1 worker, not treated": base_m & (nw_el == 1) & (nw_tr == 0),
                                "2 workers, 0 treated": base_m & (nw_el == 2) & (nw_tr == 0),
                                "2 workers, 1 treated": base_m & (nw_el == 2) & (nw_tr == 1),
                                "2 workers, 2 treated": base_m & (nw_el == 2) & (nw_tr == 2),
                                "0 workers": base_m & (nw_el == 0)}.items():
                    R["fig4a"].append({"run": i, "alpha": a, "age": AGE3[k], "cell": cell,
                                       "n": int(m.sum()),
                                       "risk": float(y[m].mean()) if m.any() else np.nan,
                                       "risk_no_intervention": float(yb[m].mean()) if m.any() else np.nan})
                t1 = base_m & (nw_el == 1) & (nw_tr == 1)
                t0 = base_m & (nw_el == 1) & (nw_tr == 0)
                if t1.any() and t0.any():
                    r1, r0 = y[t1].mean(), y[t0].mean()
                    R["fig4a"].append({"run": i, "alpha": a, "age": AGE3[k],
                                       "cell": "contrast: worker treated vs not",
                                       "rd": r1 - r0, "rr": r1 / r0 if r0 > 0 else np.nan})
            for t in range(3):
                m = nonw & C & (tert == t)
                p = T.paired(y, yb, m)
                R["modifier"].append({"run": i, "alpha": a, "modifier": f"size tertile {t + 1}",
                                      "rd": p["rd"], "rr": p["rr"]})
            fh = os.path.join(runs, f"trial_{a}_hh", f"run_{i:03d}.npz")
            if os.path.exists(fh):
                H = RP.load(fh, pop)
                yh = H["inf"].astype(float)
                for k in range(3):
                    m = nonw & C & (pop.age3 == k)
                    for lab, yy in (("no displacement", y), ("household x1.10, neighbourhood x1.05", yh)):
                        p = T.paired(yy, yb, m)
                        R["displacement"].append({"run": i, "alpha": a, "group": f"not eligible {AGE3[k]}",
                                                  "version": lab, "rd": p["rd"], "rr": p["rr"]})
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-seir", action="store_true",
                    help="accepted for old command lines; the age-structured comparison was removed")
    ap.add_argument("--by", default=",".join(S.DEFAULT_BY),
                    help="comma-separated stratifiers: any agents.parquet column, or "
                         "disco_major / disco_submajor / disco_minor / age3; '' for none")
    ap.add_argument("--min-n", type=int, default=1000,
                    help="skip levels with fewer people than this")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.runs, "run_meta.json")))
    pop = RP.Population(meta["population_dir"])
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame([{"sim_start": meta["sim_start"], "n_days": meta["n_days"],
                   "time_zero": meta.get("time_zero") or "",
                   "time_zero_day": int(meta.get("time_zero_day", 0))}]).to_csv(
        os.path.join(a.out, "run_info.csv"), index=False)
    by = [b for b in a.by.split(",") if b]
    if by == ["income"]:
        by = list(S.INCOME_VARIANTS)
    eligible = None
    if any(b == "inc_elig" for b in by):
        af = sorted(glob.glob(os.path.join(a.runs, "assign", "draw_*.npz")))[0]
        eligible = np.load(af)["eligible"].astype(bool)
    strata = S.load_strata(meta["population_dir"], by, eligible=eligible) if by else None
    R = per_draw(a.runs, pop, meta["arms"], strata=strata, min_n=a.min_n)
    keys = {"table1": ["alpha", "group"],
            "fig2": ["alpha", "outcome", "weighting", "effect", "group", "estimand"],
            "fig3_leak": ["alpha", "mixing"],
            "fig3_bias": ["alpha", "outcome", "weighting", "effect", "group"],
            "fig4a": ["alpha", "age", "cell"],
            "displacement": ["alpha", "group", "version"], "modifier": ["alpha", "modifier"],
            "leak_setting": ["alpha", "setting"], "checks": ["arm"],
            "strata_effects": S.EFFECT_KEYS, "strata_risks": S.RISK_KEYS}
    names = {"fig4a": "fig4a_household",
             "displacement": "supp_displacement", "modifier": "supp_modifier",
             "leak_setting": "supp_leak_setting"}
    for k, rows in R.items():
        if not rows:
            continue
        nm = names.get(k, k)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"{nm}_draws.csv"), index=False)
        summarise(rows, keys[k]).to_csv(os.path.join(a.out, f"{nm}.csv"), index=False)
    R1 = RP.per_draw(a.runs, pop, ["baseline"])
    k1 = {"fig1_sar": ["household_size"], "fig1_hhrate": ["age", "workers_at_home"], "fig1_age": []}
    for name in ("fig1_sar", "fig1_hhrate", "fig1_age", "fig1_curve"):
        rows = R1.get(name, [])
        if not rows:
            continue
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"{name}_draws.csv"), index=False)
        if name == "fig1_curve":
            df = pd.DataFrame(rows).groupby("day")[["infections", "detected", "admissions", "deaths"]]
            s = df.median().join(df.quantile(0.025).add_suffix("_lo")).join(
                df.quantile(0.975).add_suffix("_hi")).reset_index()
            s.to_csv(os.path.join(a.out, "fig1_curve.csv"), index=False)
            continue
        df = pd.DataFrame(rows)
        kk = k1[name]
        if not kk:
            df = df.assign(_all="all")
            kk = ["_all"]
        RP.summarise(df.to_dict("records"), kk).to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    RP.observed_series(meta, a.out)
    print(f"wrote trial figure data to {a.out}")


if __name__ == "__main__":
    main()

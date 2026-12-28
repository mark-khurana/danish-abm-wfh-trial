"""Trial effects and risks stratified by any agent variable (post hoc analyses)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from wfh_trial import assignment as T

DEFAULT_BY = ("income_level", "socio13", "disco_major", "disco_submajor", "age_group",
              "age3", "sex")
DISCO_MISSING = 999999
SKIP_COLUMNS = {"agent_id", "id", "person_id", "PERSON_ID", "municipality"}


def _labels(values):
    """Level labels as strings; NaN / None become 'missing'."""
    s = pd.Series(values)
    out = s.astype(str)
    out[s.isna().to_numpy()] = "missing"
    out = out.str.replace(r"\.0$", "", regex=True)
    return out.to_numpy()


INCOME_VARIANTS = ("inc_all_q1miss", "inc_all", "inc_2069", "inc_2069_quint", "inc_2069_dec",
                   "inc_withinage", "inc_elig", "inc_2069_x_age3")


def _cut(v, ref, k, prefix="Q"):
    """Levels of v by the k-quantile cut-offs of ref (R quantile type 7, right-closed bins, as
    in extract_agent_information_autumn2020.R); NaN -> 'missing'."""
    cuts = np.quantile(ref[~np.isnan(ref)], np.arange(1, k) / k)
    b = np.digitize(v, cuts, right=True) + 1
    w = 2 if k >= 10 else 1
    out = np.array([f"{prefix}{x:0{w}d}" for x in b], dtype=object)
    out[np.isnan(v)] = "missing"
    return out


def income_variants(pop_dir, ag, names, eligible=None):
    """Several income groupings from <pop_dir>/income_value.parquet (agent_id, mean_income [NaN
    = no positive income record], age at time zero). inc_all_q1miss quartiles over all ages,
    missing -> Q1 (the old income_level rule) inc_all quartiles over all ages, missing its
    own group (option a) inc_2069 cut-offs among 20-69, everyone placed, missing own (option
    b) inc_2069_quint quintiles, cut-offs among 20-69 inc_2069_dec deciles, cut-offs among
    20-69 (D01..D10) inc_withinage quartiles cut within each age band 0-19 / 20-69 / 70+
    inc_elig cut-offs among eligible workers (option c) inc_2069_x_age3 inc_2069 crossed
    with age band, e.g. 'Q1|20-69'"""
    iv = pd.read_parquet(os.path.join(pop_dir, "income_value.parquet"))
    if iv["agent_id"].duplicated().any():
        raise ValueError("income_value.parquet has duplicated agent_id")
    idc = next(c for c in ("agent_id", "id", "person_id", "PERSON_ID") if c in ag.columns)
    m = ag[[idc]].merge(iv.rename(columns={"agent_id": idc}), on=idc, how="left")
    if len(m) != len(ag) or m["age"].isna().any():
        raise ValueError(f"income_value.parquet misses {int(m['age'].isna().sum())} agents")
    v = m["mean_income"].to_numpy(dtype=float); age = m["age"].to_numpy(dtype=float)
    a3 = np.where(age < 20, "0-19", np.where(age < 70, "20-69", "70+"))
    wa = (age >= 20) & (age <= 69)
    out = {}
    for name in names:
        if name == "inc_all_q1miss":
            x = _cut(v, v, 4); x[x == "missing"] = "Q1"
        elif name == "inc_all":
            x = _cut(v, v, 4)
        elif name == "inc_2069":
            x = _cut(v, v[wa], 4)
        elif name == "inc_2069_quint":
            x = _cut(v, v[wa], 5)
        elif name == "inc_2069_dec":
            x = _cut(v, v[wa], 10, prefix="D")
        elif name == "inc_withinage":
            x = np.empty(len(v), dtype=object)
            for band in ("0-19", "20-69", "70+"):
                sel = a3 == band
                x[sel] = _cut(v[sel], v[sel], 4)
        elif name == "inc_elig":
            if eligible is None:
                raise ValueError("inc_elig needs the eligibility mask (read_trial passes it)")
            e = np.asarray(eligible, bool)
            if len(e) != len(v):
                raise ValueError(f"eligibility mask has {len(e)} agents, population {len(v)}")
            x = _cut(v, v[e], 4)
        elif name == "inc_2069_x_age3":
            x = np.array([f"{q}|{b}" for q, b in zip(_cut(v, v[wa], 4), a3)], dtype=object)
        else:
            raise KeyError(name)
        out[name] = x
    return out


def load_strata(pop_dir, by=DEFAULT_BY, eligible=None):
    """{name: per-agent level labels (str)} in agents.parquet row order."""
    ag = pd.read_parquet(os.path.join(pop_dir, "agents.parquet"))
    out = income_variants(pop_dir, ag, [b for b in by if b in INCOME_VARIANTS], eligible)
    for name in by:
        if name in out:
            continue
        if name in ag.columns:
            out[name] = _labels(ag[name].to_numpy())
        elif name.startswith("disco_"):
            if "disco08" not in ag.columns:
                raise KeyError(f"{name} needs a disco08 column in agents.parquet")
            ndig = {"disco_major": 1, "disco_submajor": 2, "disco_minor": 3}[name]
            d = pd.to_numeric(ag["disco08"], errors="coerce")
            miss = d.isna() | (d == DISCO_MISSING)
            s = d.fillna(0).astype(np.int64).astype(str).str.zfill(6).str[:ndig]
            s[miss.to_numpy()] = "missing"
            out[name] = s.to_numpy()
        elif name == "age3":
            a = ag["age_group"].to_numpy().astype(int)
            out[name] = np.where(a <= 1, "0-19", np.where(a <= 6, "20-69", "70+"))
        elif os.path.exists(os.path.join(pop_dir, f"{name}.parquet")):
            ex = pd.read_parquet(os.path.join(pop_dir, f"{name}.parquet"))
            idc = next(c for c in ("agent_id", "id", "person_id", "PERSON_ID") if c in ag.columns)
            if ex["agent_id"].duplicated().any():
                raise ValueError(f"{name}.parquet has duplicated agent_id")
            v = ag[[idc]].merge(ex.rename(columns={"agent_id": idc}), on=idc, how="left")[name]
            if len(v) != len(ag) or v.isna().any():
                raise ValueError(f"{name}.parquet misses {int(v.isna().sum())} agents")
            out[name] = _labels(v.to_numpy())
        else:
            raise KeyError(f"stratifier {name!r} is not an agents.parquet column or a "
                           f"derived variable; columns: {sorted(ag.columns)}")
    return out


def rows_for_draw(run, alpha_pct, y_by_out, yb_by_out, cluster, interv, treated, eligible,
                  strata, min_n=1000, weightings=("person", "cluster"), keep=None):
    """Effect rows and risk rows for one draw and one coverage, every stratifier. `keep`
    restricts to the analysed population (at risk at time zero, municipality not excluded);
    `eligible` is eligibility regardless of risk."""
    alpha = alpha_pct / 100
    C = np.asarray(interv, bool)
    A = np.asarray(treated, bool)
    el = np.asarray(eligible, bool)
    cl = np.asarray(cluster)
    K = np.ones(len(C), bool) if keep is None else np.asarray(keep, bool)
    eff, risk = [], []
    for by, lab in strata.items():
        lab_k = np.asarray(lab)[K]
        levels, counts = np.unique(lab_k, return_counts=True)
        for lev, n in zip(levels, counts):
            if n < min_n:
                continue
            L = (np.asarray(lab) == lev) & K
            idx = np.flatnonzero(L)
            c, a_, e, k = C[idx], A[idx], el[idx], cl[idx]
            head = {"run": run, "alpha": alpha_pct, "by": by, "level": lev}
            roles = {"treated (eligible), intervention": e & c & a_,
                     "untreated eligible, intervention": e & c & ~a_,
                     "not eligible, intervention": ~e & c,
                     "eligible, control": e & ~c, "not eligible, control": ~e & ~c}
            for out, y_full in y_by_out.items():
                y, yb = y_full[idx], yb_by_out[out][idx]
                for role, m in roles.items():
                    risk.append({**head, "outcome": out, "role": role, "n": int(m.sum()),
                                 "risk_trial": float(y[m].mean()) if m.any() else np.nan,
                                 "risk_no_intervention": float(yb[m].mean()) if m.any() else np.nan})
                for wt in weightings:
                    h = {**head, "outcome": out, "weighting": wt}
                    if (e & c).any() and (e & ~c).any():
                        bu = T.buchanan(y, k, c, a_, e, alpha, weighting=wt)
                        model = {"direct": {"rd": bu["direct"]["hajek"], "rr": bu["direct"]["hajek_rr"]},
                                 "indirect": T.paired(y, yb, e & c & ~a_, k, wt),
                                 "total": T.paired(y, yb, e & c & a_, k, wt),
                                 "overall": T.paired(y, yb, e & c, k, wt)}
                        for ef in T.EFFECTS:
                            eff.append({**h, "population": "eligible", "effect": ef,
                                        "estimand": "trial", "rd": bu[ef]["hajek"],
                                        "rr": bu[ef]["hajek_rr"]})
                            eff.append({**h, "population": "eligible", "effect": ef,
                                        "estimand": "model", "rd": model[ef]["rd"],
                                        "rr": model[ef]["rr"]})
                    for pop_lab, m, ef in (("not eligible", ~e, "indirect"),
                                           ("everyone", np.ones(len(idx), bool), "overall")):
                        if not ((m & c).any() and (m & ~c).any()):
                            continue
                        tr = T.cluster_contrast(y, k, c, m, wt)
                        mo = T.paired(y, yb, m & c, k, wt)
                        eff.append({**h, "population": pop_lab, "effect": ef,
                                    "estimand": "trial", "rd": tr["rd"], "rr": tr["rr"]})
                        eff.append({**h, "population": pop_lab, "effect": ef,
                                    "estimand": "model", "rd": mo["rd"], "rr": mo["rr"]})
    return eff, risk


EFFECT_KEYS = ["by", "level", "alpha", "outcome", "weighting", "population", "effect", "estimand"]
RISK_KEYS = ["by", "level", "alpha", "outcome", "role"]

"""Local (sub-national) measures: per-municipality, per-day multipliers on one layer."""
from __future__ import annotations

import os
from datetime import date

import numpy as np

WHO = ("lives", "works", "lives_or_works")


def load_spec(path):
    import yaml
    with open(path) as fh:
        spec = yaml.safe_load(fh) or {}
    ms = spec.get("measures") or []
    if not ms:
        raise ValueError(f"{path}: no measures")
    for m in ms:
        for k in ("name", "layer", "who", "start", "end", "municipalities"):
            if k not in m:
                raise ValueError(f"{path}: measure {m.get('name')!r} lacks {k!r}")
        if m["who"] not in WHO:
            raise ValueError(f"{path}: measure {m['name']}: who={m['who']!r}, expected {WHO}")
        for code, v in m["municipalities"].items():
            if not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"{path}: measure {m['name']}: multiplier {v} for {code} "
                                 f"outside [0, 1]")
    return ms


def _day(d, start):
    d = date.fromisoformat(str(d))
    s = date.fromisoformat(str(start))
    return (d - s).days


def workplace_municipality(pop_dir, residence, agent_ids):
    """Per-agent municipality of the main workplace (NaN when none), from
    agents_workplace.parquet. `agent_ids` is agents.parquet's agent_id in row order."""
    import pandas as pd
    f = os.path.join(pop_dir, "agents_workplace.parquet")
    if not os.path.exists(f):
        raise FileNotFoundError(f"who: works needs {f} (written by the R extraction)")
    wp = pd.read_parquet(f)
    row = pd.Series(np.arange(len(agent_ids)), index=pd.Index(agent_ids))
    wp = wp[wp["agent_id"].isin(row.index)]
    r = row.loc[wp["agent_id"].to_numpy()].to_numpy()
    arb = wp["arb_nr"].to_numpy()
    res = np.asarray(residence)[r]
    df = pd.DataFrame({"arb": arb, "kom": res})
    cnt = df.groupby(["arb", "kom"]).size().rename("n").reset_index()
    cnt = cnt.sort_values(["arb", "n", "kom"], ascending=[True, False, True])
    wkom = cnt.drop_duplicates("arb").set_index("arb")["kom"]
    out = np.full(len(agent_ids), np.nan)
    out[r] = wkom.loc[arb].to_numpy()
    return out


def agent_factors(measure, residence, work_muni=None, birth_year=None):
    """Per-agent factor in [0, 1] for one measure."""
    mult = {int(k): float(v) for k, v in measure["municipalities"].items()}
    n = len(residence)

    def lookup(codes):
        c = np.asarray(codes, dtype=float)
        f = np.ones(n)
        for k, v in mult.items():
            f[c == k] = v
        return f

    who = measure["who"]
    if who == "lives":
        f = lookup(residence)
    elif who == "works":
        f = lookup(work_muni)
    else:
        f = np.minimum(lookup(residence), lookup(work_muni))
    by = measure.get("birth_year")
    if by is not None:
        if birth_year is None:
            raise KeyError(f"measure {measure['name']} has birth_year {by} but the "
                           f"population has no birth_year column")
        lo, hi = int(by[0]), int(by[1])
        b = np.asarray(birth_year, dtype=float)
        f = np.where((b >= lo) & (b <= hi), f, 1.0)
    return f


def count_links_numpy(src, dst, layer_of_edge):
    """A link counter over in-memory numpy edges (tests, small populations)."""
    src, dst, lay = np.asarray(src), np.asarray(dst), np.asarray(layer_of_edge)

    def count(li, f):
        sel = lay == li
        fe = np.minimum(f[src[sel]], f[dst[sel]])
        red = fe < 1.0
        return int(red.sum()), int(sel.sum()), float(fe[red].mean()) if red.any() else float("nan")
    return count


def build(spec_path, pop_dir, start_date, n_days, layer_names, count_links):
    """Everything the simulator needs: a list of (layer_idx, day0, day1, factor array), plus a
    report. count_links(layer_idx, factor) -> (n_reduced, n_in_layer, mean multiplier on
    reduced links); the simulator passes a GPU-chunked counter."""
    import pandas as pd
    ms = load_spec(spec_path)
    ag = pd.read_parquet(os.path.join(pop_dir, "agents.parquet"))
    residence = pd.to_numeric(ag["municipality"], errors="coerce").to_numpy()
    birth = (pd.to_numeric(ag["birth_year"], errors="coerce").to_numpy()
             if "birth_year" in ag.columns else None)
    known = set(np.unique(residence[np.isfinite(residence)]).astype(int))
    work = None
    out, rep = [], []
    for m in ms:
        bad = [int(k) for k in m["municipalities"] if int(k) not in known]
        if bad:
            raise ValueError(f"measure {m['name']}: municipality codes {bad} not in the "
                             f"population")
        if m["layer"] not in layer_names:
            raise ValueError(f"measure {m['name']}: layer {m['layer']!r} not in {layer_names}")
        if m["who"] != "lives" and work is None:
            idc = next(c for c in ("agent_id", "id", "person_id") if c in ag.columns)
            work = workplace_municipality(pop_dir, residence, ag[idc].to_numpy())
        f = agent_factors(m, residence, work, birth)
        d0 = max(0, _day(m["start"], start_date))
        d1 = min(int(n_days), _day(m["end"], start_date))
        li = layer_names.index(m["layer"])
        n_links, n_layer, mean_red = count_links(li, f)
        r = {"name": m["name"], "layer": m["layer"], "who": m["who"],
             "day_start": d0, "day_end": d1, "start": str(m["start"]), "end": str(m["end"]),
             "agents_covered": int((f < 1.0).sum()), "links_reduced": n_links,
             "links_in_layer": n_layer, "mean_multiplier_on_reduced_links": mean_red}
        if d0 >= d1:
            raise ValueError(f"measure {m['name']}: {m['start']}..{m['end']} lies outside "
                             f"the simulation ({start_date}, {n_days} days)")
        if n_links == 0:
            raise ValueError(f"measure {m['name']} reduces no link: {r}")
        rep.append(r)
        out.append((li, d0, d1, f.astype(np.float32)))
    return out, rep

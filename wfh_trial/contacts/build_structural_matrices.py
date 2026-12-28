#!/usr/bin/env python
"""Pass 1 of the structural estimation: joint edge-count matrices per network layer."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from danish_abm.substeps.utils import (
    _AGENT_ID_COLUMNS,
    CONTAINER_DEGREE_ALPHA,
    CONTAINER_DEGREE_LAYERS,
    LAYER_NAMES,
    container_degree_weights_single_layer,
)

N_AGE_GROUPS = 8
INCOME_LABELS = ["Q1", "Q2", "Q3", "Q4"]


def load_agent_strata(population_dir):
    """Load per-agent stratum codes, aligned to agents.parquet ROW ORDER."""
    path = None
    for ext in (".parquet", ".pq"):
        p = os.path.join(population_dir, f"agents{ext}")
        if os.path.exists(p):
            path = p
            break
    if path is None:
        raise FileNotFoundError(f"no agents.parquet in {population_dir}")

    import pyarrow.parquet as pq
    schema = pq.read_schema(path).names
    print(f"  agents.parquet columns: {schema}")

    def pick(cands):
        return next((c for c in cands if c in schema), None)

    age_col = pick(["age_group", "age", "alder"])
    inc_col = pick(["income_level", "income_quartile", "income"])
    soc_col = pick(["socio13", "SOCIO13", "socio"])

    cols = [c for c in (age_col, inc_col, soc_col) if c is not None]
    if not cols:
        raise ValueError(f"none of age/income/socio13 found in {schema}")
    df = pd.read_parquet(path, columns=cols)
    n = len(df)
    print(f"  {n:,} agents")

    strata = {}

    def as_labels(series):
        """Normalise any column to (string labels, is_numeric)."""
        if isinstance(series.dtype, pd.CategoricalDtype):
            series = series.astype(str)
        if pd.api.types.is_numeric_dtype(series):
            return series, True
        return series.astype(str).str.strip(), False

    if age_col is not None:
        raw, age_is_num = as_labels(df[age_col])
        if not age_is_num:
            uniq = sorted(raw.dropna().unique(),
                          key=lambda s: int(str(s).split("-")[0].rstrip("+") or 0))
            lut = {v: i for i, v in enumerate(uniq)}
            codes = raw.map(lut).fillna(-1).to_numpy().astype(np.int64)
            labels = [str(u) for u in uniq]
        else:
            codes = pd.to_numeric(raw, errors="coerce").fillna(-1).to_numpy().astype(np.int64)
            if codes.max() > N_AGE_GROUPS:
                print(f"  age column '{age_col}' looks like YEARS (max {codes.max()}) "
                      f"— binning to 10-year groups")
                codes = np.where(codes < 0, -1, np.minimum(codes // 10, N_AGE_GROUPS - 1))
            labels = ["0-9", "10-19", "20-29", "30-39",
                      "40-49", "50-59", "60-69", "70+"]
        strata["age"] = (codes, labels)

    if inc_col is not None:
        raw, is_num = as_labels(df[inc_col])
        if is_num:
            vals = pd.to_numeric(raw, errors="coerce")
            uniq = sorted(v for v in vals.dropna().unique())
            lut = {v: i for i, v in enumerate(uniq)}
            codes = vals.map(lut).fillna(-1).to_numpy().astype(np.int64)
            labels = [f"Q{int(u)}" if float(u).is_integer() else str(u) for u in uniq]
        else:
            present = [v for v in raw.dropna().unique() if v not in ("nan", "None", "")]
            if set(present) <= set(INCOME_LABELS):
                uniq = [q for q in INCOME_LABELS if q in present]
            else:
                uniq = sorted(present)
            lut = {v: i for i, v in enumerate(uniq)}
            codes = raw.map(lut).fillna(-1).to_numpy().astype(np.int64)
            labels = list(uniq)
        strata["income"] = (codes, labels)

    if soc_col is not None:
        raw, is_num = as_labels(df[soc_col])
        if is_num:
            vals = pd.to_numeric(raw, errors="coerce")
            uniq = sorted(vals.dropna().unique())
            lut = {v: i for i, v in enumerate(uniq)}
            codes = vals.map(lut).fillna(-1).to_numpy().astype(np.int64)
            labels = [str(int(u)) if float(u).is_integer() else str(u) for u in uniq]
        else:
            uniq = sorted(v for v in raw.dropna().unique()
                          if v not in ("nan", "None", ""))
            lut = {v: i for i, v in enumerate(uniq)}
            codes = raw.map(lut).fillna(-1).to_numpy().astype(np.int64)
            labels = list(uniq)
        strata["socio13"] = (codes, labels)

    fatal = []
    for name, (codes, labels) in strata.items():
        n_missing = int((codes < 0).sum())
        pct = 100.0 * n_missing / n
        print(f"  {name}: {len(labels)} levels {labels[:6]}"
              f"{'...' if len(labels) > 6 else ''}"
              f"  missing={n_missing:,} ({pct:.3f}%)")
        if pct > 5.0:
            fatal.append(f"{name}: {pct:.1f}% of agents have no code "
                         f"(levels found: {labels[:8]})")
        if len(labels) < 2:
            fatal.append(f"{name}: only {len(labels)} level(s) — cannot stratify")
    if fatal:
        raise ValueError(
            "stratum coding failed, refusing to build matrices that would be "
            "silently empty:\n  - " + "\n  - ".join(fatal)
            + "\n  Inspect the column with:\n"
              "    python -c \"import pandas as pd; "
              "d=pd.read_parquet('<pop_dir>/agents.parquet'); "
              "print({c: (d[c].dtype, d[c].unique()[:8]) for c in d.columns})\"")
    return strata, n


def build_id_lookup(population_dir):
    """Build a register-ID -> agents.parquet-row lookup, once."""
    path = None
    for ext in (".parquet", ".pq"):
        p = os.path.join(population_dir, f"agents{ext}")
        if os.path.exists(p):
            path = p
            break
    if path is None:
        return None
    import pyarrow.parquet as pq
    schema = pq.read_schema(path).names
    id_col = next((c for c in _AGENT_ID_COLUMNS if c in schema), None)
    if id_col is None:
        print("  WARNING: no agent ID column found; assuming edge endpoints are "
              "already 0-indexed agent rows")
        return None
    ids = pd.read_parquet(path, columns=[id_col])[id_col].to_numpy().astype(np.int64)
    order = np.argsort(ids, kind="stable")
    print(f"  ID lookup on '{id_col}': {len(ids):,} agents, "
          f"range [{ids.min():,}, {ids.max():,}]")
    return order, ids[order]


def _read_layer_edges(path, lookup, n_agents):
    """Read one layer's edge list and map endpoints onto agents.parquet rows."""
    if path.endswith((".parquet", ".pq")):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    cols = df.columns.tolist()
    src = next((c for c in cols if "source" in c.lower() or c == "src"), cols[0])
    dst = next((c for c in cols if "target" in c.lower() or c in ("dst", "tgt")), cols[1])
    edges = df[[src, dst]].to_numpy().astype(np.int64)
    del df

    if lookup is None or int(edges.max()) < n_agents:
        return edges

    order, sorted_ids = lookup
    pos = np.clip(np.searchsorted(sorted_ids, edges), 0, len(sorted_ids) - 1)
    found = sorted_ids[pos] == edges
    mapped = order[pos].astype(np.int64)
    n_missing = int(found.size - int(found.sum()))
    if n_missing:
        mapped = np.where(found, mapped, -1)
        keep = (mapped[:, 0] >= 0) & (mapped[:, 1] >= 0)
        print(f"      {n_missing:,} endpoints had no agent row; kept "
              f"{int(keep.sum()):,}/{len(mapped):,} edges")
        mapped = mapped[keep]
    return mapped


def joint_counts(edges, codes, n_levels, weights=None, chunk=20_000_000):
    """Symmetric joint edge-MASS matrix over a stratum."""
    M = torch.zeros(n_levels * n_levels, dtype=torch.float64)
    n_dropped = 0
    mass_kept = 0.0
    for start in range(0, len(edges), chunk):
        e = edges[start:start + chunk]
        a = codes[e[:, 0]]
        b = codes[e[:, 1]]
        ok = (a >= 0) & (b >= 0)
        n_dropped += int((~ok).sum())
        a, b = a[ok], b[ok]
        if weights is None:
            w = None
            mass_kept += float(len(a))
        else:
            w = weights[start:start + chunk][torch.from_numpy(ok)].double()
            mass_kept += float(w.sum())
        idx = torch.from_numpy(a * n_levels + b)
        M += torch.bincount(idx, weights=w, minlength=n_levels * n_levels).double()
        idx_r = torch.from_numpy(b * n_levels + a)
        M += torch.bincount(idx_r, weights=w, minlength=n_levels * n_levels).double()
    return M.reshape(n_levels, n_levels), n_dropped, mass_kept


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--population-dir", required=True)
    ap.add_argument("--out", default=None,
                    help="Default: <population-dir>/networks/_structural_matrices.pt")
    ap.add_argument("--chunk", type=int, default=20_000_000)
    a = ap.parse_args()

    pop_dir = a.population_dir
    out = a.out or os.path.join(pop_dir, "networks", "_structural_matrices.pt")
    t0 = time.time()

    print(f"\n=== Structural edge-count matrices ===\n  population: {pop_dir}")
    strata, n_agents = load_agent_strata(pop_dir)

    net_dir = os.path.join(pop_dir, "networks")
    if not os.path.isdir(net_dir):
        raise FileNotFoundError(f"no networks/ dir in {pop_dir}")

    layer_files = {}
    for layer in LAYER_NAMES:
        for ext in (".parquet", ".pq", ".csv"):
            p = os.path.join(net_dir, f"{layer}{ext}")
            if os.path.exists(p):
                layer_files[layer] = p
                break
    if not layer_files:
        raise FileNotFoundError(
            f"no per-layer network files in {net_dir}; expected {LAYER_NAMES}")
    print(f"\n  layers found: {list(layer_files)}")
    missing = [l for l in LAYER_NAMES if l not in layer_files]
    if missing:
        print(f"  WARNING: no file for {missing} — these layers will be absent "
              f"and their q cannot be derived")

    result = {
        "layer_names": list(layer_files),
        "n_agents": int(n_agents),
        "stratum_labels": {k: v[1] for k, v in strata.items()},
        "matrices": {},
        "n_edges": {},
        "n_dropped": {},
        "container_degree_alpha": float(CONTAINER_DEGREE_ALPHA),
        "container_degree_layers": list(CONTAINER_DEGREE_LAYERS),
        "edge_mass": {},
        "degree_stats": {},
        "stratum_counts": {
            name: torch.bincount(torch.from_numpy(codes[codes >= 0]).long(),
                                 minlength=len(labels)).double()
            for name, (codes, labels) in strata.items()
        },
    }

    lookup = build_id_lookup(pop_dir)

    for layer, path in layer_files.items():
        print(f"\n  [{layer}] reading {os.path.basename(path)}")
        edges = _read_layer_edges(path, lookup, n_agents)
        n_e = len(edges)
        print(f"  [{layer}] {n_e:,} edges")
        result["n_edges"][layer] = int(n_e)
        result["matrices"][layer] = {}
        result["n_dropped"][layer] = {}

        weights = None
        if layer in CONTAINER_DEGREE_LAYERS and CONTAINER_DEGREE_ALPHA > 0:
            weights, dstats = container_degree_weights_single_layer(
                torch.from_numpy(edges[:, 0]), torch.from_numpy(edges[:, 1]),
                int(n_agents), CONTAINER_DEGREE_ALPHA, dtype=torch.float64)
            result["degree_stats"][layer] = dstats
            print(f"  [{layer}] B_n alpha={CONTAINER_DEGREE_ALPHA}: raw mean degree "
                  f"{dstats['raw_mean_degree']:.1f} -> mean effective contacts "
                  f"{dstats['mean_effective_contacts']:.1f}; effective edge mass "
                  f"{float(weights.sum()):,.0f} of {n_e:,} "
                  f"({100.0 * float(weights.sum()) / max(n_e, 1):.1f}%)")
        else:
            print(f"  [{layer}] B_n = 1.0 (not a container layer)")

        for name, (codes, labels) in strata.items():
            M, dropped, mass = joint_counts(edges, codes, len(labels),
                                            weights=weights, chunk=a.chunk)
            result["matrices"][layer][name] = M
            result["n_dropped"][layer][name] = int(dropped)
            result["edge_mass"].setdefault(layer, {})[name] = float(mass)
            total = float(M.sum())
            expect = 2.0 * mass
            if abs(total - expect) > 1e-6 * max(expect, 1.0):
                raise AssertionError(
                    f"{layer}/{name}: joint mass sums to {total:,.0f}, expected "
                    f"{expect:,.0f} (2 x kept B_n mass). Stratum alignment is wrong.")
            print(f"  [{layer}] {name}: {len(labels)}x{len(labels)}, "
                  f"dropped {dropped:,} edges ({100.0 * dropped / max(n_e, 1):.3f}%)")
        del edges, weights

    counts = list(result["n_edges"].values())
    if len(counts) > 1 and len(set(counts)) == 1:
        raise AssertionError(
            f"all {len(counts)} layers report identical edge counts ({counts[0]:,}). "
            f"The per-layer read is returning the same array for every layer — the "
            f"resulting matrices would all be the whole-network matrix. Check that "
            f"networks/<layer>.parquet files are distinct and that no population-level "
            f"remap cache is being returned in place of the layer's own edges.")
    mats = [result["matrices"][L]["age"] for L in result["matrices"]]
    if len(mats) > 1 and all(torch.allclose(mats[0], m) for m in mats[1:]):
        raise AssertionError(
            "all layers produced identical age matrices — per-layer attribution failed")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(result, out)
    print(f"\n  wrote {out}")

    summary = {
        "n_agents": result["n_agents"],
        "n_edges": result["n_edges"],
        "container_degree_alpha": result["container_degree_alpha"],
        "container_degree_layers": result["container_degree_layers"],
        "effective_edge_mass": {L: v.get("age") for L, v in result["edge_mass"].items()},
        "degree_stats": result["degree_stats"],
        "stratum_levels": {k: len(v) for k, v in result["stratum_labels"].items()},
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.splitext(out)[0] + "_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"  {json.dumps(summary, indent=2)}")
    print(f"\n  done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

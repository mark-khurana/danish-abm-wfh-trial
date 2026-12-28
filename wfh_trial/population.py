"""Population I/O shared by the trial scripts: one place that reads a network layer."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ID_COLUMNS = ("agent_id", "id", "person_id")


def agent_ids(pop_dir):
    ag = pd.read_parquet(os.path.join(pop_dir, "agents.parquet"))
    col = next((c for c in ID_COLUMNS if c in ag.columns), None)
    return (ag[col].to_numpy() if col else np.arange(len(ag))), len(ag)


def layer_edges(pop_dir, layer):
    """(src, dst) int64 row indices of one layer. Raises if the layer is absent or an edge ID
    matches no agent."""
    base = os.path.join(pop_dir, "networks", layer)
    for ext in (".parquet", ".pq", ".csv"):
        f = base + ext
        if os.path.exists(f):
            break
    else:
        raise FileNotFoundError(f"no networks/{layer}.parquet|.csv under {pop_dir}")
    df = pd.read_parquet(f) if ext != ".csv" else pd.read_csv(f)
    e = df.iloc[:, :2].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(np.int64)
    ids, n = agent_ids(pop_dir)
    if len(e) and int(e.max()) >= n:
        order = np.argsort(ids, kind="stable")
        sid = np.asarray(ids)[order]
        pos = np.searchsorted(sid, e)
        pos = np.clip(pos, 0, len(sid) - 1)
        if not (sid[pos] == e).all():
            bad = int((sid[pos] != e).sum())
            raise ValueError(f"networks/{layer}{ext}: {bad:,} edge endpoints match no "
                             f"agent_id in agents.parquet")
        e = order[pos]
    return e[:, 0], e[:, 1]


def degree(pop_dir, layer, n):
    s, d = layer_edges(pop_dir, layer)
    return np.bincount(np.concatenate([s, d]), minlength=n)[:n]

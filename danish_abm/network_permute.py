"""Network edits applied when the register layers are loaded."""
from __future__ import annotations

import os

import numpy as np

WORKING_BANDS = (2, 3, 4, 5, 6)


def _pair_keys(e, n):
    a = np.minimum(e[:, 0], e[:, 1]).astype(np.int64)
    b = np.maximum(e[:, 0], e[:, 1]).astype(np.int64)
    return a * np.int64(n) + b


def drop_family_duplicating_household(edges, types, household_idx, family_idx):
    """Remove family edges whose pair is also a household edge. Returns new arrays and the
    number dropped."""
    if os.environ.get("ABM_KEEP_DUP_FAMILY", "").strip() == "1":
        return edges, types, 0
    hh = types == household_idx
    fam = types == family_idx
    if not hh.any() or not fam.any():
        return edges, types, 0
    n = int(edges.max()) + 1
    dup = np.isin(_pair_keys(edges[fam], n), _pair_keys(edges[hh], n))
    keep = np.ones(len(edges), dtype=bool)
    keep[np.where(fam)[0][dup]] = False
    return edges[keep], types[keep], int(dup.sum())


def shuffle_seed():
    v = (os.environ.get("ABM_SHUFFLE_WORKPLACES") or "").strip()
    return int(v) if v else None


def shuffle_mapping(agents, seed):
    """Permutation `perm` (old agent -> new agent) within age band x sex x municipality for
    working ages; identity elsewhere. `agents` is a DataFrame in model row order."""
    n = len(agents)
    age = agents["age_group"].to_numpy().astype(int) if "age_group" in agents else np.zeros(n, int)
    sub = np.zeros(n, dtype=int)
    if "age" in agents:
        ex = agents["age"].to_numpy()
        sub = ((age == 6) & (ex >= 65)).astype(int)
    sex = agents["sex"].fillna(-1).to_numpy().astype(int) if "sex" in agents else np.zeros(n, int)
    mun = agents["municipality"].fillna(-1).to_numpy().astype(np.int64) \
        if "municipality" in agents else np.zeros(n, np.int64)
    perm = np.arange(n)
    rng = np.random.default_rng(seed)
    movable = np.isin(age, WORKING_BANDS)
    key = ((age * 2 + sub) * 3 + (sex + 1)) * np.int64(10**6) + mun
    idx = np.where(movable)[0]
    order = idx[np.argsort(key[idx], kind="stable")]
    k_sorted = key[order]
    cuts = np.flatnonzero(np.diff(k_sorted)) + 1
    for grp in np.split(order, cuts):
        perm[grp] = rng.permutation(grp)
    return perm


def shuffle_workplace_slots(edges, types, colleague_idx, perm):
    """Re-point colleague edges: the person in slot i is replaced by perm[i]."""
    col = types == colleague_idx
    out = edges.copy()
    out[col] = perm[edges[col]]
    return out

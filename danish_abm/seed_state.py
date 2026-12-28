"""Seed the initial disease state from the register, instead of starting empty."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

STAGE_S, STAGE_E, STAGE_I = 0, 1, 2


def seed_dir(pop_dir):
    """Where the seed files of THIS job live. DANISH_ABM_SEED_DIR, when set, keeps jobs that
    share a population but differ in their seed (e.g. a sensitivity wave with another
    infectious period) from reading each other's files; otherwise the population directory,
    as before."""
    import os
    d = os.environ.get("DANISH_ABM_SEED_DIR")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        return Path(d)
    return Path(pop_dir)


def atomic_write(path, write):
    """write(tmp_path), then rename over `path`: a concurrent reader sees the old file or the
    new one, never half of one."""
    import os
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    write(tmp)
    os.replace(tmp, path)
_POSITIVE = {"1", "1.0", "positive", "pos", "true", "True"}


def _read_tests(path):
    p = str(path)
    if p.endswith((".parquet", ".pq")):
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    ren = {}
    for c in df.columns:
        cl = str(c).strip().lower().replace(" ", "_")
        if cl in ("date", "test_date", "dato", "prdate", "sampledate"):
            ren[c] = "date"
        elif cl in ("agent_id", "id", "person_id", "agent"):
            ren[c] = "agent_id"
        elif cl in ("result", "positive", "pos", "svar"):
            ren[c] = "result"
    df = df.rename(columns=ren)
    missing = {"date", "agent_id", "result"} - set(df.columns)
    if missing:
        raise SystemExit(f"{p}: test file lacks {sorted(missing)}; columns are {list(df.columns)}")
    df["date"] = pd.to_datetime(df["date"])
    return df


def _to_row_index(df, n_agents, tests_path, label=""):
    """Map the register's agent ids to model row indices, or say loudly that it could not."""
    try:
        from .registry_data import _build_agent_id_map
    except ImportError:
        from danish_abm.registry_data import _build_agent_id_map

    p = Path(tests_path)
    id_map = None
    for candidate in (p.parent.parent / "agents.parquet", p.parent / "agents.parquet"):
        id_map = _build_agent_id_map(candidate)
        if id_map is not None:
            break

    n_in = len(df)
    if id_map is None:
        ids = df["agent_id"].astype("int64")
        if len(ids) and int(ids.max()) >= n_agents:
            raise SystemExit(
                f"[seed] no agents.parquet beside {p}, and the register's agent ids run to "
                f"{int(ids.max()):,} against n_agents={n_agents:,}. Truncating them would "
                f"silently drop part of the {label}. "
                f" Put agents.parquet in the wave directory."
            )
        df = df[(ids >= 0) & (ids < n_agents)]
        print(f"  [seed] no agents.parquet beside {p}; ids are already row indices, "
              f"FELL BACK to the range check and kept {len(df):,} of {n_in:,} {label} "
              f"(safe here)")
        return df, {"id_map": False, "n_before": int(n_in), "n_after": int(len(df))}

    valid_ids = set(id_map.keys())
    df = df[df["agent_id"].isin(valid_ids)].copy()
    df["agent_id"] = df["agent_id"].map(id_map).astype(int)
    print(f"  [seed] id map applied to {label}: kept {len(df):,} of {n_in:,}")
    return df, {"id_map": True, "n_before": int(n_in), "n_after": int(len(df))}


def build_stages(n_agents, tests_path, start_date, latent_days, infectious_days,
                 pis, ages=None, rng=None, max_scale=20.0, onset_to_test=0.0):
    """Return (stages, report). Pure: no file is written and nothing is read but tests."""
    rng = rng or np.random.default_rng(20260910)
    t0 = pd.Timestamp(start_date)
    df = _read_tests(tests_path)
    pos = df[df["result"].astype(str).isin(_POSITIVE)].copy()
    pos["infection_date"] = pos["date"] - pd.Timedelta(days=float(latent_days) + float(onset_to_test))

    pre = pos[pos["infection_date"] < t0].sort_values("infection_date")
    latest = pre.groupby("agent_id", as_index=False).last()
    latest, _idrep = _to_row_index(latest, n_agents, tests_path, "seed cohort")

    age_e = (t0 - latest["infection_date"]).dt.total_seconds() / 86400.0
    is_e = age_e <= latent_days
    is_i = (age_e > latent_days) & (age_e <= latent_days + infectious_days)

    det_e = latest.loc[is_e.values, "agent_id"].astype(int).to_numpy()
    det_i = latest.loc[is_i.values, "agent_id"].astype(int).to_numpy()

    residual = np.full(n_agents, -1.0)
    _age = age_e.to_numpy()
    residual[det_e] = np.clip(latent_days - _age[is_e.values], 0.0, None)
    residual[det_i] = np.clip(latent_days + infectious_days - _age[is_i.values], 0.0, None)

    scale = min(1.0 / max(float(pis), 1e-3), float(max_scale))
    stages = np.zeros(n_agents, dtype=np.int64)
    stages[det_e] = STAGE_E
    stages[det_i] = STAGE_I

    def _extra(detected, stage, label):
        want = int(round(len(detected) * scale)) - len(detected)
        if want <= 0:
            return 0
        free = np.flatnonzero(stages == STAGE_S)
        if ages is None:
            pick = rng.choice(free, size=min(want, len(free)), replace=False)
        else:
            a = np.asarray(ages)
            comp = pd.Series(a[detected]).value_counts(normalize=True)
            picks = []
            for band, share in comp.items():
                pool = free[a[free] == band]
                k = min(int(round(want * float(share))), len(pool))
                if k > 0:
                    picks.append(rng.choice(pool, size=k, replace=False))
            pick = np.concatenate(picks) if picks else np.empty(0, dtype=int)
        stages[pick] = stage
        return len(pick)

    n_extra_i = _extra(det_i, STAGE_I, "I")
    n_extra_e = _extra(det_e, STAGE_E, "E")

    report = {
        "start_date": str(t0.date()), "n_agents": int(n_agents),
        "latent_days": float(latent_days), "infectious_days": float(infectious_days),
        "pis": float(pis), "scale_applied": float(scale),
        "detected_E": int(len(det_e)), "detected_I": int(len(det_i)),
        "undetected_E": int(n_extra_e), "undetected_I": int(n_extra_i),
        "seeded_E": int((stages == STAGE_E).sum()), "seeded_I": int((stages == STAGE_I).sum()),
        "seeded_total": int(((stages == STAGE_E) | (stages == STAGE_I)).sum()),
    }
    report["seeded_prevalence_pct"] = round(100.0 * report["seeded_total"] / max(n_agents, 1), 4)
    report["dated_from_register"] = int((residual >= 0).sum())
    report["id_map"] = _idrep
    return stages, report, residual


def build_pending(n_agents, tests_path, start_date, max_lead,
                  pis, ages=None, rng=None, max_scale=20.0, exclude=None, seeded_e=None,
                  onset_to_test=0):
    """Which agents crossed E->I in the `max_lead` days before the window opens."""
    rng = rng or np.random.default_rng(20260912)
    t0 = pd.Timestamp(start_date)
    max_lead = int(max_lead)
    df = _read_tests(tests_path)
    pos = df[df["result"].astype(str).isin(_POSITIVE)].copy()
    if pos.empty:
        raise SystemExit(f"{tests_path}: no positive tests, so no pre-window E->I mass")

    first = pos["date"].min()

    pos["date"] = pos["date"].dt.round("D")

    _ott = int(round(float(onset_to_test)))
    win = pos[(pos["date"] < t0 + pd.Timedelta(days=_ott))
              & (pos["date"] >= t0 - pd.Timedelta(days=max_lead - _ott))].copy()
    win["lead_day"] = (t0 - win["date"]).dt.days.astype(int) + _ott
    n_in_window = int((win["lead_day"] < 1).sum())
    if n_in_window:
        print(f"  [seed] dropped {n_in_window:,} records dated inside the window that "
              f"reached the pre-window filter; check the register's date convention")
    win = win[win["lead_day"] >= 1]

    n_records = len(win)
    win = win.sort_values("date").drop_duplicates(subset=["agent_id"], keep="first")
    n_deduped = len(win)
    win, _idrep = _to_row_index(win, n_agents, tests_path, "pending cohort")

    MIN_COVER_FRAC = 0.05
    by_lead = win["lead_day"].value_counts()
    med = float(by_lead.median()) if len(by_lead) else 0.0
    covered = 0
    for d in range(1, max_lead + 1):
        if d > _ott and float(by_lead.get(d, 0)) < MIN_COVER_FRAC * med:
            break
        covered = d
    win = win[win["lead_day"] <= covered]

    if seeded_e is not None and len(win):
        _e = set(int(x) for x in np.asarray(seeded_e).ravel())
        _dup = win["agent_id"].astype(int).isin(_e)
        if _dup.any():
            print(f"  [seed] {int(_dup.sum()):,} pre-window positives belong to agents seeded "
                  f"in E (their E->I is in the window); not primed")
        win = win[~_dup]

    scale = min(1.0 / max(float(pis), 1e-3), float(max_scale))
    rows = []
    a = np.asarray(ages) if ages is not None else None
    taken = np.zeros(n_agents, dtype=bool)
    taken[win["agent_id"].astype(int).to_numpy()] = True
    if exclude is not None:
        ex = np.asarray(exclude, dtype=int)
        taken[ex[(ex >= 0) & (ex < n_agents)]] = True
    n_short = 0
    for lead, grp in win.groupby("lead_day"):
        det = grp["agent_id"].astype(int).to_numpy()
        rows.append(pd.DataFrame({"agent_id": det, "lead_day": int(lead), "detected": 1}))
        want = int(round(len(det) * scale)) - len(det)
        if want <= 0:
            continue
        free = np.flatnonzero(~taken)
        if a is None:
            k = min(want, len(free))
            pick = rng.choice(free, size=k, replace=False) if k > 0 else np.empty(0, dtype=int)
        else:
            comp = pd.Series(a[det]).value_counts(normalize=True)
            picks = []
            for band, share in comp.items():
                pool = free[a[free] == band]
                k = min(int(round(want * float(share))), len(pool))
                if k > 0:
                    picks.append(rng.choice(pool, size=k, replace=False))
            pick = np.concatenate(picks) if picks else np.empty(0, dtype=int)
        if len(pick) < want:
            n_short += want - len(pick)
        if len(pick):
            taken[pick] = True
            rows.append(pd.DataFrame({"agent_id": pick.astype(int), "lead_day": int(lead),
                                      "detected": 0}))

    out = (pd.concat(rows, ignore_index=True) if rows
           else pd.DataFrame({"agent_id": [], "lead_day": [], "detected": []}, dtype=int))
    if n_short:
        print(f"  [seed] ** the undetected cohort fell {n_short:,} agents short of the "
              f"1/PIS target: the age bands it wanted were exhausted **")
    if scale >= max_scale - 1e-9:
        print(f"  [seed] ** the under-ascertainment scale hit its clamp at {max_scale:g}x "
              f"(PIS {pis:g}); the primed cohort is censored **")
    report = {
        "max_lead_requested": max_lead,
        "covered_lead": covered,
        "residual_burn_in_days": int(max(0, max_lead - covered)),
        "register_first_date": str(first.date()),
        "scale_applied": float(scale),
        "n_records_in_window": int(n_records),
        "n_detected": int(len(win)),
        "repeat_records_dropped": int(n_records - n_deduped),
        "undetected_short": int(n_short),
        "n_primed": int(len(out)),
        "by_lead": {int(k): int(v) for k, v in out["lead_day"].value_counts().sort_index().items()},
        "id_map": _idrep,
    }
    return out, report


def write_stages(pop_dir, n_agents, tests_path, start_date, latent_days, infectious_days,
                 pis, ages=None, rng=None, quiet=False, hosp_delay=None, death_delay=None,
                 onset_to_test=0.0):
    """Write disease_stages.csv for one wave and a JSON record of what went into it."""
    stages, report, residual = build_stages(n_agents, tests_path, start_date, latent_days,
                                            infectious_days, pis, ages=ages, rng=rng,
                                            onset_to_test=onset_to_test)
    report["onset_to_test_days"] = float(onset_to_test)
    path = seed_dir(pop_dir) / "disease_stages.csv"
    atomic_write(path, lambda f: np.savetxt(f, stages.reshape(-1, 1), fmt="%d"))
    rpath = seed_dir(pop_dir) / "disease_stages_residual.csv"
    atomic_write(rpath, lambda f: np.savetxt(f, residual.reshape(-1, 1), fmt="%.4f"))
    report["residual_path"] = str(rpath)
    report["path"] = str(path)

    if hosp_delay is None and death_delay is None:
        print("  [seed] ** no hospitalization_delay or death_delay given: the admission "
              "and death queues will start EMPTY and the first days of the window will "
              "be an artefact, not model output **")
    if hosp_delay is not None or death_delay is not None:
        max_lead = int(max(hosp_delay or 0, death_delay or 0))
        seeded_ids = np.flatnonzero((stages == STAGE_E) | (stages == STAGE_I))
        pend, prep = build_pending(n_agents, tests_path, start_date,
                                   max_lead, pis, ages=ages, rng=rng,
                                   exclude=seeded_ids,
                                   seeded_e=np.flatnonzero(stages == STAGE_E),
                                   onset_to_test=onset_to_test)
        ppath = seed_dir(pop_dir) / "seed_pending.csv"
        atomic_write(ppath, lambda f: pend.to_csv(f, index=False))
        prep["path"] = str(ppath)
        prep["hosp_delay"] = (int(hosp_delay) if hosp_delay is not None else None)
        prep["death_delay"] = (int(death_delay) if death_delay is not None else None)
        report["pending"] = prep
        if not quiet:
            print(f"  [seed] wrote {ppath}: {prep['n_primed']:,} pre-window E->I agents over "
                  f"{prep['covered_lead']} lead days, so the admission and death queues start "
                  f"full rather than empty")
            if prep["residual_burn_in_days"] > 0:
                print(f"  [seed] ** the register begins {prep['register_first_date']}: the queues "
                      f"are primed for lead days 1-{prep['covered_lead']} only (with onset-to-test "
                      f"{float(onset_to_test):g} d), and the longest delay is "
                      f"{max_lead} days: the FIRST {prep['residual_burn_in_days']} DAY(S) of the "
                      f"window are still under-filled. Declare them as burn-in; do not fit them. **")
    else:
        report["pending"] = None

    with open(seed_dir(pop_dir) / "disease_stages_seed.json", "w") as fh:
        json.dump(report, fh, indent=2)
    if not quiet:
        print(f"  [seed] {report['seeded_E']:,} exposed and {report['seeded_I']:,} infectious "
              f"at t=0 ({report['seeded_prevalence_pct']}% of the population), from "
              f"{report['detected_E'] + report['detected_I']:,} register positives scaled by "
              f"{report['scale_applied']:.2f}x for under-ascertainment")
        print(f"  [seed] wrote {path}")
        print(f"  [seed] wrote {rpath}: {report['dated_from_register']:,} agents carry their "
              f"own time-to-go from the register; the rest are spread over the stage")
    return report


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", help="directory holding data_config.yaml")
    ap.add_argument("--pis", type=float, default=None,
                    help="fraction of true infections detected; default: the wave's own "
                         "data_config.yaml, then the checkpoint, then 0.5")
    ap.add_argument("--checkpoint", default=None,
                    help="fallback source for PIS, used only when neither --pis nor the "
                         "wave's data_config.yaml supplies one")
    ap.add_argument("--latent", type=float, default=None)
    ap.add_argument("--infectious", type=float, default=None)
    ap.add_argument("--seed", type=int, default=20260910)
    a = ap.parse_args(argv)

    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from danish_abm.data_config import DataConfig

    dc_path = os.path.join(a.config, "data_config.yaml")
    dc_path = dc_path if os.path.exists(dc_path) else os.path.join(a.config, "config.yaml")
    dc = DataConfig.from_yaml(dc_path)
    pis, pis_src = a.pis, "--pis"
    cfg_pis = getattr(dc, "seed_ascertainment", None) or getattr(dc, "prior_immunity_scale", None)
    if pis is None and cfg_pis:
        pis, pis_src = float(cfg_pis), dc_path
    if pis is None and a.checkpoint and os.path.exists(a.checkpoint):
        import torch
        ck = torch.load(a.checkpoint, weights_only=False, map_location="cpu")
        pis, pis_src = float((ck.get("params") or {}).get("PIS", 0.5)), a.checkpoint
    if pis is None:
        pis, pis_src = 0.5, "the 0.5 default (no --pis, no config value, no checkpoint)"
    print(f"  [seed] PIS {pis:.4f} from {pis_src}   "
          f"(every register positive becomes {1.0 / max(pis, 1e-3):.3f} infections)")
    if a.checkpoint and os.path.exists(a.checkpoint) and pis_src != a.checkpoint:
        try:
            import torch
            _ckp = (torch.load(a.checkpoint, weights_only=False,
                               map_location="cpu").get("params") or {}).get("PIS")
            if _ckp is not None and abs(float(_ckp) - pis) > 1e-6:
                print(f"  [seed] NOTE {os.path.basename(a.checkpoint)} carries PIS "
                      f"{float(_ckp):.4f}; {pis_src} wins at {pis:.4f}. That checkpoint "
                      f"was fitted against a different seed and is now stale -- refit.")
        except Exception as _e:
            print(f"  [seed] (could not read the checkpoint's PIS for comparison: {_e})")

    dp = getattr(dc, "_disease_params", None) or {}

    def _dur(key, flag):
        if flag is not None:
            return float(flag)
        v = dp.get(key)
        if isinstance(v, dict):
            v = v.get("mean")
        if not v:
            raise SystemExit(
                f"{key} is not in this configuration's config ({dc_path}). The seed's E/I split is "
                f"defined by the latent and infectious periods, so guessing one would put "
                f"agents in the wrong compartment. Pass --latent/--infectious explicitly.")
        return float(v)

    latent = _dur("latent_period", a.latent)
    infectious = _dur("infectious_period", a.infectious)
    print(f"  [seed] latent {latent} d, infectious {infectious} d, start {dc.start_date}")

    ages = None
    ap_path = Path(dc.population_dir) / "age.pickle"
    if ap_path.exists():
        import pickle
        with open(ap_path, "rb") as fh:
            _a = pickle.load(fh)
        ages = np.asarray(_a.iloc[:, 0] if hasattr(_a, "iloc") else _a).squeeze()
    else:
        print(f"  [seed] no {ap_path}: seeds not spread by age", flush=True)

    if not dc.individual_test_csv:
        raise SystemExit("this configuration has no individual test file; cannot seed from the register")
    hd, dd = dc.delay_days("hospitalization_delay"), dc.delay_days("death_delay")
    if hd is None or dd is None:
        raise SystemExit(
            f"{dc_path}: hospitalization_delay={hd}, death_delay={dd}. Both are needed to "
            f"prime the delay queues; without them the first days of the window are an "
            f"initial-condition artefact that M and H silently absorb. Declare them in "
            f"the wave's config.yaml.")
    print(f"  [seed] delay queues: admission {hd} d, death {dd} d")
    _ott = (getattr(dc, "_disease_params", None) or {}).get("onset_to_test")
    _ott = float(_ott.get("mean") if isinstance(_ott, dict) else (_ott or 0.0))
    print(f"  [seed] onset to test {_ott:g} d")
    write_stages(dc.population_dir, dc.num_agents, dc.individual_test_csv, dc.start_date,
                 latent, infectious, pis, ages=ages,
                 rng=np.random.default_rng(a.seed),
                 hosp_delay=hd, death_delay=dd, onset_to_test=_ott)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

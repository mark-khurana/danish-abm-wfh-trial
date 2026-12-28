#!/usr/bin/env python
"""Run the emulated two-stage trial of working from home: every parameter draw is simulated
without the intervention and at each coverage, with the same random numbers."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ARM_ENV = {
    "baseline": {},
    "baseline_local": {"ABM_SPATIAL_WEIGHTS": "1,0,0"},
    "baseline_national": {"ABM_SPATIAL_WEIGHTS": "0,0,1"},
    "trial_50_hh": {"ABM_WP_MODE": "stayhome", "ABM_WP_ALPHA": "0.5", "ABM_WP_ASSIGN": "ASSIGN",
                    "ABM_WP_HH_MULT": "1.10", "ABM_WP_NB_MULT": "1.05"},
}
for _a in (25, 50, 75):
    ARM_ENV[f"trial_{_a}"] = {"ABM_WP_MODE": "stayhome", "ABM_WP_ALPHA": str(_a / 100),
                              "ABM_WP_ASSIGN": "ASSIGN"}
    ARM_ENV[f"trial_{_a}_local"] = dict(ARM_ENV[f"trial_{_a}"], ABM_SPATIAL_WEIGHTS="1,0,0")
    ARM_ENV[f"trial_{_a}_national"] = dict(ARM_ENV[f"trial_{_a}"], ABM_SPATIAL_WEIGHTS="0,0,1")
_ALL_KEYS = sorted({k for v in ARM_ENV.values() for k in v} | {"ABM_WP_SEED", "ABM_WP_START_DATE", "ABM_SNAPSHOT_DAY"})
_TRIAL_ARMS = {k for k, v in ARM_ENV.items() if v.get("ABM_WP_MODE") == "stayhome"}


def pressure_groups(pop_dir, n):
    """Group per agent for setting-level pressure: age (0-19, 20-69, 70+) x worker. 0..2 =
    non-workers by age, 3..5 = workers by age."""
    import pandas as pd
    from wfh_trial import population as popio
    ag = pd.read_parquet(os.path.join(pop_dir, "agents.parquet"))
    age = ag["age_group"].to_numpy().astype(int)[:n]
    a3 = np.where(age <= 1, 0, np.where(age <= 6, 1, 2))
    deg = popio.degree(pop_dir, "colleague", n)
    return (a3 + 3 * (deg > 0)).astype(np.int64)


def trial_eligibility(pop_dir, n, trial_cfg):
    """Per-agent eligibility: at least one colleague link AND, when trial.eligibility ==
    "disco", an eligible DISCO-08 occupation (data/eligible_occupations_4digit.csv via
    danish_abm.telework.disco_eligible). Returns (eligible, report)."""
    import pandas as pd
    from wfh_trial import population as popio
    deg = popio.degree(pop_dir, "colleague", n)
    has_link = deg > 0
    how = (trial_cfg or {}).get("eligibility", "worker")
    rep = {"eligibility": how, "with_colleague_link": int(has_link.sum())}
    if how == "worker":
        return has_link, rep
    if how != "disco":
        raise ValueError(f"trial.eligibility={how!r}; expected 'worker' or 'disco'")
    from danish_abm import telework as TW
    ag = pd.read_parquet(os.path.join(pop_dir, "agents.parquet"))
    if "disco08" not in ag.columns:
        raise KeyError("trial.eligibility=disco needs a disco08 column in agents.parquet")
    cut = (trial_cfg or {}).get("eligibility_cutoff")
    occ = TW.disco_eligible(pd.to_numeric(ag["disco08"], errors="coerce").to_numpy()[:n],
                            cutoff=cut)
    rep["eligibility_cutoff"] = 0.75 if cut is None else float(cut)
    el = has_link & occ
    rep.update(occupation_eligible=int(occ.sum()), eligible=int(el.sum()),
               occupation_eligible_without_link=int((occ & ~has_link).sum()))
    if el.sum() == 0:
        raise ValueError(f"no eligible workers: {rep}")
    return el, rep


def write_assignment(pop_dir, n, seed, path, trial_cfg=None):
    """Two-stage trial assignment for one draw (trial.py), by municipality of residence."""
    import pandas as pd
    from wfh_trial import assignment as T
    ag = pd.read_parquet(os.path.join(pop_dir, "agents.parquet"))
    muni = ag["municipality"].to_numpy()[:n]
    el, _ = trial_eligibility(pop_dir, n, trial_cfg)
    tc = trial_cfg or {}
    strata = T.load_strata(_resolve(tc["strata_file"])) if tc.get("strata_file") else None
    a = T.assign(muni, el, seed, strata=strata, exclude=tc.get("exclude") or ())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, u=a["u"], interv=a["interv"], muni=muni,
                        eligible=a["eligible"], codes=a["codes"],
                        interv_muni=a["interv_muni"], stratum=a["stratum"],
                        excluded=a["excluded"],
                        fingerprint=assignment_fingerprint(seed, n, trial_cfg, el))
    return a


def assignment_fingerprint(seed, n, trial_cfg, eligible):
    """What an assignment file was made from: a re-run into the same output directory after
    changing eligibility, strata, exclusions or the population must not silently reuse the
    old assignment."""
    tc = {k: v for k, v in (trial_cfg or {}).items() if k != "time_zero"}
    return json.dumps({"seed": int(seed), "n": int(n), "trial": tc,
                       "n_eligible": int(np.asarray(eligible).sum())}, sort_keys=True, default=str)


def _resolve(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="directory with data_config.yaml/config.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-runs", type=int, default=50)
    ap.add_argument("--runs", default=None, help="subset of draws, e.g. 0-9 or 3,7")
    ap.add_argument("--arms", default="baseline,trial_25,trial_50,trial_75")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--shuffle-seed", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--uncertainty", choices=("calibrated", "none"), default="calibrated",
                    help="'none' runs every draw at the fitted parameters (seed varies)")
    ap.add_argument("--no-daily-reseed", action="store_true",
                    help="turn off day-by-day common random numbers (ABM_DAILY_RESEED)")
    ap.add_argument("--eligibility-cutoff", type=float, default=None,
                    help="sensitivity: teleworkability threshold for eligibility (main 0.75)")
    ap.add_argument("--exclude-munis", default=None,
                    help="comma-separated municipality codes taken out of the trial "
                         "(sensitivity analysis); overrides trial.exclude in the wave config")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.no_daily_reseed:
        os.environ["ABM_DAILY_RESEED"] = "1"

    arms = [s.strip() for s in a.arms.split(",") if s.strip()]
    bad = [x for x in arms if x not in ARM_ENV]
    if bad:
        raise SystemExit(f"unknown arms {bad}; known {sorted(ARM_ENV)}")

    if not os.environ.get("DANISH_ABM_INTERV_DIR"):
        os.environ["DANISH_ABM_INTERV_DIR"] = os.path.join(
            os.path.abspath(a.out), f"_interv_{os.getpid()}")
    os.makedirs(os.environ["DANISH_ABM_INTERV_DIR"], exist_ok=True)

    import torch
    from danish_abm.scenario import ScenarioRunner, ScenarioSpec
    from danish_abm.uncertainty import UncertaintyConfig

    dc = os.path.join(a.config, "data_config.yaml")
    if not os.path.exists(dc):
        dc = os.path.join(a.config, "config.yaml")
    from danish_abm.data_config import DataConfig
    import calibrate as _train
    _train.seed_initial_state(DataConfig.from_yaml(dc))
    runner = ScenarioRunner.from_checkpoint(a.checkpoint, dc, device=a.device)
    pop_dir = runner.base_config["simulation_metadata"]["population_dir"]
    if not os.path.isabs(pop_dir):
        pop_dir = os.path.join(ROOT, pop_dir)
    n = int(runner.n_agents)
    sim_meta = runner.base_config["simulation_metadata"]
    trial_cfg = dict(sim_meta.get("trial") or {})
    if a.eligibility_cutoff is not None:
        trial_cfg["eligibility_cutoff"] = float(a.eligibility_cutoff)
    if a.exclude_munis is not None:
        trial_cfg["exclude"] = [int(x) for x in a.exclude_munis.split(",") if x.strip()]
    time_zero = trial_cfg.get("time_zero")
    d0 = 0
    if time_zero is not None:
        from datetime import date
        d0 = (date.fromisoformat(str(time_zero)) - date.fromisoformat(str(runner.sim_start))).days
        if not 0 <= d0 < int(runner.n_days):
            raise SystemExit(f"trial.time_zero {time_zero} outside the run "
                             f"({runner.sim_start}, {runner.n_days} days)")
        print(f"  trial time zero {time_zero} = day {d0} of the run", flush=True)
    if any(x in _TRIAL_ARMS for x in arms):
        el, el_rep = trial_eligibility(pop_dir, n, trial_cfg)
        print(f"  trial eligibility: {el_rep}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    pg = os.path.join(a.out, "pressure_groups.npy")
    np.save(pg, pressure_groups(pop_dir, n))
    os.environ["ABM_PRESSURE_GROUPS"] = pg

    if a.uncertainty == "calibrated":
        us = sim_meta.get("uncertainty_scales")
        unc = UncertaintyConfig.calibrated_scales(1, overrides=us)
        print("  [uncertainty] " + ", ".join(
            f"{k} cv {unc.priors[k].params.get('cv', float('nan')):.4g}"
            for k in ("R_scale", "M_scale", "H_scale"))
            + (f" (configuration: {us.get('source')})" if us else " (preset)"), flush=True)
        samples = unc.get_ensemble_plan(a.n_runs, seed=a.seed)
    else:
        samples = [None] * a.n_runs

    if a.runs:
        sel = set()
        for part in a.runs.split(","):
            if "-" in part:
                lo, hi = part.split("-")
                sel |= set(range(int(lo), int(hi) + 1))
            else:
                sel.add(int(part))
        plan = [(i, s) for i, s in enumerate(samples) if i in sel]
    else:
        plan = list(enumerate(samples))

    meta = {"arms": arms, "n_runs": a.n_runs, "seed": a.seed, "shuffle_seed": a.shuffle_seed,
            "config": a.config, "checkpoint": a.checkpoint, "population_dir": pop_dir,
            "uncertainty": a.uncertainty, "n_agents": n,
            "sim_start": runner.sim_start, "n_days": int(runner.n_days),
            "daily_reseed": not a.no_daily_reseed,
            "trial": trial_cfg, "time_zero": time_zero,
            "time_zero_day": d0}
    meta_path = os.path.join(a.out, "run_meta.json")
    if os.path.exists(meta_path):
        old_meta = json.load(open(meta_path))
        diff = [k for k in meta if k != "arms" and k in old_meta and old_meta[k] != meta[k]]
        if diff:
            raise SystemExit(f"{meta_path} was written by a run with a different set-up "
                             f"({', '.join(diff)} differ): use a new --out")
        meta["arms"] = list(dict.fromkeys(list(old_meta.get("arms", [])) + arms))
    tmp = f"{meta_path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(tmp, meta_path)

    spec = ScenarioSpec(name="fitted", npi_base="denmark_historical")
    outer_env = {k: os.environ[k] for k in _ALL_KEYS if k in os.environ}
    if outer_env:
        print(f"  environment applied to every arm: {outer_env}", flush=True)
    totals = []
    for i, sample in plan:
        assign_path = os.path.join(a.out, "assign", f"draw_{i:03d}.npz")
        if any(x in _TRIAL_ARMS for x in arms) and os.path.exists(assign_path):
            _seed_i = a.seed + 7919 * (i + 1)
            _el_now, _ = trial_eligibility(pop_dir, n, trial_cfg)
            _want = assignment_fingerprint(_seed_i, n, trial_cfg, _el_now)
            _old = np.load(assign_path)
            _have = str(_old["fingerprint"]) if "fingerprint" in _old.files else None
            if _have != _want:
                raise SystemExit(f"{assign_path} was made from a different trial setup "
                                 f"(or predates fingerprints): delete {os.path.dirname(assign_path)} "
                                 f"and its pg_*.npy, or use a new --out")
        if any(x in _TRIAL_ARMS for x in arms) and not os.path.exists(assign_path):
            asg = write_assignment(pop_dir, n, a.seed + 7919 * (i + 1), assign_path, trial_cfg)
            print(f"  draw {i:3d} assignment: {int(asg['interv_muni'].sum())} of "
                  f"{len(asg['codes'])} municipalities to intervention; "
                  f"{int(np.isfinite(asg['u']).sum()):,} eligible workers there", flush=True)
        if any(x in _TRIAL_ARMS for x in arms):
            pg_i = os.path.join(a.out, "assign", f"pg_{i:03d}.npy")
            if not os.path.exists(pg_i):
                interv = np.load(assign_path)["interv"].astype(np.int64)
                np.save(pg_i, np.load(pg) + 6 * interv)
            os.environ["ABM_PRESSURE_GROUPS"] = pg_i
        for arm in arms:
            for k in _ALL_KEYS:
                os.environ.pop(k, None)
            os.environ.update(outer_env)
            for k, v in ARM_ENV[arm].items():
                os.environ[k] = (str(a.shuffle_seed) if v == "SHUF"
                                 else assign_path if v == "ASSIGN" else v)
            if arm in _TRIAL_ARMS and time_zero is not None:
                os.environ["ABM_WP_START_DATE"] = str(time_zero)
            if time_zero is not None:
                os.environ["ABM_SNAPSHOT_DAY"] = str(d0)
            os.environ["ABM_WP_SEED"] = str(a.seed + i)
            path = os.path.join(a.out, arm, f"run_{i:03d}.npz")
            if os.path.exists(path):
                print(f"  draw {i:3d} {arm:<18s} already done, skipped", flush=True)
                continue
            os.environ["ABM_AGENT_DUMP"] = path
            torch.manual_seed(a.seed + i)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(a.seed + i)
            t0 = time.time()
            spec.name = f"{arm}_{i:03d}"
            res = (runner.run(spec) if sample is None
                   else runner.run_with_uncertainty(spec, sample))
            totals.append({"run": i, "arm": arm,
                           "infections": int(res.total_infections),
                           "deaths": float(res.total_deaths),
                           "hospitalisations": float(res.total_hospitalizations),
                           "seconds": round(time.time() - t0, 1)})
            print(f"  draw {i:3d} {arm:<18s} infections {res.total_infections:>9,} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            res.outcome_analysis = None
            del res
    for k in _ALL_KEYS + ["ABM_AGENT_DUMP", "ABM_PRESSURE_GROUPS"]:
        os.environ.pop(k, None)
    import pandas as pd
    f = os.path.join(a.out, f"run_totals_{plan[0][0]:03d}.csv" if plan else "run_totals.csv")
    df = pd.DataFrame(totals)
    if os.path.exists(f):
        df = pd.concat([pd.read_csv(f), df]).drop_duplicates(["run", "arm"], keep="last")
    df.sort_values(["run", "arm"]).to_csv(f, index=False)
    print(f"wrote {len(totals)} runs to {a.out}")


if __name__ == "__main__":
    main()

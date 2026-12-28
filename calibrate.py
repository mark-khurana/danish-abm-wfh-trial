#!/usr/bin/env python
"""Train / calibrate the Danish ABM against ground-truth surveillance data."""

from __future__ import annotations

import argparse
import copy
import gc
import os
import sys
import time
import warnings

import json
import math

warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step\\(\\)` before `optimizer.step\\(\\)`")
warnings.filterwarnings("ignore", message="To copy construct from a tensor")

import types

import torch
import numpy as np
from omegaconf import OmegaConf


def _step_no_snapshots(self, num_steps=None):
    import re as _re
    from agent_torch.core.helpers import get_by_path, set_by_path

    from danish_abm.substeps.utils import _check_property_length
    assert self.state is not None
    if not num_steps:
        num_steps = self.config["simulation_metadata"]["num_steps_per_episode"]
    num_substeps = self.config["simulation_metadata"]["num_substeps_per_step"]
    print(f"  [patch] _step_no_snapshots active (fully inlined, no copy_module)", flush=True)
    for time_step in range(num_steps):
        self.state["current_step"] = time_step
        for substep in self.config["substeps"].keys():
            observation_profile, action_profile = {}, {}
            for agent_type in self.config["substeps"][substep]["active_agents"]:
                observation_profile[agent_type] = self.controller.observe(
                    self.state, self.initializer.observation_function, agent_type
                )
                action_profile[agent_type] = self.controller.act(
                    self.state, observation_profile[agent_type],
                    self.initializer.policy_function, agent_type,
                )
            next_substep = (int(substep) + 1) % num_substeps
            self.state["current_substep"] = str(next_substep)
            for trans_func in self.config["substeps"][substep]["transition"].keys():
                updated_vals = self.initializer.transition_function[substep][trans_func](
                    state=self.state, action=action_profile
                )
                for var_name, value in updated_vals.items():
                    source_path = self.config["substeps"][substep]["transition"][
                        trans_func]["input_variables"][var_name]
                    _path = _re.split("/", source_path)
                    _check_property_length(self.state, _path, value, substep,
                                           trans_func, var_name, time_step)
                    set_by_path(self.state, _path, value)
            del observation_profile, action_profile


def _patch_runner_no_snapshots(runner):
    """Replace runner.step with snapshot-free, in-place version."""
    runner.step = types.MethodType(_step_no_snapshots, runner)
    runner.state_trajectory = []


IAR_SOURCES = ("auto", "aggregate", "register", "fixed")


def parse_args():
    p = argparse.ArgumentParser(description="Calibrate Danish ABM")
    p.add_argument(
        "--data",
        required=True,
        help="Path to the wave's data config YAML (e.g. wfh_trial/"
             "autumn2020/data_config.yaml)",
    )
    p.add_argument("--episodes", type=int, default=100,
                   help="Calibration episodes (gradient steps). 100 recommended "
                        "for robust calibration; 10-20 for quick smoke tests.")
    p.add_argument("--lr", type=float, default=0.03, help="Learning rate")
    p.add_argument("--n-runs", type=int, default=200,
                   help="Ensemble runs per scenario (200=stable 95%% CIs, 1=quick test)")
    p.add_argument("--no-pdf", action="store_true", help="Skip PDF generation")
    p.add_argument("--calibrate-only", action="store_true",
                   help="Stop after the fit: write calibrated_params.pt, "
                        "calibration_history.csv, the parameter table and "
                        "channel_shares.csv, then exit WITHOUT running the "
                        "counterfactual scenarios. Those are four more "
                        "full-population simulations in the same process and are "
                        "best run separately. Run them separately against the checkpoint.")
    p.add_argument("--output-dir", default=".", help="Directory for output files")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device for training",
    )

    p.add_argument("--transfer-layers", default=None,
                   help="Comma-separated layer names whose weights should be taken "
                        "from another wave and held fixed, e.g. 'colleague,classmate'. "
                        "Use when the channel was closed for this whole wave, so the "
                        "data cannot identify it. Requires --transfer-from.")
    p.add_argument("--transfer-from", default=None,
                   help="calibrated_params.pt of a wave where those channels WERE "
                        "open, to take the weights from.")
    p.add_argument("--transfer-scale", type=float, default=1.0,
                   help="Multiply the transferred/derived weights by this factor. For "
                        "the sensitivity analysis the manuscript needs: re-run at e.g. "
                        "0.5 and 1.5 and report how the counterfactual moves.")
    p.add_argument("--structural-q", default=None,
                   help="JSON from wfh_trial/contacts/fit_structural_q.py. Layer "
                        "weights DERIVED from the contact network plus published "
                        "setting shares (q_L ~ share_L / structural mass) and held "
                        "fixed, so calibration fits only the overall scale (weekly R2) "
                        "plus severity and ascertainment. Preferred over "
                        "--transfer-from: five layer weights are not identifiable from "
                        "national incidence curves.")

    p.add_argument("--no-anchor-r2", action="store_true",
                   help="Skip the pre-calibration R2 scale anchoring. Only for "
                        "reproducing older runs; without it the "
                        "infection level is set by a hardcoded 2.5 placeholder.")
    p.add_argument("--anchor-r2-iters", type=int, default=8,
                   help="Max bisection steps when anchoring R2 (default 8). Each "
                        "step is one full forward run.")
    p.add_argument("--anchor-r2-lo", type=float, default=None, metavar="SCALE",
                   help="Lower end of the R2 multiplier bracket for the anchor "
                        "(default R2_LO).")
    p.add_argument("--anchor-r2-hi", type=float, default=None, metavar="SCALE",
                   help="Upper end of the R2 multiplier bracket for the anchor "
                        "(default R2_HI). Lower it to keep the search off the "
                        "burnt-out branch when the pre-saturation root is known "
                        "to sit below the initial scale.")
    p.add_argument("--preflight", action="store_true",
                   help="Probe the model across decades of R2, verify it responds "
                        "and that the anchor target sits above the seeding floor, "
                        "then EXIT without calibrating. Runs the same setup path a "
                        "real run does. Use with --sample-frac for a fast check.")
    p.add_argument("--anchor-test-types", default=None, metavar="TYPES",
                   help="Comma-separated test_type values the positivity anchor may "
                        "use, e.g. 'antigen'. The anchor reads positivity as "
                        "population prevalence, which holds only for unselected "
                        "testing; Danish antigen swabs were the coronapas access "
                        "regime (~200k/day) and are the usable screening proxy. "
                        "Omit to use all tests, which requires --test-seeking-bias to "
                        "be stated explicitly.")
    p.add_argument("--antigen-sensitivity", type=float, default=None, metavar="S",
                   help="Override antigen sensitivity (default 0.60). The "
                        "antigen-anchored target scales as 1/S, so sweep 0.55-0.73 "
                        "(Dinnes et al. 2022) as a sensitivity analysis.")
    p.add_argument("--test-seeking-bias", type=float, default=None, metavar="B",
                   help="Prevalence among the tested divided by population "
                        "prevalence. Fitted level goes as 1/B, so B=1 (unselected "
                        "testing) is the most permissive admissible value, not a "
                        "neutral one. Defaults to 1.0 ONLY for an antigen-restricted "
                        "anchor; required otherwise, because this register measures "
                        "relative selection between arms at 2.97 (W2) and 2.26 (W3) "
                        "and assuming 1.0 on a symptom-indicated arm contradicts that. ")
    p.add_argument("--no-reanchor", action="store_true",
                   help="Skip the re-anchor after the episode loop. The re-anchor exists "
                        "because M and H are NOT pure output scalers -- I->D routing "
                        "removes infectious agents, so once their closed-form MLEs move "
                        "them the anchored level no longer holds. Skipping this leaves the level unverified.")
    p.add_argument("--no-freeze-transmission", action="store_true",
                   help="Let the episodes keep fitting the transmission parameters. OFF "
                        "by default, and turning it on invalidates the anchored level: "
                        "the anchor measures positivity as a function of R2, q_layers, "
                        "R_community, spillover, spatial mixing, isolation and PIS at "
                        "their initial values, so the level it finds only holds while "
                        "those stay put. Diagnostic use only.")
    p.add_argument("--test-specificity", type=float, default=None, metavar="SP",
                   help="Override the specificity of the register's POSITIVE FLAG (not "
                        "of the raw assay). (1-SP) is a hard false-positive floor under "
                        "model positivity, so observed positivity >= (1-SP) bounds it "
                        "from the data. Sweep the admissible range to show the fitted "
                        "level is insensitive to it.")
    p.add_argument("--provisional-anchor", action="store_true",
                   help="Allow a structural-q file with no channel_balance, for the "
                        "anchor that runs BEFORE balancing. Its checkpoint "
                        "only seeds the balance stage and the bias estimate; never report it.")
    p.add_argument("--balance-channels", default=None, metavar="OUT.json",
                   help="Measure the realised split PER LAYER from forward passes, "
                        "write a --structural-q file with each q_L corrected onto "
                        "its target share, and EXIT. The structural mass omits "
                        "factors _lam applies (infector A(j), /I_bar) and both are "
                        "age-dependent, so the gap differs by layer.")
    p.add_argument("--balance-iters", type=int, default=8,
                   help="Max re-measure iterations for --balance-channels "
                        "(default 8). The correction is first-order: moving the "
                        "split moves the epidemic, so it is re-measured. 8 because "
                        "a 4.4x starting miss needs 3-6 passes to reach 15%% under "
                        "plausible feedback, and each pass is one forward run.")
    p.add_argument("--balance-tol", type=float, default=0.15,
                   help="Convergence tolerance for --balance-channels: stop when "
                        "every layer is within this fraction of its target share "
                        "(default 0.15).")
    p.add_argument("--balance-r2-scale", default="auto",
                   help="R2 scale at which --balance-channels measures the split: "
                        "a float, or 'auto' (default) to take the anchored level "
                        "from the checkpoint already in --output-dir. The raw "
                        "derived-q scale is NOT a safe default because it can run far above the fitted level.")
    p.add_argument("--balance-level-runs", type=int, default=5,
                   help="Forward runs allowed to restore the level between balance "
                        "iterations (default 5). Raise it near the epidemic threshold."
                        "")
    p.add_argument("--balance-damping", type=float, default=1.0,
                   help="Exponent on each balance correction (default 1.0 = full "
                        "step). Lower it to ~0.6 if the per-layer ratios oscillate "
                        "between iterations instead of shrinking.")
    p.add_argument("--anchor-r2-tol", type=float, default=0.10,
                   help="Relative tolerance on model/observed positivity for the "
                        "R2 anchor (default 0.10).")

    p.add_argument("--no-multi-strain", action="store_true")
    p.add_argument("--no-distributional", action="store_true")
    p.add_argument("--no-seasonal", action="store_true")
    p.add_argument("--no-vaccination", action="store_true")
    p.add_argument("--no-testing", action="store_true")

    p.add_argument("--sample-frac", type=float, default=None,
                   help="Stratified sample fraction for calibration (e.g. 0.05 for 5%%). "
                        "Calibrates on sample, runs scenarios on full population.")

    p.add_argument("--initial-infection-ratio", type=float, default=0.01)
    p.add_argument("--importation-rate", type=float, default=None,
                   help="per susceptible per day; default the wave's importation_per_day, "
                        "else 5e-5 (uncited legacy value)")
    p.add_argument("--vaccination-capacity", type=int, default=2500)
    p.add_argument("--vaccination-start-day", type=int, default=27)
    p.add_argument("--hospitalization-delay", type=int, default=5)
    p.add_argument("--iar-source", default="auto", choices=list(IAR_SOURCES),
                   help="Which testing series drives the in-wave ascertainment rate "
                        "(IAR = sigmoid(a*log(tests_per_capita)+b)). 'aggregate' uses "
                        "the national SSI Test_pos_over_time.csv, which matches the "
                        "cases term's target (national reported cases). 'register' uses "
                        "the individual test records, which matches what the positivity "
                        "anchor scores. 'fixed' is a learnable scalar with no volume "
                        "signal. 'auto' (default) keeps the historical precedence — "
                        "aggregate if the CSV is found, else register, else fixed — "
                        "which decides a modelling choice by which files are on disk. "
                        "An explicitly requested source that is unavailable is an "
                        "error, never a silent fallback. Changing this changes the "
                        "calibrated level: recalibrate, do not mix.")

    return p.parse_args()


def build_config(data_cfg, args):
    """Build the full model config from base YAML + data config + CLI args."""
    from danish_abm.data_config import DataConfig

    dc = data_cfg

    base_yaml = os.path.join(dc.repo_root, "danish_abm", "yamls", "config.yaml")
    cfg_omega = OmegaConf.load(base_yaml)
    _pop_dir = str(dc.population_dir)
    _ds_path = str(dc.population_dir / "disease_stages.csv")
    cfg_omega.simulation_metadata.population_dir = _pop_dir
    cfg_omega.simulation_metadata.num_agents = dc.num_agents
    cfg_omega.simulation_metadata.disease_stage_file = _ds_path
    cfg_omega.simulation_metadata.age_group_file = str(dc.population_dir / "age.pickle")
    cfg_omega.simulation_metadata.infection_network_file = str(dc.network_file)
    cfg_omega.simulation_metadata.mapping_path = str(dc.population_dir / "mapping.json")
    cfg_omega.simulation_metadata.num_steps_per_episode = dc.n_days
    cfg_omega.simulation_metadata.NUM_WEEKS = (dc.n_days + 6) // 7
    cfg_omega.simulation_metadata.INFINITY_TIME = dc.n_days + 50
    config = OmegaConf.to_container(cfg_omega, resolve=True)

    dc.patch_model_config(config)

    meta = config["simulation_metadata"]
    meta["device"] = args.device

    meta["multi_strain"] = not args.no_multi_strain
    if meta["multi_strain"]:
        from danish_abm.strains import StrainConfig as _SC
        meta["strain_config"] = {
            "preset": _SC.preset_for_variant(meta.get("variant_name"))}

    meta["disease_params_distributional"] = not args.no_distributional
    if meta["disease_params_distributional"] and "disease_params" not in meta:
        meta["disease_params"] = {
            "latent_period": {"mean": 3.0, "ci95": [1.0, 6.0]},
            "infectious_period": {"mean": 5.0, "ci95": [3.0, 8.0]},
            "generation_time": {"mean": 5.5, "ci95": [2.5, 9.5]},
            "immunity_waning": {"mean": 180.0, "ci95": [90.0, 365.0]},
        }

    if not args.no_seasonal and "seasonal" not in meta:
        meta["seasonal"] = "covid_mild"
    _seasonal_resolved = meta.get("seasonal", None)
    if _seasonal_resolved is None and not args.no_seasonal:
        print("  [seasonal] NO seasonal forcing (config sets `seasonal: null`, which "
              "defeats the covid_mild default at calibrate.py's membership test). The "
              "level is anchored without forcing; scenarios read this from the "
              "checkpoint so both paths agree.")
    else:
        print(f"  [seasonal] forcing = {_seasonal_resolved!r}")

    meta["vaccination_enabled"] = (not args.no_vaccination) and not meta.get("no_vaccination", False)
    if meta.get("no_vaccination"):
        print("  [vaccination] OFF: the configuration sets no_vaccination", flush=True)
    meta["vaccination_daily_capacity"] = args.vaccination_capacity
    meta["vaccination_start_day"] = args.vaccination_start_day
    if "vaccination_vaccine_type" not in meta:
        meta["vaccination_vaccine_type"] = "mrna_covid"
    if "vaccination_age_efficacy" not in meta:
        meta["vaccination_age_efficacy"] = {"7": 0.75}

    meta["testing_enabled"] = not args.no_testing
    if "base_testing_rate" not in meta:
        meta["base_testing_rate"] = 0.015
    if "symptomatic_testing_multiplier" not in meta:
        meta["symptomatic_testing_multiplier"] = 5.0
    if "isolation_compliance" not in meta:
        meta["isolation_compliance"] = 0.8
    if "isolation_duration" not in meta:
        meta["isolation_duration"] = 10

    meta["initial_infection_ratio"] = args.initial_infection_ratio
    if args.importation_rate is not None or "daily_importation_rate" not in meta:
        meta["daily_importation_rate"] = (args.importation_rate if args.importation_rate is not None
                                          else 0.00005)
        print(f"  [importation] rate {meta['daily_importation_rate']:.3g} per susceptible per "
              f"day ({'--importation-rate' if args.importation_rate is not None else 'DEFAULT: not set in the configuration'})",
              flush=True)
    else:
        print(f"  [importation] {meta.get('importation_per_day')} per day, set in the configuration "
              f"(rate {meta['daily_importation_rate']:.3g} per susceptible per day)", flush=True)
    if args.hospitalization_delay != 5:
        meta["hospitalization_delay"] = args.hospitalization_delay
    elif "hospitalization_delay" not in meta:
        meta["hospitalization_delay"] = 6
    if "REINFECTION_SUSCEPTIBILITY" not in meta:
        meta["REINFECTION_SUSCEPTIBILITY"] = 0.0

    return config, dc


def fit_burn_in_by_stream(meta, override_env="ABM_FIT_BURN_IN"):
    """Days at the head of the window that are NOT in-window model output, per stream."""
    env = os.environ.get(override_env, "")
    if env != "":
        n = max(0, int(env))
        return {"deaths": n, "hosp": n, "cases": 0}
    _d = int(meta.get("death_delay", 0) or 0)
    _h = int(meta.get("hospitalization_delay", 0) or 0)
    return {"deaths": _d + 1 if _d > 0 else 0, "hosp": _h + 1 if _h > 0 else 0, "cases": 0}


def _seed_duration(dc, key, default):
    """A disease duration in days for the seed, from THIS wave's config."""
    dp = getattr(dc, "_disease_params", None) or {}
    v = dp.get(key)
    if isinstance(v, dict):
        v = v.get("mean")
    if not v:
        raise SystemExit(
            f"{key} is not in this configuration's config, and the seed's E/I split is defined by "
            f"it. Set ABM_SEED_LATENT / ABM_SEED_INFECTIOUS explicitly, or "
            f"ABM_SEED_PREVALENCE=0 to start empty (which is the defect this fixes).")
    return float(v)


def _seed_onset_to_test(dc):
    """Onset-to-test delay in days for the seed's back-dating: the wave's declared
    `onset_to_test`, else 0 (a test on the day of onset, the reading before 28 Nov), said."""
    dp = getattr(dc, "_disease_params", None) or {}
    v = dp.get("onset_to_test")
    if isinstance(v, dict):
        v = v.get("mean")
    if v is None:
        print("  [seed] onset_to_test not set in the configuration: positives back-dated by the "
              "latent period only (test on the day of onset)", flush=True)
        return 0.0
    return float(v)


def _seed_ages(dc):
    """Age band per agent, so the undetected seeds follow the detected age structure."""
    import numpy as _np2
    import pandas as _pd2
    p = dc.population_dir / "agents.parquet"
    if not p.exists():
        return None
    df = _pd2.read_parquet(p)
    col = next((c for c in ("age", "age_group", "alder") if c in df.columns), None)
    return None if col is None else _np2.asarray(df[col].values).squeeze()


def generate_derived_population_files(dc):
    """Regenerate disease_stages.csv and the attribute pickles from agents.parquet."""
    import numpy as _np
    import os as _os
    import pandas as _pd
    import pickle as _pkl

    from danish_abm.seed_state import seed_dir as _seed_dir, atomic_write as _atomic
    _ds_path = _seed_dir(dc.population_dir) / "disease_stages.csv"
    _atomic(_ds_path, lambda f: _np.savetxt(f, _np.zeros((dc.num_agents, 1), dtype=int), fmt="%d"))
    print(f"  Generated {_ds_path}: {dc.num_agents:,} rows (all susceptible)")


    _agents_path = dc.population_dir / "agents.parquet"
    if _agents_path.exists():
        _adf = _pd.read_parquet(_agents_path)
        _col_map = {
            "age": next((c for c in ["age", "age_group", "alder"] if c in _adf.columns), None),
            "sex": next((c for c in ["sex", "koen"] if c in _adf.columns), None),
            "municipality": next((c for c in ["municipality", "kommune", "muni_id"] if c in _adf.columns), None),
            "comorbidity": next((c for c in ["charlson_comorbidity_index", "charlson", "cci"] if c in _adf.columns), None),
            "income": next((c for c in ["income_level", "income"] if c in _adf.columns), None),
            "socio13": next((c for c in ["socio13", "SOCIO13", "socio"] if c in _adf.columns), None),
        }
        for _pkl_name, _parquet_col in _col_map.items():
            if _parquet_col is not None:
                _pkl_path = dc.population_dir / f"{_pkl_name}.pickle"
                _data = _pd.DataFrame(_adf[_parquet_col].values, columns=[_pkl_name])
                with open(_pkl_path, "wb") as _f:
                    _pkl.dump(_data, _f)
        _generated = [k for k, v in _col_map.items() if v is not None]
        print(f"  Generated pickle files from agents.parquet: {_generated}")
        del _adf

    seed_initial_state(dc)


def seed_initial_state(dc):
    """Write this configuration's starting state (disease_stages.csv, residuals,
    seed_pending.csv) into seed_dir(population_dir). Deterministic given the wave config.
    Called by calibrate.py AND by every scenario run (run_trial.py), so a run never starts
    from another wave's seed left in a shared population directory."""
    import numpy as _np
    import os as _os
    if _os.environ.get("ABM_SEED_PREVALENCE", "1") != "0":
        try:
            from danish_abm.seed_state import write_stages as _seed_write
            _pis = float(_os.environ.get("ABM_SEED_PIS", "") or
                         (dc.seed_ascertainment if getattr(dc, "seed_ascertainment", None) else
                          (dc.prior_immunity_scale if getattr(dc, "prior_immunity_scale", None) else 0.5)))
            print(f"  [seed] ascertainment {_pis:.3f} ("
                  + ("seed_ascertainment" if getattr(dc, "seed_ascertainment", None) else "prior_immunity_scale")
                  + ")", flush=True)
            _lat = float(_os.environ.get("ABM_SEED_LATENT", "") or _seed_duration(dc, "latent_period", 5.1))
            _inf = float(_os.environ.get("ABM_SEED_INFECTIOUS", "") or _seed_duration(dc, "infectious_period", 5.0))
            if not dc.individual_test_csv:
                print("  [seed] ** this configuration has no individual test file: starting empty, "
                      "which cannot reproduce a wave already in progress **")
            else:
                _hd = dc.delay_days("hospitalization_delay")
                _dd = dc.delay_days("death_delay")
                if _hd is None or _dd is None:
                    raise SystemExit(
                        f"hospitalization_delay={_hd}, death_delay={_dd} in this configuration's "
                        f"config. Both are needed to prime the admission and death delay "
                        f"queues; without them the first days of the window are an "
                        f"initial-condition artefact that the closed-form M and H absorb "
                        f"into the severity parameters.")
                _seed_write(dc.population_dir, dc.num_agents, dc.individual_test_csv,
                            dc.start_date, _lat, _inf, _pis,
                            ages=_seed_ages(dc),
                            rng=_np.random.default_rng(int(_os.environ.get("ABM_SEED_RNG", "20260910"))),
                            hosp_delay=_hd, death_delay=_dd,
                            onset_to_test=_seed_onset_to_test(dc))
        except Exception as _e:
            raise SystemExit(f"seeding the initial state failed ({type(_e).__name__}: {_e}). "
                             f"Set ABM_SEED_PREVALENCE=0 to run without it, knowing that the "
                             f"wave then starts with nobody infected.")
    else:
        print("  [seed] ABM_SEED_PREVALENCE=0: starting with nobody infected")


def build_npi_schedule_for_dates(start_date, end_date, profile=None):
    """Build NPI schedule from OxCGRT data for any date range."""
    try:
        from danish_abm.data.oxcgrt.prep_oxcgrt import oxcgrt_to_npi_schedule
        schedule = oxcgrt_to_npi_schedule(start_date, end_date, profile=profile)
        print(f"  NPI schedule from OxCGRT: {start_date} to {end_date}"
              + (f" (profile {profile})" if profile else ""))
        print(f"  {schedule.describe()}")
        return schedule
    except Exception as e:
        if profile is not None:
            raise
        print(f"  WARNING: Could not load OxCGRT data ({e}), using empty NPI schedule")
        from danish_abm.npi import NPISchedule
        from datetime import datetime
        n_days = (datetime.strptime(end_date, "%Y-%m-%d") -
                  datetime.strptime(start_date, "%Y-%m-%d")).days
        return NPISchedule(n_days=n_days)


def _smooth7(x):
    """7-day rolling mean for a 1D tensor or array."""
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()
    if len(x) < 7:
        return x
    kernel = torch.ones(1, 1, 7) / 7.0
    padded = torch.nn.functional.pad(x.view(1, 1, -1), (3, 3), mode="replicate")
    return torch.nn.functional.conv1d(padded, kernel).squeeze()


def _init_r2_from_deaths(gt_deaths, n_weeks, n_days, ifr=0.005, *,
                         infection_to_death_days, deaths_after_window=None,
                         log=print):
    """Initialize the weekly R2 SHAPE from the death curve."""
    def _np1(x):
        if x is None:
            return np.zeros(0)
        if hasattr(x, "detach"):
            x = x.detach()
        if hasattr(x, "numpy"):
            x = x.numpy()
        return np.asarray(x, dtype=float).reshape(-1)

    deaths_np = _np1(gt_deaths)[:n_days]
    tail = _np1(deaths_after_window)

    lag = int(round(float(infection_to_death_days)))
    if lag < 1:
        raise ValueError(
            f"infection_to_death_days={infection_to_death_days!r} gives a lag of {lag} "
            f"days. The weekly R2 shape IS the death curve shifted back by the "
            f"infection->death lag; a non-positive lag means it is not shifted at all.")

    extended = np.concatenate([deaths_np, tail])
    n_weeks_eff = max(1, int(n_weeks))

    covered = max(0, min(n_days, len(extended) - lag))
    shifted = np.zeros(n_days)
    if covered > 0:
        shifted[:covered] = extended[lag:lag + covered]

    weekly = np.full(n_weeks_eff, np.nan)
    for w in range(n_weeks_eff):
        lo = w * 7
        hi = min(lo + 7, n_days)
        hi_c = min(hi, covered)
        if lo < hi_c:
            weekly[w] = float(shifted[lo:hi_c].mean()) * 7.0

    n_missing = int(np.isnan(weekly).sum())
    if n_missing == n_weeks_eff:
        log(f"  ** R2 init: no death data reaches ANY week at a {lag}-day lag "
            f"({len(deaths_np)} in-window days, {len(tail)} after). Falling back to a "
            f"FLAT shape -- the level still comes from the anchor, but the trajectory "
            f"is now unshaped. **")
        return [2.5] * n_weeks_eff

    last = np.nan
    for w in range(n_weeks_eff):
        if np.isnan(weekly[w]):
            weekly[w] = last
        else:
            last = weekly[w]
    if np.isnan(weekly).any():
        weekly = np.where(np.isnan(weekly), np.nanmean(weekly), weekly)

    mean_proxy = float(weekly.mean())
    if not np.isfinite(mean_proxy) or mean_proxy <= 0:
        log(f"  ** R2 init: the {lag}-day-lagged death curve sums to {mean_proxy!r}; "
            f"falling back to a FLAT shape. **")
        return [2.5] * n_weeks_eff

    _raw = [2.5 * (weekly[w] / mean_proxy) for w in range(n_weeks_eff)]
    r2 = [float(max(0.3, min(8.0, v))) for v in _raw]
    _lo_hits = sum(1 for v in _raw if v < 0.3)
    _hi_hits = sum(1 for v in _raw if v > 8.0)
    if _lo_hits or _hi_hits:
        log(f"  ** R2 init: {_lo_hits} week(s) clipped at the 0.3 floor and "
            f"{_hi_hits} at the 8.0 ceiling, out of {n_weeks_eff}. The weekly shape is "
            f"the clip, not the death curve, in those weeks (raw range "
            f"{min(_raw):.2f}-{max(_raw):.2f}). **")
    else:
        log(f"  R2 init: weekly shape spans {max(_raw) / max(min(_raw), 1e-12):.1f}x "
            f"({min(_raw):.2f}-{max(_raw):.2f}), clear of the [0.3, 8.0] clip")

    log(f"  R2 init: infection->death lag {lag} d, "
        f"{covered}/{n_days} days covered"
        + (f", {len(tail)} post-window death days used" if len(tail) else
           " (NO post-window deaths passed)"))
    if n_missing:
        log(f"  ** R2 init: the last {n_missing} of {n_weeks_eff} weeks had no death "
            f"to look forward to and CARRY FORWARD the last data-driven week. Pass "
            f"deaths_after_window to remove the extrapolation. **")
    return r2


def _init_r2_from_rt(rt_csv, sim_start, n_weeks, n_days, seasonal_cfg=None,
                     sim_start_doy=0, log=print):
    """Weekly R2 SHAPE from a renewal-model R_t for the same window."""
    import pandas as pd
    rt = pd.read_csv(rt_csv, parse_dates=["date"]).set_index("date")["mean"]
    days = pd.date_range(pd.Timestamp(sim_start), periods=n_days, freq="D")
    missing = days.difference(rt.index)
    if len(missing):
        raise SystemExit(f"R2 init from R_t: {rt_csv} lacks {len(missing)} window days "
                         f"(first {missing[0].date()})")
    r = rt.reindex(days).to_numpy(dtype=float)
    seas = np.ones(n_days)
    if seasonal_cfg:
        from danish_abm.seasonal import SeasonalForcing, get_seasonal
        sf = (get_seasonal(seasonal_cfg) if isinstance(seasonal_cfg, str) else
              get_seasonal(seasonal_cfg["preset"]) if seasonal_cfg.get("preset") else
              SeasonalForcing(**seasonal_cfg))
        seas = np.array([sf(d, sim_start_doy) for d in range(n_days)], dtype=float)
    weekly = []
    for w in range(n_weeks):
        lo, hi = w * 7, min(w * 7 + 7, n_days)
        if lo >= n_days:
            weekly.append(weekly[-1])
            continue
        weekly.append(float((r[lo:hi] / seas[lo:hi]).mean()))
    weekly = np.array(weekly)
    r2 = list(2.5 * weekly / weekly.mean())
    log(f"  R2 init from R_t ({os.path.basename(rt_csv)}): weekly R_t/seasonal spans "
        f"{weekly.min():.3f}-{weekly.max():.3f} ({weekly.max() / weekly.min():.2f}x); "
        f"shape {[f'{v:.2f}' for v in r2]}")
    return [float(v) for v in r2]


def infection_to_sample_pmf(onset_to_test=2, meanlog=1.621, sdlog=0.418, max_days=40):
    """Daily pmf of the delay from infection to test sample: Lauer et al. 2020 incubation,
    log-normal (1.621, 0.418), plus onset-to-test `onset_to_test` days (Bosdriesz et al.
    2025). The same delay the epidemia fit uses (fit_epidemia.R i2case), so the agent-based
    cases term compares like with like."""
    from math import erf, log, sqrt
    cdf = lambda x: 0.0 if x <= 0 else 0.5 * (1 + erf((log(x) - meanlog) / (sdlog * sqrt(2))))
    k = np.arange(max_days + 1)
    inc = np.array([cdf(d + 1) - cdf(d) for d in range(max_days + 1)])
    pmf = np.zeros(max_days + 1)
    pmf[onset_to_test:] = inc[:max_days + 1 - onset_to_test]
    return pmf / pmf.sum()


def delay_series(x, pmf):
    """Causal convolution: expected events on day t from infections on days <= t."""
    x = torch.as_tensor(x, dtype=torch.float32)
    w = torch.as_tensor(pmf, dtype=torch.float32)
    out = torch.zeros_like(x)
    for k in range(min(len(w), len(x))):
        if w[k] > 0:
            out[k:] += w[k] * x[:len(x) - k]
    return out


def _anchor_r2_scale(measure, observed_positivity, *, lo=None, hi=None,
                     max_iters=8, tol=0.10, branch_tol=0.05, log=print):
    """Find the scalar multiplier on R2 that reproduces observed test positivity."""
    lo = R2_LO if lo is None else lo
    hi = R2_HI if hi is None else hi
    if not (observed_positivity > 0):
        raise ValueError(
            f"observed positivity must be positive, got {observed_positivity}")

    evals = []
    _state = {"descending": False}

    def _diag(status, scale, ratio):
        return {"status": status, "scale": scale, "ratio": ratio,
                "evals": evals, "descending": _state["descending"]}

    def _ratio(s):
        pos = measure(s)
        r = pos / observed_positivity
        evals.append({"scale": s, "model_positivity": pos, "ratio": r})
        log(f"    [anchor-R2] scale={s:.5f} -> model positivity "
            f"{pos * 100:.3f}% / observed {observed_positivity * 100:.3f}% "
            f"({r:.2f}x)")
        return r

    log(f"  Anchoring R2's absolute scale to observed test positivity "
        f"({observed_positivity * 100:.2f}%)")
    log(f"    bracket [{lo:g}, {hi:g}], tol {tol:.0%}, up to {max_iters} "
        f"bisection steps after bracketing")

    s_mid = 1.0
    r_mid = _ratio(s_mid)
    if abs(r_mid - 1.0) <= tol:
        log(f"    [anchor-R2] initial scale already within tolerance")
        return s_mid, _diag("converged", s_mid, r_mid)

    s_under = s_over = None
    if r_mid > 1.0:
        s_over = s_mid
        s = s_mid
        while s > lo:
            s = max(s / 4.0, lo)
            if _ratio(s) < 1.0:
                s_under = s
                break
            s_over = s
        if s_under is None:
            log(f"    [anchor-R2] ** FLOOR REACHED ** even at scale {lo:g} the "
                f"model overshoots observed positivity. R2 is not the binding "
                f"constraint — check the q absolute scale, initial seeding / "
                f"importation rate, and prior immunity.")
            return lo, _diag("floor_reached", lo, evals[-1]["ratio"])
    else:
        s_dn = max(s_mid / 4.0, lo)
        r_dn = _ratio(s_dn) if s_dn < s_mid else r_mid
        _state["descending"] = (s_dn < s_mid
                                and r_dn > r_mid * (1.0 + branch_tol))
        if _state["descending"]:
            log(f"    [anchor-R2] the initial scale UNDERSHOOTS ({r_mid:.2f}x), but "
                f"LOWERING it RAISED positivity ({r_dn:.2f}x at scale {s_dn:.5g}). "
                f"That is the burnt-out branch — the target is BELOW, not above. "
                f"Searching downward.")
            s_under, s, r = s_mid, s_dn, r_dn
            peak = {"scale": s_dn, "ratio": r_dn}
            while True:
                if abs(r - 1.0) <= tol:
                    log(f"    [anchor-R2] converged on the descending branch: "
                        f"scale {s:.5f} ({r:.2f}x)")
                    return s, _diag("converged", s, r)
                if r > 1.0:
                    s_over = s
                    break
                if r > peak["ratio"]:
                    peak = {"scale": s, "ratio": r}
                s_under = s
                if s <= lo:
                    break
                s = max(s / 4.0, lo)
                r = _ratio(s)
            if s_over is None:
                log(f"    [anchor-R2] ** TARGET UNREACHABLE ** positivity peaks at "
                    f"{peak['ratio']:.2f}x observed (scale {peak['scale']:.5g}) and "
                    f"never reaches the target anywhere in [{lo:g}, {hi:g}]. No "
                    f"transmission scale puts enough prevalence inside the test "
                    f"window, so R2 is not the binding constraint: check the "
                    f"natural-history timing, the seeding date and the test-seeking "
                    f"bias. Report this as a property of the model, not as a fit.")
                return peak["scale"], _diag("unreachable_max", peak["scale"],
                                            peak["ratio"])
        else:
            s_under = s_mid
            s = s_mid
            while s < hi:
                s = min(s * 4.0, hi)
                if _ratio(s) > 1.0:
                    s_over = s
                    break
                s_under = s
            if s_over is None:
                log(f"    [anchor-R2] ** CEILING REACHED ** even at scale {hi:g} the "
                    f"model undershoots observed positivity.")
                return hi, _diag("ceiling_reached", hi, evals[-1]["ratio"])

    best = min(evals, key=lambda e: abs(math.log(max(e["ratio"], 1e-12))))
    for _ in range(max_iters):
        s = math.sqrt(s_under * s_over)
        r = _ratio(s)
        if abs(math.log(max(r, 1e-12))) < abs(math.log(max(best["ratio"], 1e-12))):
            best = evals[-1]
        if abs(r - 1.0) <= tol:
            log(f"    [anchor-R2] converged: scale {s:.5f} ({r:.2f}x)")
            return s, _diag("converged", s, r)
        if r > 1.0:
            s_over = s
        else:
            s_under = s

    log(f"    [anchor-R2] out of iterations; best scale {best['scale']:.5f} "
        f"({best['ratio']:.2f}x)")
    return best["scale"], _diag("best_effort", best["scale"], best["ratio"])


def check_anchor_branch(evals, scale, observed_positivity, measure=None,
                        branch_tol=0.05, log=print):
    """Verify the anchored scale is on the pre-saturation branch, not a burnt-out one."""
    path = sorted(((e["scale"], e["model_positivity"]) for e in evals),
                  key=lambda p: p[0])
    non_monotone = [(a, b) for (sa, a), (sb, b) in zip(path, path[1:]) if b < a - 1e-12]
    if non_monotone:
        log(f"    [anchor-R2] NOTE: positivity is not monotone in the scale over the "
            f"probed range — expected, and caused by epidemic burnout at high "
            f"transmission. The target may therefore have more than one solution.")

    below = [(s, v) for s, v in path if s < scale * 0.95]
    if below:
        s_lo, v_lo = below[-1]
    elif measure is not None:
        s_lo = max(scale / 3.0, R2_LO)
        v_lo = measure(s_lo)
    else:
        log("    [anchor-R2] cannot verify the branch: no probe below the anchored "
            "scale and no measure function supplied")
        return False, {"branch_ok": False, "reason": "unverifiable"}

    v_at = next((e["model_positivity"] for e in reversed(evals)
                 if abs(e["scale"] - scale) < 1e-12), None)
    if v_at is None:
        v_at = observed_positivity

    span = abs(v_at - v_lo) / max(v_at, 1e-12)
    if span <= branch_tol:
        log(f"    [anchor-R2] branch check: scale {s_lo:.5g} gives "
            f"{v_lo * 100:.3f}% vs {v_at * 100:.3f}% at the anchored scale "
            f"{scale:.5g} -> INDETERMINATE ({span * 100:.1f}% apart, inside the "
            f"{branch_tol:.0%} run-to-run tolerance)")
        log("    [anchor-R2] ** FLAT ** positivity does not respond to the "
            "transmission scale here, so the branch cannot be identified — and "
            "neither can the level. A curve this flat carries the same conclusion "
            "FLOOR/CEILING REACHED do: R2 is not the binding constraint at the "
            "anchored point.")
        return False, {"branch_ok": False, "reason": "indeterminate",
                       "scale_below": s_lo, "positivity_below": v_lo,
                       "positivity_at": v_at, "span": span,
                       "non_monotone_steps": len(non_monotone)}

    ok = v_lo < v_at
    log(f"    [anchor-R2] branch check: scale {s_lo:.5g} gives "
        f"{v_lo * 100:.3f}% vs {v_at * 100:.3f}% at the anchored scale {scale:.5g} "
        f"-> {'pre-saturation (OK)' if ok else 'SATURATED SIDE'}")
    if not ok:
        log(f"    [anchor-R2] ** WRONG BRANCH ** reducing transmission did not reduce "
            f"positivity, so the anchored scale sits on the burnt-out side of the "
            f"curve: the model reproduces observed positivity by infecting almost "
            f"everyone early rather than by transmitting at the right rate. Re-run "
            f"with a lower --anchor-r2-hi, or inspect the probe path above for the "
            f"low-transmission root.")
    return ok, {"branch_ok": ok,
                "reason": "pre_saturation" if ok else "burnt_out",
                "scale_below": s_lo, "positivity_below": v_lo,
                "positivity_at": v_at, "span": span,
                "non_monotone_steps": len(non_monotone)}


def _bound_flag(value, lo, hi, log_scale=True, near_factor=1.5):
    """Annotate a calibrated value with AT / NEAR bound."""
    if value is None:
        return ""
    if log_scale:
        at_lo, at_hi = value <= lo * 1.01, value >= hi * 0.99
        near_lo = value <= lo * near_factor
        near_hi = value >= hi / near_factor
    else:
        span = max(hi - lo, 1e-12)
        at_lo, at_hi = value <= lo + 0.01 * span, value >= hi - 0.01 * span
        near_lo = value <= lo + 0.10 * span
        near_hi = value >= hi - 0.10 * span
    if at_lo:
        return " ** AT LOWER BOUND **"
    if at_hi:
        return " ** AT UPPER BOUND **"
    if near_lo:
        return f" ** NEAR LOWER BOUND ({value / lo:.2f}x) **" if log_scale \
            else " ** NEAR LOWER BOUND **"
    if near_hi:
        return f" ** NEAR UPPER BOUND ({hi / max(value, 1e-12):.2f}x) **" if log_scale \
            else " ** NEAR UPPER BOUND **"
    return ""


def apply_channel_balance(payload, k, diagnostics=None):
    """Return a copy of a derived-q payload with q_layers scaled by k."""
    import copy as _copy
    out = _copy.deepcopy(payload)
    per_layer = isinstance(k, dict)

    def _kf(layer):
        return float(k.get(layer, 1.0)) if per_layer else float(k)

    out["q_layers_named"] = {l: float(v) * _kf(l)
                             for l, v in (out.get("q_layers_named") or {}).items()}
    for bkey in ("q_layers_lo", "q_layers_hi"):
        if out.get(bkey):
            out[bkey] = {l: float(v) * _kf(l) for l, v in out[bkey].items()}

    prev_by_layer = dict(payload.get("channel_balance_by_layer") or {})
    layers = set(prev_by_layer) | set(out["q_layers_named"])
    prev_scalar = float(payload.get("channel_balance") or 1.0)
    out["channel_balance_by_layer"] = {
        l: float(prev_by_layer.get(l, prev_scalar)) * _kf(l) for l in sorted(layers)
    }
    if per_layer:
        import math as _math
        vals = [v for v in out["channel_balance_by_layer"].values() if v > 0]
        out["channel_balance"] = (
            _math.exp(sum(_math.log(v) for v in vals) / len(vals)) if vals
            else prev_scalar)
        out["channel_balance_is_per_layer"] = True
    else:
        out["channel_balance"] = prev_scalar * float(k)
    if diagnostics:
        out.setdefault("provenance", {})["channel_balance"] = diagnostics
    return out


def measure_layer_balance(realised_shares, target_shares,
                          mean_field_key="community(mean-field)", damping=1.0,
                          max_step=50.0):
    """Per-layer q corrections that put every network layer on its target share."""
    s_mf = float(realised_shares.get(mean_field_key) or 0.0)
    t_mf = float(target_shares.get(mean_field_key) or 0.0)
    if not (s_mf > 0 and t_mf > 0):
        raise ValueError(
            f"the mean-field channel is the reference the network is balanced "
            f"against, and it is unusable: realised {s_mf}, target {t_mf}. "
            f"Build the contact matrix first "
            f"(wfh_trial/contacts/build_contact_matrix.py); without it the split "
            f"has nothing to be pinned to.")

    factors, ratios, notes = {}, {}, []
    for layer, tgt in target_shares.items():
        if layer == mean_field_key:
            continue
        tgt = float(tgt or 0.0)
        got = float(realised_shares.get(layer) or 0.0)
        if tgt <= 0:
            notes.append(f"{layer}: no target share — left at 1.00x")
            factors[layer] = 1.0
            continue
        if got <= 0:
            notes.append(
                f"{layer}: carries NO realised pressure against a {tgt:.3f} target "
                f"— left at 1.00x. This is a wiring fault, not a weight: check the "
                f"layer has edges and is in transmission_layers.")
            factors[layer] = 1.0
            continue
        r = (got / tgt) / (s_mf / t_mf)
        ratios[layer] = r
        f = r ** (-float(damping))
        factors[layer] = float(min(max(f, 1.0 / max_step), max_step))

    max_dev = max((max(r, 1.0 / r) for r in ratios.values()), default=1.0)
    return factors, ratios, max_dev, notes


def preflight_report(probes, seed_floor_frac, target_attack_frac,
                     net_share_target=None, log=print):
    """Decide, from cheap probes, whether a calibration run can possibly succeed."""
    findings = []

    def add(name, ok_, detail):
        findings.append((name, "PASS" if ok_ else "FAIL", detail))

    if len(probes) < 2:
        add("RESPONDS", False, "need at least two probes at different R2 scales")
        return False, findings

    hi, lo = probes[0], probes[-1]
    scale_ratio = hi["scale"] / max(lo["scale"], 1e-12)
    ar_hi = hi["attack_rate"]
    ar_lo = lo["attack_rate"]
    drop = 1.0 - (ar_lo / max(ar_hi, 1e-12))
    add("RESPONDS", drop >= 0.5,
        f"R2 cut {scale_ratio:.0f}x -> attack rate {ar_hi * 100:.1f}% to "
        f"{ar_lo * 100:.1f}% ({drop * 100:.0f}% drop; need >=50%). "
        f"A small drop means an unscaled transmission channel.")

    if target_attack_frac is not None:
        add("REACHABLE", seed_floor_frac < target_attack_frac * 0.7,
            f"seeding+importation floor {seed_floor_frac * 100:.2f}% vs target "
            f"{target_attack_frac * 100:.2f}% attack rate "
            f"({target_attack_frac / max(seed_floor_frac, 1e-12):.1f}x headroom; "
            f"need >1.4x). Below that, lower --importation-rate — that is the only "
            f"knob any substep reads (initial_infection_ratio is inert). R2 cannot "
            f"reach it.")
        add("BRACKETED", ar_lo <= target_attack_frac,
            f"attack rate at the lowest probe {ar_lo * 100:.1f}% vs target "
            f"{target_attack_frac * 100:.2f}%. The anchor bisects between the "
            f"probes, so the target must sit inside them.")

    have_p = all(p.get("network_pressure") and p.get("community_pressure")
                 for p in (hi, lo))
    if have_p:
        net_f = lo["network_pressure"] / max(hi["network_pressure"], 1e-30)
        com_f = lo["community_pressure"] / max(hi["community_pressure"], 1e-30)
        rel = net_f / max(com_f, 1e-30)
        add("CHANNELS SCALE TOGETHER", 0.7 <= rel <= 1.4,
            f"under the same R2 cut, network pressure x{net_f:.3g} vs mean-field "
            f"x{com_f:.3g} (ratio {rel:.2f}, need 0.7-1.4). They are one derived "
            f"scale; divergence means R2 reaches only one of them.")
    else:
        add("CHANNELS SCALE TOGETHER", False,
            "per-channel pressure not recorded — cannot verify the two channels "
            "share the transmission scale. Check _layer_pressure is populated "
            "for the community slot (num_layers+1).")

    log("")
    log("  " + "=" * 68)
    log("  PREFLIGHT")
    log("  " + "=" * 68)
    for p in probes:
        log(f"    scale {p['scale']:<9.5g} attack {p['attack_rate'] * 100:>5.1f}%   "
            f"positivity {p['model_positivity'] * 100:>6.3f}%   "
            f"network {p.get('network_pressure') or 0:.4g}   "
            f"mean-field {p.get('community_pressure') or 0:.4g}")
    log("")
    for name, status, detail in findings:
        log(f"    [{status}] {name}")
        log(f"           {detail}")
    ok = all(s == "PASS" for _, s, _ in findings)
    if have_p and net_share_target is not None:
        _tot_p = hi["network_pressure"] + hi["community_pressure"]
        if _tot_p > 0:
            _net_share = hi["network_pressure"] / _tot_p
            log("")
            log(f"    [INFO] realised network share {_net_share * 100:.2f}% vs "
                f"derived target {net_share_target * 100:.1f}%")
            if abs(_net_share - net_share_target) > 0.15:
                log(f"           OFF by {abs(_net_share - net_share_target) * 100:.0f} "
                    f"points. Expected under --sample-frac (edges fall as the SQUARE "
                    f"of the agent fraction, so the network is decimated relative to "
                    f"the mean field). At FULL population this is a wiring fault and "
                    f"every channel-share result would be biased.")
            log(f"           NOT gated — a subsample run cannot validate the split. "
                f"Run preflight without --sample-frac before trusting it.")

    log("")
    log(f"  PREFLIGHT {'PASSED — plumbing OK' if ok else 'FAILED — do NOT calibrate'}")
    if ok:
        log("    Checks cover response to R2 and target reachability. They do NOT "
            "cover the channel SPLIT (see [INFO] above) — that needs a "
            "full-population run.")
    log("  " + "=" * 68)
    return ok, findings


TRANSMISSION_PARAM_NAMES = (
    "calibrate_R2",
    "calibrate_q_layers",
    "calibrate_R_community",
    "calibrate_spillover_logits",
    "calibrate_spatial_mixing_logits",
    "calibrate_spatial_local_pop_slope",
    "calibrate_isolation_reduction",
)


def gradient_is_from_data(attr, live, frozen_attrs):
    """Whether a live gradient on `attr` is evidence the DATA moved it."""
    return bool(live) and attr not in set(frozen_attrs or ())


def collect_transmission_params(runner, extra=()):
    """Snapshot every learnable parameter the anchored level is conditional on."""
    snap = {"runner": runner, "by_attr": {}, "extra": list(extra)}
    for _name, mod in runner.named_modules():
        for attr in TRANSMISSION_PARAM_NAMES:
            t = getattr(mod, attr, None)
            if torch.is_tensor(t) and attr not in snap["by_attr"]:
                snap["by_attr"][attr] = t.detach().clone()
    return snap


def transmission_snapshot_size(snapshot):
    """Number of tensors held, for reporting."""
    if not snapshot:
        return 0
    return len(snapshot["by_attr"]) + len(snapshot["extra"])


def transmission_snapshot_value(snapshot, attr):
    """The frozen value of one parameter, for verification."""
    if not snapshot:
        return None
    return snapshot["by_attr"].get(attr)


def _shared_eta_min(default_eta, r2_lr):
    """CosineAnnealingLR takes ONE eta_min for every param group, so it must sit under the
    SMALLEST base lr in the optimizer -- which, once R2's lr is scaled to the anchored level
    (~0.0012), is R2's and not the default's (~0.0009 in phase 1). Above it, the cosine
    interpolates the wrong way and R2's rate RISES over training, silently, because no
    per-group lr is ever printed."""
    return min(float(default_eta), float(r2_lr) * 0.03)


def _assert_r2_lr_anneals_down(r2_lr, eta_min, where):
    """CosineAnnealingLR's `eta_min` is ONE scalar shared by every param group."""
    if r2_lr <= eta_min:
        raise SystemExit(
            f"{where}: R2's base lr {r2_lr:.3g} is at or below the scheduler's eta_min "
            f"{eta_min:.3g}, so CosineAnnealingLR would RAISE it over training. The "
            f"anchored R2 level is small enough that the shared eta_min no longer sits "
            f"under it. Lower eta_min, or raise the boost in _r2_group_lr.")


def _r2_floor(anchored_mean):
    """The per-week lower bound on R2, scaled to the level it is bounding."""
    if anchored_mean is None or not (anchored_mean > 0):
        return R2_LO
    return min(R2_LO, float(anchored_mean) / 100.0)


LEVEL_TOL = 1e-6


def _reanchor_base(r2_init, fitted_r2, anchored_mean, shape_fitted, tol=1e-4,
                   log=print):
    """Which weekly vector the post-loop re-anchor should probe AND save."""
    if not shape_fitted or not fitted_r2:
        return list(r2_init)
    fitted = [float(v) for v in fitted_r2]
    if len(fitted) != len(r2_init):
        log(f"    ** the fitted R2 has {len(fitted)} weeks against the anchored "
            f"{len(r2_init)}; re-anchoring on the anchored base. **")
        return list(r2_init)
    mean = sum(fitted) / len(fitted)
    if anchored_mean is None or anchored_mean <= 0:
        return list(r2_init)
    if abs(mean - anchored_mean) > tol * max(anchored_mean, 1e-12):
        log(f"    ** the episode loop left R2 at mean {mean:.6f} against the anchored "
            f"{anchored_mean:.6f} ({mean / max(anchored_mean, 1e-12):.2f}x). The freeze "
            f"restores the mean exactly, so this means it did not hold. Re-anchoring on "
            f"the ANCHORED base and discarding the fitted shape. **")
        return list(r2_init)
    log(f"    re-anchoring on the FITTED weekly shape (mean {mean:.6f} matches the "
        f"anchor; min/max {min(fitted):.4f}/{max(fitted):.4f})")
    return fitted


def _infection_to_death_days(meta):
    """Infection -> death in days for THIS wave, for the weekly R2 shape."""
    def _mean(v):
        if isinstance(v, dict):
            v = v.get("mean")
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    lat = _mean((meta.get("disease_params") or {}).get("latent_period"))
    dd = _mean(meta.get("_death_delay_ci"))
    if dd is None:
        dd = _mean(meta.get("death_delay"))
    if lat is None or dd is None:
        return None
    return lat + dd


def _r2_group_lr(lr, anchored_r2_mean, boost=3.0):
    """Adam's step size is ~lr in PARAMETER units, so R2's lr must scale with R2."""
    if anchored_r2_mean is None or not (anchored_r2_mean > 0):
        return lr * boost
    return lr * boost * float(anchored_r2_mean)


def restore_transmission_params(snapshot, level_only_attrs=(), band=4.0):
    """Write the frozen values back, re-resolving modules from the LIVE runner."""
    if not snapshot:
        return
    runner = snapshot["runner"]
    by_attr = snapshot["by_attr"]
    level_only = set(level_only_attrs or ())
    with torch.no_grad():
        for _name, mod in runner.named_modules():
            for attr, value in by_attr.items():
                t = getattr(mod, attr, None)
                if not torch.is_tensor(t):
                    continue
                if t.shape != value.shape:
                    raise RuntimeError(
                        f"frozen {attr} has shape {tuple(t.shape)} but the snapshot "
                        f"holds {tuple(value.shape)}; refusing to leave the anchored "
                        f"level unrestored, which no log would show")
                if attr in level_only:
                    tgt_mean = float(value.mean())
                    if not (tgt_mean > 0):
                        t.copy_(value)
                        continue
                    floor = _r2_floor(tgt_mean)
                    lo = (value / band).clamp(min=floor)
                    hi = (value * band).clamp(max=R2_HI)
                    _t_det = t.detach()
                    if not bool(torch.isfinite(_t_det).all()) or bool((_t_det < 0).any()):
                        t.copy_(value)
                        snapshot["level_only_fallbacks"] = (
                            snapshot.get("level_only_fallbacks", 0) + 1)
                        if snapshot["level_only_fallbacks"] == 1:
                            print(f"    ** {attr}: non-finite or negative values from the "
                                  f"optimizer; the frozen vector was restored. This is a "
                                  f"gradient blow-up, not a shape. **")
                        continue
                    cur = _t_det.clamp(min=floor, max=R2_HI)
                    for _ in range(64):
                        cur = torch.maximum(torch.minimum(cur, hi), lo)
                        m = float(cur.mean())
                        if m <= 1e-12 or abs(m - tgt_mean) <= LEVEL_TOL * tgt_mean:
                            break
                        cur = cur * (tgt_mean / m)
                    cur = torch.maximum(torch.minimum(cur, hi), lo)
                    if abs(float(cur.mean()) - tgt_mean) <= LEVEL_TOL * tgt_mean:
                        t.copy_(cur)
                    else:
                        t.copy_(value)
                        snapshot["level_only_fallbacks"] = (
                            snapshot.get("level_only_fallbacks", 0) + 1)
                        if snapshot["level_only_fallbacks"] == 1:
                            print(f"    ** {attr}: the clamp/renormalise did not reach "
                                  f"the anchored mean {tgt_mean:.6f} within 64 "
                                  f"iterations, so the frozen vector was restored and "
                                  f"this episode's shape discarded. A shape carrying "
                                  f"that mean always EXISTS (the frozen vector is one), "
                                  f"so this is slow convergence, not infeasibility. If "
                                  f"it repeats, the weekly shape is NOT being fitted. **")
                    continue
                t.copy_(value)
        for mod, attr, value in snapshot["extra"]:
            t = getattr(mod, attr, None)
            if torch.is_tensor(t) and t.shape == value.shape:
                t.copy_(value)


def implied_prevalence(pos_obs, sensitivity, specificity, bias=1.0):
    """Invert the positivity forward model for population prevalence."""
    fp = 1.0 - float(specificity)
    denom = (float(sensitivity) - fp) * max(float(bias), 1e-12)
    if denom <= 0:
        return float("nan")
    return (float(pos_obs) - fp) / denom


def report_level_identifiability(pos_obs, sensitivity, specificity, bias=1.0,
                                 n_days=None, detectable_days=10.0, log=print,
                                 warn_span=1.5, spec_floor=None):
    """Report how much the fitted level moves across the admissible specificity range."""
    pos_obs = float(pos_obs)
    if (1.0 - float(specificity)) >= pos_obs:
        return None
    spec_lo_identity = 1.0 - pos_obs
    spec_lo_assay = float(spec_floor) if spec_floor is not None else 0.0

    if spec_lo_assay <= spec_lo_identity:
        prev_hi = implied_prevalence(pos_obs, sensitivity, 1.0, bias)
        log(f"    level identifiability: prevalence 0-{prev_hi * 100:.3f}% — the assay "
            f"bound ({spec_lo_assay:.5f}) does not clear the identity bound "
            f"({spec_lo_identity:.5f}), so specificity arbitrarily close to the latter "
            f"is admissible and the level is NOT BOUNDED AWAY FROM ZERO")
        log(f"    [anchor] ** THE INFECTION LEVEL IS NOT IDENTIFIED. Observed "
            f"positivity ({pos_obs * 100:.4f}%) is within the raw assay's "
            f"false-positive rate ({(1.0 - spec_lo_assay) * 100:.3f}%), so this arm "
            f"cannot pin the level down at any specificity. Do not quote a point "
            f"estimate for this study period's attack rate or for anything derived from it; "
            f"report an upper bound, or anchor the level on an independent measurement "
            f"such as seroprevalence. **")
        return float("inf"), 0.0, prev_hi

    cands = sorted({s for s in {spec_lo_assay, 0.999, 0.9995, 0.9999,
                                float(specificity), 1.0} if s >= spec_lo_assay})
    vals = [implied_prevalence(pos_obs, sensitivity, s, bias) for s in cands]
    vals = [v for v in vals if v == v and v > 0]
    if not vals:
        return None
    prev_lo, prev_hi = min(vals), max(vals)
    span = prev_hi / max(prev_lo, 1e-12)
    log(f"    level identifiability: prevalence {prev_lo * 100:.3f}%-"
        f"{prev_hi * 100:.3f}% across admissible specificity "
        f"[{spec_lo_assay:.5f}, 1.0] -> {span:.2f}x span")
    if n_days:
        _c = float(n_days) / max(float(detectable_days), 1e-9)
        log(f"      indicative attack rate: {prev_lo * _c * 100:.1f}%-"
            f"{prev_hi * _c * 100:.1f}% over {n_days}d — flat-curve approximation, "
            f"off by ~30% in either direction; use the anchor's realised rate")
    if span > warn_span:
        log(f"    [anchor] ** THE LEVEL IS POORLY IDENTIFIED ({span:.2f}x span). "
            f"Report it as a range and sweep --test-specificity. **")
    return span, prev_lo, prev_hi


def resolve_test_seeking_bias(anchor_test_types, declared, unselected_arms=("antigen",)):
    """Return the bias to use, refusing to assume 1.0 on a selected arm."""
    if declared is not None:
        return float(declared), "declared"
    arms = None
    if anchor_test_types:
        arms = {t.strip().lower() for t in str(anchor_test_types).split(",") if t.strip()}
    if arms and arms.issubset(set(unselected_arms)):
        return TEST_SEEKING_BIAS, "unselected-arm default"
    raise SystemExit(
        "REFUSING TO ASSUME UNSELECTED TESTING: the positivity anchor is not "
        f"restricted to an unselected arm ({sorted(arms) if arms else 'all tests'}), "
        f"so test-seeking bias cannot default to {TEST_SEEKING_BIAS}. Danish testing "
        "outside the coronapas antigen regime was symptom-indicated, and this register "
        "measures relative selection between arms at 2.97 (W2) and 2.26 (W3) — "
        "assuming 1.0 here would contradict that."
        " Pass --test-seeking-bias explicitly, or "
        "restrict the anchor with --anchor-test-types antigen.")


SSI_TEST_CSV_NAME = "Test_pos_over_time.csv"
SSI_TEST_CSV_FALLBACK = None


def find_ssi_test_csv(gt_dir, fallback=SSI_TEST_CSV_FALLBACK, exists=os.path.exists):
    """Locate the aggregate SSI test-volume CSV. Returns (path, provenance)."""
    if gt_dir:
        p = os.path.join(gt_dir, SSI_TEST_CSV_NAME)
        if exists(p):
            return p, "ground-truth dir"
    if fallback:
        p = os.path.expanduser(fallback)
        if exists(p):
            return p, "home-directory fallback"
    return None, "not found"


def resolve_iar_source(requested, *, ssi_csv, have_register):
    """Choose the ascertainment source, and say why it was chosen."""
    if requested not in IAR_SOURCES:
        raise ValueError(
            f"unknown --iar-source {requested!r}; expected one of {list(IAR_SOURCES)}")

    if requested == "aggregate":
        if not ssi_csv:
            raise SystemExit(
                "--iar-source aggregate was requested but the SSI test-volume CSV "
                f"({SSI_TEST_CSV_NAME}) was not found. Point --data at a wave whose "
                "ground_truth_dir contains it, or pass --iar-source register to "
                "drive ascertainment from the individual test records instead.")
        return "aggregate", "requested"

    if requested == "register":
        if not have_register:
            raise SystemExit(
                "--iar-source register was requested but there are no individual "
                "test records loaded, so there is no per-day test volume to drive "
                "ascertainment with. Check that the wave's data_config points at "
                "its events/tests.csv, or pass --iar-source aggregate.")
        return "register", "requested"

    if requested == "fixed":
        return "fixed", "requested"

    if ssi_csv:
        return "aggregate", "auto: SSI CSV present"
    if have_register:
        return "register", "auto: no SSI CSV, individual test records present"
    return "fixed", "auto: no testing data of either kind"


def report_inert_parameters(hist, log=print, rel_tol=1e-4):
    """Which fitted parameters actually MOVED, and which never budged."""
    rows = [r for r in (hist or []) if isinstance(r, dict)]
    if len(rows) < 2:
        return None
    keys = [k for k in ("M", "H", "ascertainment", "R_community")
            if any(isinstance(r.get(k), (int, float)) for r in rows)]
    verdict = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float))]
        if not vals:
            continue
        spread = max(vals) - min(vals)
        scale = max(abs(v) for v in vals) or 1.0
        verdict[k] = {
            "first": vals[0], "last": vals[-1], "min": min(vals), "max": max(vals),
            "rel_spread": spread / scale,
            "moved": (spread / scale) > rel_tol,
        }
    if not verdict:
        return None
    log("  Did the fitted parameters move? (an INERT parameter is an assumption, "
        "not an estimate — report it with a citation)")
    for k, v in verdict.items():
        flag = "moved" if v["moved"] else "** INERT **"
        note = ""
        if k == "R_community" and not v["moved"]:
            note = "  (expected: frozen by the structural transfer)"
        log(f"    {k:16s} {v['first']:.6g} -> {v['last']:.6g}   "
            f"range [{v['min']:.6g}, {v['max']:.6g}]   "
            f"rel spread {v['rel_spread']:.2e}   {flag}{note}")
    _inert = [k for k, v in verdict.items() if not v["moved"] and k != "R_community"]
    if _inert:
        log(f"    ** {', '.join(_inert)} never moved across {len(rows)} episodes. "
            f"Either the gradient does not reach them, or they belong in Methods as "
            f"fixed assumptions. PIS and the spillover matrix are known cases; both "
            f"scale quantities the paper reports. **")
    return verdict


def best_history_row(hist):
    """The history episode `best_params` was actually selected from."""
    rows = [r for r in (hist or [])
            if isinstance(r, dict) and r.get("ema_loss") is not None]
    if not rows:
        return None
    phases = [r["phase"] for r in rows if r.get("phase") is not None]
    if phases:
        _last = max(phases)
        rows = [r for r in rows if r.get("phase") == _last]
    return min(rows, key=lambda r: r["ema_loss"])


def _print_fitted_level(cal_params, population, log=print):
    """Report the attack rate and positivity ratio the FIT reached."""
    hist = cal_params.get("history") if isinstance(cal_params, dict) else None
    if not hist:
        return None
    best = best_history_row(hist)
    if best is None:
        return None
    inf = best.get("infections_model")
    ar = (float(inf) / max(int(population), 1)) if inf is not None else None
    log("  Fitted level (from the checkpoint's own episode, "
        f"#{best.get('episode')} of {len(hist)}, phase {best.get('phase')}, "
        f"by EMA loss within that phase):")
    if ar is not None:
        flag = "OK" if ar <= 0.40 else "** SATURATED: >40% is the final-size regime, " \
                                      "where NPIs have nothing to redistribute **"
        log(f"    attack rate        = {ar * 100:.1f}%  [{flag}]")
    pr = best.get("pos_ratio")
    if pr is not None:
        pflag = "OK" if 0.8 <= float(pr) <= 1.25 else "** OFF TARGET **"
        log(f"    positivity ratio   = {float(pr):.2f}x model/observed  [{pflag}]")
    if inf is not None and best.get("deaths_model"):
        ifr = float(best["deaths_model"]) / max(float(inf), 1.0)
        log(f"    realised IFR       = {ifr * 100:.4f}%  (deaths/infections; a "
            f"plausible IFR does NOT validate the level — M is fitted to these deaths)")
    return ar


def _print_calibrated_params(cal_params):
    """Print the calibrated parameter table with bound flags."""
    m_cal = cal_params.get("M", None)
    h_cal = cal_params.get("H", None)
    pis_cal = cal_params.get("PIS", None)
    r2_list = cal_params.get("R2", [])
    asc_cal = cal_params.get("ascertainment", None)
    print("=" * 70)
    print("  Calibrated parameters:")
    if m_cal is not None:
        print(f"    M (severity scale, NOT the IFR) = {m_cal:.5f}  "
              f"[bounds: {M_LO:.4f}-{M_HI:.4f}]{_bound_flag(m_cal, M_LO, M_HI)}")
        print("      compare the cited IFR prior against the REALISED IFR "
              "(deaths/infections) below, never against M: M is multiplied by strain "
              "severity, age, Charlson and VE_death before it becomes a death "
              "probability.")
    if h_cal is not None:
        print(f"    H (IHR)  = {h_cal:.4f}  "
              f"[bounds: {H_LO:.2f}-{H_HI:.2f}]{_bound_flag(h_cal, H_LO, H_HI)}")
    if pis_cal is not None:
        print(f"    PIS      = {pis_cal:.3f}  "
              f"[bounds: {PIS_LO:.2f}-{PIS_HI:.2f}]"
              f"{_bound_flag(pis_cal, PIS_LO, PIS_HI, log_scale=False)}")
    if r2_list:
        r2_arr = np.array(r2_list)
        print(f"    R2       = mean {r2_arr.mean():.3f}, "
              f"range [{r2_arr.min():.3f}, {r2_arr.max():.3f}]  "
              f"[bounds: {R2_LO:g}-{R2_HI:g}]")
        _bounds_lo = _r2_floor(cal_params.get("anchored_r2_mean"))
        _report_r2_bounds(r2_list, lo=_bounds_lo)
        _anchor_info = cal_params.get("r2_anchor") or {}
        if _anchor_info.get("status") == "not_run":
            print(f"      scale anchoring: NOT RUN — the absolute infection level "
                  f"rests on the hardcoded 2.5 placeholder in "
                  f"_init_r2_from_deaths, not on data")
        elif _anchor_info:
            print(f"      scale anchored to observed positivity: "
                  f"{_anchor_info.get('status')} "
                  f"(x{_anchor_info.get('scale', float('nan')):.5f}, "
                  f"{_anchor_info.get('ratio', float('nan')):.2f}x, "
                  f"{_anchor_info.get('n_forward_runs', 0)} forward runs)")
    if asc_cal is not None:
        print(f"    IAR      = {asc_cal:.3f}")
    _la = cal_params.get("level_assumptions") or {}
    if _la:
        print("  Level assumptions (the attack rate is conditional on these):")
        print(f"    anchor arm         = {_la.get('anchor_arm')}  "
              f"(observed positivity {_la.get('observed_positivity', 0) * 100:.4f}%)")
        print(f"    sensitivity        = {_la.get('sensitivity', float('nan')):.5f}"
              f"   <- level goes as 1/sens")
        print(f"    specificity        = {_la.get('specificity', float('nan')):.5f}"
              f"   <- false-positive floor is "
              f"{_la.get('fp_floor_share_of_target', 0) * 100:.1f}% of the target")
        print(f"    test-seeking bias  = {_la.get('test_seeking_bias', float('nan')):.2f}"
              f"   <- level goes as 1/bias  [{_la.get('test_seeking_bias_source')}]")
    print("=" * 70)


def _report_r2_bounds(r2_list, log=print, lo=None):
    """Flag weeks pinned at an R2 bound, and return the count at each."""
    if r2_list is None or len(r2_list) == 0:
        return {"n_at_lo": 0, "n_at_hi": 0}
    arr = np.asarray(r2_list, dtype=float).ravel()
    _lo = R2_LO if lo is None else float(lo)
    n_lo = int((arr <= _lo * 1.05).sum())
    n_hi = int((arr >= R2_HI * 0.95).sum())
    if n_lo:
        log(f"      ** {n_lo}/{arr.size} weeks AT LOWER BOUND ({_lo:g}) ** — "
            f"the loss wants less transmission than R2 can express; the "
            f"infection level is bound-limited, not fitted")
    if n_hi:
        log(f"      ** {n_hi}/{arr.size} weeks AT UPPER BOUND ({R2_HI:g}) ** — "
            f"the loss wants more transmission than R2 can express")
    return {"n_at_lo": n_lo, "n_at_hi": n_hi}


def _init_m_h_from_data(gt_deaths, gt_hosp, gt_cases, scale_factor, ifr=0.005, ihr=0.02):
    """Initialize M and H from ground truth data ratios."""
    total_deaths = float(gt_deaths.sum())
    total_hosp = float(gt_hosp.sum())
    total_cases = float(gt_cases.sum())

    ifr_literature = ifr
    est_total_inf = total_deaths / max(ifr_literature, 1e-6)
    est_total_inf = max(est_total_inf, total_cases)

    m_init = total_deaths / max(est_total_inf, 1.0)
    m_init = max(M_LO * 1.5, min(M_HI * 0.8, m_init))

    mean_abs_ihr_inf = ihr
    h_init = total_hosp / max(est_total_inf * mean_abs_ihr_inf, 1.0)
    h_init = max(H_LO * 1.2, min(H_HI * 0.8, h_init))

    return m_init, h_init


M_LO, M_HI = 0.0001, 0.08
H_LO, H_HI = 0.05, 8.0

R2_LO, R2_HI = 1e-3, 8.0

TEST_SEEKING_BIAS = 1.0

TEST_ACCURACY = {
    "pcr": {"sensitivity": 0.972, "specificity": 0.9995},
    "antigen": {"sensitivity": 0.60, "specificity": 0.9999975},
}

RAW_ASSAY_SPECIFICITY = {"pcr": 0.997, "antigen": 0.995}
PIS_LO, PIS_HI = 0.05, 0.95


def _constrained_param(raw, lo, hi):
    """Map unconstrained raw parameter to [lo, hi] via sigmoid."""
    return lo + (hi - lo) * torch.sigmoid(raw)


def _inv_constrained(val, lo, hi):
    """Inverse of _constrained_param: map [lo, hi] value to unconstrained raw."""
    frac = (val - lo) / (hi - lo)
    frac = max(0.01, min(0.99, frac))
    return float(np.log(frac / (1 - frac)))


def _inv_constrained_exact(val, lo, hi):
    """Inverse of _constrained_param with the full bound range reachable."""
    frac = (val - lo) / (hi - lo)
    frac = min(max(frac, 1e-9), 1.0 - 1e-9)
    return float(np.log(frac / (1 - frac)))


LAYER_NAMES_DEFAULT = ["family", "household", "neighborhood", "colleague", "classmate"]


def apply_layer_transfer(transmission_mod, config, transfer):
    """Import specific layer transmission weights from another wave and freeze them."""
    if not transfer:
        return {}
    t = getattr(transmission_mod, "calibrate_q_layers", None)
    if t is None:
        print("  [transfer] WARNING: no calibrate_q_layers tensor — transfer skipped")
        return {}

    names = list(config["simulation_metadata"].get(
        "network_layer_names", LAYER_NAMES_DEFAULT))
    n = t.detach().reshape(-1).numel()

    applied = {}
    idxs = []
    with torch.no_grad():
        flat = t.detach().reshape(-1)
        for layer in transfer["layers"]:
            if layer not in names:
                print(f"  [transfer] WARNING: unknown layer '{layer}' "
                      f"(known: {names}) — skipped")
                continue
            i = names.index(layer)
            if i >= n:
                print(f"  [transfer] WARNING: layer '{layer}' index {i} beyond "
                      f"q_layers size {n} — skipped")
                continue
            src = transfer["values"].get(layer)
            if src is None:
                print(f"  [transfer] WARNING: '{layer}' not in source checkpoint "
                      f"— skipped")
                continue
            val = float(src) * float(transfer["scale"])
            flat[i] = val
            idxs.append(i)
            applied[layer] = {
                "value": val,
                "source": transfer["source"],
                "index": i,
                "scale": float(transfer["scale"]),
            }
        t.detach().reshape(-1).copy_(flat)

    if transfer.get("kind") == "structural":
        _rct = getattr(transmission_mod, "calibrate_R_community", None)
        if _rct is None:
            print("  [transfer] WARNING: no calibrate_R_community tensor — the "
                  "mean-field rate stays free and may absorb the difference")
        else:
            _rc_src = transfer.get("r_community")
            with torch.no_grad():
                if _rc_src is not None:
                    _rct.detach().reshape(-1)[:] = float(_rc_src) * float(
                        transfer["scale"])
                    _src_note = "derived (structural)"
                else:
                    _src_note = "config prior (source predates derivation)"
            _rc_val = float(_rct.detach().reshape(-1)[0].item())
            _rct.register_hook(lambda g: torch.zeros_like(g))
            applied["R_community"] = {
                "value": _rc_val, "source": _src_note,
                "index": -1, "scale": float(transfer["scale"]),
            }
            print(f"  [transfer] R_community = {_rc_val:.6f} — FROZEN, {_src_note}")
            if _rc_src is None:
                print("  [transfer] WARNING: no R_community in the derived-q file. "
                      "Re-run fit_structural_q.py — the config prior 0.30 is not on a "
                      "common scale with q_layers and was never calibrated.")

    if idxs:
        mask = torch.ones_like(t.detach().reshape(-1))
        for i in idxs:
            mask[i] = 0.0
        mask = mask.reshape(t.shape)
        t.register_hook(lambda g, _m=mask: g * _m)
        for layer, info in applied.items():
            scale_note = (f" x{info['scale']:g}" if info["scale"] != 1.0 else "")
            print(f"  [transfer] {layer} = {info['value']:.4f}{scale_note} "
                  f"(from {os.path.basename(info['source'])}) — FROZEN, "
                  f"reported as transferred, not estimated")
    return applied


def parse_transfer_spec(layers_arg, from_path, scale=1.0, config=None):
    """Read the named layer weights out of another wave's checkpoint."""
    if not layers_arg or not from_path:
        return None
    layers = [s.strip() for s in layers_arg.split(",") if s.strip()]
    if not layers:
        return None
    if not os.path.exists(from_path):
        raise FileNotFoundError(
            f"--transfer-from checkpoint not found: {from_path}")

    ck = torch.load(from_path, weights_only=False, map_location="cpu")
    params = ck.get("params", {}) or {}
    q = params.get("q_layers")
    if q is None:
        raise ValueError(
            f"{from_path} has no 'q_layers' in its params — cannot transfer. "
            f"Was it produced before per-layer weights were estimable?")
    q = np.asarray(q, dtype=float).ravel()

    names = LAYER_NAMES_DEFAULT
    if config is not None:
        names = list(config["simulation_metadata"].get(
            "network_layer_names", LAYER_NAMES_DEFAULT))

    values = {}
    for layer in layers:
        if layer in names:
            i = names.index(layer)
            if i < q.size:
                values[layer] = float(q[i])
    return {"layers": layers, "values": values,
            "source": from_path, "scale": float(scale)}


def parse_structural_q_spec(json_path, scale=1.0, config=None, layers_arg=None,
                            require_balance=True):
    """Load layer weights DERIVED from network structure + published setting shares."""
    if not json_path:
        return None
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"--structural-q file not found: {json_path}")
    with open(json_path) as fh:
        payload = json.load(fh)

    named = payload.get("q_layers_named")
    if not named:
        raise ValueError(
            f"{json_path} has no 'q_layers_named'. Expected output of "
            f"wfh_trial/contacts/fit_structural_q.py")

    from danish_abm.substeps.utils import CONTAINER_DEGREE_ALPHA as _LIVE_ALPHA
    _file_alpha = payload.get("container_degree_alpha")
    if _file_alpha is None:
        raise ValueError(
            f"{json_path} has no 'container_degree_alpha' — it was produced when the structural masses were raw edge counts while the "
            f"simulator discounted clique layers. q_colleague and q_classmate in it "
            f"are ~5x too small.\n"
            f"  Rebuild both passes:\n"
            f"    python wfh_trial/contacts/build_structural_matrices.py "
            f"--population-dir <wave>\n"
            f"    python wfh_trial/contacts/fit_structural_q.py --structural "
            f"<wave>/networks/_structural_matrices.pt --out {json_path}")
    if abs(float(_file_alpha) - float(_LIVE_ALPHA)) > 1e-9:
        raise ValueError(
            f"container-degree alpha mismatch: {json_path} was derived at alpha="
            f"{_file_alpha} but ABM_CONTAINER_DEGREE_ALPHA={_LIVE_ALPHA} is active. "
            f"The frozen q would not correspond to the opportunity this run realises.\n"
            f"  For the alpha sensitivity analysis, rebuild and re-derive at the new "
            f"alpha — it must be varied on both sides.")
    print(f"  [structural-q] container-degree alpha {_file_alpha} matches the "
          f"simulator")

    names = LAYER_NAMES_DEFAULT
    if config is not None:
        names = list(config["simulation_metadata"].get(
            "network_layer_names", LAYER_NAMES_DEFAULT))

    wanted = ([s.strip() for s in layers_arg.split(",") if s.strip()]
              if layers_arg else list(named.keys()))
    values, layers = {}, []
    for layer in wanted:
        if layer not in names:
            print(f"  [structural-q] WARNING: '{layer}' is not a model layer "
                  f"({names}) — skipped")
            continue
        if layer not in named:
            print(f"  [structural-q] WARNING: '{layer}' absent from {json_path} "
                  f"— skipped (no observed share maps to it)")
            continue
        values[layer] = float(named[layer])
        layers.append(layer)

    if not layers:
        raise ValueError(f"{json_path} yielded no usable layers")

    _bal = payload.get("channel_balance")
    if _bal is None and not require_balance:
        print("  [structural-q] no channel_balance yet — measuring it "
              "(--balance-channels). q_layers/R_community are NOT on a common "
              "scale in this pass; its only valid output is the correction factor.")
        _bal = 1.0
    if _bal is None:
        raise ValueError(
            f"{json_path} has no 'channel_balance'. The structural mass omits "
            f"factors the simulator applies (A(j), /I_bar), so q_layers and "
            f"R_community end up on different effective scales — measured 78.7x at "
            f"full population. Measure and apply the correction:\n"
            f"    python calibrate.py --data <config>/data_config.yaml "
            f"--structural-q {json_path} \\\n"
            f"        --balance-channels {json_path}.balanced --episodes 1 "
            f"--device cuda\n"
            f"  then pass the .balanced file as --structural-q. Verify with "
            f"--preflight: '[INFO] realised network share' must match its target.")

    return {
        "layers": layers,
        "values": values,
        "channel_balance": float(_bal),
        "source": json_path,
        "scale": float(scale),
        "kind": "structural",
        "r_community": payload.get("R_community"),
        "predicted_window_shares": payload.get("predicted_window_shares", {}),
        "provenance": payload.get("provenance", {}),
        "bounds": {l: (payload.get("q_layers_lo", {}).get(l),
                       payload.get("q_layers_hi", {}).get(l)) for l in layers},
    }


def calibrate(gt, config, npi_schedule, n_episodes, lr,
              test_data=None, municipality_gt=None, data_config=None,
              transfer=None, anchor_r2=True, anchor_r2_iters=8,
              anchor_r2_tol=0.10, anchor_r2_lo=None, anchor_r2_hi=None,
              preflight=False, balance_channels=None,
              balance_iters=8, balance_tol=0.15, balance_damping=1.0,
              balance_r2_scale="auto", balance_ref_checkpoint=None,
              balance_level_runs=5,
              anchor_test_types=None, antigen_sensitivity=None,
              test_seeking_bias=None, test_specificity=None,
              freeze_transmission=True, reanchor_after_episodes=True,
              iar_source="auto"):
    """Two-phase gradient-based calibration."""
    from danish_abm import get_registry, get_runner
    from danish_abm.substeps.utils import apply_prior_immunity
    from danish_abm.observation import (
        AggregateObservationModel,
        TestingDrivenIAR,
        TrajectoryObservationModel,
        build_calibration_loss,
        test_positivity_deviance,
    )

    n_days = gt["n_days"]
    gt_cases = gt["daily_cases"][:n_days]
    gt_deaths = gt["daily_deaths"][:n_days]
    gt_hosp = gt["daily_hosp"][:n_days]
    scale_factor = gt.get("scale_factor", 0.05)

    meta = config["simulation_metadata"]
    pop_dir = meta["population_dir"]

    fit_burn_in = fit_burn_in_by_stream(meta)
    _bd, _bh = fit_burn_in["deaths"], fit_burn_in["hosp"]
    _dp = getattr(data_config, "_disease_params", None) or {}
    _ott_decl = _dp.get("onset_to_test")
    if isinstance(_ott_decl, dict):
        _ott_decl = _ott_decl.get("mean")
    if _ott_decl is not None:
        meta["onset_to_test_days"] = int(round(float(_ott_decl)))
    if "onset_to_test_days" not in meta:
        print("  [cases] onset_to_test_days not set in the configuration: default 2 d (as epidemia)",
              flush=True)
    _i2s = infection_to_sample_pmf(int(meta.get("onset_to_test_days", 2)))
    _bc = int(np.searchsorted(np.cumsum(_i2s), 0.95)) + 1
    _i2s_mean = float((np.arange(len(_i2s)) * _i2s).sum())
    print(f"  [cases] infection->sample delay mean {_i2s_mean:.1f} d (Lauer incubation + "
          f"{int(meta.get('onset_to_test_days', 2))} d, as epidemia); days 0-{_bc - 1} "
          f"excluded from the cases term (pre-window infections)")
    print(f"  [burn-in] deaths day 0-{max(_bd - 1, 0)} and admissions day 0-{max(_bh - 1, 0)} "
          f"are routed from pre-window E->I crossings, so they are the seeded cohort, not "
          f"in-window model output. Excluded from the loss, from the closed-form M and H, "
          f"and from the reported goodness of fit. Cases have no delay queue and are "
          f"fitted over the whole window.")
    from danish_abm.scenario import interv_schedule_path
    interv_path = interv_schedule_path(pop_dir)
    had_existing = os.path.exists(interv_path)
    old_data = torch.load(interv_path, weights_only=False) if had_existing else None
    npi_tensor = npi_schedule.build_multiplier_tensor()
    npi_active = npi_schedule.build_npi_active_tensor()
    torch.save({"multipliers": npi_tensor, "npi_active": npi_active}, interv_path)

    from danish_abm.npi import spillover_identifiability
    ident = spillover_identifiability(npi_schedule)
    if ident["problematic"]:
        print(f"  NOTE: {len(ident['problematic'])} correlated NPI pairs — "
              f"interpret their spillover rows with caution")

    use_individual = test_data is not None

    gt_dir = gt.get("source_dir", "")
    if not gt_dir and data_config is not None:
        gt_dir = str(data_config.ground_truth_dir)

    ssi_test_csv, _ssi_where = find_ssi_test_csv(gt_dir)
    _iar_source, _iar_reason = resolve_iar_source(
        iar_source, ssi_csv=ssi_test_csv, have_register=use_individual)

    if _iar_source == "aggregate":
        if "dates" in gt:
            sim_start = str(gt["dates"][0])[:10]
        elif data_config is not None:
            sim_start = str(data_config.start_date)[:10]
        else:
            raise ValueError("no start date for the SSI test volume: the ground truth has "
                             "no dates and no data config was given")
        obs_model = TestingDrivenIAR.from_ssi_csv(
            ssi_test_csv, sim_start, n_days,
            population=int(meta["num_agents"] / scale_factor),
            learnable=True,
        )
        _iar_provenance = f"aggregate SSI volume [{_ssi_where}]: {ssi_test_csv}"
    elif _iar_source == "register":
        obs_model = TestingDrivenIAR.from_individual_tests(
            test_data, n_days,
            population=int(meta["num_agents"] / scale_factor),
            learnable=True,
        )
        _iar_provenance = "individual register test volume"
    else:
        obs_model = AggregateObservationModel(
            n_days=n_days, mode="fixed", init_rate=0.30, learnable=True
        )
        _iar_provenance = "fixed scalar ascertainment (no testing data)"

    print(f"  IAR source: {_iar_source} ({_iar_reason}) — {_iar_provenance}")
    if meta.get("iar_alpha") is not None and hasattr(obs_model, "fix_alpha"):
        obs_model.fix_alpha(float(meta["iar_alpha"]))
        print(f"  IAR test-volume elasticity fixed at {float(meta['iar_alpha']):.3f} "
              f"(set in the configuration; epidemia posterior)")
    elif hasattr(obs_model, "alpha"):
        print("  [IAR] WARNING: ascertainment_elasticity not declared; alpha starts at "
              f"{float(obs_model.alpha):.2f} (no source) and barely moves in the fit")
    if hasattr(obs_model, "get_iar_timeseries"):
        iar_init = obs_model.get_iar_timeseries().detach()
        print(f"  Initial IAR: mean={iar_init.mean():.2f}, "
              f"range=[{iar_init.min():.2f}, {iar_init.max():.2f}]")

    traj_obs_model = None
    if use_individual:
        traj_obs_model = TrajectoryObservationModel(
            sensitivity=0.972, specificity=0.997, learnable=False
        )
    if municipality_gt is not None:
        print(f"  Using municipality-level GT ({municipality_gt['daily_cases'].shape[1]} municipalities)")

    n_weeks = meta["NUM_WEEKS"]

    wave_ifr = meta.get("ifr", {})
    ifr_val = wave_ifr.get("mean", 0.005) if isinstance(wave_ifr, dict) else float(wave_ifr or 0.005)
    _i2d = _infection_to_death_days(meta)
    if _i2d is None:
        raise SystemExit(
            f"latent_period / death_delay are not both in this configuration's config "
            f"(disease_params={sorted((meta.get('disease_params') or {}).keys())}, "
            f"death_delay={meta.get('death_delay')!r}). Both are needed for the weekly "
            f"R2 shape, which is the death curve shifted back by the infection->death "
            f"lag. A wrong lag is a phase error in transmission that the anchor cannot "
            f"correct (it is one scalar) and the freeze makes permanent.")
    _d_tail = gt.get("daily_deaths_tail")
    if _d_tail is None or len(_d_tail) == 0:
        print("  ** no post-window deaths in the ground truth: the last "
              f"{int(round(_i2d))} days of the window have nothing to look forward to "
              "and their weeks will be extrapolated. **")
    _rt_csv = meta.get("r2_shape_rt_csv")
    if _rt_csv:
        _sim_start = str(gt["dates"][0])[:10] if "dates" in gt else None
        if _sim_start is None:
            raise SystemExit("r2_shape_rt_csv is declared but the ground truth has no dates")
        r2_init = _init_r2_from_rt(_rt_csv, _sim_start, n_weeks, n_days,
                                   seasonal_cfg=meta.get("seasonal"),
                                   sim_start_doy=int(meta.get("sim_start_doy", 0)))
    else:
        print("  ** R2 init from the death curve (infection LEVEL, not a reproduction "
              "number;). Declare simulation.r2_shape_rt_csv to use R_t. **")
        r2_init = _init_r2_from_deaths(gt_deaths, n_weeks, n_days, ifr=ifr_val,
                                       infection_to_death_days=_i2d,
                                       deaths_after_window=_d_tail)
        print(f"  R2 init from deaths, lag {_i2d:.1f} d (wk 0-9): "
              f"{[f'{v:.2f}' for v in r2_init[:10]]}")

    wave_ihr = meta.get("ihr", {})
    ihr_val = wave_ihr.get("mean", 0.02) if isinstance(wave_ihr, dict) else float(wave_ihr or 0.02)
    m_init, h_init = _init_m_h_from_data(gt_deaths, gt_hosp, gt_cases, scale_factor, ifr=ifr_val, ihr=ihr_val)
    print(f"  M init: {m_init:.4f}, H init: {h_init:.4f}")

    raw_m = torch.tensor(_inv_constrained(m_init, M_LO, M_HI), requires_grad=True)
    raw_h = torch.tensor(_inv_constrained(h_init, H_LO, H_HI), requires_grad=True)

    pis_config = meta.get("prior_immunity_scale", None)
    pis_init = float(pis_config) if pis_config is not None else 0.50
    pis_active = bool(meta.get("prior_immune_fraction", 0.0) > 0 or pis_config is not None)
    if pis_active and not (PIS_LO < pis_init < PIS_HI):
        raise ValueError(f"prior_immunity_scale {pis_init} is outside the open interval "
                         f"({PIS_LO}, {PIS_HI}); it would be clamped silently")
    raw_pis = torch.tensor(_inv_constrained(pis_init, PIS_LO, PIS_HI),
                           requires_grad=pis_active)
    if pis_active:
        _pis_back = _constrained_param(raw_pis.detach(), PIS_LO, PIS_HI).item()
        assert abs(_pis_back - pis_init) < 1e-4, (
            f"prior_immunity_scale {pis_init} maps back to {_pis_back}")
    if pis_active:
        print(f"  PIS init: {pis_init:.2f} (learnable, bounds [{PIS_LO}, {PIS_HI}])")
    else:
        print(f"  PIS: inactive (no prior immunity for this study period)")
    _pis_proxy = {"n_detected": 0, "n_still_r_detected": 0,
                  "waning_days": 180.0, "n_agents": 0, "susc_frac_fixed": 1.0}

    best_params = {
        "R2": r2_init,
        "M": m_init,
        "H": h_init,
        "PIS": pis_init,
        "loss": float("inf"),
    }

    if use_individual:
        n_phase1 = max(1, n_episodes * 1 // 4)
        n_phase2 = n_episodes - n_phase1
        print(f"\n  Phase 1: {n_phase1} episodes (cases proxy + test-positivity anchor; "
              f"M/H solved analytically; IAR frozen)")
        print(f"  Phase 2: {n_phase2} episodes (cases proxy + test-positivity anchor + IAR unfrozen)")
        print(f"  Mode: INDIVIDUAL-ANCHORED — test-positivity term active from "
              f"{len(test_data)} test-days (identifies infection level)")
        print("    per-agent STE likelihood: unavailable above 1M agents "
              "(transition.py STE guard) — layer weights must come from "
              "fit_structural_q.py, not this loss")
    else:
        n_phase1 = max(1, n_episodes * 2 // 5)
        n_phase2 = n_episodes - n_phase1
        print(f"\n  Phase 1: {n_phase1} episodes (cases proxy; M/H solved analytically; IAR frozen)")
        print(f"  Phase 2: {n_phase2} episodes (cases proxy + IAR unfrozen)")
        print(f"  Mode: AGGREGATE — no individual test data, fitting to SSI curves")


    _saved_calibration = config["simulation_metadata"].get("calibration")
    _saved_record_traj = config["simulation_metadata"].get("record_trajectory")
    _saved_r2 = config["substeps"]["0"]["transition"]["new_transmission"]["arguments"]["R2"]["value"]
    _saved_m = config["substeps"]["1"]["transition"]["seirm_progression"]["arguments"]["M"]["value"]
    _saved_h = config["substeps"]["1"]["transition"]["seirm_progression"]["arguments"]["H"]["value"]

    config_cal = config
    config_cal["simulation_metadata"]["calibration"] = True
    if use_individual:
        config_cal["simulation_metadata"]["record_trajectory"] = True
        n_agents_est = meta.get("num_agents", 0)
        ste_mem_mb = n_agents_est * 4 * n_days / 1e6
        print(f"  STE trajectory memory estimate: ~{ste_mem_mb:.0f} MB "
              f"({n_agents_est} agents × {n_days} days, + graph overhead)")
    config_cal["substeps"]["0"]["transition"]["new_transmission"][
        "arguments"]["R2"]["value"] = r2_init

    m_val = _constrained_param(raw_m.detach(), M_LO, M_HI).item()
    h_val = _constrained_param(raw_h.detach(), H_LO, H_HI).item()
    config_cal["substeps"]["1"]["transition"]["seirm_progression"][
        "arguments"]["M"]["value"] = m_val
    config_cal["substeps"]["1"]["transition"]["seirm_progression"][
        "arguments"]["H"]["value"] = h_val

    torch.save({"multipliers": npi_tensor, "npi_active": npi_active}, interv_path)

    reg = get_registry()
    runner = get_runner(config_cal, reg)
    runner.init()
    _patch_runner_no_snapshots(runner)

    def _find_modules_and_tensors(runner_):
        """Find transmission/progression modules and calibratable tensors in runner."""
        tx_mod, prog_mod = None, None
        tensors = []
        tensor_names = []
        for _name, mod in runner_.named_modules():
            cls = type(mod).__name__
            if cls == "NewTransmission":
                tx_mod = mod
            if cls == "SEIRMProgression":
                prog_mod = mod
            for attr in sorted(dir(mod)):
                if attr.startswith("calibrate_"):
                    t = getattr(mod, attr)
                    if isinstance(t, torch.Tensor) and t.requires_grad:
                        tensors.append(t)
                        tensor_names.append((cls, attr))
        return tx_mod, prog_mod, tensors, tensor_names

    transmission_mod, progression_mod, cal_tensors, cal_tensor_names = _find_modules_and_tensors(runner)
    _has_reset_state = hasattr(runner, 'reset_state')

    transferred = apply_layer_transfer(transmission_mod, config, transfer)

    _tsb, _tsb_src = None, None
    test_data_pos = None
    _ids_reg_by_day = None
    if test_data is not None and transmission_mod is not None:
        _tsb, _tsb_src = resolve_test_seeking_bias(anchor_test_types, test_seeking_bias)
        os.environ["ABM_TEST_SEEKING_BIAS"] = repr(float(_tsb))
        print(f"  [testing] ABM_TEST_SEEKING_BIAS={float(_tsb)} for the simulated testing", flush=True)
        _n_ag_model = int(config["simulation_metadata"]["num_agents"])
        test_data_pos, _ids_by_day = {}, {}
        _n_drop = 0
        _want_types = None
        if anchor_test_types:
            _want_types = {t.strip().lower() for t in anchor_test_types.split(",")
                           if t.strip()}
        _n_type_drop = 0
        _pos_last_day = None
        _trial_end = getattr(data_config, "trial_end_date", None) if data_config is not None else None
        if _trial_end:
            from datetime import datetime as _dtm
            _pos_last_day = (_dtm.strptime(str(_trial_end)[:10], "%Y-%m-%d")
                             - _dtm.strptime(str(data_config.start_date)[:10], "%Y-%m-%d")).days
            print(f"  [anchor] positivity scored to {str(_trial_end)[:10]} (day {_pos_last_day}), "
                  f"not to the fit's end")
        _use_raw = all(len(v) >= 4 and v[3] is not None for v in test_data.values())
        if _use_raw:
            print("  Anchor scores UNDEDUPED positivity (prevalence). The 60-day dedup "
                  "counts episodes and is kept for the cases term only.")
        else:
            print("  [anchor] WARNING: no undeduped result column in the test data, so "
                  "the anchor is scoring EPISODE positivity against model PREVALENCE. "
                  "That biases the infection level DOWN. Rebuild the test data with a "
                  "loader that carries _result_raw.")
        for _day, _dd in test_data.items():
            if _pos_last_day is not None and int(_day) > _pos_last_day:
                continue
            _ids = _dd[0]
            _res = _dd[3] if _use_raw else _dd[1]
            if _want_types is not None:
                if len(_dd) < 3 or _dd[2] is None:
                    raise SystemExit(
                        "--anchor-test-types was given but the test register carries no "
                        "test_type column, so the anchor cannot be restricted to a "
                        "screening arm. Rebuild the wave's events/tests file with "
                        "test_type, or drop the flag and report test-seeking bias as a "
                        "limitation.")
                _tt = np.asarray([str(x).lower() for x in _dd[2]])
                _sel = np.isin(_tt, list(_want_types))
                _n_type_drop += int((~_sel).sum())
                _sel_t = torch.from_numpy(_sel)
                _ids, _res = _ids[_sel_t], _res[_sel_t]
                if _ids.numel() == 0:
                    continue
            _keep = _ids < _n_ag_model
            if not bool(_keep.all()):
                _n_drop += int((~_keep).sum())
                _ids, _res = _ids[_keep], _res[_keep]
            if _ids.numel() == 0:
                continue
            test_data_pos[int(_day)] = (_ids, _res)
            _ids_by_day[int(_day)] = _ids
        _ids_reg_by_day = None
        if os.environ.get("ANCHOR_REGISTER_IDS", "0").strip() != "1":
            _ids_reg_by_day = dict(_ids_by_day)
            _g = torch.Generator().manual_seed(162)
            for _day in sorted(test_data_pos):
                _ids0, _res0 = test_data_pos[_day]
                _rnd = torch.randint(0, _n_ag_model, (int(_ids0.numel()),), generator=_g,
                                     dtype=_ids0.dtype)
                test_data_pos[_day] = (_rnd, _res0)
                _ids_by_day[_day] = _rnd
            print("  [anchor] scores an unselected agent sample per day (same counts as the "
                  "register); test seeking enters through B only")
        transmission_mod._test_ids_by_day = _ids_by_day
        transmission_mod._test_ids_by_day_reg = _ids_reg_by_day
        _n_t = sum(int(v[1].numel()) for v in test_data_pos.values())
        _n_p = sum(int(v[1].sum()) for v in test_data_pos.values())
        _acc = dict(TEST_ACCURACY["pcr"])
        _acc_note = "PCR/mixed"
        if _want_types is not None and _want_types == {"antigen"}:
            _acc = dict(TEST_ACCURACY["antigen"])
            if antigen_sensitivity is not None:
                _acc["sensitivity"] = float(antigen_sensitivity)
            _acc_note = "antigen"
        elif _want_types is not None:
            print(f"  [anchor] test types {sorted(_want_types)} mix assays; using PCR "
                  f"accuracy. Restrict to a single arm for a clean sensitivity value.")
        _m = config["simulation_metadata"]
        if _acc_note == "PCR/mixed" and _m.get("declared_test_accuracy"):
            _acc = {"sensitivity": float(_m["test_sensitivity"]),
                    "specificity": float(_m["test_specificity"])}
            _acc_note = "PCR (set in the configuration config)"
        if test_specificity is not None:
            _acc["specificity"] = float(test_specificity)
            _acc_note += " (specificity overridden for the sensitivity analysis)"
        _anchor_sens, _anchor_spec = _acc["sensitivity"], _acc["specificity"]
        _stage_sens = _m.get("test_sensitivity_by_stage")
        if _stage_sens is None:
            _stage_sens = {"exposed": 0.50, "infectious": 0.90}
            print("  [anchor] WARNING: testing.sensitivity_by_stage not declared; using "
                  "legacy exposed 0.50 / infectious 0.90 (no source)")
        else:
            print(f"  [anchor] stage sensitivity set in the configuration: exposed "
                  f"{_stage_sens['exposed']:.3f}, infectious {_stage_sens['infectious']:.3f}")
        _sens_by_stage = {transmission_mod.EXPOSED_VAR: float(_stage_sens["exposed"]),
                          transmission_mod.INFECTED_VAR: float(_stage_sens["infectious"])}
        if _n_type_drop:
            print(f"  Anchor restricted to test_type {sorted(_want_types)}: dropped "
                  f"{_n_type_drop:,} tests from other arms")
        print(f"  Test-positivity anchor: {_n_t:,} tests over {len(test_data_pos)} days, "
              f"observed positivity {_n_p / max(_n_t, 1) * 100:.2f}%")
        print(f"    assay accuracy: {_acc_note} sensitivity {_anchor_sens:.5f}, "
              f"specificity {_anchor_spec:.5f}; implied prevalence scales as "
              f"1/sensitivity, so sweep it")
        _fp_floor = 1.0 - float(_anchor_spec)
        _obs_pos = _n_p / max(_n_t, 1)
        _fp_share = _fp_floor / max(_obs_pos, 1e-12)
        print(f"    false-positive floor: {_fp_floor * 100:.4f}% "
              f"({_fp_share * 100:.1f}% of the observed target)")
        if _fp_floor >= _obs_pos:
            raise SystemExit(
                f"UNREACHABLE POSITIVITY ANCHOR: the observed target is "
                f"{_obs_pos * 100:.4f}% but specificity {_anchor_spec:.5f} puts a "
                f"false-positive floor of {_fp_floor * 100:.4f}% under the model, so "
                f"model positivity can never fall to the target no matter how far "
                f"transmission is reduced. Either the specificity constant is wrong "
                f"for this register's positive flag (see TEST_ACCURACY: a "
                f"confirmation-filtered flag inherits the confirmatory assay's "
                f"specificity, not the screening assay's — the data bounds it at "
                f">= {1.0 - _obs_pos:.5f}) or the target arm is misidentified. "
                f"Refusing to burn forward runs on a target that cannot be hit.")
        if _fp_share > 0.25:
            print(f"    [anchor] WARNING: false positives are "
                  f"{_fp_share * 100:.0f}% of the observed target, so most of the "
                  f"signal the level is fitted against is assay noise rather than "
                  f"infection. The fitted level will be biased DOWN — the model "
                  f"earns positivity for free and needs fewer real infections to "
                  f"match. Check the specificity constant before trusting the level.")
        print(f"    test-seeking bias {_tsb:.2f} ({_tsb_src}); fitted prevalence goes "
              f"as 1/bias, so 1.0 is the most permissive admissible value")
        report_level_identifiability(
            _obs_pos, _anchor_sens, _anchor_spec, bias=_tsb, n_days=n_days,
            detectable_days=float(meta.get("preflight_detectable_days", 10.0)),
            spec_floor=RAW_ASSAY_SPECIFICITY[
                "antigen" if _acc_note.startswith("antigen") else "pcr"])
        print(f"    recording {_n_t / 1e6:.1f} MB of tested-agent stages "
              f"(one byte per test — independent of population size)")
        if _n_drop:
            print(f"    dropped {_n_drop:,} test records with agent ids beyond "
                  f"the {_n_ag_model:,}-agent model population")

    print(f"  Calibratable tensors: {len(cal_tensors)}")
    for t, (mcls, attr) in zip(cal_tensors, cal_tensor_names):
        print(f"    {mcls}.{attr}: shape={list(t.shape)}, grad={t.requires_grad}")
    if not _has_reset_state:
        print(f"  WARNING: runner lacks reset_state — using runner.init() fallback")
        print(f"           Modules/tensors will be re-captured each episode")

    r2_anchor_diag = None
    anchored_r2_mean = None
    frozen_transmission = None
    _reanchor_ctx = None
    _pos_ratio_first = None
    _pos_flat_warned = False
    r2_week_floor = R2_LO
    if (anchor_r2 or preflight or balance_channels) and test_data_pos:
        _obs_pos_target = _n_p / max(_n_t, 1)
        _anchor_n_runs = {"n": 0}
        _last_probe = {}
        _q_dirty = {"v": False}

        def _measure_positivity(scale):
            """One full forward run with R2 = r2_init * scale -> model positivity."""
            nonlocal transmission_mod, progression_mod, cal_tensors, cal_tensor_names
            _anchor_n_runs["n"] += 1
            _r2_scaled = [
                float(min(max(v * scale, r2_week_floor), R2_HI)) for v in r2_init
            ]
            if _has_reset_state:
                runner.reset_state()
                runner.state_trajectory = []
                with torch.no_grad():
                    transmission_mod.calibrate_R2.copy_(
                        torch.as_tensor(_r2_scaled, dtype=transmission_mod.calibrate_R2.dtype,
                                        device=transmission_mod.calibrate_R2.device
                                        ).reshape(transmission_mod.calibrate_R2.shape))
                if transfer and _q_dirty["v"]:
                    apply_layer_transfer(transmission_mod, config, transfer)
            else:
                config_cal["substeps"]["0"]["transition"]["new_transmission"][
                    "arguments"]["R2"]["value"] = _r2_scaled
                runner.init()
                _patch_runner_no_snapshots(runner)
                (transmission_mod, progression_mod,
                 cal_tensors, cal_tensor_names) = _find_modules_and_tensors(runner)
                if transfer:
                    apply_layer_transfer(transmission_mod, config, transfer)
                transmission_mod._test_ids_by_day = _ids_by_day
                transmission_mod._test_ids_by_day_reg = _ids_reg_by_day

            _q_dirty["v"] = False

            reset_episode_state(transmission_mod, runner)
            if getattr(transmission_mod, "_layer_pressure", None) is not None:
                transmission_mod._layer_pressure.zero_()

            _n_prior_a, _waned_a, _ = apply_prior_immunity(
                runner,
                data_config=data_config,
                meta=meta,
                prior_immune_fraction=meta.get("prior_immune_fraction", 0.0),
                prior_immunity_scale=(pis_init if pis_active else None),
                verbose=False,
            )
            if _waned_a is not None:
                transmission_mod._previously_infected = _waned_a

            with torch.no_grad():
                runner.step(n_days)

            _stages_a = getattr(transmission_mod, "_tested_stages", None)
            if not _stages_a:
                raise RuntimeError(
                    "R2 anchoring ran a forward pass but NewTransmission recorded "
                    "no tested-agent stages, so positivity cannot be measured. "
                    "Same failure mode as the episode-loop guard: check that "
                    "_test_ids_by_day survived runner.init() and that test days "
                    "overlap the simulation window.")
            _, _diag_a = test_positivity_deviance(
                None, test_data_pos,
                stages_by_day=_stages_a,
                sensitivity=_anchor_sens, specificity=_anchor_spec,
                sensitivity_by_stage=_sens_by_stage,
                prevalence_scale=None,
                test_seeking_bias=_tsb,
                exposed_var=transmission_mod.EXPOSED_VAR,
                infected_var=transmission_mod.INFECTED_VAR,
            )
            _sr = getattr(transmission_mod, "_tested_stages_reg", None) or {}
            if _sr and _stages_a:
                def _prev(_d):
                    _n = sum(int(v.numel()) for v in _d.values())
                    _k = sum(int(((v == transmission_mod.EXPOSED_VAR) |
                                  (v == transmission_mod.INFECTED_VAR)).sum()) for v in _d.values())
                    return _k / max(_n, 1)
                _pr, _pu = _prev(_sr), _prev(_stages_a)
                print(f"    [anchor #162] prevalence among register-tested {_pr * 100:.3f}% vs "
                      f"unselected sample {_pu * 100:.3f}%: ratio {_pr / max(_pu, 1e-12):.3f}",
                      flush=True)
            _inf_a = sum(transmission_mod.tracking.get("new_infections", []))
            _n_ag_a = int(config["simulation_metadata"]["num_agents"])
            _lp = getattr(transmission_mod, "_layer_pressure", None)
            _net_p = _com_p = None
            if _lp is not None:
                _nl = transmission_mod.num_layers
                _net_p = float(_lp[:_nl].sum())
                _com_p = float(_lp[_nl]) if _lp.numel() > _nl else 0.0
            _last_probe.update({
                "scale": float(scale),
                "attack_rate": _inf_a / max(_n_ag_a, 1),
                "model_positivity": float(_diag_a["model_positivity"]),
                "network_pressure": _net_p,
                "community_pressure": _com_p,
                "layer_shares": transmission_mod.layer_pressure_shares(),
            })
            print(f"      run {_anchor_n_runs['n']}: inf={_inf_a:,.0f} "
                  f"({_inf_a / max(_n_ag_a, 1) * 100:.1f}% attack rate)"
                  + (f", pressure network={_net_p:.4g} mean-field={_com_p:.4g}"
                     if _net_p is not None else ""), flush=True)
            return float(_diag_a["model_positivity"])

        if balance_channels:
            _shares_b = (transfer or {}).get("predicted_window_shares") or {}
            if not _shares_b:
                raise SystemExit(
                    "--balance-channels needs predicted_window_shares in the "
                    "--structural-q file (regenerate with fit_structural_q.py); "
                    "without the targets there is nothing to balance against.")
            _MF_K = "community(mean-field)"
            _t_mf = float(_shares_b.get(_MF_K) or 0.0)
            _t_net = sum(float(v) for k_, v in _shares_b.items()
                         if k_ != _MF_K and v is not None)
            if not (_t_mf > 0 and _t_net > 0):
                raise SystemExit(
                    f"target shares unusable: network {_t_net}, mean-field {_t_mf}")

            import json as _json
            with open(transfer["source"]) as _fh:
                _payload = _json.load(_fh)
            _cum = {}
            _hist = []
            _dev, _skew = float("inf"), float("nan")
            balance_iters = max(1, int(balance_iters))
            _LEVEL_RUNS = max(2, int(balance_level_runs))

            _bal_scale = 1.0
            _bal_scale_src = "1.0 (raw derived-q scale)"
            if isinstance(balance_r2_scale, str) and balance_r2_scale == "auto":
                _r2_mean_init = (sum(r2_init) / len(r2_init)) if r2_init else 0.0
                _ck = balance_ref_checkpoint
                _anch = None
                if _ck and os.path.exists(_ck):
                    try:
                        _c = torch.load(_ck, weights_only=False, map_location="cpu")
                        _anch = _c.get("anchored_r2_mean") or _c.get("r2_mean")
                    except Exception as _e:
                        print(f"    [balance] could not read {_ck} "
                              f"({type(_e).__name__}: {_e})")
                if _anch and _r2_mean_init > 0:
                    _bal_scale = float(_anch) / _r2_mean_init
                    _bal_scale_src = (f"auto from {os.path.basename(_ck)} "
                                      f"(anchored R2 {float(_anch):.6g} / init "
                                      f"{_r2_mean_init:.6g})")
                else:
                    print("    [balance] WARNING: no previous checkpoint to take an "
                          "anchored level from, so the split is measured at the raw "
                          "derived scale. If that scale produces a large epidemic "
                          "the measurement is compressed by susceptible depletion "
                          "and the per-layer factors will under-correct. Anchor "
                          "once, then re-run this pass with --balance-r2-scale set "
                          "from the resulting checkpoint.")
            else:
                _bal_scale = float(balance_r2_scale)
                _bal_scale_src = "explicit --balance-r2-scale"
            print(f"    measuring the split at R2 scale {_bal_scale:.6g} "
                  f"— {_bal_scale_src}")

            def _push_q(payload):
                """Stage this payload's q_layers for the next probe."""
                named = payload.get("q_layers_named") or {}
                for _l in transfer["layers"]:
                    if _l in named:
                        transfer["values"][_l] = float(named[_l])
                _q_dirty["v"] = True

            _target_ar = None
            _damp = {"v": float(balance_damping)}
            _prev_dev = {"v": None}
            _backoffs = {"n": 0}

            def _restore_level(target_ar, scale):
                """Bisect the R2 scale until the attack rate returns to target_ar."""
                lo_s, hi_s = None, None
                s = float(scale)
                for _k in range(_LEVEL_RUNS):
                    _measure_positivity(s)
                    ar = float(_last_probe.get("attack_rate") or 0.0)
                    rel = ar / max(target_ar, 1e-9)
                    print(f"      level: scale {s:.6g} -> attack rate "
                          f"{ar * 100:.1f}% ({rel:.2f}x target)")
                    if 0.85 <= rel <= 1.15:
                        return s
                    if ar > target_ar:
                        hi_s = s
                    else:
                        lo_s = s
                    if lo_s is not None and hi_s is not None:
                        s = (lo_s * hi_s) ** 0.5
                    else:
                        s = s * min(max((target_ar / max(ar, 1e-9)) ** 2.0,
                                        0.02), 50.0)
                print(f"      level: not restored in {_LEVEL_RUNS} runs; measuring "
                      f"at scale {s:.6g} anyway — treat this iteration's factors as "
                      f"approximate")
                _measure_positivity(s)
                return s

            print(f"\n  Channel balance measured from the simulator "
                  f"({balance_iters} iterations max, tol {balance_tol:.2f}x, "
                  f"damping {balance_damping:g}):")

            for _it in range(1, int(balance_iters) + 1):
                if _it > 1:
                    _push_q(_payload)
                    _bal_scale = _restore_level(_target_ar, _bal_scale)
                else:
                    _measure_positivity(_bal_scale)
                _net_p = _last_probe.get("network_pressure")
                _com_p = _last_probe.get("community_pressure")
                _sh = _last_probe.get("layer_shares") or {}
                if not _net_p or not _com_p or not _sh:
                    raise SystemExit(
                        "no per-channel pressure recorded — cannot measure the "
                        "balance. If the mean-field channel is DISABLED (no "
                        "contact_matrix.pt) build it first: python "
                        "wfh_trial/contacts/build_contact_matrix.py")

                _fac, _rat, _dev, _notes = measure_layer_balance(
                    _sh, _shares_b, mean_field_key=_MF_K, damping=_damp["v"])
                _skew = (_net_p / _t_net) / (_com_p / _t_mf)
                _ar = float(_last_probe.get("attack_rate") or 0.0)
                if _target_ar is None:
                    _target_ar = _ar
                    print(f"\n    holding the level at this iteration's attack rate "
                          f"({_ar * 100:.1f}%) for every later measurement")
                print(f"\n    iteration {_it}:  worst layer {_dev:.2f}x off, "
                      f"network/mean-field skew {_skew:.3f}x, "
                      f"attack rate {_ar * 100:.1f}%"
                      + (f", damping {_damp['v']:.2f}" if _damp["v"] != balance_damping
                         else ""))

                if _prev_dev["v"] is not None and _dev >= _prev_dev["v"] * 0.98:
                    _damp["v"] = max(0.15, _damp["v"] * 0.5)
                    _backoffs["n"] += 1
                    print(f"    [ok] no contraction ({_prev_dev['v']:.2f}x -> "
                          f"{_dev:.2f}x): halving the step to damping "
                          f"{_damp['v']:.2f} (backoff {_backoffs['n']}). This is the "
                          f"intended response to an overshooting step; one or two "
                          f"backoffs then converging is the normal path.")
                    if _backoffs["n"] >= 4 and _damp["v"] <= 0.15:
                        print(f"    [!!] {_backoffs['n']} backoffs and the step is at "
                              f"its floor with the worst layer still {_dev:.2f}x off. "
                              f"NOW suspect a split that rescaling q cannot reach — a "
                              f"layer whose realised share is pinned by a schedule "
                              f"multiplier rather than by its weight. Read the "
                              f"per-layer lines before spending more GPU.")
                _prev_dev["v"] = _dev
                _drift = _ar / max(_target_ar, 1e-9)
                if _drift > 1.25 or _drift < 0.75:
                    print(f"    [!!] the level drifted to {_drift:.2f}x iteration "
                          f"1's attack rate and could not be restored. Susceptible "
                          f"depletion compresses the split toward uniform and hits "
                          f"the densest layers hardest, so these factors would "
                          f"UNDER-correct. DISCARDING this iteration and stopping; "
                          f"the file keeps the corrections measured at the right "
                          f"level. Re-fit, then re-run this pass against the new "
                          f"checkpoint to continue.")
                    _dev = _hist[-1]["worst_ratio"] if _hist else _dev
                    break
                for _l in sorted(_shares_b):
                    if _l == _MF_K:
                        continue
                    print(f"      {_l:22s} realised {_sh.get(_l, 0.0):.4f}  "
                          f"target {float(_shares_b[_l] or 0):.4f}  "
                          f"ratio {_rat.get(_l, float('nan')):6.2f}  "
                          f"-> x{_fac.get(_l, 1.0):.4g}")
                print(f"      {_MF_K:22s} realised {_sh.get(_MF_K, 0.0):.4f}  "
                      f"target {_t_mf:.4f}  (reference, not corrected)")
                for _n in _notes:
                    print(f"      [!] {_n}")
                _hist.append({"iteration": _it, "worst_ratio": _dev,
                              "skew": _skew, "realised": dict(_sh),
                              "factors": dict(_fac)})

                if _dev <= 1.0 + float(balance_tol):
                    print(f"    converged: every layer within "
                          f"{balance_tol * 100:.0f}% of its target share")
                    break

                _payload = apply_channel_balance(_payload, _fac)
                for _l, _v in _fac.items():
                    _cum[_l] = _cum.get(_l, 1.0) * _v
            else:
                print(f"    NOT converged after {balance_iters} iterations "
                      f"(worst layer {_dev:.2f}x off). The last correction IS "
                      f"written — re-run --balance-channels against the output to "
                      f"continue, or lower --balance-damping if the ratios are "
                      f"oscillating rather than shrinking.")

            _payload.setdefault("provenance", {})["channel_balance"] = {
                "measured_from": "simulator realised per-layer pressure",
                "method": ("per-layer factor (t_L/t_MF)*(s_MF/s_L), iterated; the "
                           "mean field is the reference because it does not read "
                           "q_layers"),
                "iterations": _hist,
                "measured_at_r2_scale": _bal_scale,
                "measured_at_r2_scale_source": _bal_scale_src,
                "final_attack_rate": float(_last_probe.get("attack_rate") or 0.0),
                "factors_applied_this_pass": _cum,
                "final_worst_ratio": _dev,
                "converged": bool(_dev <= 1.0 + float(balance_tol)),
                "damping": float(balance_damping),
                "damping_final": float(_damp["v"]),
                "supersedes": ("the single scalar, which assumed a uniform gap"),
            }
            with open(balance_channels, "w") as _fh:
                _json.dump(_payload, _fh, indent=2)
            print(f"\n    wrote {balance_channels}")
            print("    cumulative per-layer balance: "
                  + ", ".join(f"{l}={v:.4g}" for l, v in
                              sorted((_payload.get("channel_balance_by_layer")
                                      or {}).items())))
            print(f"    NEXT: calibrate with --structural-q {balance_channels}; "
                  f"the level is re-anchored there, so ignore this pass's attack "
                  f"rate. channel_shares.csv at the end must show every ratio "
                  f"near 1.")
            return None, {"channel_balance_k": _cum, "skew_before": _skew,
                          "worst_ratio": _dev,
                          "converged": bool(_dev <= 1.0 + float(balance_tol)),
                          "out": balance_channels}

        if preflight:
            _probes = []
            for _s in (1.0, 0.03, R2_LO):
                _measure_positivity(_s)
                _probes.append(dict(_last_probe))

            _n_ag_pf = int(config["simulation_metadata"]["num_agents"])
            _iir = float(meta.get("initial_infection_ratio", 0.0) or 0.0)
            _imp = float(meta.get("daily_importation_rate", 0.0) or 0.0)
            _seed_floor = _imp * n_days
            _iir_note = ""
            if _iir > 0:
                _iir_note = (f"  [initial_infection_ratio={_iir:.4g} is set but "
                             f"INERT — no substep reads it; excluded from the floor]")

            _detectable_days = float(meta.get("preflight_detectable_days", 10.0))
            _target_prev = implied_prevalence(
                _obs_pos_target, _anchor_sens, _anchor_spec, bias=_tsb)
            _target_ar = _target_prev * n_days / max(_detectable_days, 1e-9)
            print(f"\n  Seeding floor: importation {_imp:.2g}/agent/day x "
                  f"{n_days}d = {_seed_floor * 100:.2f}% attack rate "
                  f"({_imp * _n_ag_pf:,.0f}/day), independent of R2{_iir_note}")
            print(f"  Target attack rate ~{_target_ar * 100:.2f}% "
                  f"(positivity {_obs_pos_target * 100:.3f}% -> prevalence "
                  f"{_target_prev * 100:.3f}% at sens {_anchor_sens:.3f}, spec "
                  f"{_anchor_spec:.5f}, bias {_tsb:.2f}; x {n_days}d / "
                  f"{_detectable_days:.0f}d detectable)")
            _net_tgt = None
            if transfer:
                _shares = transfer.get("predicted_window_shares") or {}
                if _shares:
                    _mf_k = "community(mean-field)"
                    _tot_s = sum(v for v in _shares.values() if v is not None)
                    if _tot_s > 0:
                        _net_tgt = sum(v for k, v in _shares.items()
                                       if k != _mf_k and v is not None) / _tot_s
            _ok, _ = preflight_report(_probes, _seed_floor, _target_ar,
                                      net_share_target=_net_tgt)
            return None, {"preflight_ok": _ok, "preflight_probes": _probes,
                          "seed_floor": _seed_floor, "target_attack": _target_ar}

        _t_anchor = time.time()
        _scale, r2_anchor_diag = _anchor_r2_scale(
            _measure_positivity, _obs_pos_target,
            lo=anchor_r2_lo, hi=anchor_r2_hi,
            max_iters=anchor_r2_iters, tol=anchor_r2_tol)
        _branch_ok, _branch_diag = check_anchor_branch(
            r2_anchor_diag["evals"], _scale, _obs_pos_target,
            measure=_measure_positivity)
        r2_anchor_diag.update(_branch_diag)
        if not _branch_ok:
            r2_anchor_diag["status"] = "wrong_branch"
        r2_init = [float(min(max(v * _scale, R2_LO), R2_HI)) for v in r2_init]
        print(f"  R2 anchored: scale x{_scale:.5f} in "
              f"{_anchor_n_runs['n']} forward runs, {time.time() - _t_anchor:.0f}s "
              f"({r2_anchor_diag['status']})")
        print(f"    R2 now (wk 0-9): {[f'{v:.3f}' for v in r2_init[:10]]}")
        if r2_anchor_diag["status"] == "wrong_branch":
            print(f"    ** The anchored scale is on the SATURATED side of the "
                  f"positivity curve. The level reproduces observed positivity by "
                  f"burning through the population early rather than by transmitting "
                  f"at the right rate. Do not trust this calibration. **")
        if r2_anchor_diag["status"] == "ceiling_reached":
            print("    ** CEILING REACHED: the anchor ran out of bracket going UP "
                  "and every weekly R2 is pinned at the bound. The level is a "
                  "bound, not a fit. Check the attack rate on the probes above: if "
                  "it is already high at scale 1, the model is past the burnout "
                  "hump and the root is BELOW -- re-run, since the direction probe "
                  "should have caught that. Do not read results from this run. **")
        if r2_anchor_diag["status"] == "unreachable_max":
            print(f"    ** The target positivity is ABOVE anything the model can "
                  f"produce at any transmission scale "
                  f"({r2_anchor_diag.get('ratio', float('nan')):.2f}x at the peak). "
                  f"R2 is not the binding constraint. This is a finding about the "
                  f"natural-history timing, the seeding date or the test-seeking "
                  f"bias -- not a search failure, and not something more episodes "
                  f"can fix. **")
        if r2_anchor_diag["status"] == "floor_reached":
            print(f"    ** The infection level is NOT reachable by scaling R2. "
                  f"Calibration will proceed but the level will stay wrong; "
                  f"investigate the q absolute scale / seeding before trusting "
                  f"any result from this run. **")
        anchored_r2_mean = float(np.mean(r2_init))
        r2_week_floor = _r2_floor(anchored_r2_mean)
        if r2_week_floor < R2_LO:
            print(f"    per-week R2 floor scaled to {r2_week_floor:.2e} "
                  f"(was the flat R2_LO={R2_LO:.0e}, which bound "
                  f"{sum(1 for v in r2_init if v / 4.0 < R2_LO)} of {len(r2_init)} "
                  f"weeks at this level)")
        _reanchor_ctx = (_measure_positivity, _obs_pos_target, _anchor_n_runs)
        if r2_anchor_diag.get("status") != "converged":
            print(f"    NOTE: the anchor did not converge "
                  f"({r2_anchor_diag.get('status')}), so the frozen level is a frozen "
                  f"WRONG level. The freeze is kept deliberately, to keep this run "
                  f"diagnosable — do not read results from it.")
        best_params["R2"] = r2_init
        config_cal["substeps"]["0"]["transition"]["new_transmission"][
            "arguments"]["R2"]["value"] = r2_init
        with torch.no_grad():
            transmission_mod.calibrate_R2.copy_(
                torch.as_tensor(r2_init, dtype=transmission_mod.calibrate_R2.dtype,
                                device=transmission_mod.calibrate_R2.device
                                ).reshape(transmission_mod.calibrate_R2.shape))
        if freeze_transmission:
            _pis_holder = types.SimpleNamespace(raw=raw_pis)
            frozen_transmission = collect_transmission_params(
                runner, extra=[(_pis_holder, "raw", raw_pis.detach().clone())])
            _snap_r2 = transmission_snapshot_value(frozen_transmission, "calibrate_R2")
            print(f"    TRANSMISSION FROZEN at the anchored point: "
                  f"{transmission_snapshot_size(frozen_transmission)} parameter tensors held "
                  f"(R2, q_layers, R_community, spillover, spatial, isolation, PIS).")
            print("      the NPI displacement (spillover) matrix is therefore FIXED at its "
                  "literature prior in this fit, not estimated -- its prior-pull loss term "
                  "is skipped and it is reported as 'fixed at prior'.")
            _snap_mean = float(_snap_r2.mean()) if _snap_r2 is not None else float("nan")
            if not (abs(_snap_mean - anchored_r2_mean)
                    <= 1e-6 * max(anchored_r2_mean, 1e-12)):
                raise RuntimeError(
                    f"frozen R2 snapshot mean {_snap_mean:.6f} != anchored mean "
                    f"{anchored_r2_mean:.6f}. The snapshot must be taken AFTER the "
                    f"anchored value is written into the module, or every episode past "
                    f"the first runs at the last anchor probe's scale. Refusing to "
                    f"continue rather than produce another unusable calibration.")
            print(f"      snapshot verified against the anchored R2 mean "
                  f"({anchored_r2_mean:.6f})")
            print("      Only M, H (closed-form Poisson MLEs) and ascertainment stay "
                  "fitted. Every transmission input is now traceable to the network, "
                  "the genomic layer shares, the OxCGRT schedule, published NPI "
                  "effect sizes, or this anchor — none to a fit against aggregates "
                  "that free scalers can match at any level.")
        else:
            print("    --no-freeze-transmission: the anchored level is NOT held. "
                  "The level will drift and deaths/hosp/cases cannot detect it.")
        for _t in cal_tensors:
            _t.requires_grad_(True)
    elif anchor_r2:
        print("  R2 anchoring SKIPPED: no test-positivity data, so there is no "
              "level target to anchor to (the infection scale stays a flat "
              "direction in the loss — see test_positivity_deviance)")

    for p in obs_model.parameters():
        p.requires_grad_(False)

    spatial_names = {"calibrate_spatial_mixing_logits", "calibrate_spatial_local_pop_slope"}
    r2_names = {"calibrate_R2"}
    spatial_tensors = [t for t, (_, attr) in zip(cal_tensors, cal_tensor_names) if attr in spatial_names]
    r2_tensors = [t for t, (_, attr) in zip(cal_tensors, cal_tensor_names) if attr in r2_names]
    other_tensors = [t for t, (_, attr) in zip(cal_tensors, cal_tensor_names)
                     if attr not in spatial_names and attr not in r2_names]

    _pis_params = [raw_pis] if pis_active else []
    _lr_r2 = _r2_group_lr(lr, anchored_r2_mean)
    print(f"  R2 group lr {_lr_r2:.3g} (scaled to the anchored mean "
          f"{anchored_r2_mean if anchored_r2_mean is not None else float('nan'):.6f})")
    if r2_init:
        _fr = sorted(100.0 * _lr_r2 / max(float(v), 1e-12) for v in r2_init)
        print(f"    one step as a share of each week: min {_fr[0]:.0f}%, "
              f"median {_fr[len(_fr) // 2]:.0f}%, max {_fr[-1]:.0f}% "
              f"(over {len(_fr)} weeks; a week above ~50% reaches the band in 1-2 "
              f"episodes and its fitted value is the bound, not a fit)")
    p1_param_groups = [
        {"params": r2_tensors, "lr": _lr_r2},
        {"params": other_tensors, "lr": lr},
        {"params": _pis_params, "lr": lr * 0.5},
    ]
    optimizer_p1 = torch.optim.Adam(p1_param_groups)
    if spatial_tensors:
        print(f"  spatial mixing: FIXED at prior ({len(spatial_tensors)} tensors, "
              f"no gradient path in the assembled loss) — reported as fixed, not calibrated")
    scheduler_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p1, T_max=n_phase1, eta_min=_shared_eta_min(lr * 0.03, _lr_r2)
    )
    _assert_r2_lr_anneals_down(_lr_r2, _shared_eta_min(lr * 0.03, _lr_r2), "phase 1")

    optimizer_p2 = None
    scheduler_p2 = None

    ema_loss = None
    ema_alpha = 0.2
    best_ema_loss = float("inf")
    patience_counter = 0
    patience_limit = max(15, n_episodes // 5)
    STALL_WINDOW = 10
    STALL_TOL = 0.01

    history = []

    _grad_live = {}
    _param_init = {}
    _frozen_attrs = (set(frozen_transmission["by_attr"])
                     if frozen_transmission else set())
    _r2_shape_fitted = (bool(frozen_transmission)
                        and os.environ.get("ABM_FREEZE_R2_SHAPE", "") != "1")
    _frozen_for_audit = _frozen_attrs - ({"calibrate_R2"} if _r2_shape_fitted else set())
    with torch.no_grad():
        for _t, (_mcls, _attr) in zip(cal_tensors, cal_tensor_names):
            _param_init[_attr] = _t.detach().cpu().clone()
        _param_init["M"] = float(_constrained_param(raw_m, M_LO, M_HI).item())
        _param_init["H"] = float(_constrained_param(raw_h, H_LO, H_HI).item())
        if pis_active:
            _param_init["PIS"] = float(
                _constrained_param(raw_pis, PIS_LO, PIS_HI).item())
        _param_init["ascertainment"] = float(
            obs_model.get_iar_timeseries().detach().mean().item()
            if hasattr(obs_model, "get_iar_timeseries")
            else getattr(obs_model, "ascertainment", torch.tensor(0.30)).detach().mean().item()
        )

    _iar_level_solved = False

    for episode in range(n_episodes):
        phase = 1 if episode < n_phase1 else 2

        if episode == n_phase1:
            print(f"\n  --- Switching to Phase 2 (adding cases, unfreezing IAR) ---")
            for p in obs_model.parameters():
                p.requires_grad_(True)
            optimizer_p2 = torch.optim.Adam([
                {"params": r2_tensors, "lr": _r2_group_lr(lr, anchored_r2_mean, 1.0)},
                {"params": other_tensors, "lr": lr * 0.3},
                {"params": list(obs_model.parameters()), "lr": lr * 0.15},
                {"params": _pis_params, "lr": lr * 0.3},
            ])
            scheduler_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer_p2, T_max=n_phase2,
                eta_min=_shared_eta_min(lr * 0.01,
                                        _r2_group_lr(lr, anchored_r2_mean, 1.0))
            )
            _assert_r2_lr_anneals_down(
                _r2_group_lr(lr, anchored_r2_mean, 1.0),
                _shared_eta_min(lr * 0.01, _r2_group_lr(lr, anchored_r2_mean, 1.0)),
                "phase 2")
            ema_loss = None
            best_ema_loss = float("inf")
            patience_counter = 0

        optimizer = optimizer_p1 if phase == 1 else optimizer_p2
        scheduler = scheduler_p1 if phase == 1 else scheduler_p2

        if _has_reset_state:
            runner.reset_state()
            runner.state_trajectory = []
        else:
            old_cal_values = {
                name: t.detach().clone()
                for t, name in zip(cal_tensors, cal_tensor_names)
            }
            with torch.no_grad():
                cur_r2 = transmission_mod.calibrate_R2.detach().clamp(
                    min=r2_week_floor, max=R2_HI)
                config_cal["substeps"]["0"]["transition"]["new_transmission"][
                    "arguments"]["R2"]["value"] = cur_r2.squeeze().tolist()
                m_v = _constrained_param(raw_m, M_LO, M_HI).item()
                h_v = _constrained_param(raw_h, H_LO, H_HI).item()
                config_cal["substeps"]["1"]["transition"]["seirm_progression"][
                    "arguments"]["M"]["value"] = m_v
                config_cal["substeps"]["1"]["transition"]["seirm_progression"][
                    "arguments"]["H"]["value"] = h_v
            runner.init()
            _patch_runner_no_snapshots(runner)
            transmission_mod, progression_mod, cal_tensors, cal_tensor_names = _find_modules_and_tensors(runner)
            with torch.no_grad():
                for t, name in zip(cal_tensors, cal_tensor_names):
                    if name in old_cal_values and t.shape == old_cal_values[name].shape:
                        t.copy_(old_cal_values[name])
                    t.requires_grad_(True)
            if transfer:
                apply_layer_transfer(transmission_mod, config, transfer)
            if test_data_pos:
                transmission_mod._test_ids_by_day = _ids_by_day
                transmission_mod._test_ids_by_day_reg = _ids_reg_by_day
                transmission_mod._tested_stages = {}
            for p_obs in obs_model.parameters():
                p_obs.requires_grad_(phase != 1)
            spatial_tensors = [t for t, (_, attr) in zip(cal_tensors, cal_tensor_names) if attr in spatial_names]
            r2_tensors = [t for t, (_, attr) in zip(cal_tensors, cal_tensor_names) if attr in r2_names]
            other_tensors = [t for t, (_, attr) in zip(cal_tensors, cal_tensor_names)
                             if attr not in spatial_names and attr not in r2_names]
            p1_param_groups = [
                {"params": r2_tensors, "lr": _r2_group_lr(lr, anchored_r2_mean, 3.0)},
                {"params": other_tensors, "lr": lr},
                {"params": _pis_params, "lr": lr * 0.5},
            ]
            optimizer_p1 = torch.optim.Adam(p1_param_groups)
            scheduler_p1 = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer_p1, T_max=n_phase1,
                eta_min=_shared_eta_min(lr * 0.03,
                                        _r2_group_lr(lr, anchored_r2_mean, 3.0))
            )
            _assert_r2_lr_anneals_down(
                _r2_group_lr(lr, anchored_r2_mean, 3.0),
                _shared_eta_min(lr * 0.03, _r2_group_lr(lr, anchored_r2_mean, 3.0)),
                "phase 1 (rebuild)")
            for _ in range(min(episode, n_phase1)):
                scheduler_p1.step()
            if phase == 2:
                optimizer_p2 = torch.optim.Adam([
                    {"params": r2_tensors, "lr": _r2_group_lr(lr, anchored_r2_mean, 1.0)},
                    {"params": other_tensors, "lr": lr * 0.3},
                    {"params": list(obs_model.parameters()), "lr": lr * 0.15},
                    {"params": _pis_params, "lr": lr * 0.3},
                ])
                scheduler_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer_p2, T_max=n_phase2,
                    eta_min=_shared_eta_min(lr * 0.01,
                                            _r2_group_lr(lr, anchored_r2_mean, 1.0))
                )
                _assert_r2_lr_anneals_down(
                    _r2_group_lr(lr, anchored_r2_mean, 1.0),
                    _shared_eta_min(lr * 0.01, _r2_group_lr(lr, anchored_r2_mean, 1.0)),
                    "phase 2 (rebuild)")
                for _ in range(episode - n_phase1):
                    scheduler_p2.step()
            optimizer = optimizer_p1 if phase == 1 else optimizer_p2
            scheduler = scheduler_p1 if phase == 1 else scheduler_p2

        with torch.no_grad():
            m_val = _constrained_param(raw_m, M_LO, M_HI)
            h_val = _constrained_param(raw_h, H_LO, H_HI)
            if progression_mod is not None:
                if hasattr(progression_mod, 'calibrate_M'):
                    progression_mod.calibrate_M.fill_(m_val.item())
                if hasattr(progression_mod, 'calibrate_H'):
                    progression_mod.calibrate_H.fill_(h_val.item())

        if transmission_mod is not None:
            reset_episode_state(transmission_mod, runner)

        _dc = data_config
        _pis_fixed = _constrained_param(raw_pis, PIS_LO, PIS_HI).item() if pis_active else None
        _n_prior, _waned_mask, _proxy_info = apply_prior_immunity(
            runner,
            data_config=_dc,
            meta=meta,
            prior_immune_fraction=meta.get("prior_immune_fraction", 0.0),
            prior_immunity_scale=_pis_fixed,
            verbose=(episode == 0),
        )
        _pis_proxy.update(_proxy_info)
        if transmission_mod is not None and _waned_mask is not None:
            transmission_mod._previously_infected = _waned_mask

        optimizer.zero_grad()

        if episode == 0:
            _tx_check = None
            for _nm, _mod in runner.named_modules():
                if type(_mod).__name__ == "NewTransmission":
                    _tx_check = _mod
                    break
            _same = _tx_check is transmission_mod
            print(f"  [diag] transmission_mod is runner's module: {_same}")
            if not _same:
                print(f"  [diag] WARNING: stale module reference! "
                      f"runner module id={id(_tx_check)}, our ref id={id(transmission_mod)}")
            print(f"  [diag] calibrate_R2 id={id(transmission_mod.calibrate_R2)}, "
                  f"in optimizer: {any(transmission_mod.calibrate_R2 is p for g in optimizer.param_groups for p in g['params'])}")
            print(f"  [diag] reset_state available: {_has_reset_state}")

        _rss = os.popen(f'ps -o rss= -p {os.getpid()}').read().strip()
        if _rss:
            print(f"  [mem] before step: {int(_rss)/1024/1024:.1f} GB RSS", flush=True)
        with torch.no_grad():
            runner.step(n_days)

        if episode == 0:
            _n_track = len(transmission_mod.tracking.get("new_infections", []))
            _total_inf = sum(transmission_mod.tracking.get("new_infections", []))
            _n_agents = runner.state["agents"]["citizens"]["disease_stage"].shape[0]
            _import_rate = config["simulation_metadata"].get("daily_importation_rate", 0.0)
            _expected_daily_import = int(_import_rate * _n_agents)
            print(f"  [diag] tracking entries: {_n_track}, total new_infections: {_total_inf:.0f}")
            print(f"  [diag] n_agents={_n_agents:,}, import_rate={_import_rate}, "
                  f"expected_daily_imports={_expected_daily_import}")
            if _n_track > 0:
                _first5 = [f"{x:.0f}" for x in transmission_mod.tracking["new_infections"][:5]]
                _last5 = [f"{x:.0f}" for x in transmission_mod.tracking["new_infections"][-5:]]
                print(f"  [diag] first 5 daily: {_first5}, last 5: {_last5}")
            _stages = runner.state["agents"]["citizens"]["disease_stage"].detach().squeeze()
            _stage_names = ["S", "E", "I", "R", "M"]
            _stage_counts = [((_stages == i).sum().item()) for i in range(5)]
            _stage_str = ", ".join(f"{_stage_names[i]}={_stage_counts[i]:,}" for i in range(5))
            print(f"  [diag] final states: {_stage_str}")
            _weekly = []
            _inf_list = transmission_mod.tracking["new_infections"]
            for _w in range(0, len(_inf_list), 7):
                _weekly.append(f"{sum(_inf_list[_w:_w+7]):.0f}")
            print(f"  [diag] weekly infections: [{', '.join(_weekly)}]")
            _reff = transmission_mod.tracking.get("R_eff", [])
            if _reff:
                _reff_weekly = []
                for _w in range(0, len(_reff), 7):
                    _chunk = _reff[_w:_w+7]
                    _reff_weekly.append(f"{sum(_chunk)/max(len(_chunk),1):.2f}")
                print(f"  [diag] weekly R_eff: [{', '.join(_reff_weekly)}]")


        model_inf_daily = torch.tensor(
            transmission_mod.tracking["new_infections"][:n_days], dtype=torch.float32
        )
        _inf_for_cases = delay_series(model_inf_daily, _i2s)
        _inf_for_cases[:_bc] = 0.0
        gt_cases_fit = gt_cases.clone().float()
        gt_cases_fit[:_bc] = 0.0
        model_deaths_daily = runner.state["environment"]["daily_deaths"].detach().cpu().squeeze()[:n_days]
        model_hosp_daily = runner.state["environment"]["daily_hosp"].detach().cpu().squeeze()[:n_days]

        if obs_model is not None:
            if (phase == 2 and not _iar_level_solved
                    and hasattr(obs_model, "solve_level")):
                _lvl = obs_model.solve_level(_inf_for_cases, gt_cases_fit)
                _iar_level_solved = True
                print(f"  [IAR] level solved: mean {_lvl['iar_before']:.4f} -> "
                      f"{_lvl['iar_after']:.4f} (beta={_lvl['beta']:+.4f}), "
                      f"cases {_lvl['modelled_cases']:,.0f}/{_lvl['observed_cases']:,.0f} "
                      f"({_lvl['ratio']:.3f}x)")
                if not _lvl["reachable"]:
                    print(f"  [IAR] ** the observed case count is NOT reachable at "
                          f"IAR_HI={type(obs_model).IAR_HI} over these infections: "
                          f"{_lvl['frac_at_bound']:.0%} of days pinned. The infection "
                          f"LEVEL is too low to explain the cases at a plausible "
                          f"ascertainment -- a statement about the test-seeking bias "
                          f"arm, for the limitations, not a bound to move. **")
            model_cases_daily = obs_model(_inf_for_cases)
        else:
            model_cases_daily = model_inf_daily * 0.30

        def _poisson_dev(pred, obs):
            pred_c = pred.clamp(min=0.1)
            obs_c = obs.clamp(min=0)
            dev = 2 * (obs_c * torch.log((obs_c + 0.1) / pred_c) - (obs_c - pred_c))
            return dev.sum()

        _r2_vec = transmission_mod.calibrate_R2.squeeze()
        r2_mean = _r2_vec.mean()
        q_mean = transmission_mod.calibrate_q_layers.mean()
        r_comm = transmission_mod.calibrate_R_community.squeeze()

        if _r2_vec.dim() > 0 and _r2_vec.numel() > 1:
            _gt = meta.get("disease_params", {}).get("generation_time", 5.0)
            if isinstance(_gt, dict):
                _gt = _gt.get("mean", 5.0)
            _lag = int(round(float(_gt) + _i2s_mean))
            _n_w = _r2_vec.numel()
            _week_of_day = torch.tensor(
                [min(max((d - _lag) // 7, 0), _n_w - 1) for d in range(n_days)],
                dtype=torch.long,
            )
            _r2_per_day = _r2_vec[_week_of_day.to(_r2_vec.device)]
            _r_scale = (_r2_per_day / (_r2_per_day.detach() + 1e-12)).cpu()
            _n_common = min(_r_scale.numel(), model_cases_daily.numel())
            if _n_common < _r_scale.numel():
                _r_scale = _r_scale[:_n_common]
        else:
            _r_scale = (r2_mean / (r2_mean.detach() + 1e-12)).cpu()

        _q_scale = (q_mean / (q_mean.detach() + 1e-12)).cpu()
        _rc_scale = (r_comm / (r_comm.detach() + 1e-12)).cpu()
        _mc = model_cases_daily
        if _r_scale.dim() > 0 and _r_scale.numel() > 1:
            _n = min(_mc.numel(), _r_scale.numel())
            _mc, _r_scale = _mc[:_n], _r_scale[:_n]
        pred_cases_adjusted = _mc * _r_scale * _q_scale * _rc_scale
        cases_proxy = _poisson_dev(pred_cases_adjusted, gt_cases_fit)

        _pos_scale = _r_scale * _q_scale * _rc_scale

        pos_dev = None
        pos_diag = None
        if test_data_pos:
            _stages_pos = getattr(transmission_mod, "_tested_stages", None)
            if _stages_pos:
                pos_dev, pos_diag = test_positivity_deviance(
                    None, test_data_pos,
                    stages_by_day=_stages_pos,
                    sensitivity=_anchor_sens, specificity=_anchor_spec,
                    sensitivity_by_stage=_sens_by_stage,
                    prevalence_scale=_pos_scale,
                    test_seeking_bias=_tsb,
                    exposed_var=transmission_mod.EXPOSED_VAR,
                    infected_var=transmission_mod.INFECTED_VAR,
                )
            elif episode == 0:
                raise RuntimeError(
                    "test-positivity anchor requested but NewTransmission "
                    "recorded no tested-agent stages. Check that "
                    "_test_ids_by_day survived runner init and that the test "
                    "days overlap the simulation window. Without this term the "
                    "infection scale is a flat direction in the loss."
                )

        indiv_dev = None
        indiv_n_tests = 0
        if traj_obs_model is not None and test_data is not None:
            _traj = getattr(transmission_mod, "_trajectory", None)
            _ste = getattr(transmission_mod, "_newly_exposed_ste", None)
            if _traj is not None and _ste:
                traj_obs_model.to(_traj.device)
                _ll, indiv_n_tests = traj_obs_model.log_likelihood_from_trajectory(
                    _traj, test_data, newly_exposed_ste=_ste
                )
                if indiv_n_tests > 0:
                    indiv_dev = (-2.0 * _ll).cpu()

        MH_DAMPING = 0.7

        m_fixed = progression_mod.calibrate_M.detach().item()
        h_fixed = progression_mod.calibrate_H.detach().item()

        death_transitions = model_deaths_daily / max(m_fixed, 1e-12)
        hosp_transitions = model_hosp_daily / max(h_fixed, 1e-12)

        mh_solved = {}
        _md = slice(_bd, None) if _bd > 0 else slice(None)
        _mh = slice(_bh, None) if _bh > 0 else slice(None)
        with torch.no_grad():
            for _label, _raw, _T, _obs, _lo, _hi, _fixed in (
                ("M", raw_m, death_transitions[_md], gt_deaths[_md], M_LO, M_HI, m_fixed),
                ("H", raw_h, hosp_transitions[_mh], gt_hosp[_mh] if gt_hosp is not None else None,
                 H_LO, H_HI, h_fixed),
            ):
                if _obs is None:
                    continue
                _denom = float(_T.sum().item())
                if _denom <= 1e-9:
                    continue
                _star = min(max(float(_obs.sum().item()) / _denom, _lo), _hi)
                _new = math.exp((1.0 - MH_DAMPING) * math.log(max(_fixed, 1e-12))
                                + MH_DAMPING * math.log(max(_star, 1e-12)))
                _new = min(max(_new, _lo), _hi)
                _raw.data.fill_(_inv_constrained_exact(_new, _lo, _hi))
                mh_solved[_label] = (_star, _new)

        raw_deaths_val = _poisson_dev(model_deaths_daily[_md], gt_deaths[_md]).item()
        raw_hosp_val = (_poisson_dev(model_hosp_daily[_mh], gt_hosp[_mh]).item()
                        if gt_hosp is not None else 0.0)

        loss = cases_proxy
        if indiv_dev is not None:
            loss = loss + indiv_dev
        if pos_dev is not None:
            loss = loss + pos_dev

        raw_cases_val = _poisson_dev(model_cases_daily, gt_cases_fit).item()
        components = {
            "cases": raw_cases_val,
            "deaths": raw_deaths_val,
            "hosp": raw_hosp_val,
        }
        if pos_dev is not None:
            components["pos"] = float(pos_dev.item())
            components["pos_per_test"] = float(pos_dev.item()) / max(
                pos_diag["n_tests"], 1)
        if indiv_dev is not None:
            components["indiv"] = float(indiv_dev.item())
            components["indiv_per_test"] = float(indiv_dev.item()) / max(indiv_n_tests, 1)

        r2_tensor = transmission_mod.calibrate_R2.squeeze()
        if r2_tensor.dim() > 0 and len(r2_tensor) > 1:
            diff = r2_tensor[1:] - r2_tensor[:-1]
            loss = loss + 0.005 * diff.pow(2).sum()
        loss = loss + 0.01 * torch.relu(-r2_tensor).pow(2).sum()

        if (hasattr(transmission_mod, 'calibrate_spillover_logits')
                and 'calibrate_spillover_logits' not in _frozen_attrs):
            spillover_vals = torch.exp(transmission_mod.calibrate_spillover_logits)
            prior_means = transmission_mod._spillover_prior_means
            prior_stds = transmission_mod._spillover_prior_stds
            mask = (prior_means != 1.0)
            if mask.any():
                log_dev = (torch.log(spillover_vals) - torch.log(prior_means))[mask]
                log_std = (prior_stds[mask] / prior_means[mask].clamp(min=1e-6)
                           ).clamp(min=0.02)
                prior_loss = 0.5 * (log_dev / log_std).pow(2).sum()
                loss = loss + 0.1 * prior_loss

        if pis_active and _pis_proxy["n_detected"] > 0:
            pis_val = _constrained_param(raw_pis, PIS_LO, PIS_HI)
            n_det = float(_pis_proxy["n_detected"])
            n_det_r = float(_pis_proxy["n_still_r_detected"])
            wd = float(_pis_proxy["waning_days"])
            n_ag = float(_pis_proxy["n_agents"])
            sf_fixed = max(float(_pis_proxy["susc_frac_fixed"]), 0.01)

            frac_still_imm = min(wd, 182.0) / 182.0

            n_undet_diff = n_det * (1.0 / pis_val - 1.0)
            n_undet_immune_diff = n_undet_diff * frac_still_imm
            total_immune_diff = n_det_r + n_undet_immune_diff
            susc_frac_diff = (1.0 - total_immune_diff / n_ag).clamp(min=0.01)

            _pis_scale = (susc_frac_diff / sf_fixed)
            pred_cases_adjusted_pis = pred_cases_adjusted * _pis_scale
            pis_cases_proxy = _poisson_dev(pred_cases_adjusted_pis, gt_cases_fit)
            loss = loss - 1.0 * cases_proxy + 1.0 * pis_cases_proxy

            pis_literature = torch.tensor(pis_init)
            pis_prior_std = 0.15
            pis_prior_loss = 0.5 * ((pis_val - pis_literature) / pis_prior_std).pow(2)
            loss = loss + 0.1 * pis_prior_loss

        loss.backward()

        r2_grad = transmission_mod.calibrate_R2.grad
        grad_info = "no_grad"
        if r2_grad is not None:
            grad_norm = r2_grad.norm().item()
            grad_info = f"grad_norm={grad_norm:.4f}"

        _q_grad = getattr(transmission_mod.calibrate_q_layers, "grad", None)
        if _q_grad is not None:
            _qg = _q_grad.detach().squeeze().reshape(-1)
            if _qg.numel() > 1:
                _spread = (_qg.max() - _qg.min()).abs().item()
                _mag = _qg.abs().mean().item()
                _rel = _spread / max(_mag, 1e-12)
                grad_info += f", q_grad_spread={_rel:.3f}"
                _n_frozen = len([k for k in (transferred or {})
                                 if k != "R_community"])
                if _mag == 0.0 and _n_frozen >= _qg.numel():
                    grad_info += " [q frozen: structural transfer, all layers]"
                elif _rel < 1e-6 and episode > 0:
                    grad_info += " [WARN: layer grads identical — NOT identified]"
        if mh_solved:
            grad_info += ", " + ", ".join(
                f"{k}*={star:.5f}→{applied:.5f}" for k, (star, applied) in mh_solved.items()
            )

        for _t, (_mcls, _attr) in zip(cal_tensors, cal_tensor_names):
            _g = _t.grad
            _live = (
                _g is not None
                and bool(torch.isfinite(_g).all())
                and float(_g.abs().sum()) > 0.0
            )
            _grad_live[_attr] = (
                _grad_live.get(_attr, False)
                or gradient_is_from_data(_attr, _live, _frozen_for_audit))

        def _is_live(_tensors):
            for _p in _tensors:
                _g = getattr(_p, "grad", None)
                if (_g is not None and bool(torch.isfinite(_g).all())
                        and float(_g.abs().sum()) > 0.0):
                    return True
            return False

        if pis_active:
            _grad_live["PIS"] = _grad_live.get("PIS", False) or _is_live([raw_pis])
        _grad_live["ascertainment"] = (
            _grad_live.get("ascertainment", False)
            or _is_live(list(obs_model.parameters()))
        )

        for g in optimizer.param_groups:
            graded = [p for p in g["params"] if isinstance(p, torch.Tensor) and p.grad is not None]
            if graded:
                torch.nn.utils.clip_grad_norm_(graded, max_norm=50.0)
        optimizer.step()
        scheduler.step()

        if frozen_transmission:
            restore_transmission_params(
                frozen_transmission,
                level_only_attrs=("calibrate_R2",) if _r2_shape_fitted else ())
        elif anchored_r2_mean is not None:
            with torch.no_grad():
                _q_t = getattr(transmission_mod, "calibrate_q_layers", None)
                if _q_t is not None:
                    _q_mean = float(_q_t.detach().clamp(min=0).mean())
                    if _q_mean > 1e-12:
                        _q_t.mul_(1.0 / _q_mean)

        with torch.no_grad():
            new_r2 = transmission_mod.calibrate_R2.detach().clamp(
                min=r2_week_floor, max=R2_HI)
            m_val_scalar = _constrained_param(raw_m, M_LO, M_HI).item()
            h_val_scalar = _constrained_param(raw_h, H_LO, H_HI).item()
            _asc_bound_str = ""
            if hasattr(obs_model, 'get_iar_timeseries'):
                asc_rate = obs_model.get_iar_timeseries().detach().mean().item()
                _fb = obs_model.frac_days_at_bound()
                _asc_bound_str = f" ({_fb:.0%} AT BOUND)" if _fb > 0.0 else ""
            elif hasattr(obs_model, 'ascertainment'):
                asc_rate = obs_model.ascertainment.detach().clamp(0.05, 1.0).item()
            else:
                asc_rate = 0.30
            r_comm = transmission_mod.calibrate_R_community.detach().item()
            q_layers = transmission_mod.calibrate_q_layers.detach().tolist()
            spillover_logits_val = None
            spillover_vals = None
            if hasattr(transmission_mod, 'calibrate_spillover_logits'):
                spillover_logits_val = transmission_mod.calibrate_spillover_logits.detach().cpu().tolist()
                spillover_vals = torch.exp(transmission_mod.calibrate_spillover_logits).detach().cpu().tolist()
            iso_reduction_val = None
            iso_reduction_logit = None
            for _name, _mod in runner.named_modules():
                if type(_mod).__name__ == "TestingAndIsolation":
                    if hasattr(_mod, 'calibrate_isolation_reduction'):
                        iso_reduction_logit = _mod.calibrate_isolation_reduction.detach().item()
                        iso_reduction_val = float(torch.sigmoid(torch.tensor(iso_reduction_logit)))
                    break
            if hasattr(transmission_mod, 'calibrate_spatial_mixing_logits'):
                spatial_logits = transmission_mod.calibrate_spatial_mixing_logits.detach().squeeze()
                spatial_w = torch.softmax(spatial_logits, dim=0).tolist()
                if hasattr(transmission_mod, 'calibrate_spatial_local_pop_slope'):
                    pop_slope = transmission_mod.calibrate_spatial_local_pop_slope.detach().item()
                else:
                    pop_slope = 0.0
            else:
                spatial_w = None
                pop_slope = 0.0

        loss_val = loss.item() + raw_deaths_val + raw_hosp_val

        if ema_loss is None:
            ema_loss = loss_val
        else:
            ema_loss = ema_alpha * loss_val + (1 - ema_alpha) * ema_loss

        _dd = runner.state["environment"]["daily_deaths"].detach().squeeze()[:n_days]
        _hh = runner.state["environment"]["daily_hosp"].detach().squeeze()[:n_days]
        model_deaths_total = _dd[_md].sum().item()
        model_hosp_total = _hh[_mh].sum().item()
        model_deaths_full = _dd.sum().item()
        model_hosp_full = _hh.sum().item()
        model_inf_total = sum(transmission_mod.tracking["new_infections"][:n_days])

        if ema_loss < best_ema_loss:
            best_ema_loss = ema_loss
            patience_counter = 0
            best_params["loss"] = ema_loss
            best_params["R2"] = new_r2.squeeze().tolist()
            best_params["M"] = m_val_scalar
            best_params["H"] = h_val_scalar
            best_params["ascertainment"] = asc_rate
            best_params["PIS"] = _constrained_param(raw_pis, PIS_LO, PIS_HI).item()
            best_params["R_community"] = r_comm
            best_params["q_layers"] = q_layers
            if spillover_logits_val is not None:
                best_params["spillover_logits"] = spillover_logits_val
                best_params["spillover_values"] = spillover_vals
            if iso_reduction_val is not None:
                best_params["isolation_reduction"] = iso_reduction_val
                best_params["isolation_reduction_logit"] = iso_reduction_logit
            if spatial_w is not None:
                best_params["spatial_mixing"] = {
                    "municipality": spatial_w[0],
                    "region": spatial_w[1],
                    "national": spatial_w[2],
                    "pop_slope": pop_slope,
                }
        else:
            patience_counter += 1

        cur_lr = optimizer.param_groups[0]["lr"]
        comp_str = ", ".join(f"{k}={v:.2f}" for k, v in components.items())
        r2_summary = [f"{v:.2f}" for v in new_r2.squeeze().tolist()[:6]]
        gt_d = gt_deaths[_md].sum().item()
        gt_h = gt_hosp[_mh].sum().item()
        inv_sf = 1.0 / scale_factor if scale_factor > 0 else 1.0
        spatial_str = f"spatial=[{', '.join(f'{w:.2f}' for w in spatial_w)}|slope={pop_slope:.2f}], " if spatial_w else ""
        _pos_str = ""
        if pos_diag is not None and pos_diag["n_tests"] > 0:
            _pos_str = (f"pos={pos_diag['model_positivity']*100:.2f}%/"
                        f"{pos_diag['obs_positivity']*100:.2f}% "
                        f"({pos_diag['positivity_ratio']:.2f}x), ")
            if pos_diag["days_skipped"]:
                _pos_str += (f"[{pos_diag['days_skipped']}d/"
                             f"{pos_diag['tests_skipped']} tests unscored], ")
            if hasattr(obs_model, "frac_days_at_bound"):
                _f_ab = obs_model.frac_days_at_bound()
                if _f_ab > 0.2:
                    _pos_str += (f"[WARN: IAR at bound on {_f_ab*100:.0f}% of days "
                                 f"— cases term now fights the anchor], ")
        _spill_mean = 0.0
        if spillover_vals is not None:
            _flat = [v for row in spillover_vals for v in row]
            _spill_mean = sum(_flat) / len(_flat) if _flat else 0.0
        print(
            f"  P{phase} Ep {episode+1}/{n_episodes}: loss={loss_val:.2f} "
            f"(ema={ema_loss:.2f}) [{comp_str}], "
            f"M={m_val_scalar:.4f}, H={h_val_scalar:.4f}, asc={asc_rate:.2f}"
            f"{_asc_bound_str}, "
            f"PIS={_constrained_param(raw_pis, PIS_LO, PIS_HI).item():.3f}, "
            f"spill={_spill_mean:.2f}, "
            f"R_comm={r_comm:.3f}, {spatial_str}"
            f"deaths={model_deaths_total * inv_sf:.0f}/{gt_d * inv_sf:.0f}, "
            f"hosp={model_hosp_total * inv_sf:.0f}/{gt_h * inv_sf:.0f}, "
            f"(fitted span; full window {model_deaths_full * inv_sf:.0f}/"
            f"{model_hosp_full * inv_sf:.0f}) "
            f"inf={model_inf_total * inv_sf:.0f}, "
            f"{_pos_str}"
            f"R2={r2_summary}, lr={cur_lr:.5f}, {grad_info}",
            flush=True,
        )

        _hist_row = {
            "episode": episode + 1,
            "phase": phase,
            "loss": loss_val,
            "ema_loss": ema_loss,
            "deaths_model": model_deaths_total * inv_sf,
            "deaths_obs": gt_d * inv_sf,
            "hosp_model": model_hosp_total * inv_sf,
            "hosp_obs": gt_h * inv_sf,
            "deaths_model_full_window": model_deaths_full * inv_sf,
            "hosp_model_full_window": model_hosp_full * inv_sf,
            "burn_in_deaths": _bd,
            "burn_in_hosp": _bh,
            "infections_model": model_inf_total * inv_sf,
            "M": m_val_scalar,
            "H": h_val_scalar,
            "ascertainment": asc_rate,
            "R_community": r_comm,
            "lr": cur_lr,
        }
        if pos_diag is not None and pos_diag["n_tests"] > 0:
            _hist_row["pos_model"] = pos_diag["model_positivity"]
            _hist_row["pos_obs"] = pos_diag["obs_positivity"]
            _hist_row["pos_ratio"] = pos_diag["positivity_ratio"]
            _pr_now = float(pos_diag["positivity_ratio"])
            if frozen_transmission and _pr_now > 0:
                if _pos_ratio_first is None:
                    _pos_ratio_first = _pr_now
                else:
                    _rel = abs(_pr_now - _pos_ratio_first) / _pos_ratio_first
                    if _rel > 0.15 and not _pos_flat_warned:
                        _pos_flat_warned = True
                        print(f"  [frozen] ** POSITIVITY IS DRIFTING ({_pr_now:.3f}x "
                              f"vs {_pos_ratio_first:.3f}x at episode 1, "
                              f"{_rel * 100:.0f}% off) WITH TRANSMISSION FROZEN. "
                              f"Something that changes infection is still being "
                              f"fitted — only M, H and ascertainment should be, and "
                              f"none of them touch infection. The anchored level is "
                              f"not being held; do not use this run. Check "
                              f"TRANSMISSION_PARAM_NAMES against the module's actual "
                              f"learnable tensors. **", flush=True)
            _hist_row["pos_n_tests"] = pos_diag["n_tests"]
            _hist_row["pos_days_skipped"] = pos_diag["days_skipped"]
            if hasattr(obs_model, "frac_days_at_bound"):
                _hist_row["iar_frac_at_bound"] = obs_model.frac_days_at_bound()
        for _ck, _cv in components.items():
            _hist_row[f"comp_{_ck}"] = float(_cv)
        history.append(_hist_row)

        _still_moving = []
        if len(history) >= STALL_WINDOW + 1:
            _recent = history[-(STALL_WINDOW + 1):]
            for _pname in ("M", "H", "R_community", "ascertainment"):
                _vals = [float(r[_pname]) for r in _recent if r.get(_pname) is not None]
                if len(_vals) < 2:
                    continue
                _scale = max(max(abs(v) for v in _vals), 1e-12)
                _travel = abs(_vals[-1] - _vals[0]) / _scale
                if _travel > STALL_TOL:
                    _still_moving.append(f"{_pname} {_travel * 100:.1f}%")

        if patience_counter >= patience_limit and episode > n_phase1 + 10:
            if _still_moving:
                if patience_counter % 10 == 0:
                    print(f"  [converge] EMA plateaued {patience_counter} episodes but "
                          f"params still moving over last {STALL_WINDOW}: "
                          f"{', '.join(_still_moving)} — continuing")
            else:
                print(f"\n  Early stopping: EMA loss hasn't improved for "
                      f"{patience_limit} episodes and all monitored params settled "
                      f"(<{STALL_TOL * 100:.0f}% travel over {STALL_WINDOW} episodes; "
                      f"best EMA={best_ema_loss:.4f})")
                break

    if frozen_transmission and _r2_shape_fitted:
        _fb = frozen_transmission.get("level_only_fallbacks", 0)
        _snap_r2v = transmission_snapshot_value(frozen_transmission, "calibrate_R2")
        _fit_r2v = best_params.get("R2")
        if _fb:
            print(f"\n  ** R2 shape: {_fb} episode(s) fell back to the frozen vector, so "
                  f"the weekly shape was NOT fitted on those episodes. **")
        else:
            print("\n  R2 shape: fitted on every episode (no fallback to the frozen "
                  "vector)")
        if _snap_r2v is not None and _fit_r2v:
            _sv = np.asarray(_snap_r2v.detach().cpu(), dtype=float).ravel()
            _fv = np.asarray(_fit_r2v, dtype=float).ravel()
            if _sv.size == _fv.size:
                _n_lo = int((_fv <= _sv / 4.0 * 1.001).sum())
                _n_hi = int((_fv >= _sv * 4.0 * 0.999).sum())
                if _n_lo or _n_hi:
                    print(f"      {_n_lo + _n_hi}/{_fv.size} weeks sit ON the +/-4x band "
                          f"({_n_lo} low, {_n_hi} high): those weeks' values are the "
                          f"bound, not a fit -- report them as such")
                else:
                    print("      no week reached the +/-4x band; the shape is interior")

    if reanchor_after_episodes and _reanchor_ctx is not None:
        _ra_measure, _ra_target, _ra_runs = _reanchor_ctx
        r2_init = _reanchor_base(r2_init, best_params.get("R2"), anchored_r2_mean,
                                 _r2_shape_fitted)
        print(f"\n{'=' * 70}")
        print("  RE-ANCHORING the level with M and H at their converged values")
        print("=" * 70)
        _n_before = _ra_runs["n"]
        _t_ra = time.time()
        try:
            _scale2, _diag2 = _anchor_r2_scale(
                _ra_measure, _ra_target, lo=anchor_r2_lo, hi=anchor_r2_hi,
                max_iters=anchor_r2_iters, tol=anchor_r2_tol)
            _ok2, _bd2 = check_anchor_branch(
                _diag2["evals"], _scale2, _ra_target, measure=_ra_measure)
            _diag2.update(_bd2)
            if not _ok2:
                _diag2["status"] = "wrong_branch"
            r2_final = [float(min(max(v * _scale2, r2_week_floor), R2_HI))
                        for v in r2_init]
            _rf_mean = float(np.mean(r2_final))
            _bp_mean = float(np.mean(best_params.get("R2", r2_init)))
            if abs(_bp_mean - _rf_mean) > 1e-6 * max(_rf_mean, 1e-12):
                print(f"    NOTE: the episode loop had left R2 at mean {_bp_mean:.6f}, "
                      f"but the verified level is {_rf_mean:.6f} "
                      f"({_bp_mean / max(_rf_mean, 1e-12):.2f}x). Saving the VERIFIED "
                      f"vector. A large factor here means the freeze did not hold "
                      f"during the episodes — check that the snapshot is keyed by "
                      f"attribute name against the live runner, not by module "
                      f"reference (runner.init() rebuilds the modules).")
            best_params["R2"] = r2_final
            _lvl_ref_before = anchored_r2_mean
            anchored_r2_mean = reanchored_level_reference(
                _diag2["status"], anchored_r2_mean, _rf_mean)
            best_params["r2_reanchor"] = {
                "status": _diag2["status"],
                "scale": float(_scale2),
                "ratio": _diag2.get("ratio"),
                "n_forward_runs": _ra_runs["n"] - _n_before,
                "level_reference_before": (float(_lvl_ref_before)
                                           if _lvl_ref_before is not None else None),
                "level_reference_after": (float(anchored_r2_mean)
                                          if anchored_r2_mean is not None else None),
            }
            print(f"  Level re-anchored: additional scale x{_scale2:.5f} in "
                  f"{_ra_runs['n'] - _n_before} forward runs, "
                  f"{time.time() - _t_ra:.0f}s ({_diag2['status']})")
            print(f"    positivity ratio now {_diag2.get('ratio', float('nan')):.3f}x "
                  f"-- VERIFIED on a forward run with the final parameter set, not "
                  f"inferred")
            if _diag2["status"] != "converged":
                print(f"    ** the re-anchor did not converge ({_diag2['status']}); the "
                      f"saved level is NOT verified **")
        except Exception as _e:
            print(f"  [WARN] re-anchor failed ({type(_e).__name__}: {_e}); the saved "
                  f"level is the one from before M and H converged, which the cal10 "
                  f"runs showed can be 2.6x off. Treat this checkpoint as unverified.")

    _channel_pressure = None
    try:
        if transmission_mod is not None and getattr(
                transmission_mod, "_layer_pressure", None) is not None:
            _lp = transmission_mod._layer_pressure.detach().cpu().tolist()
            _names = list(config["simulation_metadata"].get(
                "network_layer_names", LAYER_NAMES_DEFAULT))
            _names = _names[:max(len(_lp) - 1, 0)] + ["community(mean-field)"]
            _channel_pressure = {n: float(v) for n, v in zip(_names, _lp)}
    except Exception as _e:
        print(f"  [WARN] could not capture realised channel pressure: {_e}")

    del runner, reg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    config["simulation_metadata"]["calibration"] = _saved_calibration
    config["simulation_metadata"]["record_trajectory"] = _saved_record_traj
    config["substeps"]["0"]["transition"]["new_transmission"]["arguments"]["R2"]["value"] = _saved_r2
    config["substeps"]["1"]["transition"]["seirm_progression"]["arguments"]["M"]["value"] = _saved_m
    config["substeps"]["1"]["transition"]["seirm_progression"]["arguments"]["H"]["value"] = _saved_h

    if old_data is not None:
        torch.save(old_data, interv_path)
    elif os.path.exists(interv_path):
        os.remove(interv_path)

    print(f"\n  Final R2: {[f'{v:.2f}' for v in best_params['R2'][:15]]}")
    print(f"  M={best_params['M']:.4f}, H={best_params['H']:.4f}")
    print(f"  R_community={best_params.get('R_community', 'N/A')}")
    if "q_layers" in best_params:
        print(f"  q_layers={[f'{v:.3f}' for v in best_params['q_layers']]}")
    if "spatial_mixing" in best_params:
        sm = best_params["spatial_mixing"]
        print(f"  spatial_mixing [FIXED PRIOR, not calibrated]: "
              f"muni={sm['municipality']:.3f}, "
              f"region={sm['region']:.3f}, national={sm['national']:.3f}, "
              f"pop_slope={sm['pop_slope']:.3f}")
    if "spillover_values" in best_params:
        from danish_abm.npi import SPILLOVER_NPI_NAMES, SPILLOVER_PRIORS
        spill_vals = best_params["spillover_values"]
        layer_names_print = config["simulation_metadata"].get(
            "network_layer_names", ["family", "household", "neighborhood", "colleague", "classmate"])
        print(f"  Spillover matrix (non-trivial entries):")
        for ni, npi_name in enumerate(SPILLOVER_NPI_NAMES):
            for li, layer_name in enumerate(layer_names_print):
                v = spill_vals[ni][li]
                if abs(v - 1.0) > 0.005:
                    prior = SPILLOVER_PRIORS.get((npi_name, layer_name), (1.0, 0.0))
                    print(f"    {npi_name} → {layer_name}: {v:.3f} (prior={prior[0]:.2f})")
    if "isolation_reduction" in best_params:
        print(f"  isolation_reduction={best_params['isolation_reduction']:.3f} "
              f"(detected agents reduce transmission by {best_params['isolation_reduction']*100:.0f}%)")
    print(f"  Ascertainment (mean IAR): {best_params.get('ascertainment', 0.30):.3f}")

    if hasattr(obs_model, 'get_iar_summary'):
        iar_summary = obs_model.get_iar_summary()
        best_params["iar"] = iar_summary
        print(f"  IAR: mean={iar_summary['mean']:.3f}, "
              f"range=[{iar_summary['min']:.3f}, {iar_summary['max']:.3f}]")

    if traj_obs_model is not None:
        sens = traj_obs_model.sensitivity.detach().item()
        spec = traj_obs_model.specificity.detach().item()
        print(f"  Test sensitivity={sens:.3f}, specificity={spec:.3f} (fixed)")

    best_params["history"] = history
    if r2_anchor_diag is not None:
        best_params["r2_anchor"] = {
            "status": r2_anchor_diag["status"],
            "scale": r2_anchor_diag["scale"],
            "ratio": r2_anchor_diag["ratio"],
            "n_forward_runs": len(r2_anchor_diag["evals"]),
        }
    else:
        best_params["r2_anchor"] = {"status": "not_run"}
    if test_data_pos:
        best_params["level_assumptions"] = {
            "anchor_arm": _acc_note,
            "anchor_test_types": anchor_test_types,
            "sensitivity": float(_anchor_sens),
            "specificity": float(_anchor_spec),
            "test_seeking_bias": float(_tsb),
            "test_seeking_bias_source": _tsb_src,
            "testing_applies_bias": os.environ.get("ABM_TEST_SEEKING_BIAS", "") != "",
            "observed_positivity": float(_obs_pos),
            "fp_floor_share_of_target": float(_fp_share),
        }
    best_params["fit_end_date"] = str(config["simulation_metadata"].get("end_date", ""))
    if _channel_pressure is not None:
        best_params["channel_pressure"] = _channel_pressure

    from danish_abm.identifiability import classify_identifiability

    _ident = {}
    with torch.no_grad():
        for _t, (_mcls, _attr) in zip(cal_tensors, cal_tensor_names):
            _init = _param_init.get(_attr)
            _final = _t.detach().cpu()
            if _init is not None and _init.shape == _final.shape:
                _denom = float(_init.abs().mean().item())
                _moved = float((_final - _init).abs().mean().item()) / max(_denom, 1e-12)
            else:
                _moved = 0.0
            _has_grad = bool(_grad_live.get(_attr, False))
            _ident[_attr] = {
                "method": "gradient" if _has_grad else "fixed",
                "has_gradient": _has_grad,
                "moved_rel": _moved,
                "verdict": classify_identifiability(_attr, _moved, _has_grad),
            }

        for _nm, _lo, _hi, _raw in (("M", M_LO, M_HI, raw_m), ("H", H_LO, H_HI, raw_h)):
            _fin = float(_constrained_param(_raw, _lo, _hi).item())
            _ini = float(_param_init.get(_nm, _fin))
            _moved = abs(_fin - _ini) / max(abs(_ini), 1e-12)
            _at_bound = (_fin <= _lo * 1.001) or (_fin >= _hi * 0.999)
            _ident[_nm] = {
                "method": "analytic MLE",
                "has_gradient": True,
                "moved_rel": _moved,
                "verdict": classify_identifiability(_nm, _moved, True, at_bound=_at_bound),
                "at_bound": _at_bound,
            }

        for _nm, _final in (
            ("PIS", float(_constrained_param(raw_pis, PIS_LO, PIS_HI).item())
                    if pis_active else None),
            ("ascertainment", best_params.get("ascertainment")),
        ):
            if _final is None or _nm not in _param_init:
                continue
            _ini = float(_param_init[_nm])
            _moved = abs(float(_final) - _ini) / max(abs(_ini), 1e-12)
            _hg = bool(_grad_live.get(_nm, False))
            _ident[_nm] = {
                "method": "gradient" if _hg else "fixed",
                "has_gradient": _hg,
                "moved_rel": _moved,
                "verdict": classify_identifiability(_nm, _moved, _hg),
            }
        _is_structural = bool(transfer and transfer.get("kind") == "structural")
        for _layer, _info in (transferred or {}).items():
            _ident[f"q_{_layer}"] = {
                "method": (f"derived (structural) from "
                           f"{os.path.basename(_info['source'])}" if _is_structural
                           else f"transferred from {os.path.basename(_info['source'])}"),
                "has_gradient": False,
                "moved_rel": 0.0,
                "verdict": ("derived (structural)" if _is_structural
                            else "transferred (fixed)"),
                "transfer_value": _info["value"],
                "transfer_scale": _info["scale"],
                "transfer_source": _info["source"],
            }
    best_params["identifiability"] = _ident
    if transferred:
        best_params["transferred_layers"] = transferred

    print("\n  Parameter identifiability (how each value was actually obtained):")
    for _k in sorted(_ident):
        _v = _ident[_k]
        _note = ""
        if _v["verdict"] == "fixed at prior":
            _note = "  <== NOT calibrated; report as a cited assumption"
        elif _v.get("at_bound"):
            _note = "  <== pinned at a bound; widen it or fix at a prior"
        print(f"    {_k:34s} {_v['verdict']:18s} "
              f"({_v['method']}, moved {_v['moved_rel'] * 100:.1f}%){_note}")

    if anchored_r2_mean is not None:
        best_params["anchored_r2_mean"] = float(anchored_r2_mean)

    best_params["iar_source"] = _iar_source
    best_params["iar_source_reason"] = _iar_reason
    best_params["iar_provenance"] = _iar_provenance

    best_params["seasonal"] = meta.get("seasonal", None)
    best_params["importation_rate"] = float(meta.get("daily_importation_rate", 0.0) or 0.0)

    best_params["inert_parameters"] = report_inert_parameters(best_params.get("history"))

    r2_out = torch.tensor(best_params["R2"]).unsqueeze(1)
    return r2_out, best_params


def reset_episode_state(transmission_mod, runner=None):
    """Return every carried-over tensor to its start-of-episode value."""
    transmission_mod.tracking = {
        "R_eff": [], "S": [], "E": [], "I": [], "R": [], "M": [],
        "new_infections": [], "new_infections_by_age": [],
    }
    if getattr(transmission_mod, "_trajectory", None) is not None:
        transmission_mod._trajectory.zero_()
    transmission_mod._newly_exposed_ste = []
    transmission_mod._tested_stages = {}
    transmission_mod._previously_infected = None
    if getattr(transmission_mod, "_layer_pressure", None) is not None:
        try:
            transmission_mod._layer_pressure.zero_()
        except AttributeError:
            transmission_mod._layer_pressure = None
    transmission_mod._strain_manager = None
    transmission_mod._immunity_tracker = None

    if runner is None:
        return
    for _name, _mod in runner.named_modules():
        _cls = type(_mod).__name__
        if _cls == "TestingSubstep" or hasattr(_mod, "_is_detected"):
            _mod._is_detected = None
            _mod._is_isolating = None
            _mod._isolation_end_day = None
        if _cls == "SEIRMProgression" or hasattr(_mod, "_strain_refs_resolved"):
            _mod._strain_refs_resolved = False
            _mod._strain_manager_ref = None
            _mod._immunity_tracker_ref = None
            _mod._strain_config_ref = None
            _mod._vaccine_death_factor = None
            _mod._primed_totals = None
        if _cls == "VaccinationRollout":
            _mod._dose_count = None


def run_scenario(config, n_days, r2_values, npi_schedule=None, label="", extra_meta=None):
    from danish_abm import get_registry, get_runner

    config = copy.deepcopy(config)
    meta = config["simulation_metadata"]
    if extra_meta:
        meta.update(extra_meta)

    config["substeps"]["0"]["transition"]["new_transmission"]["arguments"]["R2"][
        "value"
    ] = r2_values.squeeze().tolist()

    if "_cal_M" in meta:
        config["substeps"]["1"]["transition"]["seirm_progression"]["arguments"]["M"]["value"] = meta.pop("_cal_M")
    if "_cal_H" in meta:
        config["substeps"]["1"]["transition"]["seirm_progression"]["arguments"]["H"]["value"] = meta.pop("_cal_H")

    tx_args = config["substeps"]["0"]["transition"]["new_transmission"]["arguments"]
    if "_cal_q_layers" in meta:
        tx_args["q_layers"]["value"] = meta.pop("_cal_q_layers")
    if "_cal_R_community" in meta:
        tx_args["R_community"]["value"] = meta.pop("_cal_R_community")
    if "_cal_spatial_mixing_logits" in meta:
        tx_args["spatial_mixing_logits"]["value"] = meta.pop("_cal_spatial_mixing_logits")
    if "_cal_spatial_local_pop_slope" in meta:
        tx_args["spatial_local_pop_slope"]["value"] = meta.pop("_cal_spatial_local_pop_slope")
    if "_cal_spillover_logits" in meta:
        tx_args["spillover_logits"]["value"] = meta.pop("_cal_spillover_logits")

    pop_dir = meta["population_dir"]
    from danish_abm.scenario import interv_schedule_path
    interv_path = interv_schedule_path(pop_dir)
    had_existing = os.path.exists(interv_path)
    old_data = torch.load(interv_path, weights_only=False) if had_existing else None

    if npi_schedule is not None:
        tensor = npi_schedule.build_multiplier_tensor()
        npi_active = npi_schedule.build_npi_active_tensor()
        torch.save({"multipliers": tensor, "npi_active": npi_active}, interv_path)
    elif had_existing:
        os.remove(interv_path)

    reg = get_registry()
    runner = get_runner(config, reg)
    runner.init()
    _patch_runner_no_snapshots(runner)

    from danish_abm.substeps.utils import apply_prior_immunity
    _pis_scenario = meta.get("prior_immunity_scale", None)
    _pif_scenario = meta.get("prior_immune_fraction", 0.0)
    if _pis_scenario is not None or _pif_scenario > 0:
        _dc_scenario = meta.get("_data_config", None)
        _n, _wm, _pi = apply_prior_immunity(
            runner,
            data_config=_dc_scenario,
            meta=meta,
            prior_immune_fraction=_pif_scenario,
            prior_immunity_scale=_pis_scenario,
            verbose=True,
        )
        if _wm is not None:
            for _nm, _mod in runner.named_modules():
                if type(_mod).__name__ == "NewTransmission":
                    _mod._previously_infected = _wm
                    break
        print(f"  [{label}] Prior immunity: {_n:,} agents")

    t0 = time.time()
    runner.step(n_days)
    elapsed = time.time() - t0
    print(f"  [{label}] {n_days} steps in {elapsed:.1f}s")

    result = {"label": label, "elapsed": elapsed}
    for name, mod in runner.named_modules():
        cls = type(mod).__name__
        if cls == "NewTransmission":
            result["tracking"] = {k: list(v) for k, v in mod.tracking.items()}
            if mod._strain_manager:
                result["strain_daily"] = {
                    k: list(v) for k, v in mod._strain_manager.daily_by_strain.items()
                }
            if mod._immunity_tracker:
                immunity = mod._immunity_tracker.get_immunity(n_days)
                result["immunity_summary"] = {}
                for i, ag in enumerate(mod._immunity_tracker.antigen_names):
                    levels = immunity[:, i]
                    n_imm = (levels > 0.01).sum().item()
                    mean_l = levels[levels > 0.01].mean().item() if n_imm > 0 else 0
                    result["immunity_summary"][ag] = (n_imm, mean_l)
                result["antigen_names"] = list(mod._immunity_tracker.antigen_names)
        elif cls == "VaccinationRollout":
            result["vaccination"] = list(getattr(mod, "_daily_vaccinated", []))
        elif cls == "SEIRMProgression":
            if hasattr(mod, "tracking") and "deaths_by_age" in mod.tracking:
                result["deaths_by_age"] = mod.tracking["deaths_by_age"]
                result["hosp_by_age"] = mod.tracking.get("hosp_by_age", [])
            if hasattr(mod, "_total_transitioning"):
                result["total_transitioning"] = mod._total_transitioning
            if hasattr(mod, "_total_transitioning_by_age") and mod._total_transitioning_by_age is not None:
                result["transitioning_by_age"] = mod._total_transitioning_by_age.cpu().tolist()
        elif cls == "TestingAndIsolation":
            result["testing"] = {k: list(v) for k, v in mod.tracking.items()}

    result["daily_deaths"] = runner.state["environment"]["daily_deaths"].detach().cpu().numpy().squeeze().copy()
    result["daily_hosp"] = runner.state["environment"]["daily_hosp"].detach().cpu().numpy().squeeze().copy()
    result["daily_infected"] = runner.state["environment"]["daily_infected"].detach().cpu().numpy().squeeze().copy()

    if old_data is not None:
        torch.save(old_data, interv_path)
    elif os.path.exists(interv_path):
        os.remove(interv_path)

    del runner, reg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"  [{label}] GPU after teardown: "
              f"{torch.cuda.memory_allocated() / 1e9:.2f} GB allocated, "
              f"{torch.cuda.memory_reserved() / 1e9:.2f} GB reserved, "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        torch.cuda.reset_peak_memory_stats()
    return result


def reanchored_level_reference(status, anchored_mean, reanchored_mean):
    """Which mean the level check must compare the saved checkpoint against."""
    if status == "converged" and reanchored_mean is not None:
        return float(reanchored_mean)
    return anchored_mean


def save_checkpoint(cal_params, r2, output_dir):
    """Save calibrated parameters to a torch checkpoint."""
    path = os.path.join(output_dir, "calibrated_params.pt")
    anchored = None
    if isinstance(cal_params, dict):
        anchored = cal_params.get("anchored_r2_mean")

    r2_mean = float(torch.as_tensor(r2).detach().float().mean())
    if anchored is not None:
        match = abs(r2_mean - anchored) <= 1e-6 * max(abs(anchored), 1e-12)
        if match:
            print(f"  Level check: checkpoint R2 mean {r2_mean:.6f} == "
                  f"anchored {anchored:.6f}  MATCH")
        else:
            print(f"  Level check: checkpoint R2 mean {r2_mean:.6f} != "
                  f"anchored {anchored:.6f}  MISMATCH ({r2_mean / anchored:.3f}x) "
                  f"— the saved level is NOT the anchored level. Do not run "
                  f"scenarios off this checkpoint until this is explained.")
            _ra = cal_params.get("r2_reanchor") if isinstance(cal_params, dict) else None
            if isinstance(_ra, dict):
                print(f"    the re-anchor ran with status '{_ra.get('status')}' "
                      f"(scale x{_ra.get('scale')}); a status other than 'converged' "
                      f"keeps the pre-re-anchor reference on purpose, because that "
                      f"saved level was never verified on a forward run.")

    torch.save(
        {
            "R2": r2,
            "params": cal_params,
            "anchored_r2_mean": anchored,
            "r2_mean": r2_mean,
        },
        path,
    )
    print(f"  Saved checkpoint: {path}")
    return path


def export_calibration_fit(output_dir, gt, scenarios, cal_params,
                           start_date=None, burn_in=None, baseline_runs=None):
    """Write calibration_fit.csv — calibrated baseline model vs observed SSI."""
    import pandas as pd
    n_days = int(gt["n_days"])
    burn_in = dict(burn_in or {})
    burn_in = {k: max(0, min(int(burn_in.get(k, 0) or 0), n_days))
               for k in ("deaths", "hosp", "cases")}

    def _np(x):
        return np.asarray(x, dtype=float).squeeze()[:n_days]

    s0 = scenarios[0]
    asc = float(cal_params.get("ascertainment", 0.30)) if isinstance(cal_params, dict) else 0.30
    model_inf = _np(s0["tracking"]["new_infections"])
    rows = {
        "day": np.arange(n_days),
        "deaths_model": _np(s0["daily_deaths"]),
        "deaths_obs": gt["daily_deaths"].numpy().squeeze()[:n_days],
        "hosp_model": _np(s0["daily_hosp"]),
        "hosp_obs": gt["daily_hosp"].numpy().squeeze()[:n_days],
        "cases_model_detected": model_inf * asc,
        "cases_obs": gt["daily_cases"].numpy().squeeze()[:n_days],
        "infections_model": model_inf,
    }
    n_ens = 0
    if baseline_runs and len(baseline_runs) > 1:
        for label, key, mul in (("deaths_model", "daily_deaths", 1.0),
                                ("hosp_model", "daily_hosp", 1.0),
                                ("cases_model_detected", None, asc)):
            stack = []
            for r in baseline_runs:
                v = (_np(r["tracking"]["new_infections"]) if key is None
                     else _np(r[key]))
                stack.append(v * mul)
            stack = np.vstack(stack)
            if stack.shape[0] >= 20:
                lo, hi = np.percentile(stack, [2.5, 97.5], axis=0)
            else:
                lo, hi = stack.min(axis=0), stack.max(axis=0)
            rows[f"{label}_lo"], rows[f"{label}_hi"] = lo, hi
        n_ens = len(baseline_runs)

    if start_date:
        rows["date"] = (pd.to_datetime(start_date) +
                        pd.to_timedelta(rows["day"], unit="D")).strftime("%Y-%m-%d")
    _day = np.arange(n_days)
    for _st in ("deaths", "hosp", "cases"):
        rows[f"phase_{_st}"] = np.where(_day < burn_in[_st], "burn-in", "fitted")
    path = os.path.join(output_dir, "calibration_fit.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  Wrote {path} ({n_days} days, burn-in deaths {burn_in['deaths']} d / "
          f"admissions {burn_in['hosp']} d"
          + (f", band over {n_ens} runs)" if n_ens else ", NO band: single run)"))

    try:
        _np_params = 0
        if isinstance(cal_params, dict):
            _r2 = cal_params.get("R2")
            _np_params = (len(_r2) if hasattr(_r2, "__len__") else 1)
            _np_params += sum(1 for _k in ("M", "H", "ascertainment", "PIS")
                              if cal_params.get(_k) is not None)
        gof = compute_model_fit_metrics(rows, _np_params, burn_in=burn_in)
        gof_path = os.path.join(output_dir, "calibration_gof.json")
        with open(gof_path, "w") as fh:
            json.dump(gof, fh, indent=2)
        print(f"  Wrote {gof_path}")
        for _s, _m in gof["by_stream"].items():
            print(f"    {_s:18s} model/obs {_m['ratio_model_obs']:.3f}  "
                  f"r={_m['pearson_r']:+.3f}  peak error "
                  f"{_m['peak_day_error']:+d}d  dev/df {_m['deviance_per_df']:.1f}")
    except Exception as e:
        print(f"  [WARN] calibration_gof.json failed ({type(e).__name__}: {e})")
    return path


def compute_model_fit_metrics(rows, n_params, burn_in=None):
    """Goodness-of-fit per observed stream, from the same series written to
    calibration_fit.csv."""
    def _dev(pred, obs):
        p = np.maximum(np.asarray(pred, dtype=float), 0.1)
        o = np.maximum(np.asarray(obs, dtype=float), 0.0)
        return float((2.0 * (o * np.log((o + 0.1) / p) - (o - p))).sum())

    def _stream(pred, obs):
        p = np.asarray(pred, dtype=float)
        o = np.asarray(obs, dtype=float)
        n = len(o)
        dev = _dev(p, o)
        sd_p, sd_o = p.std(), o.std()
        r = (float(np.corrcoef(p, o)[0, 1]) if sd_p > 0 and sd_o > 0 else None)
        return {
            "n_days": n,
            "total_model": float(p.sum()),
            "total_obs": float(o.sum()),
            "ratio_model_obs": (float(p.sum() / o.sum()) if o.sum() > 0 else None),
            "poisson_deviance": dev,
            "deviance_per_day": (dev / max(n, 1)),
            "deviance_per_df": (dev / max(n - n_params, 1)),
            "rmse": float(np.sqrt(((p - o) ** 2).mean())),
            "mae": float(np.abs(p - o).mean()),
            "pearson_r": r,
            "peak_day_model": int(np.argmax(p)) if n else None,
            "peak_day_obs": int(np.argmax(o)) if n else None,
            "peak_day_error": (int(np.argmax(p)) - int(np.argmax(o))) if n else None,
        }

    _b = {k: max(0, int((burn_in or {}).get(k, 0) or 0)) for k in ("deaths", "hosp", "cases")}
    streams = {
        "deaths": _stream(rows["deaths_model"][_b["deaths"]:], rows["deaths_obs"][_b["deaths"]:]),
        "hospitalisations": _stream(rows["hosp_model"][_b["hosp"]:], rows["hosp_obs"][_b["hosp"]:]),
        "cases": _stream(rows["cases_model_detected"][_b["cases"]:],
                         rows["cases_obs"][_b["cases"]:]),
    }
    for _k, _sk in (("deaths", "deaths"), ("hospitalisations", "hosp"), ("cases", "cases")):
        streams[_k]["burn_in_days_excluded"] = _b[_sk]
        for _f in ("peak_day_model", "peak_day_obs"):
            if streams[_k].get(_f) is not None:
                streams[_k][_f] += _b[_sk]
    total_dev = sum(s["poisson_deviance"] for s in streams.values())
    return {
        "by_stream": streams,
        "total_poisson_deviance": total_dev,
        "n_effective_params": int(n_params),
        "dic_approx": total_dev + 2.0 * n_params,
        "note": "Poisson deviance is the calibration objective, so it is comparable "
                "across runs of the same wave but not across waves (it scales with "
                "case counts). ratio_model_obs is the headline fit number.",
    }


def export_channel_shares(output_dir, cal_params, transfer=None):
    """Write channel_shares.csv — realised transmission share per channel, against the
    structurally derived target."""
    import pandas as pd
    cp = (cal_params or {}).get("channel_pressure")
    if not cp:
        print("  [skip] no realised channel pressure recorded "
              "(older checkpoint, or --episodes 0)")
        return None

    targets = {}
    if transfer:
        targets = dict(transfer.get("predicted_window_shares") or {})

    total = sum(cp.values())
    rows = []
    for name, val in cp.items():
        share = (val / total) if total > 0 else 0.0
        tgt = targets.get(name)
        rows.append({
            "channel": name,
            "realised_pressure": val,
            "realised_share": share,
            "target_window_share": tgt,
            "difference": (share - tgt) if tgt is not None else None,
            "ratio": (share / tgt) if tgt else None,
        })
    path = os.path.join(output_dir, "channel_shares.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  Wrote {path}")
    for r in rows:
        tgt_s = (f"target {r['target_window_share']:.3f}  "
                 f"ratio {r['ratio']:.2f}" if r["ratio"] else "target n/a")
        print(f"    {r['channel']:24s} realised {r['realised_share']:.3f}   {tgt_s}")
    if any(r["realised_share"] < 0.005 for r in rows):
        _dead = [r["channel"] for r in rows if r["realised_share"] < 0.005]
        print(f"  [!] channels carrying <0.5% of transmission: {', '.join(_dead)}. "
              f"A counterfactual that closes one of these cannot move anything — "
              f"check the channel is wired and its q is not orders out.")

    _GATE_LO, _GATE_HI = 0.40, 2.50
    _bad = [r for r in rows
            if r["channel"] != "community(mean-field)" and r["ratio"] is not None
            and not (_GATE_LO <= r["ratio"] <= _GATE_HI)]

    def _severity(r):
        """How far off target, as a factor >= 1. A dead channel is infinitely off."""
        return float("inf") if r["ratio"] <= 0 else max(r["ratio"], 1.0 / r["ratio"])

    if _bad:
        _worst = max(_severity(r) for r in _bad)
        _worst_s = ("a DEAD channel" if _worst == float("inf")
                    else f"{_worst:.2f}x")
        print(f"\n  [!!] {len(_bad)} channel(s) beyond what displacement plausibly "
              f"explains ({_GATE_LO:g}x-{_GATE_HI:g}x), worst {_worst_s}:")
        for r in sorted(_bad, key=lambda r: -_severity(r)):
            print(f"       {r['channel']:22s} realised {r['realised_share']:.3f} "
                  f"vs target {r['target_window_share']:.3f}  ({r['ratio']:.2f}x)"
                  + ("   ** DEAD: contributed nothing. A multiplier of exactly zero "
                     "or an empty edge set, not a weight — rebalancing cannot fix it, "
                     "and no counterfactual on this channel can move anything. **"
                     if r["ratio"] <= 0 else ""))
        print("       The attribution claim is that the SPLIT is externally pinned "
              "by genomic shares rather than fitted. At these ratios it is not "
              "pinned, and every displacement number from this run inherits the "
              "error. Re-balance and re-fit:")
        print("         python calibrate.py --data <config>/data_config.yaml \\\n"
              "           --structural-q <derived_q>.json --balance-channels "
              "<derived_q>.perlayer.json \\\n"
              "           --episodes 1 --device cuda   # 0 is refused: the probes "
              "run inside calibrate()")
        print("       Then calibrate against the .balanced.json. If a layer will "
              "not come onto target, it is a wiring fault (no edges, layer absent "
              "from transmission_layers), not a weight.")

    _MF = "community(mean-field)"
    _mf = next((r for r in rows if r["channel"] == _MF), None)
    if _mf is not None and _mf["target_window_share"]:
        _net_real = sum(r["realised_share"] for r in rows if r["channel"] != _MF)
        _net_tgt = sum(r["target_window_share"] or 0.0
                       for r in rows if r["channel"] != _MF)
        if _net_tgt > 0 and _mf["target_window_share"] > 0:
            _skew = ((_net_real / _net_tgt)
                     / (_mf["realised_share"] / _mf["target_window_share"]))
            print(f"    {'network / mean-field skew':24s} {_skew:.2f}x   "
                  f"(network {_net_real:.3f} vs target {_net_tgt:.3f}; "
                  f"mean-field {_mf['realised_share']:.3f} vs "
                  f"{_mf['target_window_share']:.3f})")
            _out = None
            if _skew < 0.7 or _skew > 1.4:
                for _r in rows:
                    if _r["channel"] == _MF or not _r["target_window_share"]:
                        continue
                    _nr = _net_real - _r["realised_share"]
                    _nt = _net_tgt - (_r["target_window_share"] or 0.0)
                    if _nt <= 0:
                        continue
                    _s2 = ((_nr / _nt)
                           / (_mf["realised_share"] / _mf["target_window_share"]))
                    if 0.7 <= _s2 <= 1.4:
                        _out = (_r["channel"], _r["ratio"], _s2)
                        break
            if _out is not None:
                print(f"      the aggregate is ONE channel: {_out[0]} at "
                      f"{_out[1]:.2f}x its window target. Without it the skew is "
                      f"{_out[2]:.2f}x, inside tolerance, and every other channel "
                      f"is on the mean field's scale. That is displacement between "
                      f"settings — the result being measured — not a wiring fault. "
                      f"Read it in channel_shares.csv.")
            elif _skew < 0.7 or _skew > 1.4:
                print(f"  [!] the network and mean-field channels are on DIFFERENT "
                      f"effective scales ({_skew:.2f}x), and no single channel "
                      f"accounts for it. The structural derivation puts them on one "
                      f"scale, so no amount of displacement produces this — it means "
                      f"a transmission multiplier is applied to one channel and not "
                      f"the other. Every channel-share and displacement result from "
                      f"this run is biased. Check that weekly R2 reaches BOTH _lam() "
                      f"and _community_lambda().")
    return path


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    from danish_abm.substeps.utils import install_resilient_stdio
    install_resilient_stdio()

    print("=" * 70)
    print("  DANISH ABM — CALIBRATION + COUNTERFACTUALS")
    print("=" * 70)
    print(f"  Command: {' '.join(sys.argv)}")

    from danish_abm.data_config import DataConfig

    dc = DataConfig.from_yaml(args.data)
    if dc.fit_end_date:
        if dc.fit_end_date < dc.end_date:
            raise SystemExit(f"fit_end_date {dc.fit_end_date} is before end_date {dc.end_date}")
        print(f"  [fit window] end_date {dc.end_date} -> fit_end_date {dc.fit_end_date}")
        if dc.individual_test_csv and str(dc.individual_test_csv).endswith(".parquet"):
            import pandas as _pd
            import pyarrow.parquet as _pq
            _cols = _pq.read_schema(dc.individual_test_csv).names
            _dcol = "test_date" if "test_date" in _cols else "date"
            _tmax = _pd.read_parquet(dc.individual_test_csv, columns=[_dcol])[_dcol].max()
            if _pd.Timestamp(_tmax) < _pd.Timestamp(dc.fit_end_date) and not os.environ.get("ABM_ALLOW_SHORT_TESTS"):
                raise SystemExit(f"test events end {_pd.Timestamp(_tmax).date()}, before fit_end_date "
                                 f"{dc.fit_end_date}: re-extract the register tests or shorten the fit")
            print(f"  [fit window] test events run to {_pd.Timestamp(_tmax).date()}")
        dc.trial_end_date = dc.end_date
        dc.end_date = dc.fit_end_date
    print(f"\n{dc}\n")

    gt = dc.load_ground_truth()
    n_days = gt["n_days"]
    print(f"Ground truth: {n_days} days")
    print(f"  Scaled cases:  {gt['daily_cases'].sum():.0f} total")
    print(f"  Scaled deaths: {gt['daily_deaths'].sum():.0f} total")
    print(f"  Scaled hosp:   {gt['daily_hosp'].sum():.0f} total")
    print(f"  scale_factor:  {dc.scale_factor:.6f}")
    print(f"  num_agents:    {dc.num_agents:,}")
    print(f"  real_pop:      {dc.real_population:,}")
    _ir = (args.importation_rate if args.importation_rate is not None
           else (float(dc.importation_per_day) / float(dc.real_population)
                 if getattr(dc, "importation_per_day", None) is not None else 0.00005))
    print(f"  import_rate:   {_ir} → ~{int(_ir * dc.num_agents)}/day × {n_days}d = ~{int(_ir * dc.num_agents * n_days):,} expected")

    _agents_path = dc.population_dir / "agents.parquet"
    if _agents_path.exists():
        import pandas as _pd
        _adf = _pd.read_parquet(_agents_path)
        print(f"\n  agents.parquet: {len(_adf):,} rows, {_adf.shape[1]} cols")
        print(f"  columns: {list(_adf.columns)}")
        print(f"  file: {_agents_path}")

        if "age" in _adf.columns:
            _age_labels = {0: "U19", 1: "20-29", 2: "30-39", 3: "40-49", 4: "50-64", 5: "65+"}
            _age_vc = _adf["age"].value_counts().sort_index()
            _age_str = ", ".join(f"{_age_labels.get(k, k)}:{v:,}({v/len(_adf)*100:.1f}%)" for k, v in _age_vc.items())
            print(f"  Age groups: {_age_str}")

        if "sex" in _adf.columns:
            _sex_vc = _adf["sex"].value_counts().sort_index()
            _sex_labels = {0: "F", 1: "M"}
            _sex_str = ", ".join(f"{_sex_labels.get(k, k)}:{v:,}({v/len(_adf)*100:.1f}%)" for k, v in _sex_vc.items())
            print(f"  Sex: {_sex_str}")

        if "municipality" in _adf.columns:
            _n_muni = _adf["municipality"].nunique()
            _muni_sizes = _adf["municipality"].value_counts()
            print(f"  Municipalities: {_n_muni} unique, "
                  f"pop range: {_muni_sizes.min():,}-{_muni_sizes.max():,}, "
                  f"median: {int(_muni_sizes.median()):,}")
            _top5 = _muni_sizes.head(5)
            _top_str = ", ".join(f"{k}:{v:,}" for k, v in _top5.items())
            print(f"  Top 5 munis: {_top_str}")

        if "income_level" in _adf.columns:
            _inc_vc = _adf["income_level"].value_counts().sort_index()
            _inc_labels = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}
            _inc_str = ", ".join(f"{_inc_labels.get(k, k)}:{v:,}({v/len(_adf)*100:.1f}%)" for k, v in _inc_vc.items())
            print(f"  Income: {_inc_str}")

        if "education_level" in _adf.columns:
            _edu_vc = _adf["education_level"].value_counts().sort_index()
            _edu_str = ", ".join(f"L{k}:{v:,}({v/len(_adf)*100:.1f}%)" for k, v in _edu_vc.items())
            print(f"  Education: {_edu_str}")

        if "charlson_comorbidity_index" in _adf.columns:
            _cci = _adf["charlson_comorbidity_index"]
            _cci_any = (_cci > 0).sum()
            print(f"  Charlson: {_cci_any:,}/{len(_adf):,} ({_cci_any/len(_adf)*100:.1f}%) with CCI>0, "
                  f"mean={_cci.mean():.2f}, max={_cci.max()}")

        del _adf
    else:
        print(f"\n  agents.parquet not found at {_agents_path}")

    _net_dir = dc.population_dir / "networks"
    if _net_dir.exists():
        import pandas as _pd
        _layer_names = ["family", "household", "neighborhood", "colleague", "classmate"]
        _total_edges = 0
        _net_lines = []
        for _ln in _layer_names:
            for _ext in (".parquet", ".pq", ".csv"):
                _nf = _net_dir / f"{_ln}{_ext}"
                if _nf.exists():
                    if _ext in (".parquet", ".pq"):
                        _ndf = _pd.read_parquet(_nf)
                    else:
                        _ndf = _pd.read_csv(_nf)
                    _ne = len(_ndf)
                    _total_edges += _ne
                    _net_lines.append(f"{_ln}: {_ne:,} edges ({_nf.stat().st_size/1024/1024:.1f}MB)")
                    del _ndf
                    break
        if _net_lines:
            print(f"\n  Networks ({_total_edges:,} total edges):")
            for _nl in _net_lines:
                print(f"    {_nl}")
            if dc.num_agents > 0:
                print(f"  Avg degree: {_total_edges / dc.num_agents:.1f} contacts/agent")

    _ds_path = dc.population_dir / "disease_stages.csv"
    if _ds_path.exists():
        import numpy as _np
        _ds = _np.loadtxt(_ds_path, dtype=int)
        _ds_flat = _ds.flatten()
        _nonzero = (_ds_flat != 0).sum()
        print(f"\n  disease_stages.csv: {len(_ds_flat):,} entries, "
              f"{_nonzero:,} non-zero ({_nonzero/max(len(_ds_flat),1)*100:.1f}%)")
        if _nonzero > 0:
            _vc = dict(zip(*_np.unique(_ds_flat, return_counts=True)))
            print(f"  stage counts: {_vc}")
    else:
        print(f"\n  disease_stages.csv not found at {_ds_path}")
    print()

    dc_full = dc
    if args.sample_frac is not None and args.sample_frac < 1.0:
        print(f"\nCreating {args.sample_frac*100:.0f}% stratified sample for calibration...")
        dc = dc.create_sample(args.sample_frac)
        gt = dc.load_ground_truth()
        n_days = gt["n_days"]
        print(f"  Sample scale factor: {dc.scale_factor:.6f}")
        print(f"  Rescaled GT: cases={gt['daily_cases'].sum():.0f}, "
              f"deaths={gt['daily_deaths'].sum():.0f}, hosp={gt['daily_hosp'].sum():.0f}")

    generate_derived_population_files(dc)

    config, dc = build_config(dc, args)

    print(f"  Config resolved: citizens.number={config['state']['agents']['citizens']['number']:,}, "
          f"disease_stage_file={config['simulation_metadata']['disease_stage_file']}")
    npi_schedule = build_npi_schedule_for_dates(dc.start_date, dc.end_date,
                                                profile=getattr(dc, "npi_profile", None))

    test_data = None
    municipality_gt = None
    agents_file = dc.population_dir / "agents.parquet"

    if dc.has_individual_test_data:
        from danish_abm.registry_data import load_individual_test_data
        print(f"Loading individual test data: {dc.individual_test_csv}")
        actual_n_agents = config["simulation_metadata"]["num_agents"]
        agents_file = dc.population_dir / "agents.parquet"
        if args.structural_q and args.episodes != 0:
            parse_structural_q_spec(
                args.structural_q, args.transfer_scale, config,
                args.transfer_layers,
                require_balance=not (args.balance_channels or args.provisional_anchor))

        test_data = load_individual_test_data(
            dc.individual_test_csv, dc.start_date, n_days, actual_n_agents,
            agents_file=agents_file if agents_file.exists() else None,
        )

    if dc.has_individual_vaccination_data and dc.individual_vaccination_csv:
        from danish_abm.registry_data import build_vaccination_schedule_from_csv
        sched_path = os.path.join(
            config["simulation_metadata"]["population_dir"], "vaccination_schedule.pt"
        )
        print(f"Building vaccination schedule from: {dc.individual_vaccination_csv}")
        build_vaccination_schedule_from_csv(
            dc.individual_vaccination_csv, sched_path,
            dc.start_date, n_days, dc.num_agents,
            agents_file=agents_file if agents_file.exists() else None,
        )
        config["simulation_metadata"]["vaccination_schedule_path"] = sched_path
        config["simulation_metadata"]["vaccination_strategy"] = "registry"

    if dc.has_municipality_data:
        from danish_abm.registry_data import load_municipality_ground_truth
        print(f"Loading municipality GT: {dc.municipality_cases_csv}")
        municipality_gt = load_municipality_ground_truth(
            dc.municipality_cases_csv, dc.start_date, n_days, dc.scale_factor
        )

    t_start_all = time.time()
    _transfer = None
    if (args.preflight or args.balance_channels) and args.episodes == 0:
        raise SystemExit(
            "--preflight with --episodes 0 does nothing: --episodes 0 loads an "
            "existing checkpoint and never enters calibrate(), which is where the "
            "probes run. Use --episodes 1 (preflight exits before the loop).")
    if args.episodes == 0:
        ckpt_path = os.path.join(args.output_dir, "calibrated_params.pt")
        print(f"Loading existing checkpoint (--episodes 0): {ckpt_path}")
        _ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
        cal_params = _ckpt["params"]
        r2_cal = _ckpt["R2"]
    else:
        if args.structural_q and args.transfer_from:
            raise SystemExit(
                "--structural-q and --transfer-from are mutually exclusive: both set "
                "and freeze q_layers, so using them together would silently let one "
                "win. Pick the provenance you intend to report.")
        if args.structural_q:
            _transfer = parse_structural_q_spec(
                args.structural_q, args.transfer_scale, config, args.transfer_layers,
                require_balance=not (args.balance_channels or args.provisional_anchor))
            print(f"\nDeriving layer weights {_transfer['layers']} from network "
                  f"structure + published setting shares ({args.structural_q})"
                  + (f" (scaled x{args.transfer_scale:g})"
                     if args.transfer_scale != 1.0 else ""))
            for _l in _transfer["layers"]:
                _lo, _hi = _transfer["bounds"].get(_l, (None, None))
                _b = (f"  [{_lo:.4f}, {_hi:.4f}]"
                      if _lo is not None and _hi is not None else "")
                print(f"    {_l:14s} {_transfer['values'][_l]:.4f}{_b}")
        else:
            _transfer = parse_transfer_spec(
                args.transfer_layers, args.transfer_from, args.transfer_scale, config)
            if _transfer:
                print(f"\nTransferring layer weights {_transfer['layers']} from "
                      f"{args.transfer_from}"
                      + (f" (scaled x{args.transfer_scale:g})"
                         if args.transfer_scale != 1.0 else ""))
        print("Calibrating...")
        r2_cal, cal_params = calibrate(
            gt, config, npi_schedule, args.episodes, args.lr,
            test_data=test_data, municipality_gt=municipality_gt,
            data_config=dc, transfer=_transfer,
            anchor_r2=not args.no_anchor_r2,
            anchor_r2_iters=args.anchor_r2_iters,
            anchor_r2_tol=args.anchor_r2_tol,
            anchor_r2_lo=args.anchor_r2_lo,
            anchor_r2_hi=args.anchor_r2_hi,
            preflight=args.preflight,
            balance_channels=args.balance_channels,
            balance_iters=args.balance_iters,
            balance_tol=args.balance_tol,
            balance_damping=args.balance_damping,
            balance_r2_scale=args.balance_r2_scale,
            balance_level_runs=args.balance_level_runs,
            balance_ref_checkpoint=os.path.join(args.output_dir,
                                                "calibrated_params.pt"),
            anchor_test_types=args.anchor_test_types,
            antigen_sensitivity=args.antigen_sensitivity,
            test_seeking_bias=args.test_seeking_bias,
            test_specificity=args.test_specificity,
            freeze_transmission=not args.no_freeze_transmission,
            reanchor_after_episodes=not args.no_reanchor,
            iar_source=args.iar_source,
        )
        if args.balance_channels:
            sys.exit(0 if (cal_params or {}).get("converged") else 1)
        if args.preflight:
            _pf_ok = bool((cal_params or {}).get("preflight_ok"))
            if not (cal_params or {}).get("preflight_probes"):
                print("\n  PREFLIGHT COULD NOT RUN: no individual test data, so "
                      "there is no positivity target to probe against and the "
                      "infection level would be unconstrained anyway. Check "
                      "--data points at the wave's data_config.yaml.")
                _pf_ok = False
            sys.exit(0 if _pf_ok else 1)
        save_checkpoint(cal_params, r2_cal, args.output_dir)

    _hist = cal_params.get("history") if isinstance(cal_params, dict) else None
    if _hist:
        import pandas as _pd
        _hist_path = os.path.join(args.output_dir, "calibration_history.csv")
        _pd.DataFrame(_hist).to_csv(_hist_path, index=False)
        print(f"  Wrote {_hist_path} ({len(_hist)} episodes)")

    if isinstance(cal_params, dict):
        _print_calibrated_params(cal_params)
        _print_fitted_level(cal_params, dc.real_population)
    try:
        export_channel_shares(args.output_dir, cal_params, _transfer)
    except Exception as e:
        print(f"  [WARN] channel_shares.csv export failed ({type(e).__name__}: {e})")

    if isinstance(cal_params, dict):
        import pandas as _pd
        import numpy as _np
        _prows = []
        for _k in ["M", "H", "ascertainment", "PIS", "R_community",
                   "isolation_reduction", "loss"]:
            _v = cal_params.get(_k)
            if isinstance(_v, (int, float)):
                _prows.append({"parameter": _k, "value": _v})
        if "R2" in cal_params:
            _r2 = _np.asarray(cal_params["R2"], dtype=float).ravel()
            _prows += [{"parameter": "R2_mean", "value": float(_r2.mean())},
                       {"parameter": "R2_min", "value": float(_r2.min())},
                       {"parameter": "R2_max", "value": float(_r2.max())}]
        if isinstance(cal_params.get("spatial_mixing"), dict):
            for _kk, _vv in cal_params["spatial_mixing"].items():
                if isinstance(_vv, (int, float)):
                    _prows.append({"parameter": f"spatial_{_kk}", "value": _vv})
        if "q_layers" in cal_params:
            _ql = _np.asarray(cal_params["q_layers"], dtype=float).ravel()
            _lnames = config["simulation_metadata"].get(
                "network_layer_names",
                ["family", "household", "neighborhood", "colleague", "classmate"])
            for _i, _qv in enumerate(_ql):
                _nm = _lnames[_i] if _i < len(_lnames) else f"layer{_i}"
                _prows.append({"parameter": f"q_{_nm}", "value": float(_qv)})

        _ident = cal_params.get("identifiability") or {}
        _alias = {
            "M": "M", "H": "H",
            "ascertainment": "ascertainment",
            "PIS": "PIS",
            "R_community": "calibrate_R_community",
            "isolation_reduction": "calibrate_isolation_reduction",
            "R2_mean": "calibrate_R2", "R2_min": "calibrate_R2", "R2_max": "calibrate_R2",
        }
        for _r in _prows:
            _p = _r["parameter"]
            if _p.startswith("q_") and _p in _ident:
                _key = _p
            elif _p.startswith("q_"):
                _key = "calibrate_q_layers"
            elif _p == "spatial_pop_slope":
                _key = "calibrate_spatial_local_pop_slope"
            elif _p.startswith("spatial_"):
                _key = "calibrate_spatial_mixing_logits"
            else:
                _key = _alias.get(_p, _p)
            _info = _ident.get(_key) or _ident.get(_p)
            if _info:
                _r["verdict"] = _info["verdict"]
                _r["method"] = _info["method"]
                _r["moved_pct"] = round(100.0 * float(_info["moved_rel"]), 3)
            elif _p == "loss":
                _r["verdict"] = "n/a"
                _r["method"] = "objective"
                _r["moved_pct"] = ""
            else:
                _r["verdict"] = "UNKNOWN — provenance not tracked"
                _r["method"] = "unknown"
                _r["moved_pct"] = ""

        if _prows:
            _pp = os.path.join(args.output_dir, "calibrated_params_table.csv")
            _pd.DataFrame(_prows).to_csv(_pp, index=False)
            print(f"  Wrote {_pp} ({len(_prows)} parameters)")
            _fixed = [r["parameter"] for r in _prows
                      if r.get("verdict") == "fixed at prior"]
            if _fixed:
                print(f"  [!] NOT calibrated (report as cited assumptions, not "
                      f"estimates): {', '.join(_fixed)}")
            _weak = [r["parameter"] for r in _prows
                     if r.get("verdict") == "weakly identified"]
            if _weak:
                print(f"  [!] Weakly identified (report with a CI from "
                      f"run_identifiability.py profile): {', '.join(_weak)}")
    print()

    n_runs = args.n_runs
    print(f"Running scenarios ({'ensemble ×' + str(n_runs) if n_runs > 1 else 'single run'})...")
    cal_meta = {"_data_config": dc}
    if "M" in cal_params:
        cal_meta["_cal_M"] = cal_params["M"]
    if "H" in cal_params:
        cal_meta["_cal_H"] = cal_params["H"]
    if "q_layers" in cal_params:
        cal_meta["_cal_q_layers"] = cal_params["q_layers"]
    if "R_community" in cal_params:
        cal_meta["_cal_R_community"] = cal_params["R_community"]
    if "spillover_logits" in cal_params:
        cal_meta["_cal_spillover_logits"] = cal_params["spillover_logits"]
    if "PIS" in cal_params:
        cal_meta["prior_immunity_scale"] = cal_params["PIS"]
    if "spatial_mixing" in cal_params:
        sm = cal_params["spatial_mixing"]
        w_muni = max(sm["municipality"], 1e-6)
        w_reg = max(sm["region"], 1e-6)
        w_nat = max(sm["national"], 1e-6)
        cal_meta["_cal_spatial_mixing_logits"] = [
            math.log(w_muni), math.log(w_reg), math.log(w_nat)
        ]
        cal_meta["_cal_spatial_local_pop_slope"] = sm.get("pop_slope", 0.3)

    def _run(npi_schedule, label, extra_meta=None):
        meta = {**cal_meta, **(extra_meta or {})}
        if n_runs > 1:
            results = []
            for i in range(n_runs):
                print(f"    {label} run {i+1}/{n_runs}...", end=" ", flush=True)
                r = run_scenario(config, n_days, r2_cal, npi_schedule=npi_schedule,
                                 label=label, extra_meta=meta)
                results.append(r)
                inf = sum(r["tracking"]["new_infections"][:n_days])
                print(f"({inf:,.0f} inf)", flush=True)
            return results
        else:
            return [run_scenario(config, n_days, r2_cal, npi_schedule=npi_schedule,
                                  label=label, extra_meta=meta)]

    if args.calibrate_only:
        print("\n  --calibrate-only: the fit and everything derived from it alone "
              "is written. Skipping the counterfactual scenarios.")
        print(f"  Run them against {os.path.join(args.output_dir, 'calibrated_params.pt')}")
        sys.exit(0)

    results_baseline = _run(npi_schedule, "Baseline (calibrated)")
    results_no_npi = _run(None, "No NPIs")
    try:
        _n_ag_early = int(config["simulation_metadata"]["num_agents"])
        _bl_inf = sum(results_baseline[0]["tracking"]["new_infections"][:n_days])
        _nn_inf = sum(results_no_npi[0]["tracking"]["new_infections"][:n_days])
        _ar = _bl_inf / max(_n_ag_early, 1)
        _npi_eff = 1.0 - _bl_inf / max(_nn_inf, 1)
        print("\n  Early pass check (full health check follows the scenarios):")
        print(f"    Attack rate:              {_ar * 100:.1f}%  "
              f"[{'OK' if _ar <= 0.40 else 'SATURATED'}]")
        print(f"    NPI effect on infections: {_npi_eff * 100:.1f}%  "
              f"[{'OK' if _npi_eff >= 0.05 else 'NO HEADROOM'}]", flush=True)
    except Exception as e:
        print(f"  [WARN] early pass check failed ({type(e).__name__}: {e})")
    results_no_vax = _run(npi_schedule, "No vaccination",
                          extra_meta={"vaccination_enabled": False})

    from danish_abm.npi import NPISchedule
    delay_days = 60
    baseline_tensor = npi_schedule.build_multiplier_tensor()
    baseline_active = npi_schedule.build_npi_active_tensor()

    mean_start = baseline_tensor[0].mean().item()
    mean_end = baseline_tensor[-1].mean().item()
    all_scenario_runs = {
        "Baseline (calibrated)": results_baseline,
        "No NPIs": results_no_npi,
        "No vaccination": results_no_vax,
    }

    if mean_start > mean_end + 0.05:
        print(f"  Skipping delayed reopening: wave starts relaxed (NPI mult "
              f"{mean_start:.2f}) and tightens ({mean_end:.2f})")
    else:
        delayed = NPISchedule(n_days=n_days)
        shifted = torch.zeros_like(baseline_tensor)
        shifted[:delay_days] = baseline_tensor[0].unsqueeze(0)
        shifted[delay_days:] = baseline_tensor[:n_days - delay_days]
        shifted_active = torch.zeros_like(baseline_active)
        shifted_active[:delay_days] = baseline_active[0].unsqueeze(0)
        shifted_active[delay_days:] = baseline_active[:n_days - delay_days]
        delayed._loaded_tensor = shifted
        delayed.build_multiplier_tensor = lambda: shifted
        delayed._loaded_npi_active = shifted_active
        delayed.build_npi_active_tensor = lambda: shifted_active
        all_scenario_runs["Delayed reopening (+60d)"] = _run(delayed, "Delayed reopening (+60d)")

    if n_runs > 1:
        ensemble_path = os.path.join(args.output_dir, "ensemble_results.json")
        ensemble_summary = {}
        for label, runs in all_scenario_runs.items():
            infs = [sum(r["tracking"]["new_infections"][:n_days]) for r in runs]
            deaths = [r["daily_deaths"][:n_days].sum() for r in runs]
            ensemble_summary[label] = {
                "n_runs": len(runs),
                "infections": {"mean": float(np.mean(infs)), "std": float(np.std(infs)),
                               "median": float(np.median(infs)),
                               "p2.5": float(np.percentile(infs, 2.5)),
                               "p97.5": float(np.percentile(infs, 97.5))},
                "deaths": {"mean": float(np.mean(deaths)), "std": float(np.std(deaths)),
                           "median": float(np.median(deaths)),
                           "p2.5": float(np.percentile(deaths, 2.5)),
                           "p97.5": float(np.percentile(deaths, 97.5))},
            }
        with open(ensemble_path, "w") as f:
            json.dump(ensemble_summary, f, indent=2)
        print(f"\n  Ensemble results saved: {ensemble_path}")

    scenarios = [runs[0] for runs in all_scenario_runs.values()]

    print()
    gt_cases_np = gt["daily_cases"].numpy()[:n_days]
    gt_deaths_np = gt["daily_deaths"].numpy()[:n_days]
    gt_inf_total = gt_cases_np.sum()
    gt_death_total = gt_deaths_np.sum()


    print()
    print("=" * 70)
    for label, runs in all_scenario_runs.items():
        if n_runs > 1:
            infs = [sum(r["tracking"]["new_infections"][:n_days]) for r in runs]
            deaths = [r["daily_deaths"][:n_days].sum() for r in runs]
            print(f"  {label:35s}  inf={np.median(infs):>8,.0f} "
                  f"[{np.percentile(infs,2.5):,.0f}-{np.percentile(infs,97.5):,.0f}]  "
                  f"deaths={np.median(deaths):>5,.0f} "
                  f"[{np.percentile(deaths,2.5):,.0f}-{np.percentile(deaths,97.5):,.0f}]")
        else:
            s = runs[0]
            t = sum(s["tracking"]["new_infections"][:n_days])
            d = s["daily_deaths"][:n_days].sum()
            cfr = d / max(t, 1) * 100
            print(f"  {label:35s}  inf={t:>8,.0f}  deaths={d:>5,.0f}  CFR={cfr:.3f}%")
    gt_cfr = gt_death_total / max(gt_inf_total, 1) * 100
    print(f"  {'SSI data (scaled)':35s}  inf={gt_inf_total:>8,.0f}  deaths={gt_death_total:>5,.1f}  CFR={gt_cfr:.3f}%")
    print("=" * 70)

    bl_runs = all_scenario_runs.get("Baseline (calibrated)", [])
    if bl_runs:
        bl = bl_runs[0]
        bl_deaths = bl["daily_deaths"][:n_days].sum()
        bl_inf = sum(bl["tracking"]["new_infections"][:n_days])
        ratio_d = bl_deaths / max(gt_death_total, 1)
        ratio_i = bl_inf / max(gt_inf_total, 1)
        status_d = "OK" if 0.8 <= ratio_d <= 1.2 else ("HIGH" if ratio_d > 1.2 else "LOW")
        status_i = "OK" if 0.5 <= ratio_i <= 3.0 else ("HIGH" if ratio_i > 3.0 else "LOW")
        print("\n  Health check:")
        print(f"    Deaths ratio (model/SSI): {ratio_d:.2f}x  [FITTED, not validation: "
              f"M is a closed-form MLE on these deaths]{'' if status_d == 'OK' else ' ** ' + status_d + ' **'}")
        print("    Hosp is likewise fitted through H; the only level-identifying "
              "comparison in this block is the attack rate below.")
        print(f"    Inf ratio (model/SSI):    {ratio_i:.2f}x  [{status_i}]"
              f"  (>1 expected: SSI = confirmed only)")

        _n_ag_hc = int(config["simulation_metadata"]["num_agents"])
        attack_rate = bl_inf / max(_n_ag_hc, 1)
        status_ar = "OK" if attack_rate <= 0.40 else "SATURATED"
        print(f"    Attack rate:              {attack_rate * 100:.1f}%  "
              f"[{status_ar}]  (>40% = final-size regime, R2 gradient is flat)")
        _nonpi_runs = all_scenario_runs.get("No NPIs", [])
        if _nonpi_runs:
            _nonpi_inf = sum(_nonpi_runs[0]["tracking"]["new_infections"][:n_days])
            npi_effect = 1.0 - bl_inf / max(_nonpi_inf, 1)
            status_npi = "OK" if npi_effect >= 0.05 else "NO HEADROOM"
            print(f"    NPI effect on infections: {npi_effect * 100:.1f}%  "
                  f"[{status_npi}]  (baseline {bl_inf:,.0f} vs no-NPI "
                  f"{_nonpi_inf:,.0f})")
            if status_ar != "OK" or status_npi != "OK":
                print(f"    ** Do NOT use this calibration for scenario or SES "
                      f"decomposition results. The infection level is in the "
                      f"saturated regime, where NPIs have almost no effect to "
                      f"redistribute and the positivity anchor's gradient cannot "
                      f"move the level. Check the R2 anchoring block above: a "
                      f"'floor_reached' status means R2 is not the binding "
                      f"constraint. **")

    age_bands = ["0-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
    print(f"\n  Deaths by age group:")
    print(f"  {'Scenario':35s}  " + "  ".join(f"{b:>6s}" for b in age_bands) + "   total")
    print(f"  {'-'*35}  " + "  ".join("------" for _ in age_bands) + "  ------")
    for label, runs in all_scenario_runs.items():
        s = runs[0]
        if "deaths_by_age" in s and s["deaths_by_age"]:
            age_deaths = np.array(s["deaths_by_age"][:n_days]).sum(axis=0)
            row = "  ".join(f"{v:>6.1f}" for v in age_deaths)
            print(f"  {label:35s}  {row}  {age_deaths.sum():>6.1f}")
        else:
            print(f"  {label:35s}  (no age data)")

    print(f"\n  CFR by age group (deaths / total outcomes):")
    print(f"  {'Scenario':35s}  " + "  ".join(f"{b:>7s}" for b in age_bands))
    print(f"  {'-'*35}  " + "  ".join("-------" for _ in age_bands))
    for label, runs in all_scenario_runs.items():
        s = runs[0]
        if ("deaths_by_age" in s and s["deaths_by_age"]
                and "transitioning_by_age" in s):
            age_deaths = np.array(s["deaths_by_age"][:n_days]).sum(axis=0)
            age_recov = np.array(s["transitioning_by_age"])
            age_total = age_deaths + age_recov
            age_cfr = np.where(age_total > 0, age_deaths / age_total * 100, 0.0)
            row = "  ".join(f"{v:>6.2f}%" for v in age_cfr)
            print(f"  {label:35s}  {row}")
            if len(age_cfr) >= 8 and age_cfr[7] > 10:
                print(f"    ** WARNING: 70+ CFR = {age_cfr[7]:.1f}% — "
                      f"check M bound or IFR params **")
    print()

    print(f"  I->R transitions by age group:")
    print(f"  {'Scenario':35s}  " + "  ".join(f"{b:>8s}" for b in age_bands) + "    total")
    print(f"  {'-'*35}  " + "  ".join("--------" for _ in age_bands) + "  --------")
    for label, runs in all_scenario_runs.items():
        s = runs[0]
        if "transitioning_by_age" in s:
            tba = s["transitioning_by_age"]
            row = "  ".join(f"{v:>8.0f}" for v in tba)
            total = sum(tba)
            print(f"  {label:35s}  {row}  {total:>8.0f}")
        elif "total_transitioning" in s:
            print(f"  {label:35s}  (no age breakdown, total={s['total_transitioning']:.0f})")
    print()

    elapsed_total = time.time() - t_start_all
    h, m = divmod(int(elapsed_total), 3600)
    m, s = divmod(m, 60)
    print(f"  Total wall time (calibration + scenarios): {h}h {m}m {s}s")

    try:
        export_calibration_fit(args.output_dir, gt, scenarios, cal_params,
                               start_date=dc.start_date,
                               burn_in=fit_burn_in_by_stream(
                                   config["simulation_metadata"]),
                               baseline_runs=all_scenario_runs.get("Baseline (calibrated)"))
    except Exception as e:
        print(f"  [WARN] calibration_fit.csv export failed ({type(e).__name__}: {e})")


    if not args.no_pdf:
        pdf_path = os.path.join(args.output_dir, "results.pdf")
        print(f"\nGenerating {pdf_path}...")
        generate_pdf(pdf_path, gt, scenarios, r2_cal, cal_params, dc)
        print(f"PDF: {os.path.abspath(pdf_path)}")


def generate_pdf(pdf_path, gt, scenarios, r2_cal, cal_params, dc):
    """Generate results PDF. Separated so --no-pdf can skip the matplotlib import."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    n_days = gt["n_days"]
    gt_cases_np = gt["daily_cases"].numpy()[:n_days]
    gt_deaths_np = gt["daily_deaths"].numpy()[:n_days]
    gt_hosp_np = gt["daily_hosp"].numpy()[:n_days]
    colors = ["#2171b5", "#cb181d", "#238b45", "#6a51a3"]

    kernel7 = np.ones(7) / 7
    def smooth(arr):
        a = np.array(arr, dtype=float)
        return np.convolve(a, kernel7, mode="same") if len(a) > 7 else a

    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig.suptitle(
            f"Danish ABM Calibrated vs SSI Data ({dc.start_date} to {dc.end_date})",
            fontsize=13, fontweight="bold",
        )

        ax = axes[0, 0]
        ax.plot(smooth(gt_cases_np), "k-", lw=2, label="SSI cases (scaled)")
        s1 = scenarios[0]
        model_det = smooth(s1["tracking"]["new_infections"][:n_days]) * cal_params.get("ascertainment", 0.30)
        ax.plot(model_det, "--", color=colors[0], lw=1.5, label="Model detected")
        ax.set_title("Cases"); ax.legend(fontsize=7); ax.grid(alpha=0.2)

        ax = axes[0, 1]
        ax.plot(smooth(gt_deaths_np), "k-", lw=2, label="SSI deaths")
        ax.plot(smooth(s1["daily_deaths"][:n_days]), "--", color=colors[0], lw=1.5, label="Model")
        ax.set_title("Deaths"); ax.legend(fontsize=7); ax.grid(alpha=0.2)

        ax = axes[1, 0]
        for s, c in zip(scenarios, colors):
            ax.plot(smooth(s["tracking"]["new_infections"][:n_days]), color=c, lw=1.2, label=s["label"])
        ax.set_title("Counterfactuals"); ax.legend(fontsize=6); ax.grid(alpha=0.2)

        ax = axes[1, 1]
        ax.bar(range(len(r2_cal)), r2_cal.squeeze().numpy(), color=colors[0], alpha=0.7)
        ax.axhline(1.0, color="gray", ls="--", alpha=0.5)
        ax.set_title("Calibrated R2 (weekly)"); ax.grid(alpha=0.2)

        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)


if __name__ == "__main__":
    main()

"""Testing and isolation substep — detects infections and triggers isolation."""

import os
import torch
import re

from agent_torch.core.substep import SubstepTransition
from agent_torch.core.helpers import get_by_path


_TEST_SCHEDULE_CACHE = {}


class TestingAndIsolation(SubstepTransition):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.device = torch.device(self.config["simulation_metadata"]["device"])
        self.n_agents = self.config["simulation_metadata"]["num_agents"]
        self.num_timesteps = self.config["simulation_metadata"]["num_steps_per_episode"]

        self.enabled = self.config["simulation_metadata"].get("testing_enabled", False)

        self.test_sensitivity = self.config["simulation_metadata"].get("test_sensitivity", 0.8)
        self.test_sensitivity_by_stage = self.config["simulation_metadata"].get(
            "test_sensitivity_by_stage")
        self.test_specificity = self.config["simulation_metadata"].get("test_specificity", 0.99)

        self._daily_test_counts = None
        self._load_test_schedule()

        self.base_testing_rate = self.config["simulation_metadata"].get("base_testing_rate", 0.015)
        self.symptomatic_multiplier = self.config["simulation_metadata"].get(
            "symptomatic_testing_multiplier", 5.0
        )

        self.isolation_duration = self.config["simulation_metadata"].get("isolation_duration", 10)

        self.isolation_reduction = self.config["simulation_metadata"].get(
            "isolation_reduction", 0.70
        )
        self.isolation_compliance = self.config["simulation_metadata"].get("isolation_compliance", 0.8)
        self.isolation_effectiveness = self.config["simulation_metadata"].get(
            "isolation_effectiveness", 0.1
        )

        self.calibration_mode = self.config["simulation_metadata"].get("calibration", False)
        if self.calibration_mode and self.config["simulation_metadata"].get("isolation_reduction_fixed"):
            print(f"  [testing] isolation_reduction fixed at {self.isolation_reduction:.3f} "
                  "(set in the configuration, not fitted)", flush=True)
            self.calibration_mode = False
        if self.calibration_mode:
            import torch.nn as nn
            init_logit = torch.log(torch.tensor(self.isolation_reduction / (1.0 - self.isolation_reduction)))
            self.calibrate_isolation_reduction = nn.Parameter(
                torch.tensor(init_logit, dtype=torch.float32)
            )

        self._weekly_testing_rate = None
        weekly_rates = self.config["simulation_metadata"].get("weekly_testing_rates", None)
        if weekly_rates is not None:
            self._weekly_testing_rate = torch.tensor(weekly_rates, dtype=torch.float32, device=self.device)

        self._is_detected = None
        self._is_isolating = None
        self._isolation_end_day = None
        self._daily_detected = None

        self.SUSCEPTIBLE_VAR = self.config["simulation_metadata"]["SUSCEPTIBLE_VAR"]
        self.INFECTED_VAR = self.config["simulation_metadata"]["INFECTED_VAR"]
        self.EXPOSED_VAR = self.config["simulation_metadata"]["EXPOSED_VAR"]

        self.tracking = {"daily_tests": [], "daily_positives": [], "daily_isolating": []}

        from danish_abm import runtime_set
        runtime_set(self.config, "testing_tracking", self.tracking)

    def _load_test_schedule(self):
        """Load daily test counts from individual test records (events/tests.csv)."""
        import os
        import pandas as pd
        from datetime import datetime, timedelta

        test_path = self.config["simulation_metadata"].get("individual_test_data_path")
        if not test_path:
            _m = self.config["simulation_metadata"]
            print("  Testing: no individual_test_data_path configured — using ASSUMED "
                  f"base_testing_rate={_m.get('base_testing_rate', 0.015)} "
                  f"x{_m.get('symptomatic_testing_multiplier', 5.0)} for symptomatics, "
                  "NOT real SSI test volumes.")
            return

        if not os.path.exists(test_path):
            raise FileNotFoundError(
                f"individual_test_data_path is set to {test_path!r} but that file does "
                "not exist. Refusing to fall back to an assumed testing rate: the case "
                "series is ~84% of the calibration objective, so this would silently "
                "change what the model is fitted to."
            )

        start_date = self.config["simulation_metadata"].get("start_date")
        if not start_date:
            raise KeyError(
                "simulation_metadata['start_date'] is missing, so the test schedule "
                f"in {test_path!r} cannot be placed on the simulation's day axis. "
                "DataConfig.patch_model_config must set it (it sets sim_start_doy "
                "beside it)."
            )

        scale_factor = self.config["simulation_metadata"].get("scale_factor", 1.0)
        cache_key = (str(test_path), str(start_date), int(self.num_timesteps),
                     float(scale_factor))
        cached = _TEST_SCHEDULE_CACHE.get(cache_key)
        if cached is not None:
            self._daily_test_counts = cached.to(self.device)
            return

        try:
            from danish_abm.agent_properties import read_tabular

            def _is_date_col(name):
                return name.strip().lower().replace(" ", "_") in ("date", "test_date", "dato")

            def _is_result_col(name):
                return name.strip().lower().replace(" ", "_") in ("result", "test_result")

            if str(test_path).lower().endswith((".parquet", ".pq")):
                import pyarrow.parquet as pq
                names = list(pq.ParquetFile(test_path).schema_arrow.names)
                date_cols = [c for c in names if _is_date_col(c)]
                if not date_cols:
                    raise KeyError(
                        f"{test_path!r} has no date column. Looked for date/test_date/"
                        f"dato among {names}. Widen the match rather than falling back "
                        "to an assumed testing rate."
                    )
                result_cols = [c for c in names if _is_result_col(c)]
                df = read_tabular(test_path, columns=[date_cols[0]] + result_cols[:1])
            else:
                df = read_tabular(test_path)

            col_map = {}
            for c in df.columns:
                if _is_date_col(c):
                    col_map[c] = "date"
            df = df.rename(columns=col_map)
            if "date" not in df.columns:
                raise KeyError(
                    f"{test_path!r} has no date column among {list(df.columns)}"
                )
            _rc = [c for c in df.columns if _is_result_col(c)]
            if _rc:
                _res = pd.to_numeric(df[_rc[0]], errors="coerce")
                _keep = _res.isin([0, 1])
                _n_drop = int((~_keep).sum())
                if _n_drop:
                    print(f"  Testing: dropped {_n_drop:,} register rows with a result "
                          f"code other than 0/1 from the daily test volume")
                df = df[_keep]
            df["date"] = pd.to_datetime(df["date"]).dt.round("D")

            start_dt = pd.Timestamp(start_date)
            end_dt = start_dt + timedelta(days=self.num_timesteps)

            mask = (df["date"] >= start_dt) & (df["date"] < end_dt)
            daily = df[mask].groupby(df[mask]["date"].dt.date).size()

            counts = torch.zeros(self.num_timesteps, dtype=torch.float32, device=self.device)
            for date_val, count in daily.items():
                day_idx = (pd.Timestamp(date_val) - start_dt).days
                if 0 <= day_idx < self.num_timesteps:
                    counts[day_idx] = float(count)

            if scale_factor > 0 and scale_factor < 1.0:
                counts = counts * scale_factor

            if counts.sum() <= 0:
                raise ValueError(
                    f"{test_path!r} yielded no tests inside the simulation window "
                    f"starting {start_date} ({self.num_timesteps} days). The file "
                    "covers every wave, so an empty window means the dates do not "
                    "overlap -- check start_date, not the file."
                )
            self._daily_test_counts = counts
            _TEST_SCHEDULE_CACHE[cache_key] = counts.detach().cpu()
            _nz = int((counts > 0).sum().item())
            print(f"  Testing: loaded {int(counts.sum().item()):,} test events "
                  f"from {test_path} ({self.num_timesteps} days, {_nz} non-empty, "
                  f"mean {counts.sum().item() / max(self.num_timesteps, 1):,.0f}/day)")
        except Exception as e:
            raise RuntimeError(
                f"could not load the test schedule from {test_path!r}: {e}"
            ) from e

    def _clinical_flag(self, n):
        """Per-person clinical (symptomatic) flag, or None if the configuration sets none."""
        if getattr(self, "_clinical", "unset") != "unset":
            return self._clinical
        self._clinical = None
        y = self.config["simulation_metadata"].get("clinical_fraction_by_age")
        if y is None:
            return None
        import numpy as _np
        import pandas as _pd
        pop_dir = self.config["simulation_metadata"]["population_dir"]
        ages = _pd.read_parquet(os.path.join(pop_dir, "agents.parquet"),
                                columns=["age_group"])["age_group"].to_numpy().astype(int)
        if len(ages) != n:
            raise ValueError(f"clinical flag: {len(ages)} agents in agents.parquet, {n} in the "
                             "state; the per-person flag needs the full population")
        y = _np.asarray(y, dtype=float)
        rng = _np.random.default_rng(1000003 + int(os.environ.get("ABM_WP_SEED", "0")))
        flag = rng.random(n) < y[_np.clip(ages, 0, len(y) - 1)]
        self._clinical = torch.as_tensor(flag, dtype=torch.bool, device=self.device)
        print(f"  [testing] clinical flag from declared fractions: {flag.mean():.3f} of agents "
              "symptomatic if infected", flush=True)
        return self._clinical

    def _test_seeking_bias(self):
        """B from ABM_TEST_SEEKING_BIAS (set by calibrate.py after it resolves B, and by
        ScenarioRunner.from_checkpoint from a checkpoint whose fit used it), else None.
        Announces B once per value."""
        v = os.environ.get("ABM_TEST_SEEKING_BIAS", "").strip()
        if not v:
            return None
        b = float(v)
        if b <= 0:
            raise ValueError(f"ABM_TEST_SEEKING_BIAS={v!r}: must be > 0")
        if getattr(self, "_tsb_for", None) != b:
            self._tsb_for = b
            print(f"  [testing] test seeking B={b:.3f} applied to simulated testing: infected "
                  f"people's weight solved daily so prevalence among the tested = B x "
                  f"prevalence", flush=True)
        return b

    def _tsb_mean_weight(self):
        import math
        w = [x for x in self.tracking.get("daily_tsb_weight", []) if not math.isnan(x)]
        return sum(w) / len(w) if w else float("nan")

    def _init_state(self):
        self._tsb_acc = [0.0, 0.0, 0.0]
        self.tracking["daily_tsb_weight"] = []
        self.realised_test_seeking = None
        self._is_detected = torch.zeros(self.n_agents, dtype=torch.bool, device=self.device)
        self._detected_day = torch.full((self.n_agents,), -1, dtype=torch.int16,
                                        device=self.device)
        self._is_isolating = torch.zeros(self.n_agents, dtype=torch.bool, device=self.device)
        self._isolation_end_day = torch.full(
            (self.n_agents,), -1, dtype=torch.long, device=self.device
        )
        self._daily_detected = torch.zeros(self.num_timesteps, device=self.device)
        self._seed_pre_window_detections()

    def _seed_pre_window_detections(self):
        """Carry the pre-window positives' detection and isolation into day 0."""
        import os
        pop_dir = self.config["simulation_metadata"].get("population_dir")
        from danish_abm.seed_state import seed_dir as _seed_dir
        path = str(_seed_dir(pop_dir) / "seed_pending.csv") if pop_dir else None
        if not path or not os.path.exists(path):
            print(f"  [testing] no seed_pending.csv ({path}): no one starts the window in "
                  f"isolation", flush=True)
            return
        try:
            import pandas as pd
            df = pd.read_csv(path)
            if "detected" in df.columns:
                df = df[df["detected"].astype(int) == 1]
            else:
                print("  [testing] ** seed_pending.csv has no 'detected' column (written "
                      "before #117): every row, including undetected stand-ins, is "
                      "treated as diagnosed. Regenerate the seed. **")
            ids = df["agent_id"].astype(int).to_numpy()
            leads = df["lead_day"].astype(int).to_numpy()
            keep = (ids >= 0) & (ids < self.n_agents)
            ids, leads = ids[keep], leads[keep]
            if not len(ids):
                return
            idx = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            end = torch.as_tensor(self.isolation_duration - leads, dtype=torch.long,
                                  device=self.device)
            self._is_detected[idx] = True
            self._detected_day[idx] = -2
            still = end > 0
            self._is_isolating[idx[still]] = True
            self._isolation_end_day[idx[still]] = end[still]
            print(f"  [testing] {len(ids):,} pre-window positives start detected, "
                  f"{int(still.sum()):,} of them still isolating, so they are not "
                  f"re-tested and re-counted as new cases inside the window")
        except Exception as e:
            print(f"  [testing] ** could not seed pre-window detections from {path} "
                  f"({type(e).__name__}: {e}); pre-window positives will be re-counted as "
                  f"new cases **")

    def _get_testing_rate(self, t):
        """Get the testing rate for day t."""
        if self._weekly_testing_rate is not None:
            week = min(t // 7, len(self._weekly_testing_rate) - 1)
            return self._weekly_testing_rate[week].item()
        return self.base_testing_rate

    def forward(self, state, action):
        if not self.enabled:
            return {}
        from danish_abm.substeps.utils import substep_reseed
        substep_reseed(3)

        t = int(state["current_step"])

        disease_stages = get_by_path(
            state, re.split("/", self.input_variables["disease_stage"])
        ).squeeze()

        actual_n = disease_stages.shape[0]
        if actual_n != self.n_agents:
            self.n_agents = actual_n

        if self._is_detected is None or t == 0:
            self._init_state()

        expired = self._is_isolating & (self._isolation_end_day <= t)
        self._is_isolating[expired] = False

        is_symptomatic = (disease_stages == self.INFECTED_VAR)
        _clin = self._clinical_flag(disease_stages.shape[0])
        if _clin is not None:
            is_symptomatic = is_symptomatic & _clin

        if self._daily_test_counts is not None:
            n_target = int(self._daily_test_counts[min(t, len(self._daily_test_counts) - 1)].item())
            n_eligible = int((~self._is_isolating).sum().item())
            if n_target <= 0 or n_eligible <= 0:
                test_prob = torch.zeros(self.n_agents, device=self.device)
            else:
                eligible = ~self._is_isolating
                test_prob = eligible.float()
                _pr = os.environ.get("SYMPTOMATIC_PRIORITY_OVERRIDE", "").strip()
                test_prob[is_symptomatic & eligible] = float(_pr) if _pr else float(
                    self.config["simulation_metadata"].get("symptomatic_test_priority", 5.0))
                _tsb = self._test_seeking_bias()
                if _tsb is not None:
                    _inf_now = (disease_stages == self.INFECTED_VAR) | (disease_stages == self.EXPOSED_VAR)
                    _wi = float(test_prob[_inf_now & eligible].sum().item())
                    _wu = float(test_prob[~_inf_now & eligible].sum().item())
                    _q = _tsb * float(_inf_now.sum().item()) / float(self.n_agents)
                    if _wi > 0 and _wu > 0 and _q < 0.95:
                        _c = _q * _wu / ((1.0 - _q) * _wi)
                        test_prob[_inf_now & eligible] *= _c
                    else:
                        _c = float("nan")
                    self.tracking.setdefault("daily_tsb_weight", []).append(_c)
                    if os.environ.get("ABM_TSB_DEBUG") and t % 10 == 0:
                        print(f"    [tsb t={t}] q={_q:.4f} W_I={_wi:.1f} W_U={_wu:.1f} c={_c:.3f} "
                              f"n_inf={int(_inf_now.sum())} elig_inf={int((_inf_now & eligible).sum())}", flush=True)
                if os.environ.get("ABM_TEST_BUDGET_NORMALISE", "").strip() == "1":
                    total_weight = test_prob.sum()
                    if total_weight > 0:
                        test_prob.mul_(min(n_target, n_eligible) / total_weight.item())
                else:
                    test_prob.mul_(min(n_target, n_eligible) / float(self.n_agents))
                test_prob.clamp_(0.0, 1.0)
        else:
            testing_rate = self._get_testing_rate(t)
            test_prob = torch.full((self.n_agents,), testing_rate, device=self.device)

            test_prob[is_symptomatic] *= self.symptomatic_multiplier

            test_prob[self._is_isolating] = 0.0

        test_prob = test_prob.clamp(0.0, 1.0)

        tested = torch.bernoulli(test_prob).bool()
        n_tested = tested.sum().item()

        truly_infected = (disease_stages == self.INFECTED_VAR) | (disease_stages == self.EXPOSED_VAR)

        tp_candidates = tested & truly_infected
        n_tp_cand = tp_candidates.sum().item()
        self._tsb_acc[0] += n_tp_cand
        self._tsb_acc[1] += n_tested
        self._tsb_acc[2] += float(truly_infected.sum().item()) / max(self.n_agents, 1) * n_tested
        if t == self.num_timesteps - 1 and self._tsb_acc[1] > 0 and self._tsb_acc[2] > 0:
            self.realised_test_seeking = self._tsb_acc[0] / self._tsb_acc[2]
            print(f"  [testing] realised test seeking over the run: prevalence among the tested "
                  f"/ in the population = {self.realised_test_seeking:.2f} (target B "
                  f"{self._test_seeking_bias() or 1.0:.2f}); {int(self._daily_detected.sum().item()):,} "
                  f"first positives; mean daily weight on the infected "
                  f"{self._tsb_mean_weight():.2f}", flush=True)
            _nt = int(sum(self.tracking.get("daily_tests", []))) + int(n_tested)
            _npt = int(sum(self.tracking.get("daily_positive_tests", [])))
            _vol = int(self._daily_test_counts.sum().item()) if self._daily_test_counts is not None else -1
            print(f"  [testing totals] tests simulated {_nt:,} of {_vol:,} scheduled; positive "
                  f"tests {_npt:,} (to day {t - 1}); first positives "
                  f"{int(self._daily_detected.sum().item()):,}; positivity "
                  f"{_npt / max(_nt, 1) * 100:.3f}%; mean daily prevalence (E+I) "
                  f"{self._tsb_acc[2] / max(self._tsb_acc[1], 1) * 100:.3f}%", flush=True)
            _b = self._test_seeking_bias()
            if _b is not None and abs(self.realised_test_seeking / _b - 1.0) > 0.15:
                print(f"  [testing] ** realised test seeking {self.realised_test_seeking:.2f} is "
                      f"more than 15% from B={_b:.2f}: simulated positives will not match the "
                      f"anchored positivity **", flush=True)
        _u_res = torch.rand(self.n_agents, device=self.device)
        if n_tp_cand > 0:
            if self.test_sensitivity_by_stage is not None:
                _sens = torch.where(
                    disease_stages == self.EXPOSED_VAR,
                    torch.tensor(float(self.test_sensitivity_by_stage["exposed"]), device=self.device),
                    torch.tensor(float(self.test_sensitivity_by_stage["infectious"]), device=self.device))
                true_positives = tp_candidates & (_u_res < _sens)
            else:
                true_positives = tp_candidates & (_u_res < self.test_sensitivity)
        else:
            true_positives = torch.zeros(self.n_agents, dtype=torch.bool, device=self.device)

        fp_candidates = tested & ~truly_infected
        n_fp_cand = fp_candidates.sum().item()
        if n_fp_cand > 0:
            false_positives = fp_candidates & (_u_res < (1.0 - self.test_specificity))
        else:
            false_positives = torch.zeros(self.n_agents, dtype=torch.bool, device=self.device)

        test_positive = true_positives | false_positives
        n_positive = test_positive.sum().item()

        if self.calibration_mode and hasattr(self, 'calibrate_isolation_reduction'):
            iso_reduction = torch.sigmoid(self.calibrate_isolation_reduction)
        else:
            iso_reduction = self.isolation_reduction

        will_isolate = test_positive & ~self._is_isolating

        self._is_isolating[will_isolate] = True
        self._isolation_end_day[will_isolate] = t + self.isolation_duration
        _first = test_positive & (self._detected_day == -1)
        self._detected_day[_first] = int(t)
        if not hasattr(self, "_det_symptomatic"):
            self._det_symptomatic = 0
            self._det_total = 0
        self._det_symptomatic += int((_first & is_symptomatic).sum())
        self._det_total += int(_first.sum())
        self._is_detected[test_positive] = True

        self._daily_detected[t] = float(_first.sum())

        is_quarantined = state["agents"]["citizens"].get("is_quarantined")
        if is_quarantined is not None:
            iso_val = iso_reduction if isinstance(iso_reduction, float) else iso_reduction.item()
            is_quarantined = is_quarantined.view(-1)
            is_quarantined.zero_()
            is_quarantined[self._is_isolating] = iso_val
            state["agents"]["citizens"]["is_quarantined"] = is_quarantined.unsqueeze(1)

        self.tracking["daily_tests"].append(n_tested)
        self.tracking["daily_positives"].append(int(_first.sum()))
        self.tracking.setdefault("daily_positive_tests", []).append(n_positive)
        self.tracking["daily_isolating"].append(int(self._is_isolating.sum().item()))

        return {}

    @property
    def daily_detected(self):
        """Return daily detected cases tensor for comparison with SSI data."""
        if self._daily_detected is None:
            return torch.zeros(self.num_timesteps, device=self.device)
        return self._daily_detected

"""Observation model for the Danish ABM."""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from datetime import date

from .agent_properties import read_tabular


class AggregateObservationModel(nn.Module):
    """Population-level ascertainment correction."""

    def __init__(self, n_days, mode="fixed", init_rate=0.3, learnable=False):
        super().__init__()
        self.n_days = n_days
        self.mode = mode

        if mode == "fixed":
            rate = torch.tensor([init_rate])
            if learnable:
                self.ascertainment = nn.Parameter(rate)
            else:
                self.register_buffer("ascertainment", rate)

        elif mode == "time_varying":
            rates = torch.full((n_days,), init_rate)
            if learnable:
                self.ascertainment = nn.Parameter(rates)
            else:
                self.register_buffer("ascertainment", rates)

        elif mode == "weekly":
            n_weeks = (n_days + 6) // 7
            rates = torch.full((n_weeks,), init_rate)
            if learnable:
                self.ascertainment = nn.Parameter(rates)
            else:
                self.register_buffer("ascertainment", rates)

    def forward(self, daily_infections):
        """Convert daily infections → daily detected cases."""
        rate = self.ascertainment.clamp(0.01, 1.0)

        if self.mode == "fixed":
            return daily_infections * rate

        elif self.mode == "time_varying":
            n = min(len(daily_infections), len(rate))
            return daily_infections[:n] * rate[:n]

        elif self.mode == "weekly":
            daily_rate = rate.repeat_interleave(7)[:len(daily_infections)]
            return daily_infections * daily_rate


class TestingDrivenIAR(nn.Module):
    """Time-varying ascertainment rate driven by testing volume."""

    def __init__(self, daily_tests: torch.Tensor, population: int = 5_840_000,
                 learnable: bool = True):
        super().__init__()
        self.population = population
        self.register_buffer("daily_tests", daily_tests.float())

        log_tpc = torch.log(daily_tests.float().clamp(min=1) / population)
        self.register_buffer("log_tests_per_capita", log_tpc)

        if learnable:
            self.alpha = nn.Parameter(torch.tensor(0.5))
            self.beta = nn.Parameter(torch.tensor(-0.5))
        else:
            self.register_buffer("alpha", torch.tensor(1.0))
            self.register_buffer("beta", torch.tensor(3.0))

    def fix_alpha(self, value: float):
        """Hold the test-volume elasticity at a declared value."""
        if "alpha" in self._parameters:
            del self._parameters["alpha"]
        elif hasattr(self, "alpha"):
            delattr(self, "alpha")
        self.register_buffer("alpha", torch.tensor(float(value)))

    IAR_LO, IAR_HI = 0.02, 0.95

    def get_iar_timeseries(self) -> torch.Tensor:
        """Return (n_days,) IAR values, clamped to a realistic range."""
        logit = self.alpha * self.log_tests_per_capita + self.beta
        return torch.sigmoid(logit).clamp(self.IAR_LO, self.IAR_HI)

    def frac_days_at_bound(self, tol=0.02) -> float:
        """Fraction of days pinned at either ascertainment bound."""
        iar = self.get_iar_timeseries().detach()
        at = ((iar <= self.IAR_LO * (1 + tol)) | (iar >= self.IAR_HI * (1 - tol)))
        return float(at.float().mean())

    @torch.no_grad()
    def solve_level(self, daily_infections, observed_cases, *,
                    lo=-30.0, hi=30.0, max_iter=100):
        """Set beta so sum(IAR*infections) == sum(observed), in one step."""
        inf = daily_infections.detach().float().reshape(-1)
        obs = observed_cases.detach().float().reshape(-1)
        n = min(inf.numel(), obs.numel(), self.log_tests_per_capita.numel())
        inf, obs, tpc = inf[:n], obs[:n], self.log_tests_per_capita[:n]
        obs_total = float(obs.sum())

        def total_at(b):
            iar = torch.sigmoid(self.alpha * tpc + b).clamp(self.IAR_LO, self.IAR_HI)
            return float((inf * iar).sum())

        before = float(self.get_iar_timeseries().mean())
        t_lo, t_hi = total_at(lo), total_at(hi)

        reachable = t_lo <= obs_total <= t_hi
        if obs_total <= t_lo:
            beta = lo
        elif obs_total >= t_hi:
            beta = hi
        else:
            for _ in range(max_iter):
                mid = 0.5 * (lo + hi)
                if total_at(mid) < obs_total:
                    lo = mid
                else:
                    hi = mid
            beta = 0.5 * (lo + hi)

        self.beta.fill_(float(beta))
        after = float(self.get_iar_timeseries().mean())
        modelled = total_at(float(beta))
        return {
            "beta": float(beta),
            "iar_before": before,
            "iar_after": after,
            "modelled_cases": modelled,
            "observed_cases": obs_total,
            "ratio": modelled / max(obs_total, 1e-9),
            "reachable": bool(reachable),
            "frac_at_bound": self.frac_days_at_bound(),
        }

    def forward(self, daily_infections: torch.Tensor) -> torch.Tensor:
        """Convert daily true infections → daily expected detected cases."""
        iar = self.get_iar_timeseries()
        n = min(len(daily_infections), len(iar))
        return daily_infections[:n] * iar[:n]

    def get_iar_summary(self) -> dict:
        """Summary statistics for reporting."""
        iar = self.get_iar_timeseries().detach().cpu().numpy()
        return {
            "mean": float(iar.mean()),
            "min": float(iar.min()),
            "max": float(iar.max()),
            "std": float(iar.std()),
            "timeseries": iar.tolist(),
            "alpha": float(self.alpha.detach()),
            "beta": float(self.beta.detach()),
        }

    @classmethod
    def from_ssi_csv(cls, csv_path: str, sim_start: str, n_days: int,
                     population: int = 5_840_000, learnable: bool = True):
        """Load testing volume from SSI Test_pos_over_time.csv."""
        df = pd.read_csv(csv_path, sep=';', encoding='utf-8-sig')
        df = df[~df['Date'].isin(['I alt', 'Antal personer'])]
        df['Date'] = pd.to_datetime(df['Date'])

        def parse_dk(s):
            if isinstance(s, (int, float)):
                return float(s)
            return float(str(s).replace(' ', '').replace('.', '').replace(',', '.'))

        df['tested'] = df['Tested'].apply(parse_dk)

        start = pd.Timestamp(sim_start)
        df['day'] = (df['Date'] - start).dt.days
        df = df[(df['day'] >= 0) & (df['day'] < n_days)].sort_values('day')
        _covered = int(df['day'].nunique())
        if _covered == 0:
            raise ValueError(f"{csv_path} has no rows between {start.date()} and "
                             f"{(start + pd.Timedelta(days=n_days - 1)).date()}")
        if _covered < n_days:
            print(f"  [iar] {csv_path}: {n_days - _covered} of {n_days} days missing, "
                  f"filled from the previous day", flush=True)

        tests = torch.zeros(n_days)
        for _, row in df.iterrows():
            d = int(row['day'])
            if 0 <= d < n_days:
                tests[d] = row['tested']

        for i in range(n_days):
            if tests[i] == 0:
                tests[i] = tests[max(0, i - 1)]

        return cls(tests, population=population, learnable=learnable)

    @classmethod
    def from_individual_tests(cls, test_data: dict, n_days: int,
                              population: int = 5_840_000, learnable: bool = True):
        """Build from individual-level test records (including negatives)."""
        tests = torch.zeros(n_days)
        for day, _entry in test_data.items():
            agent_ids, results = _entry[0], _entry[1]
            if 0 <= day < n_days:
                tests[day] = len(agent_ids)

        for i in range(1, n_days):
            if tests[i] == 0:
                tests[i] = tests[i - 1]

        return cls(tests, population=population, learnable=learnable)


DEFAULT_TEST_ACCURACY = {
    "pcr": {"sensitivity": 0.972, "specificity": 0.997},
    "antigen": {"sensitivity": 0.684, "specificity": 0.996},
    "rt_pcr": {"sensitivity": 0.972, "specificity": 0.997},
    "rat": {"sensitivity": 0.684, "specificity": 0.996},
    "rapid": {"sensitivity": 0.684, "specificity": 0.996},
    "lateral_flow": {"sensitivity": 0.684, "specificity": 0.996},
}


class IndividualObservationModel(nn.Module):
    """Agent-level observation model using registry test data."""

    def __init__(self, sensitivity=0.972, specificity=0.997,
                 sensitivity_by_stage=None, learnable=False,
                 test_type_accuracy=None):
        """Args: sensitivity: P(test+ | truly infected). Default 0.972 for PCR (Dinnes et al.
        2022 Cochrane). specificity: P(test- | truly not infected). Default 0.997 for PCR.
        sensitivity_by_stage: optional dict {stage: sensitivity} e.g., {1: 0.5, 2: 0.9} —
        Exposed less detectable than Infected learnable: if True, sensitivity/specificity
        are learnable parameters test_type_accuracy: optional dict {test_type:
        {"sensitivity": float, "specificity": float}}. If provided, log_likelihood uses
        per-test accuracy when test_types tensor is passed."""
        super().__init__()

        if learnable:
            self.sensitivity = nn.Parameter(torch.tensor([sensitivity]))
            self.specificity = nn.Parameter(torch.tensor([specificity]))
        else:
            self.register_buffer("sensitivity", torch.tensor([sensitivity]))
            self.register_buffer("specificity", torch.tensor([specificity]))

        self.sensitivity_by_stage = sensitivity_by_stage
        self.test_type_accuracy = test_type_accuracy or DEFAULT_TEST_ACCURACY


    def log_likelihood(self, disease_stages, tested_agents, test_results,
                       test_types=None):
        """Compute log-likelihood of observed test results given model state."""
        stages = disease_stages[tested_agents]
        truly_infected = ((stages == 1) | (stages == 2)).float()

        if test_types is not None:
            sens = torch.where(
                test_types == 0,
                torch.tensor(self.test_type_accuracy.get("pcr", {}).get("sensitivity", 0.972)),
                torch.tensor(self.test_type_accuracy.get("antigen", {}).get("sensitivity", 0.684)),
            )
            spec = torch.where(
                test_types == 0,
                torch.tensor(self.test_type_accuracy.get("pcr", {}).get("specificity", 0.997)),
                torch.tensor(self.test_type_accuracy.get("antigen", {}).get("specificity", 0.996)),
            )
        else:
            sens = self.sensitivity.clamp(0.01, 1.0)
            spec = self.specificity.clamp(0.01, 1.0)

        p_positive = truly_infected * sens + (1 - truly_infected) * (1 - spec)
        p_positive = p_positive.clamp(1e-8, 1 - 1e-8)

        results = test_results.float()
        log_lik = (
            results * torch.log(p_positive)
            + (1 - results) * torch.log(1 - p_positive)
        )

        return log_lik.sum()


def load_test_data(filepath, sim_start, n_days, n_agents):
    """Load individual-level test data from registry CSV."""
    df = read_tabular(filepath)

    col_map = {}
    for c in df.columns:
        cl = c.strip().lower().replace(" ", "_")
        if cl in ("test_date", "date", "dato"):
            col_map[c] = "test_date"
        elif cl in ("agent_id", "id", "person_id"):
            col_map[c] = "agent_id"
        elif cl in ("result", "positive", "pos"):
            col_map[c] = "result"
        elif cl in ("test_type", "type", "testtype", "test_method"):
            col_map[c] = "test_type"
    df = df.rename(columns=col_map)

    df["test_date"] = pd.to_datetime(df["test_date"])

    if isinstance(sim_start, str):
        sim_start = date.fromisoformat(sim_start)

    df["day"] = (df["test_date"] - pd.Timestamp(sim_start)).dt.days
    df = df[(df["day"] >= 0) & (df["day"] < n_days)]
    df = df[df["agent_id"] < n_agents]

    has_test_type = "test_type" in df.columns
    if has_test_type:
        PCR_ALIASES = {"pcr", "rt_pcr", "rt-pcr", "naat", "molecular"}
        ANTIGEN_ALIASES = {"antigen", "rat", "rapid", "ag", "lateral_flow",
                           "lateral flow", "lft", "quicktest", "hurtigtest"}
        df["_type_code"] = df["test_type"].str.strip().str.lower().apply(
            lambda x: 0 if x in PCR_ALIASES else (1 if x in ANTIGEN_ALIASES else 0)
        )

    test_data = {}
    for day, group in df.groupby("day"):
        agent_ids = torch.tensor(group["agent_id"].values, dtype=torch.long)
        results = torch.tensor(group["result"].values, dtype=torch.float32)
        if has_test_type:
            types = torch.tensor(group["_type_code"].values, dtype=torch.long)
            test_data[int(day)] = (agent_ids, results, types)
        else:
            test_data[int(day)] = (agent_ids, results)

    n_pos = int(df["result"].sum())
    print(f"Loaded test data: {len(df):,} tests over {len(test_data)} days")
    print(f"  Positive: {n_pos:,} ({n_pos / max(len(df), 1) * 100:.1f}%)")
    print(f"  Agents tested: {df['agent_id'].nunique():,}")
    if has_test_type:
        n_pcr = int((df["_type_code"] == 0).sum())
        n_ag = int((df["_type_code"] == 1).sum())
        print(f"  PCR: {n_pcr:,} ({n_pcr / max(len(df), 1) * 100:.1f}%)")
        print(f"  Antigen: {n_ag:,} ({n_ag / max(len(df), 1) * 100:.1f}%)")

    return test_data


def test_positivity_deviance(trajectory, test_data, sensitivity=0.972,
                             specificity=0.997, sensitivity_by_stage=None,
                             prevalence_scale=None, test_seeking_bias=1.0,
                             exposed_var=1, infected_var=2,
                             stages_by_day=None):
    """Binomial deviance of observed test positivity against model prevalence."""
    sens_by_stage = sensitivity_by_stage or {exposed_var: 0.50, infected_var: 0.90}
    if stages_by_day is None and trajectory is None:
        raise ValueError(
            "test_positivity_deviance needs either stages_by_day (preferred, "
            "works at any population size) or a full trajectory. Passing "
            "neither would silently drop the only term that identifies the "
            "infection level, which is the failure this term exists to prevent."
        )
    use_compact = stages_by_day is not None
    if use_compact:
        n_traj_days, n_agents = None, None
    else:
        n_traj_days, n_agents = trajectory.shape

    for _day, _dd in test_data.items():
        _r = _dd[1]
        if _r.numel() and not bool(((_r == 0) | (_r == 1)).all()):
            _bad = torch.unique(_r[(_r != 0) & (_r != 1)])
            raise ValueError(
                f"day {_day}: test results must be 0/1 for the positivity "
                f"binomial, found {_bad.tolist()[:8]}. Sentinel codes summed as "
                f"positives are what broke the infection level before — fix the "
                f"encoding in load_individual_test_data, do not score them."
            )

    total = torch.zeros((), dtype=torch.float32)
    n_tests_all = 0
    n_pos_obs_all = 0
    n_pos_model_all = 0.0
    n_days_skipped = 0
    n_tests_skipped = 0

    for day, day_data in test_data.items():
        results = day_data[1]
        if use_compact:
            _st = stages_by_day.get(int(day))
            if _st is None:
                n_days_skipped += 1
                n_tests_skipped += int(results.numel())
                continue
            stages = _st.long()
            if stages.numel() != results.numel():
                raise ValueError(
                    f"day {day}: recorded stages ({stages.numel()}) do not align "
                    f"with test results ({results.numel()}). stages_by_day must "
                    f"be recorded from the SAME sanitised id lists that produced "
                    f"test_data, or positivity is computed on the wrong agents."
                )
            n_d = int(stages.numel())
        else:
            if day >= n_traj_days:
                n_days_skipped += 1
                n_tests_skipped += int(results.numel())
                continue
            agent_ids = day_data[0].to(trajectory.device)
            valid = agent_ids < n_agents
            if not bool(valid.all()):
                agent_ids = agent_ids[valid]
                results = results[valid.to(results.device)]
            n_d = int(agent_ids.numel())
            if n_d == 0:
                continue
            stages = trajectory[day, agent_ids].long()
        if n_d == 0:
            continue
        n_e = int((stages == exposed_var).sum())
        n_i = int((stages == infected_var).sum())
        n_inf = n_e + n_i
        prev_d = (n_inf + 0.5) / (n_d + 1)

        if n_inf > 0:
            sens_eff = (n_e * float(sens_by_stage.get(exposed_var, sensitivity))
                        + n_i * float(sens_by_stage.get(infected_var, sensitivity))) / n_inf
        else:
            sens_eff = float(sensitivity)

        prev_t = torch.tensor(prev_d * float(test_seeking_bias), dtype=torch.float32)
        if prevalence_scale is not None:
            if torch.is_tensor(prevalence_scale) and prevalence_scale.dim() > 0:
                if day >= prevalence_scale.numel():
                    n_days_skipped += 1
                    n_tests_skipped += n_d
                    continue
                prev_t = prev_t * prevalence_scale[day]
            else:
                prev_t = prev_t * prevalence_scale
        prev_t = prev_t.clamp(1e-8, 1 - 1e-8)

        pi_d = (sens_eff * prev_t + (1.0 - float(specificity)) * (1.0 - prev_t)).clamp(
            1e-8, 1 - 1e-8
        )

        o_d = float(results.sum())
        dev = torch.zeros((), dtype=torch.float32)
        if o_d > 0:
            dev = dev + o_d * torch.log(torch.tensor(o_d / n_d) / pi_d)
        if n_d - o_d > 0:
            dev = dev + (n_d - o_d) * torch.log(
                torch.tensor((n_d - o_d) / n_d) / (1.0 - pi_d)
            )
        total = total + 2.0 * dev

        n_tests_all += n_d
        n_pos_obs_all += int(o_d)
        n_pos_model_all += float(pi_d.detach()) * n_d

    if n_tests_all == 0:
        raise ValueError(
            f"test-positivity anchor scored 0 of {n_days_skipped} test days "
            f"({n_tests_skipped} tests). Nothing would constrain the infection "
            f"level. Check that the test dates overlap the wave window and that "
            f"prevalence_scale covers the simulated days."
        )

    obs_pos = n_pos_obs_all / max(n_tests_all, 1)
    mod_pos = n_pos_model_all / max(n_tests_all, 1)
    diag = {
        "n_tests": n_tests_all,
        "obs_positivity": obs_pos,
        "model_positivity": mod_pos,
        "positivity_ratio": mod_pos / max(obs_pos, 1e-12),
        "days_skipped": n_days_skipped,
        "tests_skipped": n_tests_skipped,
    }
    return total, diag


test_positivity_deviance.__test__ = False


class TrajectoryObservationModel(nn.Module):
    """Individual-level observation model — PRIMARY calibration signal."""

    def __init__(self, sensitivity=0.80, specificity=0.97,
                 sensitivity_by_stage=None, learnable=False):
        super().__init__()
        if learnable:
            self.sensitivity = nn.Parameter(torch.tensor([sensitivity]))
            self.specificity = nn.Parameter(torch.tensor([specificity]))
        else:
            self.register_buffer("sensitivity", torch.tensor([sensitivity]))
            self.register_buffer("specificity", torch.tensor([specificity]))
        self.sensitivity_by_stage = sensitivity_by_stage or {1: 0.50, 2: 0.90}

    def _compute_soft_infected(self, newly_exposed_ste, agent_ids, day,
                               infectious_window=14):
        """Compute differentiable P(agent is infected on day) from STE outputs."""
        n_days = len(newly_exposed_ste)
        start = max(0, day - infectious_window)
        end = min(day + 1, n_days)

        if start >= end:
            return torch.zeros(len(agent_ids), device=agent_ids.device)

        agent_ste = torch.stack(
            [ste[agent_ids] for ste in newly_exposed_ste[start:end]], dim=0
        )

        p_never = (1 - agent_ste).prod(dim=0)
        return 1 - p_never

    def log_likelihood_from_trajectory(self, trajectory, test_data,
                                       newly_exposed_ste=None):
        """Compute log-likelihood of observed test results against trajectory."""
        default_sens = self.sensitivity.clamp(0.01, 1.0)
        spec = self.specificity.clamp(0.01, 1.0)

        use_ste = newly_exposed_ste is not None and len(newly_exposed_ste) > 0
        device = trajectory.device
        total_ll = torch.tensor(0.0, device=device)
        n_tests = 0

        for day, day_data in test_data.items():
            if day >= trajectory.shape[0]:
                continue

            agent_ids, results = day_data[0], day_data[1]
            test_types = day_data[2] if len(day_data) > 2 else None
            if test_types is not None and not hasattr(test_types, "to"):
                _tt = np.asarray(test_types)
                if _tt.dtype.kind in ("O", "U", "S"):
                    _ag = {"antigen", "rat", "rapid", "ag", "lateral_flow", "lateral flow",
                           "lft", "quicktest", "hurtigtest"}
                    _tt = np.array([1 if str(x).strip().lower() in _ag else 0 for x in _tt],
                                   dtype=np.int64)
                test_types = torch.as_tensor(_tt)
            if test_types is not None:
                test_types = test_types.to(device)

            agent_ids = agent_ids.to(device)
            results = results.to(device)

            n_agents = trajectory.shape[1]
            valid = agent_ids < n_agents
            if not valid.all():
                agent_ids = agent_ids[valid]
                results = results[valid]
                if test_types is not None:
                    test_types = test_types[valid]
                if len(agent_ids) == 0:
                    continue

            if use_ste and day + 1 < trajectory.shape[0]:
                stages = trajectory[day + 1, agent_ids].long()
            else:
                stages = trajectory[day, agent_ids].long()

            agent_sens = default_sens.expand(len(results))
            for stage_val, stage_sens in self.sensitivity_by_stage.items():
                mask = (stages == stage_val)
                if mask.any():
                    agent_sens = torch.where(mask, torch.tensor(stage_sens, device=device), agent_sens)

            if test_types is not None:
                is_antigen = (test_types == 1)
                if is_antigen.any():
                    agent_sens = torch.where(is_antigen, agent_sens * (0.684 / 0.972), agent_sens)

            if test_types is not None:
                test_spec = torch.where(
                    test_types == 0,
                    spec,
                    torch.tensor(0.996, device=device),
                )
            else:
                test_spec = spec

            if use_ste:
                soft_infected = self._compute_soft_infected(
                    newly_exposed_ste, agent_ids, day
                )
                p_positive = soft_infected * agent_sens + (1 - soft_infected) * (1 - test_spec)
            else:
                truly_infected = ((stages == 1) | (stages == 2)).float()
                p_positive = truly_infected * agent_sens + (1 - truly_infected) * (1 - test_spec)

            p_positive = p_positive.clamp(1e-8, 1 - 1e-8)

            ll = results * torch.log(p_positive) + (1 - results) * torch.log(1 - p_positive)
            total_ll = total_ll + ll.sum()
            n_tests += len(results)

        return total_ll, n_tests

    def forward(self, trajectory, test_data, newly_exposed_ste=None):
        """Convenience: returns negative log-likelihood as a loss."""
        ll, n_tests = self.log_likelihood_from_trajectory(
            trajectory, test_data, newly_exposed_ste=newly_exposed_ste
        )
        return -ll / max(n_tests, 1)


def build_calibration_loss(model_state, gt_cases, gt_deaths,
                           observation_model=None, test_data=None,
                           trajectory=None,
                           trajectory_obs_model=None,
                           newly_exposed_ste=None,
                           municipality_gt=None,
                           municipality_model=None,
                           municipality_infections_diff=None,
                           municipality_ids=None,
                           weight_cases=1.0, weight_deaths=1.0,
                           weight_tests=1.0,
                           weight_municipality=0.5,
                           weight_geo_tests=1.0,
                           gt_hosp=None, weight_hosp=1.0):
    """Unified loss function supporting aggregate, individual, and geographic calibration."""
    pred_inf = model_state["environment"]["daily_infected"].squeeze()
    pred_deaths = model_state["environment"]["daily_deaths"].squeeze()
    pred_hosp = model_state["environment"]["daily_hosp"].squeeze()

    if observation_model is not None:
        pred_detected = observation_model(pred_inf)
    else:
        pred_detected = pred_inf

    _eps = 1e-6

    def _poisson_deviance(pred, gt):
        """Mean Poisson deviance. Returns (deviance, raw_mse_for_logging)."""
        pred_safe = pred.clamp(min=_eps)
        gt_safe = gt.clamp(min=_eps)
        deviance = 2.0 * torch.mean(
            gt * torch.log(gt_safe / pred_safe) - (gt - pred_safe)
        )
        raw_mse = torch.nn.functional.mse_loss(pred, gt)
        return deviance, raw_mse

    loss_cases, raw_cases = _poisson_deviance(pred_detected, gt_cases)

    loss_deaths, raw_deaths = _poisson_deviance(pred_deaths, gt_deaths)

    loss_hosp = torch.tensor(0.0)
    raw_hosp = 0.0
    if gt_hosp is not None:
        n = min(len(pred_hosp), len(gt_hosp))
        loss_hosp, raw_hosp = _poisson_deviance(pred_hosp[:n], gt_hosp[:n])

    total = weight_cases * loss_cases + weight_deaths * loss_deaths
    if gt_hosp is not None:
        total = total + weight_hosp * loss_hosp

    components = {
        "cases": raw_cases.item(),
        "deaths": raw_deaths.item(),
    }
    if gt_hosp is not None:
        components["hosp"] = raw_hosp.item() if torch.is_tensor(raw_hosp) else raw_hosp

    if trajectory is not None and trajectory_obs_model is not None and test_data is not None:
        loss_tests = trajectory_obs_model(
            trajectory, test_data, newly_exposed_ste=newly_exposed_ste
        )
        total = total + weight_tests * loss_tests
        components["tests_nll"] = loss_tests.item()

    elif test_data is not None and isinstance(observation_model, IndividualObservationModel):
        disease_stages = model_state["agents"]["citizens"]["disease_stage"].squeeze()
        total_ll = torch.tensor(0.0, requires_grad=True)
        for day, _e in test_data.items():
            agents, results = _e[0], _e[1]
            ll = observation_model.log_likelihood(disease_stages, agents, results)
            total_ll = total_ll + ll
        loss_tests = -total_ll / max(len(test_data), 1)
        total = total + weight_tests * loss_tests
        components["tests_nll"] = loss_tests.item()

    if municipality_gt is not None and municipality_model is not None:
        gt_muni = municipality_gt["daily_cases"]
        n = min(len(municipality_model), gt_muni.shape[0])
        if n > 0:
            model_muni = torch.tensor(
                municipality_model[:n], dtype=torch.float32, device=gt_muni.device
            )
            gt_muni_slice = gt_muni[:n]
            m = min(model_muni.shape[1], gt_muni_slice.shape[1])
            loss_muni, raw_muni = _poisson_deviance(model_muni[:, :m].flatten(), gt_muni_slice[:, :m].flatten())
            total = total + weight_municipality * loss_muni
            components["municipality"] = raw_muni.item()

    if (test_data is not None and municipality_infections_diff is not None
            and municipality_ids is not None and weight_geo_tests > 0):
        n_munis = int(municipality_ids.max().item()) + 1
        n_days_model = len(municipality_infections_diff)
        device = municipality_ids.device

        WEEK = 7
        n_weeks = max(n_days_model // WEEK, 1)

        model_weekly = torch.zeros(n_weeks, n_munis, device=device)
        for day_idx, muni_inf in enumerate(municipality_infections_diff):
            week = min(day_idx // WEEK, n_weeks - 1)
            model_weekly[week] = model_weekly[week] + muni_inf.to(device)

        obs_pos = torch.zeros(n_weeks, n_munis, device=device)
        obs_total = torch.zeros(n_weeks, n_munis, device=device)

        for day, day_data in test_data.items():
            if day >= n_days_model:
                continue
            week = min(day // WEEK, n_weeks - 1)

            agent_ids, results = day_data[0], day_data[1]

            agent_ids = agent_ids.to(device)
            results = results.to(device)

            valid = agent_ids < municipality_ids.shape[0]
            if not valid.all():
                agent_ids = agent_ids[valid]
                results = results[valid]
            if len(agent_ids) == 0:
                continue

            muni_of_tested = municipality_ids[agent_ids]
            obs_pos[week].scatter_add_(0, muni_of_tested, results)
            obs_total[week].scatter_add_(0, muni_of_tested, torch.ones_like(results))

        muni_pop = torch.zeros(n_munis, device=device)
        muni_pop.scatter_add_(0, municipality_ids,
                              torch.ones(municipality_ids.shape[0], device=device))

        geo_loss = torch.tensor(0.0, device=device)
        n_valid_weeks = 0
        eps = 1e-8
        MIN_TESTS = 20

        for w in range(n_weeks):
            model_w = model_weekly[w]

            enough_tests = obs_total[w] >= MIN_TESTS
            if enough_tests.sum() < 3 or model_w.sum() < eps:
                continue

            obs_rate = obs_pos[w] / obs_total[w].clamp(min=1)
            obs_rate = obs_rate * enough_tests.float()

            model_rate = model_w / muni_pop.clamp(min=1)
            model_rate = model_rate * enough_tests.float()

            obs_sum = obs_rate.sum()
            model_sum = model_rate.sum()
            if obs_sum < eps or model_sum < eps:
                continue

            obs_dist = (obs_rate / obs_sum).detach() + eps
            model_dist = (model_rate / model_sum) + eps
            obs_dist = obs_dist / obs_dist.sum()
            model_dist = model_dist / model_dist.sum()

            kl = (obs_dist * (obs_dist.log() - model_dist.log())).sum()
            geo_loss = geo_loss + kl
            n_valid_weeks += 1

        if n_valid_weeks > 0:
            geo_loss = geo_loss / n_valid_weeks
            total = total + weight_geo_tests * geo_loss
            components["geo_tests"] = geo_loss.item()

    return total, components

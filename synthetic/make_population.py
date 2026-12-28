#!/usr/bin/env python
"""Build a small invented population that the model and the emulated trial can run on.

Nothing here is derived from register data. The only real inputs are public: the 98
municipalities with their populations (Statistics Denmark, table FOLK1A) and the ISCO-08
occupation codes. Households, families, workplaces, incomes and test results are random
draws from simple distributions, so results from this population say nothing about Denmark.

    python synthetic/make_population.py --out synthetic_population --n 60000

Writes, in the layout the model reads:

    agents.parquet              one row per person
    income_value.parquet        agent_id, age, mean_income
    networks/<layer>.csv        one edge list per contact layer (source, target)
    events/tests.parquet        agent_id, date, result, test_type
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "wfh_trial" / "data"

AGE_WEIGHTS = np.array([10, 12, 13, 12, 12, 14, 12, 15], float)   # 0-9, 10-19, ..., 70+
NO_OCCUPATION = 999999
OCCUPATION_MIX = 0.38          # share of the employed in jobs that can be done from home


def split(ids, sizes):
    """Cut an array of ids into consecutive groups of the given sizes."""
    cuts = np.cumsum(sizes)
    return [g for g in np.split(ids, cuts[cuts < len(ids)]) if len(g)]


def link_all(groups, rng, max_links=None):
    """Link everyone within each group, or each person to at most about max_links others."""
    edges = []
    for g in groups:
        if len(g) < 2:
            continue
        if max_links is None or len(g) <= max_links:
            i, j = np.triu_indices(len(g), k=1)
            edges.append(np.column_stack([g[i], g[j]]))
        else:
            k = max_links // 2
            partner = rng.integers(1, len(g), size=(len(g), k))
            other = g[(np.arange(len(g))[:, None] + partner) % len(g)]
            edges.append(np.column_stack([np.repeat(g, k), other.ravel()]))
    e = np.sort(np.concatenate(edges), axis=1)
    return np.unique(e[e[:, 0] != e[:, 1]], axis=0)


def build(n, seed):
    rng = np.random.default_rng(seed)
    muni = pd.read_csv(DATA / "municipality_strata_2020Q4.csv")
    pop = muni["population_2020Q4"].to_numpy(float)

    # People. Municipality m holds a share of the population equal to its real share.
    where = np.sort(rng.choice(len(muni), size=n, p=pop / pop.sum()))
    age = rng.choice(8, size=n, p=AGE_WEIGHTS / AGE_WEIGHTS.sum())
    score = rng.normal(size=n) + 0.5 * np.isin(age, (3, 4, 5))
    income = pd.qcut(score, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    q = np.asarray(income.codes)
    birth_year = 2020 - (10 * age + rng.integers(0, 10, n))

    # Jobs: employment and the chance of a job that can be done from home rise with income.
    adult = (age >= 2) & (age <= 6)
    employed = adult & (rng.random(n) < np.array([.55, .75, .85, .90])[q])
    occ = pd.read_csv(DATA / "eligible_occupations_4digit.csv", dtype={"isco08_4digit": str})
    remote = occ.loc[occ["eligible"] == 1, "isco08_4digit"].astype(int).to_numpy()
    onsite = occ.loc[occ["eligible"] == 0, "isco08_4digit"].astype(int).to_numpy()
    onsite = onsite[onsite >= 1000]
    p_remote = OCCUPATION_MIX * np.array([.35, .6, 1.0, 1.7])[q]
    is_remote = employed & (rng.random(n) < p_remote)
    disco = np.full(n, NO_OCCUPATION)
    disco[is_remote] = 100 * rng.choice(remote, is_remote.sum())
    disco[employed & ~is_remote] = 100 * rng.choice(onsite, (employed & ~is_remote).sum())
    socio = np.where(employed, np.array([135, 134, 133, 132])[q],
                     np.where(age <= 1, 420, np.where(age >= 7, 321, 330)))

    # Contact layers. Households, neighbors and schools are within a municipality; families
    # and workplaces also reach across municipal borders.
    ids_by_muni = [rng.permutation(np.where(where == m)[0]) for m in range(len(muni))]
    households, neighbors, classes = [], [], []
    for ids in ids_by_muni:
        households += split(ids, rng.choice([1, 2, 3, 4, 5], size=len(ids), p=[.3, .3, .15, .15, .1]))
        neighbors += split(rng.permutation(ids), np.full(len(ids), 12))
        for a in (0, 1):
            classes += split(ids[age[ids] == a], np.full(len(ids), 22))
    first = np.array([h[0] for h in households])
    relatives = rng.choice(first, size=(len(first), 2))
    family = np.column_stack([np.repeat(first, 2), relatives.ravel()])
    family = np.unique(np.sort(family[family[:, 0] != family[:, 1]], axis=1), axis=0)

    # Workplaces: 55% of workers work where they live, the rest in the same region. People
    # in jobs that can be done from home mostly work together.
    workers = np.where(employed)[0]
    region = muni["region"].to_numpy()
    work_muni = where[workers].copy()
    for r in np.unique(region):
        away = (region[work_muni] == r) & (rng.random(len(workers)) < .45)
        choices = np.where(region == r)[0]
        work_muni[away] = rng.choice(choices, away.sum(), p=pop[choices] / pop[choices].sum())
    office = np.where(rng.random(len(workers)) < .8, is_remote[workers], rng.random(len(workers)) < .3)
    workplaces = []
    for m in range(len(muni)):
        for o in (False, True):
            g = rng.permutation(workers[(work_muni == m) & (office == o)])
            workplaces += split(g, rng.choice([1, 4, 10, 25, 60], size=len(g) + 1,
                                              p=[.25, .35, .25, .1, .05]))

    layers = {"household": link_all(households, rng),
              "family": family,
              "neighborhood": link_all(neighbors, rng, max_links=6),
              "classmate": link_all(classes, rng),
              "colleague": link_all(workplaces, rng, max_links=40)}

    agents = pd.DataFrame({
        "agent_id": np.arange(n), "age_group": age, "sex": rng.integers(0, 2, n),
        "municipality": muni["municipality_code"].to_numpy()[where], "income_level": income,
        "charlson_comorbidity_index": np.minimum(rng.poisson(.08 * (age + 1) ** 1.3), 6),
        "socio13": socio, "disco08": disco, "birth_year": birth_year})

    income_value = pd.DataFrame({"agent_id": np.arange(n), "age": 2020 - birth_year,
                                 "mean_income": np.round(250000 * np.exp(.4 * score))})

    # Test results from March to December 2020: about 1% of people have tested positive
    # before the simulation starts on 1 September, some of them in the last ten days.
    days = pd.date_range("2020-03-01", "2020-12-08")
    n_tests = int(1.2 * n)
    date = days[rng.integers(0, len(days), n_tests)]
    p_positive = np.where(date < pd.Timestamp("2020-08-15"), .01, .04)
    tests = pd.DataFrame({"agent_id": rng.integers(0, n, n_tests), "date": date,
                          "result": (rng.random(n_tests) < p_positive).astype(int),
                          "test_type": "pcr"})
    return agents, income_value, layers, tests


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="synthetic_population")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "networks").mkdir(parents=True, exist_ok=True)
    (out / "events").mkdir(exist_ok=True)
    agents, income_value, layers, tests = build(a.n, a.seed)
    agents.to_parquet(out / "agents.parquet", index=False)
    income_value.to_parquet(out / "income_value.parquet", index=False)
    tests.to_parquet(out / "events" / "tests.parquet", index=False)
    for name, e in layers.items():
        pd.DataFrame(e, columns=["source", "target"]).to_csv(out / "networks" / f"{name}.csv",
                                                             index=False)
    print(f"{a.n:,} invented people in {agents['municipality'].nunique()} municipalities, "
          f"written to {out}/")
    for name, e in layers.items():
        print(f"  {name:13s} {len(e):>9,} links")


if __name__ == "__main__":
    main()

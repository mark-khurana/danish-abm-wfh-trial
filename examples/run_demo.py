#!/usr/bin/env python
"""Run the emulated trial from start to finish on an invented population.

    python examples/run_demo.py                 a few minutes on a laptop
    python examples/run_demo.py --draws 20      narrower intervals

Steps: build the population, build the age contact matrix, simulate each draw without the
intervention and with the trial, then estimate the effects. Output goes to demo_output/.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POPULATION = ROOT / "synthetic_population"
OUT = ROOT / "demo_output"
CONFIG = "config/demo"


def step(title, *command):
    print(f"\n{title}", flush=True)
    start = time.time()
    log = OUT / "log.txt"
    env = dict(os.environ, ABM_CONTAINER_DEGREE_ALPHA="1", PYTHONPATH=str(ROOT))
    with open(log, "a") as fh:
        done = subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, env=env,
                              stdout=fh, stderr=subprocess.STDOUT)
    if done.returncode:
        print("".join(open(log, errors="replace").readlines()[-20:]))
        sys.exit(f"Failed: {title}. Full log: {log}")
    print(f"  done in {time.time() - start:.0f} s", flush=True)


def write_checkpoint(path):
    import torch
    params = json.loads((ROOT / "params/demo_parameters.json").read_text())
    r2 = torch.tensor(params.pop("R2_weekly")).reshape(-1, 1)
    params["R2"] = r2.flatten().tolist()
    torch.save({"R2": r2, "params": params, "r2_mean": float(r2.mean()),
                "anchored_r2_mean": float(r2.mean())}, path)


def effects(tables, coverage):
    """Direct, indirect, total and overall effects among eligible workers."""
    d = pd.read_csv(tables / "fig2.csv")
    d = d[(d.outcome == "infection") & (d.weighting == "person") & (d.estimand == "model")
          & (d.metric == "rd") & (d.group == "workers (eligible)") & (d.alpha == coverage)]
    d = d.set_index("effect").loc[["direct", "indirect", "total", "overall"]]
    return pd.DataFrame({"averted": -1000 * d["mean"], "lower": -1000 * d["hi"],
                         "upper": -1000 * d["lo"]})


def draw(table, coverage, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    y = range(len(table))[::-1]
    ax.axvline(0, color="#d9d9d9", lw=1)
    ax.hlines(y, table.lower, table.upper, color="#01665E", lw=1.5)
    ax.plot(table.averted, y, "o", color="#01665E")
    ax.set_yticks(list(y), [name.capitalize() for name in table.index])
    ax.set_xlabel(f"Infections averted per 1,000 eligible workers, {coverage}% coverage")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=60000, help="size of the invented population")
    ap.add_argument("--draws", type=int, default=4, help="number of simulated trials")
    ap.add_argument("--coverage", type=int, default=50, choices=(25, 50, 75))
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    a = ap.parse_args()

    for folder in (OUT, POPULATION):
        shutil.rmtree(folder, ignore_errors=True)
    OUT.mkdir()
    runs, tables = OUT / "runs", OUT / "tables"

    step("1/4  Building the population", "synthetic/make_population.py", "--out", POPULATION, "--n", a.n)
    step("2/4  Building the contact matrix", "wfh_trial/contacts/build_contact_matrix.py",
         "--population-dir", POPULATION)
    write_checkpoint(OUT / "checkpoint.pt")
    step(f"3/4  Simulating {a.draws} trials, each with and without the intervention",
         "wfh_trial/run_trial.py", "--config", CONFIG, "--checkpoint", OUT / "checkpoint.pt",
         "--n-runs", a.draws, "--arms", f"baseline,trial_{a.coverage}", "--device", a.device, "--out", runs)
    step("4/4  Estimating effects", "wfh_trial/read_trial.py", "--runs", runs, "--out", tables,
         "--min-n", 50)

    table = effects(tables, a.coverage)
    table.round(2).to_csv(OUT / "effects.csv")
    draw(table, a.coverage, OUT / "effects.png")
    print(f"\nInfections averted per 1,000 eligible workers at {a.coverage}% coverage\n")
    for name, r in table.iterrows():
        print(f"  {name.capitalize():<10}{r.averted:6.1f}   ({r.lower:.1f} to {r.upper:.1f})")
    print("\nThe population is invented, so these numbers say nothing about Denmark.")
    print("Saved: demo_output/effects.csv, demo_output/effects.png")


if __name__ == "__main__":
    main()

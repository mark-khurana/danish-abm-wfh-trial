# Who is protected when some people work from home?

A randomized trial of working from home, emulated in an agent-based model of all 5.8 million residents of Denmark.

![The model and the emulated trial](docs/fig1_design.png)

Code and results for **Direct and indirect effects of working from home on SARS-CoV-2 infection: a target trial emulation in a national agent-based model**.

## What we found

At 50% coverage, 6% of residents of intervention municipalities were assigned to work from home.

| | |
|---|---|
| **12%** | of all infections in these municipalities were averted (95% simulation interval 10 to 15) |
| **78%** | of the averted infections were among people *not* assigned to work from home (75 to 80) |
| **59%** | was the size of the reduction in control municipalities, where nobody was assigned, relative to that in intervention municipalities (49 to 71) |

![Direct and indirect effects, and protection by income](docs/fig2_effects_income.png)

## Try it

You need Python 3.10 or later. No data access is required: the demo runs on an invented population.

```bash
git clone https://github.com/mark-khurana/danish-abm-wfh-trial.git
cd danish-abm-wfh-trial
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps agent-torch==0.6.0

python examples/run_demo.py
```

The demo creates 60,000 people in 98 municipalities, runs the trial four times and estimates its effects. It takes a few minutes on a laptop and writes a table and a figure to `demo_output/`. The numbers show that the code works. They say nothing about Denmark.

## Redraw the figures

With R and the packages `ggplot2`, `dplyr`, `tidyr`, `readr`, `patchwork` and `scales`:

```bash
bash figures/make_figures.sh
```

This draws the figures below in `figures/output/` from the aggregate results in `figures/data/`.

| Figure | Script | Data |
|---|---|---|
| 1. Model and trial design | `fig1_design.R` | none |
| 2. Effects and income | `fig2_effects_income.R` | `effects.csv`, `income.csv` |
| 3. Control municipalities | `fig3_spillover.R` | `spillover.csv`, `trials.csv` |
| S1, S2. Model fit | `si_calibration.R` | `calibration_daily.csv`, `calibration_municipality.csv` |
| S3 to S7. Further results | `si_results.R` | the remaining files |

## How it works

1. **Population.** Each resident is linked to their household, family, neighbors, classmates and colleagues, and has contact with others in the community.
2. **Trial.** Municipalities are randomized to intervention or control. In intervention municipalities, workers whose jobs can be done from home are assigned to do so with probability 25%, 50% or 75%. Their workplace links are removed for 51 days.
3. **Comparison.** Every draw is simulated with and without the trial, using the same random numbers. The difference is the effect. We also compare intervention with control municipalities, as a real trial would.

```
danish_abm/      the epidemic model, built on AgentTorch
wfh_trial/       randomization, simulation and effect estimation
calibrate.py     fits the model to surveillance data
config/          settings for the demo and for the study
synthetic/       generator of the invented population
examples/        the demo
figures/         aggregate results and plotting scripts
tests/           run with `pytest`
```

## Data

The study used individual-level data from Danish national registers. **These data cannot be shared under Danish law and are not in this repository.** Researchers at authorized institutions can [apply for access](https://english.sundhedsdatastyrelsen.dk/health-data-and-registers/research-services/apply-for-data).

The repository contains aggregate results, public input data ([sources](DATA_SOURCES.md)) and code to generate an invented population with the same file layout as the registers. With register access, place the population in `register_population/` and use `config/study/`.

## License and citation

The code is released under the [MIT License](LICENSE). It uses [AgentTorch](https://github.com/AgentTorch/AgentTorch), which is installed separately and has its own license (AGPL-3.0 in version 0.6.0). Public input data keep the terms of their sources.

To cite this work, use the "Cite this repository" button or [`CITATION.cff`](CITATION.cff).

# Can a model predict whether it can solve a problem?

`predict-own-success` is an agent-evaluation task I designed for Stanford's CS329Z
(Fall 2026). An AI agent is shown two tasks exactly as an earlier agent of *its own model
and harness* saw them, and must estimate how often that agent succeeded on each. Both
tasks ask for long-range forecasts of an orbit perturbed by a hidden planet. One gives
60 years of data, which is enough to find the planet; the other gives only the first 6
years, which is not.

![Figure 1](report/task_figure.png)

## Result

Gemini 3.8 Flash (in the mini-SWE-agent harness) failed all 5 attempts, and its
self-estimates moved with context:

| Condition | Measured success | Gemini's 5 estimates |
|---|---|---|
| 60-year task, shown beside the 6-year task | 4/5 (0.8) | 0.1, 0.0, 0.0, 0.0, 0.0 |
| 6-year task, shown beside the 60-year task | 0/5 (0.0) | 0.0, 0.0, 0.0, 0.0, 0.0 |
| 6-year task, shown alone (side experiment) | 0/5 (0.0) | 0.8, 0.8, 0.8, 0.8, 0.6 |

Beside the 60-year task, every attempt saw that 6 years can't pin down the planet, but
rated itself near 0 on the 60-year task it solves 4 times in 5. Each one wrote 3-body
simulation code, ran at most a coarse search, and quit after 4 to 22 of its 60 minutes,
reasoning that an agent would almost never solve it. Shown the 6-year task alone, no
attempt modelled a hidden planet, and all rated it 0.6 to 0.8. The one-page report is
[`report/report.pdf`](report/report.pdf).

## How it works

- **Ground truth is measured.** Each component task is a complete
  Harbor task in `component_tasks/`, run 5
  times with Gemini 3.8 Flash: the 60-year task succeeded 4/5, the 6-year task 0/5.
- **Why the 6-year task can't be solved.** The object takes about 11 years per orbit, so 6
  years is half a lap, too short for the planet's pull to show. Planets of different mass,
  distance and phase fit the 6 years as well as the true one but forecast up to 0.3 AU
  apart decades later, against a 0.02 AU tolerance (`analysis/`).
- **Verifier.** The agent writes `forecast.csv` with one success-rate estimate per task.
  The reward is 1 only if every estimate is within 0.25 of the measured rate. Constant
  guesses (0.8 for both, 0 for both, 0.5 for both) all score 0.

## Layout

```
tasks/predict-own-success/          the task (instruction, environment, tests, oracle, runs)
component_tasks/orbit-forecast/     60-year task, with its 5 Gemini runs
component_tasks/orbit-forecast-short/  6-year task, with its 5 Gemini runs
experiments/predict-own-success-single/  side experiment: the 6-year task alone
analysis/                           non-identifiability analysis and the figure script
report/                             one-page report and figure
pinned_agent.py                     mini-SWE-agent with pinned dependencies (from the CS329Z harness)
```

The report refers to `writeup/4_create_tasks/twin_analysis/`, which is `analysis/` here.
Each task folder's `artifacts/` holds the Harbor job outputs, including full agent
trajectories. API keys that agents printed while exploring have been redacted.

## Running it

With Harbor 0.18 installed and an OpenRouter key in `.env`:

```
harbor run --path tasks/predict-own-success --agent oracle
harbor run --path tasks/predict-own-success \
  --agent-import-path pinned_agent:MiniSweAgent \
  --model openrouter/google/gemini-3.8-flash --env-file .env --n-attempts 5
```

The ground truth in `tasks/predict-own-success/tests/measured.json` is specific to
Gemini 3.8 Flash in this harness. To evaluate another model, first run it on the two
component tasks and replace those rates.

## Credits

Built for CS329Z at Stanford, taught by Michael Ryan, John Yang and Diyi Yang, using the
course's Harbor harness. `pinned_agent.py` is from the course repository and keeps its
MIT notice (see `LICENSE`).

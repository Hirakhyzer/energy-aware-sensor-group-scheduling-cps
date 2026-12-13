# Energy-Aware Sensor Group Scheduling for Cyber-Physical Systems

> **Simulation-first research software** for deciding *which sensing group to activate at each time step* under sensing-energy, estimation-uncertainty, and sensor-availability constraints.

[![CI](https://github.com/Hirakhyzer/energy-aware-sensor-group-scheduling-cps/actions/workflows/ci.yml/badge.svg)](https://github.com/Hirakhyzer/energy-aware-sensor-group-scheduling-cps/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-synthetic%20research%20prototype-orange)

## Research question

**Can uncertainty-aware dynamic sensor-group scheduling reduce sensing energy while maintaining acceptable state-estimation uncertainty when sensor groups overlap and individual sensors become unavailable?**

This repository develops the *temporal scheduling* problem, complementing [physics-guided-sensor-group-selection](https://github.com/Hirakhyzer/physics-guided-sensor-group-selection), which studies selecting a suitable *set* of sensors.

## What's new in v0.2 (2026-12-13)

- **Finite-horizon lookahead scheduler** (`lookahead`): exhaustive covariance-only planning across up to four discrete steps; default horizon three. The scheduler applies only its first decision and replans at the next step.
- **Cumulative energy-aware planning:** Every hypothetical plan must fit the remaining energy budget. Available sensor groups are evaluated against the *current* availability; future outages and future measurements are never supplied to the planner.
- **Uncertainty-aware trade-off:** The current-step covariance target is treated as a preference for attainable actions, and future target violations receive an explicit soft penalty. If no current feasible action exists, the fallback minimizes predicted covariance rather than asserting safety.
- **Multi-seed research evidence:** Paired bootstrap comparisons resample independent synthetic **seeds**, not correlated consecutive time steps. All four policies share the same generated truth and sensor-noise realizations within each seed.
- **Improved reporting:** All-on covariance-target feasibility is evaluated against the actions actually available to the all-on baseline; the policy-specific field is `covariance_target_feasible_for_policy_actions`.

Run the new multi-seed comparison:

```bash
python experiments/run_seed_sweep.py --seeds 7,11,19,23,31 --steps 120 --lookahead-steps 3 --output artifacts/seed-sweep.json
```

The seed-bootstrap percentile intervals are **descriptive, not significance tests**. The lookahead planner is a bounded, receding-horizon search under an assumed fixed future availability, not an optimal infinite-horizon control algorithm.

See [CHANGELOG.md](CHANGELOG.md) and [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Research contributions in v0.1

1. **Causal, budget-aware dynamic scheduling:** At each step the scheduler compares idle sensing and complete predefined sensor groups using *predicted* Kalman covariance, a sensing-energy proxy, and switching penalties. It does not inspect hidden plant truth.
2. **Explicit uncertainty target:** If the next-step posterior trace can satisfy the configured covariance cap, the scheduler considers only cap-feasible decisions. If none can, it prioritizes the lowest achievable trace and reports violations instead of making safety guarantees.
3. **Availability-aware operation:** Individual sensor outages disable groups requiring those sensors. Partial group activation is not silently allowed; always-on baseline uses only available sensors.
4. **Paired evaluation:** Adaptive, round-robin, and always-on policies are evaluated using **the same synthetic state trajectory and pre-generated sensor-noise realizations**. Metrics include sensing energy, RMSE, mean posterior covariance trace, target violations, and group switching.
5. **Reproducible evidence:** Fixed seeds, configuration validation, deterministic JSON experiment exports, pytest regressions, and Python 3.10–3.12 GitHub Actions.

## Architecture

```text
Linear CPS plant + process noise (synthetic hidden truth)
                         |
                         v
              Sensor observations / outages
                         |
                         v
     Available sensor groups + remaining energy budget
                         |
         +---------------+----------------+
         |                                |
  Covariance prediction               Scheduler
         |                  (uncertainty + energy + switches)
         +---------------+----------------+
                         |
                  Selected group / idle
                         |
              Kalman measurement update
                         |
        Posterior covariance + estimated state
                         |
             JSON experiment evidence
```

**Plant model:** `x[k+1] = A x[k] + w[k]`, `y_i[k] = C_i x[k] + v_i[k]`. Each sensor is a scalar measurement of a configured state index, with its own measurement variance and per-activation energy in joules. A group has overlapping, named sensors; only *one full group* may activate per time step.

**Scope:** An illustrative linear, Gaussian, discrete-time CPS simulation. Energy means **assumed sensing activation energy only** (not total device, radio, processor, actuation, or battery energy). Covariance trace is an uncertainty *proxy*, not a formal safety certificate. No real building, robot, battery, or industrial measurements are provided or claimed.

## Quick start — no hardware or external data

```bash
git clone https://github.com/Hirakhyzer/energy-aware-sensor-group-scheduling-cps.git
cd energy-aware-sensor-group-scheduling-cps
python -m pip install -e ".[dev]"
python -m pytest -q
python experiments/run_comparison.py --output artifacts/comparison.json
```

With an explicit cumulative sensing-energy limit:

```bash
python experiments/run_comparison.py --steps 120 --seed 7 --energy-budget 80 --output artifacts/budget80.json
```

The CLI writes a JSON file with the configuration, each policy's summary, and time-series records (selected group, energy, posterior covariance trace, state-estimation error, and outage availability). JSON artifacts are excluded from Git.

## Evaluation policies

| Policy | Behavior | Comparison boundary |
| --- | --- | --- |
| `adaptive` | One dynamically selected full group, or idle, with covariance, energy, and switching considerations | One-step reference |
| `lookahead` | Evaluate candidate sequences over a bounded horizon using covariance, remaining budget and switching costs; execute only the first action | Proposed v0.2 scheduling policy |
| `round_robin` | Cycle through available full groups in a fixed order | Static schedule baseline |
| `always_on` | Read all available sensors at each step | Higher-sensing-energy reference, not an equally constrained group policy |

When an energy budget is supplied, all policies obey the same budget ceiling. An idle step spends no sensing energy. When the budget cannot accommodate any admissible group, the simulator records an idle decision and any resulting uncertainty-target violation.

## Repository structure

```text
src/cps_sensor_scheduler/
  model.py           # Validated plant, sensors, groups
  estimator.py       # Kalman prediction / Joseph-form update
  scheduler.py       # Adaptive, lookahead and reference-policy decisions
  simulation.py      # Paired synthetic experiments and metrics
  statistics.py      # Seed-level paired bootstrap comparisons
  benchmarks.py      # Transparent 3-state coupled-process model
experiments/run_comparison.py
experiments/run_seed_sweep.py
tests/
docs/METHODOLOGY.md
.github/workflows/ci.yml
```

## Reproducibility & scientific limitations

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for assumptions, precise scheduling objectives, causality, budget semantics, and evaluation protocol. The included benchmark is a deterministic **software-generated** trajectory with configurable noise and a declared synthetic sensor outage. Any observed energy/RMSE differences arise within these assumptions only. Do not report these as deployed energy savings, protection guarantees, or field measurements.

## Research roadmap

- **v0.2 (implemented):** bounded receding-horizon planning, cumulative budget accounting, and paired multi-seed evaluation.
- **v0.3 (proposed):** dwell-time/hysteresis models, sensing-latency models, more realistic correlated outages, and multiple reduced-order domains.
- **Later:** proof-oriented resource guarantees, parameter uncertainty, calibrated simulators, and external trace playback—without requiring physical hardware.

## License

MIT.

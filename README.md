# Energy-Aware Sensor Group Scheduling for Cyber-Physical Systems

> **Simulation-first research software** for deciding *which sensing group to activate at each time step* under sensing-energy, estimation-uncertainty, and sensor-availability constraints.

[![CI](https://github.com/Hirakhyzer/energy-aware-sensor-group-scheduling-cps/actions/workflows/ci.yml/badge.svg)](https://github.com/Hirakhyzer/energy-aware-sensor-group-scheduling-cps/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-synthetic%20research%20prototype-orange)

## Research question

**Can uncertainty-aware dynamic sensor-group scheduling reduce sensing energy while maintaining acceptable state-estimation uncertainty when sensor groups overlap and individual sensors become unavailable?**

This repository develops the *temporal scheduling* problem, complementing [physics-guided-sensor-group-selection](https://github.com/Hirakhyzer/physics-guided-sensor-group-selection), which studies selecting a suitable *set* of sensors.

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
| `adaptive` | One dynamically selected full group, or idle, with covariance, energy, and switching considerations | Main algorithm |
| `round_robin` | Cycle through available full groups in a fixed order | Static schedule baseline |
| `always_on` | Read all available sensors at each step | Higher-sensing-energy reference, not an equally constrained group policy |

When an energy budget is supplied, all policies obey the same budget ceiling. An idle step spends no sensing energy. When the budget cannot accommodate any admissible group, the simulator records an idle decision and any resulting uncertainty-target violation.

## Repository structure

```text
src/cps_sensor_scheduler/
  model.py           # Validated plant, sensors, groups
  estimator.py       # Kalman prediction / Joseph-form update
  scheduler.py       # Adaptive and baseline decisions
  simulation.py      # Paired synthetic experiments and metrics
  benchmarks.py      # Transparent 3-state coupled-process model
experiments/run_comparison.py
tests/
docs/METHODOLOGY.md
.github/workflows/ci.yml
```

## Reproducibility & scientific limitations

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for assumptions, precise scheduling objectives, causality, budget semantics, and evaluation protocol. The included benchmark is a deterministic **software-generated** trajectory with configurable noise and a declared synthetic sensor outage. Any observed energy/RMSE differences arise within these assumptions only. Do not report these as deployed energy savings, protection guarantees, or field measurements.

## Research roadmap

- **v0.2:** uncertainty-aware long-horizon planning, dwell-time/hysteresis, sensing-latency models, and sensitivity sweeps.
- **v0.3:** multi-domain reduced-order simulations and more realistic correlated outages.
- **Later:** proof-oriented resource guarantees, parameter uncertainty, calibrated simulators, and external trace playback—without requiring physical hardware.

## License

MIT.

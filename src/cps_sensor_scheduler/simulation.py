"""Paired synthetic CPS experiments with four causal scheduling policies."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt

import numpy as np

from .benchmarks import coupled_process
from .estimator import predict, update
from .model import LinearCPS, finite_real, nonnegative_integer
from .scheduler import SchedulerConfig, select_action

POLICIES = ("adaptive", "lookahead", "round_robin", "always_on")


@dataclass(frozen=True)
class Outage:
    sensor: str
    start_step: int
    end_step: int

    def __post_init__(self) -> None:
        if not isinstance(self.sensor, str) or not self.sensor.strip():
            raise ValueError("outage sensor must be named")
        nonnegative_integer(self.start_step, "start_step")
        nonnegative_integer(self.end_step, "end_step")
        if self.start_step >= self.end_step:
            raise ValueError("outage must satisfy start_step < end_step")


@dataclass(frozen=True)
class ScenarioConfig:
    steps: int = 120
    seed: int = 7
    outages: tuple[Outage, ...] = (Outage("flow", 40, 65),)
    energy_budget_j: float | None = None

    def __post_init__(self) -> None:
        nonnegative_integer(self.steps, "steps", positive=True)
        nonnegative_integer(self.seed, "seed")
        object.__setattr__(self, "outages", tuple(self.outages))
        if self.energy_budget_j is not None:
            finite_real(self.energy_budget_j, "energy_budget_j", nonnegative=True)


def _generate_observations(
    system: LinearCPS, scenario: ScenarioConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-generate one state/noise realization shared by every policy."""
    rng = np.random.default_rng(scenario.seed)
    state = np.linspace(0.15, 0.60, system.dimension)
    truth = np.empty((scenario.steps, system.dimension), dtype=float)
    process_noise = rng.multivariate_normal(
        np.zeros(system.dimension), system.Q, size=scenario.steps
    )
    for step in range(scenario.steps):
        state = system.A @ state + process_noise[step]
        truth[step] = state

    sensor_noise = rng.standard_normal((scenario.steps, len(system.sensors)))
    observations = np.column_stack([
        truth[:, sensor.state_index] + sqrt(sensor.noise_variance) * sensor_noise[:, idx]
        for idx, sensor in enumerate(system.sensors)
    ])
    if not np.isfinite(truth).all() or not np.isfinite(observations).all():
        raise ValueError("simulated plant or sensor trajectory became nonfinite")
    return truth, observations


def _run_policy(
    system: LinearCPS,
    scenario: ScenarioConfig,
    scheduler: SchedulerConfig,
    policy: str,
    truth: np.ndarray,
    observations: np.ndarray,
) -> dict:
    state_estimate = np.zeros(system.dimension, dtype=float)
    covariance = np.eye(system.dimension, dtype=float)
    indices = {sensor.name: idx for idx, sensor in enumerate(system.sensors)}
    total_energy = 0.0
    previous_group: str | None = None
    switching_count = 0
    violations = 0
    infeasible_count = 0
    records = []

    for step in range(scenario.steps):
        available = tuple(
            sensor.name for sensor in system.sensors
            if not any(outage.sensor == sensor.name
                       and outage.start_step <= step < outage.end_step
                       for outage in scenario.outages)
        )
        x_prior, P_prior = predict(state_estimate, covariance, system.A, system.Q)
        remaining = None if scenario.energy_budget_j is None else max(
            0.0, scenario.energy_budget_j - total_energy
        )
        decision = select_action(
            system, P_prior, available,
            step=step, policy=policy, config=scheduler,
            previous_group=previous_group, remaining_energy_j=remaining,
            steps_remaining=scenario.steps - step,
        )
        H, R = system.observation_model(decision.sensors)
        measured = observations[step, [indices[name] for name in decision.sensors]]
        state_estimate, covariance = update(x_prior, P_prior, H, R, measured)
        posterior_trace = float(np.trace(covariance))
        error = float(np.linalg.norm(state_estimate - truth[step]))
        total_energy += decision.energy_j
        if step > 0 and decision.group != previous_group:
            switching_count += 1
        previous_group = decision.group
        violation = (
            scheduler.covariance_trace_limit is not None
            and posterior_trace > scheduler.covariance_trace_limit + 1e-12
        )
        violations += int(violation)
        infeasible_count += int(decision.cap_feasible is False)
        records.append({
            "step": step,
            "group": decision.group,
            "active_sensors": list(decision.sensors),
            "available_sensors": list(available),
            "step_energy_j": decision.energy_j,
            "cumulative_energy_j": total_energy,
            "predicted_posterior_covariance_trace": decision.predicted_posterior_trace,
            "posterior_covariance_trace": posterior_trace,
            "covariance_target_violated": bool(violation),
            "covariance_target_feasible_for_policy_actions": decision.cap_feasible,
            "state_error_l2": error,
            "truth": truth[step].tolist(),
            "estimated_state": state_estimate.tolist(),
        })

    sq_error = sum((np.asarray(row["estimated_state"]) - np.asarray(row["truth"])) ** 2
                   for row in records)
    rmse = float(np.sqrt(sq_error.mean() / len(records)))
    summary = {
        "steps": scenario.steps,
        "total_sensing_energy_j": total_energy,
        "state_rmse": rmse,
        "mean_posterior_covariance_trace": float(np.mean([
            row["posterior_covariance_trace"] for row in records
        ])),
        "covariance_target_violation_steps": violations,
        "covariance_target_infeasible_steps": infeasible_count,
        "group_switches": switching_count,
        "idle_steps": sum(row["group"] is None for row in records),
    }
    return {"summary": summary, "trace": records}


def run_comparison(
    system: LinearCPS | None = None,
    scenario: ScenarioConfig | None = None,
    scheduler: SchedulerConfig | None = None,
) -> dict:
    """Run all three policies against the exact same synthetic trajectory."""
    system = system if system is not None else coupled_process()
    scenario = scenario if scenario is not None else ScenarioConfig()
    scheduler = scheduler if scheduler is not None else SchedulerConfig()
    unknown = set(outage.sensor for outage in scenario.outages) - set(system.sensor_by_name)
    if unknown:
        raise ValueError(f"unknown outage sensors: {sorted(unknown)}")
    truth, observations = _generate_observations(system, scenario)
    policies = {
        policy: _run_policy(system, scenario, scheduler, policy, truth, observations)
        for policy in POLICIES
    }
    base = policies["always_on"]["summary"]["total_sensing_energy_j"]
    adaptive_energy = policies["adaptive"]["summary"]["total_sensing_energy_j"]
    lookahead_energy = policies["lookahead"]["summary"]["total_sensing_energy_j"]
    comparison = {
        "adaptive_energy_reduction_vs_always_on_fraction": (
            (base - adaptive_energy) / base if base > 0 else None
        ),
        "lookahead_energy_reduction_vs_always_on_fraction": (
            (base - lookahead_energy) / base if base > 0 else None
        ),
        "lookahead_minus_adaptive_rmse": (
            policies["lookahead"]["summary"]["state_rmse"]
            - policies["adaptive"]["summary"]["state_rmse"]
        ),
    }
    return {
        "protocol": "paired-synthetic-sensor-group-scheduling-v0.2",
        "boundary": "Synthetic reduced-order linear CPS. Energy is assumed sensing activation energy only; covariance is not a formal safety guarantee.",
        "scenario": {
            "steps": scenario.steps,
            "seed": scenario.seed,
            "outages": [asdict(outage) for outage in scenario.outages],
            "energy_budget_j": scenario.energy_budget_j,
        },
        "scheduler": asdict(scheduler),
        "model": {
            "A": system.A.tolist(),
            "Q": system.Q.tolist(),
            "sensors": [asdict(sensor) for sensor in system.sensors],
            "groups": [asdict(group) for group in system.groups],
        },
        "comparison": comparison,
        "policies": policies,
    }

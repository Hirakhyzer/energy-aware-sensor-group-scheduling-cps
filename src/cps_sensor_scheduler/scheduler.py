"""Causal energy-aware group scheduling and auditable reference policies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimator import forecast_posterior_covariance
from .model import LinearCPS, finite_real, nonnegative_integer


@dataclass(frozen=True)
class SchedulerConfig:
    uncertainty_weight: float = 1.0
    energy_weight: float = 0.045
    switching_weight: float = 0.01
    covariance_trace_limit: float | None = 0.20

    def __post_init__(self) -> None:
        for name in ("uncertainty_weight", "energy_weight", "switching_weight"):
            finite_real(getattr(self, name), name, nonnegative=True)
        if self.covariance_trace_limit is not None:
            finite_real(self.covariance_trace_limit, "covariance_trace_limit", positive=True)


@dataclass(frozen=True)
class Decision:
    group: str | None
    sensors: tuple[str, ...]
    energy_j: float
    predicted_posterior_trace: float
    cap_feasible: bool | None


def select_action(
    system: LinearCPS,
    predicted_covariance: np.ndarray,
    available_sensors: tuple[str, ...],
    *,
    step: int,
    policy: str = "adaptive",
    config: SchedulerConfig = SchedulerConfig(),
    previous_group: str | None = None,
    remaining_energy_j: float | None = None,
) -> Decision:
    """Choose from causal covariance, known availability, and remaining budget.

    The scheduler has no access to hidden states, measurements, or future noise.
    Group choices require every group member to be available; idle always exists.
    Baseline all-on uses all available sensors and is not group-limited.
    """
    nonnegative_integer(step, "step")
    if policy not in {"adaptive", "round_robin", "always_on"}:
        raise ValueError("unsupported scheduling policy")
    if len(set(available_sensors)) != len(available_sensors):
        raise ValueError("available_sensors must be unique")
    if set(available_sensors) - set(system.sensor_by_name):
        raise ValueError("available_sensors contains unknown sensor")
    if previous_group is not None and previous_group != "all-available" and previous_group not in {g.name for g in system.groups}:
        raise ValueError("previous_group is unknown")
    if remaining_energy_j is not None:
        finite_real(remaining_energy_j, "remaining_energy_j", nonnegative=True)

    P = np.asarray(predicted_covariance, dtype=float)
    if P.shape != (system.dimension, system.dimension):
        raise ValueError("predicted_covariance dimension mismatch")
    # Also check covariance validity even when the selected action is idle.
    idle_H, idle_R = system.observation_model(())
    idle_trace = float(np.trace(forecast_posterior_covariance(P, idle_H, idle_R)))
    available = set(available_sensors)
    cap = config.covariance_trace_limit

    def candidate(group: str | None, names: tuple[str, ...]) -> Decision:
        cost = system.sensing_energy(names)
        H, R = system.observation_model(names)
        trace = float(np.trace(forecast_posterior_covariance(P, H, R)))
        return Decision(group, names, cost, trace, None)

    def affordable(names: tuple[str, ...]) -> bool:
        return remaining_energy_j is None or system.sensing_energy(names) <= remaining_energy_j

    idle = Decision(None, (), 0.0, idle_trace, None)
    available_groups = [
        candidate(group.name, group.members)
        for group in system.groups
        if set(group.members).issubset(available) and affordable(group.members)
    ]
    # Cap feasibility is relative to the available, budget-feasible actions.
    cap_feasible = None if cap is None else any(
        item.predicted_posterior_trace <= cap for item in [idle, *available_groups]
    )

    def finalize(item: Decision) -> Decision:
        return Decision(item.group, item.sensors, item.energy_j,
                        item.predicted_posterior_trace, cap_feasible)

    if policy == "always_on":
        names = tuple(sensor.name for sensor in system.sensors if sensor.name in available)
        return finalize(candidate("all-available", names) if names and affordable(names) else idle)
    if policy == "round_robin":
        for offset in range(len(system.groups)):
            group = system.groups[(step + offset) % len(system.groups)]
            match = next((item for item in available_groups if item.group == group.name), None)
            if match is not None:
                return finalize(match)
        return finalize(idle)

    options = [idle, *available_groups]
    if cap is not None:
        feasible = [item for item in options if item.predicted_posterior_trace <= cap]
        if feasible:
            options = feasible
        else:
            # An unsatisfiable cap is never represented as a safety guarantee.
            # Prioritize minimizing uncertainty, then energy, if no action can meet it.
            return finalize(min(options, key=lambda item: (
                item.predicted_posterior_trace, item.energy_j, item.group or ""
            )))
    best = min(options, key=lambda item: (
        config.uncertainty_weight * item.predicted_posterior_trace
        + config.energy_weight * item.energy_j
        + config.switching_weight * (step > 0 and item.group != previous_group),
        item.energy_j,
        item.group or "",
    ))
    return finalize(best)

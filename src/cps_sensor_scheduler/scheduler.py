"""Causal one-step and finite-horizon energy-aware sensor-group scheduling."""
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
    lookahead_steps: int = 3
    target_violation_weight: float = 4.0

    def __post_init__(self) -> None:
        for name in ("uncertainty_weight", "energy_weight", "switching_weight",
                     "target_violation_weight"):
            finite_real(getattr(self, name), name, nonnegative=True)
        if self.covariance_trace_limit is not None:
            finite_real(self.covariance_trace_limit, "covariance_trace_limit", positive=True)
        horizon = nonnegative_integer(self.lookahead_steps, "lookahead_steps", positive=True)
        if horizon > 4:
            raise ValueError("lookahead_steps must be <= 4 to bound exhaustive search")


@dataclass(frozen=True)
class Decision:
    group: str | None
    sensors: tuple[str, ...]
    energy_j: float
    predicted_posterior_trace: float
    cap_feasible: bool | None


def _candidates(
    system: LinearCPS,
    prior: np.ndarray,
    available: set[str],
    budget: float | None,
) -> list[tuple[Decision, np.ndarray]]:
    """Return complete, available, budget-feasible groups and an idle action."""
    options: list[tuple[Decision, np.ndarray]] = []
    for group, names in [(None, ()), *(
        (group.name, group.members) for group in system.groups
    )]:
        if not set(names).issubset(available):
            continue
        cost = system.sensing_energy(names)
        if budget is not None and cost > budget + 1e-12:
            continue
        H, R = system.observation_model(names)
        posterior = forecast_posterior_covariance(prior, H, R)
        trace = float(np.trace(posterior))
        options.append((Decision(group, names, cost, trace, None), posterior))
    return options


def _stage_cost(item: Decision, previous: str | None, step: int,
                config: SchedulerConfig) -> float:
    cost = (config.uncertainty_weight * item.predicted_posterior_trace
            + config.energy_weight * item.energy_j
            + config.switching_weight * (step > 0 and item.group != previous))
    if config.covariance_trace_limit is not None:
        cost += config.target_violation_weight * max(
            item.predicted_posterior_trace - config.covariance_trace_limit, 0.0
        )
    return cost


def _lookahead(
    system: LinearCPS, prior: np.ndarray, available: set[str],
    budget: float | None, previous: str | None, step: int,
    config: SchedulerConfig, horizon: int,
    first_options: list[tuple[Decision, np.ndarray]],
) -> Decision:
    """Exhaustive receding-horizon covariance search over a bounded horizon.

    Only the first planned group is executed; the next simulation step replans
    with fresh *current* availability and updated posterior covariance.
    Future availability is assumed unchanged. No future outages, random
    observations, or true state values are passed to the planner.
    """
    def forecast(P: np.ndarray) -> np.ndarray:
        result = system.A @ P @ system.A.T + system.Q
        result = (result + result.T) * 0.5
        if not np.isfinite(result).all():
            raise ValueError("non-finite planning covariance")
        return result

    def future_cost(P: np.ndarray, last: str | None, remaining: float | None,
                    future_step: int, depth: int) -> float:
        if depth == 0:
            return 0.0
        next_prior = forecast(P)
        options = _candidates(system, next_prior, available, remaining)
        best = float("inf")
        for option, posterior in options:
            next_budget = None if remaining is None else max(0.0, remaining - option.energy_j)
            total = _stage_cost(option, last, future_step, config)
            if depth > 1:
                total += future_cost(posterior, option.group, next_budget,
                                     future_step + 1, depth - 1)
            best = min(best, total)
        return best

    best_rank: tuple[float, float, str] | None = None
    best_decision: Decision | None = None
    for item, posterior in first_options:
        next_budget = None if budget is None else max(0.0, budget - item.energy_j)
        total = _stage_cost(item, previous, step, config)
        if horizon > 1:
            total += future_cost(posterior, item.group, next_budget, step + 1, horizon - 1)
        rank = (total, item.energy_j, item.group or "")
        if best_rank is None or rank < best_rank:
            best_rank, best_decision = rank, item
    assert best_decision is not None
    return best_decision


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
    steps_remaining: int | None = None,
) -> Decision:
    """Select one group without accessing plant truth or future outage schedules.

    The finite-horizon lookahead policy assumes current availability persists,
    enforces the *same cumulative budget* on every hypothetical plan, and only
    executes its first action before replanning.
    """
    nonnegative_integer(step, "step")
    if policy not in {"adaptive", "lookahead", "round_robin", "always_on"}:
        raise ValueError("unsupported scheduling policy")
    if len(set(available_sensors)) != len(available_sensors):
        raise ValueError("available_sensors must be unique")
    available = set(available_sensors)
    if available - set(system.sensor_by_name):
        raise ValueError("available_sensors contains unknown sensor")
    if previous_group is not None and previous_group != "all-available" and previous_group not in {g.name for g in system.groups}:
        raise ValueError("previous_group is unknown")
    if remaining_energy_j is not None:
        finite_real(remaining_energy_j, "remaining_energy_j", nonnegative=True)
    if steps_remaining is not None:
        nonnegative_integer(steps_remaining, "steps_remaining", positive=True)

    P = np.asarray(predicted_covariance, dtype=float)
    if P.shape != (system.dimension, system.dimension):
        raise ValueError("predicted_covariance dimension mismatch")
    choices = _candidates(system, P, available, remaining_energy_j)
    cap = config.covariance_trace_limit

    # All-on is an intentionally different baseline, not one of the groups.
    # Its cap feasibility must be based on its actual allowed actions.
    if policy == "always_on":
        names = tuple(sensor.name for sensor in system.sensors if sensor.name in available)
        cost = system.sensing_energy(names)
        if names and (remaining_energy_j is None or cost <= remaining_energy_j + 1e-12):
            H, R = system.observation_model(names)
            covariance = forecast_posterior_covariance(P, H, R)
            choice = Decision("all-available", names, cost, float(np.trace(covariance)), None)
        else:
            choice = choices[0][0]
        feasible = None if cap is None else any(
            item.predicted_posterior_trace <= cap
            for item in (choices[0][0], choice)
        )
        return Decision(choice.group, choice.sensors, choice.energy_j,
                        choice.predicted_posterior_trace, feasible)

    feasible = None if cap is None else any(
        item.predicted_posterior_trace <= cap for item, _ in choices
    )

    def finalize(item: Decision) -> Decision:
        return Decision(item.group, item.sensors, item.energy_j,
                        item.predicted_posterior_trace, feasible)

    if policy == "round_robin":
        for offset in range(len(system.groups)):
            wanted = system.groups[(step + offset) % len(system.groups)].name
            for item, _ in choices[1:]:
                if item.group == wanted:
                    return finalize(item)
        return finalize(choices[0][0])

    options = choices
    if cap is not None:
        good = [(item, posterior) for item, posterior in options
                if item.predicted_posterior_trace <= cap]
        if good:
            options = good
        else:
            # When no *current* option meets the target, minimize uncertainty
            # rather than pretending that a hard constraint has been satisfied.
            return finalize(min(
                (item for item, _ in choices),
                key=lambda item: (item.predicted_posterior_trace,
                                  item.energy_j, item.group or ""),
            ))
    if policy == "lookahead":
        horizon = min(config.lookahead_steps, steps_remaining or config.lookahead_steps)
        return finalize(_lookahead(system, P, available, remaining_energy_j,
                                   previous_group, step, config, horizon, options))

    return finalize(min(
        (item for item, _ in options),
        key=lambda item: (
            _stage_cost(item, previous_group, step, config),
            item.energy_j,
            item.group or "",
        ),
    ))

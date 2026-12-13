import numpy as np
import pytest

from cps_sensor_scheduler.benchmarks import coupled_process
from cps_sensor_scheduler.scheduler import SchedulerConfig, select_action


def test_group_only_draws_available_sensors_and_respects_budget():
    system = coupled_process()
    result = select_action(
        system, np.eye(3), ("pressure", "level", "flow_backup"),
        step=7, remaining_energy_j=0.9,
    )
    assert set(result.sensors).issubset({"pressure", "level", "flow_backup"})
    assert result.energy_j <= 0.9
    assert result.group in {"backup-coverage", None}


def test_no_budget_requires_idle():
    system = coupled_process()
    result = select_action(
        system, np.eye(3), tuple(s.name for s in system.sensors),
        step=0, remaining_energy_j=0.0,
    )
    assert result.group is None
    assert result.energy_j == 0.0


def test_all_on_selects_every_available_sensor():
    system = coupled_process()
    selection = select_action(system, np.eye(3), ("pressure", "level"), step=0, policy="always_on")
    assert selection.group == "all-available"
    assert selection.sensors == ("pressure", "level")
    assert selection.energy_j == pytest.approx(1.0)


def test_posterior_covariance_trace_not_below_zero():
    system = coupled_process()
    result = select_action(system, np.eye(3), ("pressure", "level"), step=0)
    assert result.predicted_posterior_trace >= 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True])
def test_budget_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        select_action(coupled_process(), np.eye(3), ("pressure",), step=0, remaining_energy_j=bad)


def test_invalid_covariance_weight_rejected():
    with pytest.raises(ValueError):
        SchedulerConfig(energy_weight=float("nan"))


def test_cap_feasibility_reflects_available_and_affordable_choices():
    system = coupled_process()
    chosen = select_action(
        system, np.eye(3), ("pressure", "level"), step=0,
        config=SchedulerConfig(covariance_trace_limit=0.01),
    )
    assert chosen.cap_feasible is False
    assert chosen.group == "low-power"


def test_lookahead_with_one_step_matches_adaptive_for_same_inputs():
    system = coupled_process()
    kwargs = dict(
        predicted_covariance=np.eye(3) * 0.15,
        available_sensors=tuple(s.name for s in system.sensors),
        step=5,
        remaining_energy_j=5.0,
        previous_group="low-power",
        config=SchedulerConfig(lookahead_steps=1),
    )
    adaptive = select_action(system, policy="adaptive", **kwargs)
    planned = select_action(system, policy="lookahead", **kwargs)
    assert planned == adaptive


def test_lookahead_respects_current_availability_and_total_budget():
    system = coupled_process()
    names = ("pressure", "level", "flow_backup")
    chosen = select_action(system, np.eye(3) * 0.1, names, step=10,
                           policy="lookahead", remaining_energy_j=0.9)
    assert set(chosen.sensors).issubset(names)
    assert chosen.energy_j <= 0.9


def test_lookahead_does_not_accept_invalid_planning_depth():
    with pytest.raises(ValueError, match="lookahead_steps"):
        SchedulerConfig(lookahead_steps=0)
    with pytest.raises(ValueError, match="lookahead_steps"):
        SchedulerConfig(lookahead_steps=10)
    with pytest.raises(ValueError, match="steps_remaining"):
        select_action(coupled_process(), np.eye(3),
                      ("pressure",), step=0, policy="lookahead", steps_remaining=0)


def test_policy_specific_cap_feasibility_for_all_on():
    system = coupled_process()
    # A single full group cannot observe all states well in one step, whereas
    # the all-available baseline observes all distinct state components.
    group = select_action(system, np.eye(3), tuple(s.name for s in system.sensors),
                          step=0, config=SchedulerConfig(covariance_trace_limit=0.11))
    all_on = select_action(system, np.eye(3), tuple(s.name for s in system.sensors),
                           step=0, policy="always_on",
                           config=SchedulerConfig(covariance_trace_limit=0.11))
    assert all_on.predicted_posterior_trace < group.predicted_posterior_trace
    assert all_on.cap_feasible is True

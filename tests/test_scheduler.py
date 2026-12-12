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

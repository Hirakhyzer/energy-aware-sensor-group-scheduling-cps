import numpy as np
import pytest

from cps_sensor_scheduler.benchmarks import coupled_process
from cps_sensor_scheduler.scheduler import SchedulerConfig
from cps_sensor_scheduler.simulation import Outage, ScenarioConfig, run_comparison


def test_run_comparison_is_deterministic_for_fixed_seed():
    scenario = ScenarioConfig(steps=20, seed=13)
    a = run_comparison(scenario=scenario)
    b = run_comparison(scenario=scenario)
    assert a == b
    assert set(a["policies"]) == {"adaptive", "round_robin", "always_on"}


def test_policies_share_exact_same_truth_at_every_step():
    comparison = run_comparison(scenario=ScenarioConfig(steps=15))
    a = comparison["policies"]["adaptive"]["trace"]
    b = comparison["policies"]["always_on"]["trace"]
    assert [row["truth"] for row in a] == [row["truth"] for row in b]
    assert all(np.isfinite(row["state_error_l2"]) for row in a)


def test_energy_budget_never_exceeded_and_idle_fallback():
    budget = 4.0
    result = run_comparison(scenario=ScenarioConfig(steps=30, energy_budget_j=budget))
    for policy in result["policies"].values():
        assert policy["summary"]["total_sensing_energy_j"] <= budget + 1e-9
        assert policy["summary"]["idle_steps"] > 0


def test_sensor_outage_blocks_all_groups_using_failed_sensor():
    scenario = ScenarioConfig(steps=15, outages=(Outage("flow", 3, 10),))
    result = run_comparison(scenario=scenario)
    for policy in result["policies"].values():
        for row in policy["trace"][3:10]:
            assert "flow" not in row["active_sensors"]


def test_covariance_trace_is_finite_and_nonnegative():
    result = run_comparison(scenario=ScenarioConfig(steps=20))
    for policy in result["policies"].values():
        for row in policy["trace"]:
            assert 0 <= row["posterior_covariance_trace"] < float("inf")


def test_no_available_sensors_reports_idling_and_infeasible_cap():
    system = coupled_process()
    outages = tuple(Outage(s.name, 0, 5) for s in system.sensors)
    result = run_comparison(system=system, scenario=ScenarioConfig(steps=5, outages=outages),
                            scheduler=SchedulerConfig(covariance_trace_limit=0.01))
    for policy in result["policies"].values():
        assert policy["summary"]["idle_steps"] == 5
        assert policy["summary"]["total_sensing_energy_j"] == 0
        assert policy["summary"]["covariance_target_violation_steps"] == 5


def test_invalid_scenarios_rejected():
    with pytest.raises(ValueError):
        ScenarioConfig(steps=0)
    with pytest.raises(ValueError):
        ScenarioConfig(energy_budget_j=float("nan"))
    with pytest.raises(ValueError):
        Outage("flow", 5, 4)
    with pytest.raises(ValueError, match="unknown"):
        run_comparison(scenario=ScenarioConfig(steps=5, outages=(Outage("missing", 0, 3),)))

import pytest

from cps_sensor_scheduler.statistics import paired_bootstrap, paired_seed_sweep


def test_bootstrap_uses_matched_seed_level_differences():
    baseline = [0.30, 0.40, 0.35, 0.50]
    candidate = [0.20, 0.25, 0.32, 0.45]
    result = paired_bootstrap(baseline, candidate, samples=500, seed=12)
    assert result.pairs == 4
    assert result.candidate_minus_baseline < 0
    assert result.candidate_win_fraction == 1.0
    assert result.percentile_ci95_upper <= 0
    assert paired_bootstrap(baseline, candidate, samples=500, seed=12) == result


@pytest.mark.parametrize(("baseline", "candidate"), [
    ([1.0], [0.9]),
    ([1, 2], [1]),
    ([1, float("nan")], [0, 0]),
    ([[1, 2], [2, 3]], [[1, 2], [2, 3]]),
])
def test_bootstrap_rejects_unmatched_or_nonfinite_data(baseline, candidate):
    with pytest.raises(ValueError):
        paired_bootstrap(baseline, candidate)


def test_seed_sweep_is_paired_reproducible_and_reports_deltas():
    a = paired_seed_sweep((7, 11), steps=9, energy_budget_j=3.0,
                          lookahead_steps=2, bootstrap_samples=100)
    b = paired_seed_sweep((7, 11), steps=9, energy_budget_j=3.0,
                          lookahead_steps=2, bootstrap_samples=100)
    assert a == b
    assert len(a["records"]) == 2
    result = a["comparisons"]["lookahead_vs_adaptive_state_rmse"]
    assert result["pairs"] == 2
    assert result["candidate_minus_baseline"] == pytest.approx(
        sum(r["policies"]["lookahead"]["state_rmse"]
            - r["policies"]["adaptive"]["state_rmse"]
            for r in a["records"]) / 2
    )
    for record in a["records"]:
        assert set(record["policies"]) == {
            "adaptive", "lookahead", "round_robin", "always_on"
        }
        assert all(p["total_sensing_energy_j"] <= 3.0 + 1e-10
                   for p in record["policies"].values())


def test_seed_sweep_requires_distinct_seed_replicates():
    with pytest.raises(ValueError, match="distinct"):
        paired_seed_sweep((7, 7), steps=5)
    with pytest.raises(ValueError, match="distinct"):
        paired_seed_sweep((7,), steps=5)

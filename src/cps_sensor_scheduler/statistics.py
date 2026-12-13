"""Descriptive paired uncertainty across independent synthetic random seeds."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .model import nonnegative_integer


@dataclass(frozen=True)
class PairedBootstrap:
    pairs: int
    baseline_mean: float
    candidate_mean: float
    candidate_minus_baseline: float
    percentile_ci95_lower: float
    percentile_ci95_upper: float
    candidate_win_fraction: float


def paired_bootstrap(
    baseline: list[float] | np.ndarray,
    candidate: list[float] | np.ndarray,
    *,
    lower_is_better: bool = True,
    samples: int = 1000,
    seed: int = 2026,
) -> PairedBootstrap:
    """Resample matched *seed-level results*, never consecutive time steps.

    The percentile interval is descriptive; a small number of seeds is not a
    guarantee of frequentist coverage or experimental significance.
    """
    n = nonnegative_integer(samples, "samples", positive=True)
    if n < 100:
        raise ValueError("samples must be >= 100")
    nonnegative_integer(seed, "seed")
    x = np.asarray(baseline, dtype=float)
    y = np.asarray(candidate, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or len(x) < 2:
        raise ValueError("paired samples need at least two matched seed-level values")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("paired samples must be finite")

    diff = y - x
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(x), size=(n, len(x)))
    means = diff[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    wins = diff < 0 if lower_is_better else diff > 0
    return PairedBootstrap(
        pairs=len(x),
        baseline_mean=float(x.mean()),
        candidate_mean=float(y.mean()),
        candidate_minus_baseline=float(diff.mean()),
        percentile_ci95_lower=float(lower),
        percentile_ci95_upper=float(upper),
        candidate_win_fraction=float(np.mean(wins)),
    )


def paired_seed_sweep(
    seeds: tuple[int, ...],
    *,
    steps: int = 120,
    energy_budget_j: float | None = None,
    lookahead_steps: int = 3,
    bootstrap_samples: int = 1000,
    outage_start: int = 40,
    outage_end: int = 65,
) -> dict:
    """Repeat matched synthetic comparisons and export seed-level evidence.

    Each seed uses a single shared plant trajectory for every policy.
    """
    from .scheduler import SchedulerConfig
    from .simulation import Outage, ScenarioConfig, run_comparison

    seeds = tuple(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must contain at least two distinct integers")
    for seed in seeds:
        nonnegative_integer(seed, "seed")
    nonnegative_integer(bootstrap_samples, "bootstrap_samples", positive=True)
    if bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be >= 100")

    scheduler = SchedulerConfig(lookahead_steps=lookahead_steps)
    records = []
    for seed in seeds:
        comparison = run_comparison(
            scenario=ScenarioConfig(
                steps=steps,
                seed=seed,
                outages=(Outage("flow", outage_start, outage_end),),
                energy_budget_j=energy_budget_j,
            ),
            scheduler=scheduler,
        )
        records.append({
            "seed": seed,
            "policies": {
                name: policy["summary"] for name, policy in comparison["policies"].items()
            },
        })
    comparisons = {}
    for baseline in ("adaptive", "round_robin", "always_on"):
        for metric in ("state_rmse", "total_sensing_energy_j",
                       "covariance_target_violation_steps"):
            left = [record["policies"][baseline][metric] for record in records]
            right = [record["policies"]["lookahead"][metric] for record in records]
            result = paired_bootstrap(
                left, right, samples=bootstrap_samples,
                seed=2026, lower_is_better=True,
            )
            comparisons[f"lookahead_vs_{baseline}_{metric}"] = asdict(result)
    return {
        "protocol": "paired-seed-sweep-v0.2",
        "boundary": "All observations are synthetic; intervals resample random seeds, not time steps.",
        "steps": steps,
        "seeds": list(seeds),
        "energy_budget_j": energy_budget_j,
        "lookahead_steps": lookahead_steps,
        "bootstrap_samples": bootstrap_samples,
        "outage": {"sensor": "flow", "start_step": outage_start, "end_step": outage_end},
        "records": records,
        "comparisons": comparisons,
    }

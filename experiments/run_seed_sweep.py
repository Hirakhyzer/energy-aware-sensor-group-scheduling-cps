#!/usr/bin/env python3
"""Multi-seed paired comparison, without pseudoreplication of time steps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cps_sensor_scheduler.statistics import paired_seed_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired-seed synthetic CPS scheduler sweep")
    parser.add_argument("--seeds", default="7,11,19,23,31",
                        help="Comma-separated distinct nonnegative integer seeds.")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--energy-budget", type=float)
    parser.add_argument("--lookahead-steps", type=int, default=3)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--outage-start", type=int, default=40)
    parser.add_argument("--outage-end", type=int, default=65)
    parser.add_argument("--output", type=Path, default=Path("artifacts/seed-sweep.json"))
    args = parser.parse_args()

    try:
        seeds = tuple(int(s.strip()) for s in args.seeds.split(","))
    except ValueError as exc:
        parser.error("seeds must be comma-separated integers")
        raise AssertionError("unreachable") from exc

    report = paired_seed_sweep(
        seeds,
        steps=args.steps,
        energy_budget_j=args.energy_budget,
        lookahead_steps=args.lookahead_steps,
        bootstrap_samples=args.bootstrap_samples,
        outage_start=args.outage_start,
        outage_end=args.outage_end,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(seeds)} matched synthetic seeds to {args.output}")
    key = "lookahead_vs_adaptive_state_rmse"
    paired = report["comparisons"][key]
    print(f"Lookahead minus adaptive RMSE: {paired['candidate_minus_baseline']:+.5f} "
          f"(descriptive paired 95% percentile interval "
          f"[{paired['percentile_ci95_lower']:+.5f}, "
          f"{paired['percentile_ci95_upper']:+.5f}])")


if __name__ == "__main__":
    main()

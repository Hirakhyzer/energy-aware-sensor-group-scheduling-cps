#!/usr/bin/env python3
"""Run reproducible, strictly synthetic CPS sensor scheduling comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cps_sensor_scheduler.scheduler import SchedulerConfig
from cps_sensor_scheduler.simulation import Outage, ScenarioConfig, run_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired CPS sensor-group scheduling simulation")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--energy-budget", type=float, default=None,
                        help="Optional cumulative sensing energy budget, joules (same for all policies).")
    parser.add_argument("--lookahead-steps", type=int, default=3,
                        help="Planning horizon for the causal lookahead policy (1..4).")
    parser.add_argument("--covariance-limit", type=float, default=0.20,
                        help="Upper target on predicted posterior covariance trace.")
    parser.add_argument("--outage-sensor", default="flow")
    parser.add_argument("--outage-start", type=int, default=40)
    parser.add_argument("--outage-end", type=int, default=65)
    parser.add_argument("--output", type=Path, default=Path("artifacts/comparison.json"))
    args = parser.parse_args()

    scenario = ScenarioConfig(
        steps=args.steps, seed=args.seed, energy_budget_j=args.energy_budget,
        outages=(Outage(args.outage_sensor, args.outage_start, args.outage_end),),
    )
    scheduler = SchedulerConfig(
        covariance_trace_limit=args.covariance_limit,
        lookahead_steps=args.lookahead_steps,
    )
    evidence = run_comparison(scenario=scenario, scheduler=scheduler)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"Saved synthetic comparison to {args.output}")
    for policy, result in evidence["policies"].items():
        summary = result["summary"]
        print(
            f"{policy:12} energy={summary['total_sensing_energy_j']:.3f} J "
            f"RMSE={summary['state_rmse']:.5f} "
            f"trace={summary['mean_posterior_covariance_trace']:.5f} "
            f"violations={summary['covariance_target_violation_steps']}"
        )


if __name__ == "__main__":
    main()

# Changelog

## v0.2.0 — 2026-12-13

- Add causal, finite-horizon `lookahead` scheduling over complete available sensor groups or idle, with a bounded 1–4-step planning depth.
- Enforce remaining cumulative sensing-energy budgets for *every hypothetical sequence*, while executing only the first chosen action and replanning from the current covariance and availability.
- Include switching cost, predicted covariance, sensing energy, and optional future covariance-target violations in a transparent deterministic objective. Preserve the immediate target feasibility/fallback semantics.
- Keep future availability fixed at its current observed value inside the planner; do not reveal future outage schedules, plant truth or generated measurements.
- Compare `adaptive`, `lookahead`, `round_robin`, and `always_on` using identical synthetic trajectories/noise realizations for each random seed.
- Correct the meaning of all-on cap feasibility (measured against its own admissible actions), and label it in trace output as `covariance_target_feasible_for_policy_actions`.
- Add a seed-level paired bootstrap experiment with descriptive RMSE, sensing-energy, and covariance-violation differences. Avoid treating time steps as independent experimental replicates.
- Add regression tests for one-step consistency, exact energy limits, no future-outage leakage, matched-seed reproducibility, and estimator trace consistency.
- Expand CI with four-policy JSON validation and a deterministic multi-seed smoke test, across Python 3.10–3.12.

**Scope:** All results are from a small illustrative Gaussian linear CPS and assumed sensing-activation energy proxies. No hardware is used, and no physical energy-saving or operational safety guarantees are made.

## v0.1.0 — 2026-12-12

- Initialize validated linear CPS models, grouped sensor definitions, a Joseph-form Kalman estimator, and one-step budget-aware scheduling.
- Add round-robin and always-on references, fixed-seed synthetic observations, explicit outages and JSON experiment output.
- Add unit tests, package metadata, methodology, license, and CI.

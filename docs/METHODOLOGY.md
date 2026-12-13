# Research Methodology and Validity Boundaries

## 1. Scope and contribution

The project's scientific object is **temporal sensor-group scheduling** in a reduced-order linear cyber-physical system. It asks when a group should be activated, rather than only which sensors exist in a permanently deployed selection. All data are synthetic. There is no physical CPS, human subject, or actual battery/sensor energy measurement in v0.2.

The controller's "state" is the filter estimate and predicted covariance. The scheduler never receives ground-truth state or future measurements. It does assume **current availability of each individual sensor is immediately known**; detecting unavailable sensors, communication delay, and health uncertainty remain future work.

## 2. Mathematical model

The plant evolves as:

```text
x[k+1] = A x[k] + w[k],            w[k] ~ N(0,Q)
y_i[k] = h_i x[k] + v_i[k],        v_i[k] ~ N(0,r_i)
```

Each scalar sensor `i` measures exactly one component of the state, incurs `energy_j(i)` joules when activated, and has independent Gaussian noise variance `r_i`. The supplied three-state process model is illustrative, not physically identified. A fixed seed determines all noise realizations, independently of the scheduling policy.

An allowable group is an explicitly declared, nonempty, **complete** set of sensors. Groups may overlap; the cost of activating a group is the sum of its *distinct* member costs. A group is unavailable if any member is unavailable. The scheduler may also choose to **idle**, a zero-energy, no-measurement step.

## 3. Estimation and uncertainty

State estimation uses the linear discrete-time Kalman predict/update cycle. For state covariance `P`:

```text
P- = A P A^T + Q
S  = H P- H^T + R
K  = P- H^T S^{-1}
P+ = (I - K H) P- (I - K H)^T + K R K^T
```

The final line is the Joseph form to help preserve symmetry and positive semidefiniteness numerically. Only *chosen* observations enter the estimator; no unchosen sensor values leak into the filter. The idle action leaves the prediction covariance unchanged.

The uncertainty metric is `tr(P+)`, **not** a reachable-set certificate, physical hazard constraint, or calibrated engineering risk estimate.

## 4. Scheduling objective and feasibility

At each step, candidate actions are the currently available and affordable complete groups plus the idle action. The energy cost of a candidate is the sum of its activated sensors, and switching costs are a **dimensionless optimization penalty**, not a measured radio energy.

For each candidate, the algorithm forecasts the *measurement-independent* posterior covariance. If at least one candidate satisfies `tr(P+) <= covariance_trace_limit`, only those feasible candidates are considered. Within that set the adaptive policy minimizes:

```text
uncertainty_weight * trace(P+) +
energy_weight * sensing_energy_j +
switching_weight * indicator(action_changed)
```

If **none** satisfies the uncertainty target, the algorithm chooses the candidate with the smallest achievable trace, breaking ties by lower sensing energy and group name. A violation remains recorded. **No safety certificate or absolute feasibility guarantee** follows from this heuristic.

Optional `energy_budget_j` is a **cumulative finite-horizon budget**. Every method sees the same limit. The scheduler cannot borrow from later steps.

**v0.2 lookahead policy.** The `lookahead` scheduler exhaustively evaluates sequences of affordable **complete groups or idle** over `min(lookahead_steps, steps_remaining)` steps, with horizon bounded to 1–4 (default 3). Each hypothetical state covariance evolves as `P- = A P+ A^T + Q` and `P+ = JosephUpdate(P-, group)`. The root step receives the actual currently available sensor names and remaining budget. **All hypothetical future steps assume those same sensors remain available**; future outages, noise realizations, or ground truth are not inputs.

At the root, if any eligible action can meet the covariance cap, only those root actions are considered. If none can, the scheduler falls back to the minimum-trace root action and reports the infeasible target. Within the planned horizon, each candidate sequence minimizes the sum of

```text
uncertainty_weight * trace(P+) +
energy_weight * sensing_energy_j +
switching_weight * indicator(action_changed) +
target_violation_weight * max(0, trace(P+) - covariance_trace_limit)
```

When no cap is specified, the last term vanishes. The planner enforces a shared remaining cumulative energy budget over each **hypothetical** action sequence, but only executes the **first** planned action. It replans using current sensor availability and posterior covariance at the next physical step; this is *bounded model-predictive scheduling*, **not** a proof of optimal infinite-horizon energy allocation. The soft penalty on future target violations is not a hard assurance.

The original `adaptive` policy remains a one-step reference policy. `lookahead_steps=1` matches its action selection when supplied identical parameters, and regression tests check that behavior.

## 5. Comparison protocol

- `adaptive`: greedy, target-aware one-step covariance/energy/switching policy; one full group or idle per step.
- `lookahead`: bounded receding-horizon energy-budgeted group planning, applying only the first action before replanning.
- `round_robin`: fixed schedule over full candidate groups, scanning forward from `step % number_of_groups` for the first affordable and available group, otherwise idle.
- `always_on`: all available sensors each step if their total sensing cost fits the *remaining* budget; otherwise idle. This is an unconstrained-sensor-count reference, not a competing single-group algorithm.

**Paired noise:** process disturbances and every sensor's measurement noise are generated **once** and shared across policies. Therefore, differences reflect their selected measurement subsets and control rules, not different random plant trajectories.

**Declared outage:** the default synthetic `flow` outage spans discrete steps 40–64 inclusive; groups needing that sensor are not eligible during this interval. The backup flow sensor remains distinct.

Report each policy's total sensing energy (joules), state RMSE across all state dimensions and steps, mean posterior covariance trace, number of target violations, number of steps where no policy-admissible affordable action could meet the target, number of idle steps, and number of group changes. The JSON time series makes those aggregates auditable. The all-on baseline evaluates feasibility for its own action space (all available sensors or idle), not against the group-only candidates.

The multi-seed evaluation records one **seed-level** result per policy and computes matched lookahead-minus-baseline differences. A descriptive 95% percentile bootstrap resamples whole seed-level observations, **not individual state coordinates or correlated time steps**. Energy and covariance may be deterministic across seeds under this linear covariance-only scheduler, so bootstrap intervals for those metrics can be degenerate. Small seed counts cannot establish statistically reliable population claims.

## 6. Reproduction

```bash
python -m pip install -e ".[dev]"
python -m pytest
python experiments/run_comparison.py --steps 120 --seed 7 --output artifacts/base.json
python experiments/run_comparison.py --steps 120 --seed 7 --energy-budget 80 --lookahead-steps 3 --output artifacts/budget80.json
python experiments/run_seed_sweep.py --seeds 7,11,19,23,31 --steps 120 --lookahead-steps 3 --output artifacts/seed-sweep.json
```

Record the git commit SHA, Python/NumPy versions, command line, seed, outage window, weights, covariance threshold, and budget for each claimed outcome.

## 7. Current limitations

- No calibrated plant model, embedded-device timings, hardware measurements, real sensor-power profiles, or radio/CPU/actuator energy.
- No stochastic sensor-health estimator. Current sensor availability is known exactly by the scheduler.
- No communication latency, cross-correlated measurement noise, non-linear dynamics, actuators, or switching transients.
- No guarantee of hard covariance bounds when feasible actions are absent, and no infinite-horizon scheduling guarantee. The lookahead horizon is capped to bound exhaustive search.
- No formal proof that either adaptive or lookahead heuristics outperform the reference policies on energy, accuracy, or fairness across arbitrary parameterizations.

These limitations must accompany any interpretation of the synthetic experiment. The code demonstrates a reproducible algorithmic study, not experimentally established energy savings or field safety.

# Work-Conserving Thermal MPC Design

This note distills the second deep-research report into the next implementable
controller direction. The core lesson is that thermal credit should not be a hand-tuned
delay counter. It should be a derived short-horizon budget from a thermal model, and the
scheduler should remain work-conserving whenever thermally feasible decode work exists.

## Principle

The scheduler should treat temperature state as part of the feasible action set, not as
a separate after-the-fact pause rule. At every control slot, it should choose among
decode batch growth, prefill chunk admission, concurrency, and defer/reroute actions.
The chosen action should maximize useful LLM work subject to thermal, power, and SLO
constraints.

The most important invariant is:

```text
If the decode queue is non-empty and any decode action is thermally feasible,
the scheduler must not sleep or leave decode capacity idle.
```

That invariant directly targets the current failure mode: the old thermal-credit path
can lower temperature by serializing work, but that destroys useful LLM throughput.

## Thermal Model

Use the existing RC model as the inner controller:

```text
T_next = T_amb + a * (T - T_amb) + beta * P
a = exp(-dt / tau)
beta = R * (1 - a)
tau = R * C
```

Compute effective headroom, not raw headroom:

```text
H_eff = T_safe - (T_hat + lag_s * dTdt_hat + margin_c)
```

This penalizes rising temperature and sensor lag. A GPU at 52 C while heating quickly is
less safe than a GPU at 52 C while cooling.

The one-slot safe power boundary is:

```text
P_allow = (T_budget_next - T_amb - a * (T_hat - T_amb)) / (R * (1 - a))
```

This converts temperature into an action-feasibility check. If an action's predicted
power exceeds `P_allow`, it is infeasible for that slot.

Use leaky thermal debt for optimization and reporting:

```text
D_next = (1 - lambda * dt) * D + dt * max(0, T_hat - T_safe)
```

Cumulative debt is still useful as evidence, but a leaky or recent-window debt signal is
safer for online control because it releases after the GPU recovers.

The derived thermal-credit budget is:

```text
B_joules = dt * max(0, P_allow - P_base)
B_tokens = B_joules / e_good_token
```

That is the clean bridge between physics and serving: thermal headroom becomes the
number of extra useful tokens we can safely buy in the next slot or horizon.

## Action Scorer

For each candidate action, estimate:

- useful token or request gain,
- incremental power,
- predicted temperature rise,
- predicted debt growth,
- TTFT/TPOT risk,
- cooling or facility cost when a rack/site model is available.

The first candidate objective can be:

```text
score(a) =
    useful_tokens_gain(a)
  - alpha * TTFT_risk(a)
  - beta  * TPOT_risk(a)
  - gamma * debt_growth(a)
  - eta   * max(0, predicted_temp(a) - T_safe)
```

subject to:

```text
predicted_power(a) <= P_allow
predicted_temp(a) <= T_budget
```

Tie-breaking should prefer decode work when decode is feasible, then admit the largest
prefill chunk that does not make future decode infeasible.

## Minimal Repo Implementation Plan

1. Add a decode-preserving action scorer to the LLM serving simulator and external
   serving scheduler.
2. Add per-action power/temperature estimates for decode, attention prefill, and MLP
   prefill chunks from existing phase telemetry.
3. Replace fixed prefill delay with thermal-aware chunk sizing: choose the largest
   prefill chunk that preserves the target decode batch under the RC forecast.
4. Add a test invariant that a non-empty decode queue with feasible decode work causes
   no scheduler sleep.
5. Report `H_eff`, `P_allow`, chosen action, predicted temp, predicted debt, and whether
   a decode-preserving bypass happened.

## Implementation Status

Implemented in the simulator on 2026-06-14:

- `thermal-headroom-mpc` now explicitly chooses an admitted decode action before any
  admitted prefill action.
- Decode batch growth is now checked as a combined thermal action: the scheduler may add
  ready decode chunks up to `max_decode_batch_size`, but it rejects a larger decode batch
  when the combined batch's effective predicted temperature exceeds the safe limit.
- MPC has a first debt-pressure and queue-pressure mechanism. Debt pressure lowers the
  temperature target for extra decode-batch growth, and queue pressure can add credit
  when backlog is high.
- MPC also computes deadline-sensitive prefill utility per predicted debt growth:
  imminent decode chunks, deadline pressure, and batch-join opportunity divided by
  predicted thermal debt growth. The current batch-smoke config enables the best small
  positive candidate from `llm_serving_mpc_deadline_utility_sweep`.
- The simulator has off-by-default experimental knobs for adaptive prefill chunk sizing
  plus max-weight and virtual-queue / Lyapunov-style action scoring. These are
  implemented and tested, but current sweeps do not justify promoting them into the
  main smoke config.
- The simulator now has a promoted power-capped execution action. When full-power
  execution would exceed the RC-predicted thermal envelope, MPC may run the phase at a
  lower-power, slower sublinear-throughput point instead of idling. This is the first
  action-set change that improved good requests and energy/token in the current smoke.
- The simulator now models sticky throttle hysteresis with `thermal.throttle_hysteresis_c`.
  Throttling activates at `throttle_temp_c`, releases only below
  `throttle_temp_c - throttle_hysteresis_c`, and reports throttle residency plus
  throttle-risk residency in seconds.
- A `power-cap-only` baseline is now implemented. It keeps FIFO-style ordering but can use the
  same lower-power/slower execution action as MPC when full-power execution would exceed the
  RC-predicted envelope. The main batch smoke shows MPC beating this baseline on good requests
  and thermal debt, so the current signal is not explained by power capping alone.
- The first bounded validation matrix is conditional: MPC beats reactive and the harder thermal-safe
  reference in 4/6 hot scenarios, but seed 17 shows that `power-cap-only` can outperform the
  phase-aware path when FIFO-style batching is already thermally safe. The next controller should
  treat "power-capped FIFO batch" as an action candidate inside MPC, not only as an external
  baseline.
- A default-off pressure-gated FIFO power-cap bypass now tests that idea inside MPC. The useful
  version is not the raw bypass and not a utility-density ratio by itself; it only runs a
  power-capped FIFO prefill when decode backlog is thin and the best ready decode is below a
  deadline-pressure ceiling. On the six-scenario validation set, the best candidate
  (`max_ready_decodes=1`, `max_decode_deadline_pressure=0.80`, `max_bypasses=4`) improves mean MPC
  goodput from 0.284 to 0.351 req/s while slightly reducing mean thermal debt. This closes the
  seed-17 failure mode, but seed13 debt inflation means it remains a candidate for the next full
  matrix, not a promoted default.
- The next refinement is sparse-load delegation. The detector must use the span of observed
  arrival timestamps, not wall-clock simulation time, otherwise thermal delay makes high-load
  queues look sparse. With the corrected detector, MPC delegates to FIFO power-cap scheduling only
  in low-realized-load seed17 regimes and keeps the pressure-gated phase-aware path elsewhere.
  `reports/llm_serving_sparse_delegate_validation_matrix/` moves the six-scenario matrix to a
  `supports` verdict: 6/6 support vs reactive, 6/6 predictive-headroom wins vs thermal-credit-window,
  and 4/6 wins vs harder thermal-safe baselines. This is now the main simulator candidate.
- The matrix runner now sweeps ambient temperature as a first-class axis via
  `ambient_temp_values_c`. The 25-scenario robustness matrix adds more seeds, arrival rates, and
  ambient 48 C sensitivity. It reports `strong` evidence for the thermal-safe claim: 24/25 support
  vs reactive, 24/25 predictive-headroom wins, and 20/25 hard-baseline wins. The remaining
  falsification boundary is unconstrained FIFO: it is still faster when allowed to exceed the safe
  envelope, so the correct claim is thermal-safe/cooling-constrained useful goodput.
- A sparse FIFO full-speed branch was tested as a default-off repair for the one remaining reactive
  failure. It is not promoted: on the 25-scenario margin sweep, the branch fired hundreds of times
  but did not change goodput, good requests, debt, or joules/output-token. It duplicates the existing
  full-power path when `power-cap-only` already sees the FIFO action as one-step safe.
- Max-weight and virtual-queue scoring were also tested on the weak robustness scenarios. They were
  identical to heuristic sparse-delegate MPC because sparse delegation runs before candidate scoring.
  The next useful improvement is therefore not another scorer coefficient; it is a richer sparse
  mode selector that can choose among phase-aware MPC, power-capped FIFO, and cool sparse FIFO/reactive
  behavior under the same RC safety audit.
- Raw-temperature sparse full-speed selection was tested and rejected. Ignoring the effective
  lag/margin temperature lets sparse FIFO heat to the raw safe edge, but then creates later delay
  and worse debt on the weak boundary.
- Larger prefill chunks are the strongest new mechanism lead. A full 25-scenario matrix with
  `prefill_chunk_tokens=256` keeps the strong 24/25 support result and improves MPC mean goodput,
  p95 proxy, debt, and J/output-token, but it also improves the `power-cap-only` baseline enough
  that hard-baseline wins fall from 20/25 to 19/25. Treat this as evidence that chunk size should
  be an online thermal action, not as proof that one fixed chunk size is universally best.
- The first bounded online target-chunk selector is implemented but not promoted. It can grow MPC
  prefill chunks toward a target size only under ready-decode, debt-pressure, observed-arrival-rate,
  and effective-temperature gates. The gated target-256 diagnostic improves mean goodput and debt
  versus the current sparse delegate, but support drops to 23/25. The next design should score
  target chunk size as one action among several, instead of using a standalone gate.
- That direct action-set comparison has now been tested for fixed target chunks. Candidate mode
  preserves the existing adaptive prefill action, then evaluates the configured target chunk as an
  extra shrink-or-grow action. In `reports/llm_serving_target_candidate_fixed_robustness_matrix/`,
  the scheduler evaluated 17 target candidates and accepted 0 of them; the 25-scenario result is
  unchanged from sparse-delegate MPC. This says a constant target chunk is dominated by the current
  adaptive/sparse action set. The next implementation should derive decode batch size and prefill
  chunk size from marginal useful-work-per-thermal-cost, not from another fixed token target.
- A first derived marginal prefill action is implemented but also not promoted. Mode `marginal`
  enumerates online chunk candidates and scores admitted alternatives by prefill utility per
  predicted thermal-debt cost. It is active in
  `reports/llm_serving_marginal_prefill_robustness_matrix/` (113 evaluated candidates, 6 wins), but
  the aggregate result is a tiny safety/latency trade rather than a throughput gain: mean debt and
  p95 proxy improve slightly while goodput and J/output-token regress slightly. The accepted wins
  are larger/full-prompt chunks that unlock decode but can occupy the GPU under power cap. The next
  scorer must add queue occupancy and decode-opportunity cost, not merely thermal-debt density.
- Marginal scoring now has explicit default-off occupancy and decode-opportunity terms. With a
  96-token base chunk and `decode_opportunity_cost_c_s_per_slot=64.0`, the 25-scenario matrix
  improves mean MPC goodput from 0.320 to 0.323 req/s, debt from 69.802 to 69.743 C*s, and p95
  proxy from 35.303s to 34.846s, while slightly worsening J/output-token from 1.701 to 1.703.
  This is a small positive mechanism result: the action mix changes from only large prefill growths
  to both growths and shrinks. It is not yet a promotion because the remaining weak scenario worsens
  and the effect size is small.
- The same opportunity-cost scorer is negative when layered on the global chunk256 diagnostic. It
  only shrinks chunks in that regime and regresses goodput, debt, p95, and J/output-token versus
  plain chunk256. The next version should estimate `P(decode ready during this candidate prefill)`
  and deadline pressure directly, rather than using broad request-arrival pressure as a proxy.
- An `extra_duration` opportunity-cost mode now charges only candidate time beyond the current
  baseline action. It prevents the harmful broad-cost shrink behavior in the chunk256 regime, but
  it simply rejects all marginal candidates and recovers plain chunk256. This is a useful guardrail,
  not the breakthrough. The next predictor still needs to forecast actual decode readiness during
  a candidate prefill and charge only deadline-relevant lost decode capacity.
- A sharper `decode_unlock_delta` mode estimates time-to-decode-unlock for the candidate path
  versus the baseline chunk path. It behaves correctly as a guardrail, accepting only growths that
  do not delay decode unlock, but it still does not improve the frontier: the full 25-scenario
  matrix slightly lowers debt and p95 while slightly lowering goodput and worsening J/output-token.
  This says first-unlock timing is still too narrow. The next opportunity model should estimate
  lost decode batching value: expected decode tokens ready during the candidate, deadline pressure,
  and batch-efficiency loss.
- A first `decode_batch_value` mode now implements that accounting primitive. It prices expected
  decode tokens that could be served during a candidate prefill, self decode-unlock delay, deadline
  pressure, and decode batch-efficiency loss. The 25-scenario diagnostic in
  `reports/llm_serving_marginal_decode_batch_value_robustness_matrix/` is not promotable: it
  lands on the same frontier point as pure marginal prefill (24/25 support, 20/25 hard-baseline
  wins, 0.318 req/s mean MPC goodput, 69.678 C*s debt, 35.171s p95 proxy, 1.704 J/output-token).
  It evaluated 113 candidates and accepted 6, all growths. The lesson is that the primitive is
  useful, but the current default gate hides ready-decode pressure because marginal evaluation only
  runs with zero ready decodes. The next test should expose a single thermally blocked ready decode,
  or compare low-power decode and prefill candidates directly over one RC horizon.
- The ready-decode exposure test is neutral. Setting
  `thermal_headroom_mpc_prefill_target_max_ready_decodes=1` in
  `reports/llm_serving_marginal_decode_batch_value_ready_decode_exposure_matrix/` exactly recovers
  the zero-ready-decode result, so ready-decode marginal prefill scoring is still not the live
  bottleneck in this matrix.
- A default-off blocked-decode power-cap bypass now performs the direct low-power decode-vs-prefill
  comparison. The 25-scenario diagnostic in
  `reports/llm_serving_blocked_decode_powercap_robustness_matrix/` is neutral: 31 blocked decode
  candidates were observed, but 0 were admissible through the power-cap-only path and 0 bypasses
  fired. This says the relevant blocked decodes are not merely under-prioritized single-decode
  actions; they are physically infeasible immediately under the current RC/min-power envelope. The
  next scheduler action should compare `idle dt + decode batch` against `power-capped decode batch`
  and `power-capped prefill chunk` over a short horizon.
- A first decode cooling-recovery horizon action now implements the `idle dt + decode` leg. It
  searches bounded 100 ms cooling steps, up to 1.0 s, and schedules a delayed decode only if the
  RC model predicts the decode will become feasible. The 25-scenario diagnostic in
  `reports/llm_serving_decode_cooling_recovery_robustness_matrix/` fires, but is not promotable:
  20 candidates, 20 feasible plans, and 5 schedules lower mean p95 from 35.303s to 35.130s while
  slightly lowering goodput from 0.320 to 0.319 req/s and worsening J/output-token from 1.701 to
  1.706. This proves horizon recovery is reachable, but single-decode recovery is too local.
  Batch-level recovery is the next action.
- Batch-level recovery is now implemented and tested, but it is still not the lever. In
  `reports/llm_serving_decode_batch_cooling_recovery_robustness_matrix/`, the planner finds
  four-decode recovery batches in the same five fired scenarios, yet the aggregate frontier remains
  essentially the same as single-decode cooling recovery. Treat cooling recovery as one candidate
  inside a broader horizon selector, not as a standalone policy to tune.
- The research report's strongest baseline warning is now represented directly. Adding
  `sarathi-like` to the sparse-delegate robustness grid shows that decode-first/chunked serving can
  beat MPC raw goodput, but it does so unsafely: 0.416 req/s mean goodput, 240.327 C*s mean debt,
  and 70.556 C mean max temperature. It exceeds the safe envelope in all 25 scenarios, so it is a
  stress baseline rather than a thermal-safe competitor.
- `sarathi-power-cap` is now implemented as the first serving-aware thermal-safe hard baseline. It
  uses decode-first/chunked-prefill ordering with the same RC power-cap actuator as `power-cap-only`.
  In `reports/llm_serving_sparse_delegate_sarathi_powercap_robustness_matrix/`, it slightly beats
  sparse-delegate MPC on mean goodput and p95 (0.324 vs 0.320 req/s, 34.125s vs 35.303s), but spends
  more debt (82.005 vs 69.802 C*s). This drops the matrix verdict to `conditional` and identifies
  the next controller target: explicitly compare phase-aware MPC, decode-first power-capped
  serving, cooling recovery, and prefill chunk-size actions under one debt-aware RC objective.
- MPC now has a default-off serving-power-cap candidate that performs that direct comparison for
  one branch. The broad version is negative, but the guarded version in
  `reports/llm_serving_serving_powercap_ratio1_cap4_matrix/` is a small positive mechanism result:
  it schedules about one decode-first power-capped action per scenario, improves mean goodput from
  0.320 to 0.322 req/s, improves p95 from 35.303s to 35.103s, improves J/output-token from 1.701
  to 1.695, and slightly raises debt from 69.802 to 69.934 C*s. This validates the action family,
  not the trigger. The next trigger should be based on predicted decode/SLO stall prevention rather
  than generic local utility per debt.
- A first stall-aware trigger is implemented and tested. With
  `thermal_headroom_mpc_serving_power_cap_stall_gate: true` and no hard deadline-pressure cutoff,
  `reports/llm_serving_serving_powercap_stall0_cap4_matrix/` preserves the cap-4 improvement while
  rejecting most admissible but non-stall candidates. A fixed decode-deadline-pressure cutoff of
  0.5 was too strict and filtered away the useful actions. The next trigger should score avoided
  stall magnitude directly: lost decode tokens, p95/SLO slack consumed, or expected decode-batch
  capacity lost during the selected non-decode action.
- The avoided-stall magnitude trigger is now implemented. It adds default-off minimum avoided
  decode-token and avoided-slack thresholds plus counters/metadata for magnitude rejects. The
  8-token diagnostic in
  `reports/llm_serving_serving_powercap_stall_tokens8_cap4_matrix/` is neutral: it keeps the
  same 24/25 support, 10/25 hard-baseline wins, 0.322 req/s mean goodput, 35.103s p95 proxy,
  69.934 C*s debt, and 1.695 J/output-token as the loose stall gate. It rejects only 0.12
  candidates per scenario by magnitude, so the bottleneck is not scalar stall filtering. The next
  design step is to make the action batch-aware: score power-capped decode batches, cooling-recovery
  decode batches, power-capped prefill chunks, and the current selected MPC action in one RC
  horizon selector.
- The simulator reports `mpc_feasible_decode_slot_count` and
  `mpc_decode_preserving_bypass_count`, plus decode-batch growth and thermal-reject
  counters.
- MPC decisions now expose effective headroom inputs: temperature slope, sensor-lag
  adjustment, model margin, effective current temperature, effective predicted
  temperature, predicted action power, and the estimated safe power allowance for the
  phase duration.
- Unit tests cover the decode-preserving invariant and the lag/margin effective-headroom
  path, sticky throttle hysteresis, thermally feasible decode batch growth, and
  combined-hot batch rejection.

Still missing:

- The external real-GPU serving scheduler does not yet have a full thermal action scorer;
  it still relies on phase ordering plus admission decisions.
- Prefill chunk size is adaptive in the simulator, but the standalone shrink-on-hot
  policy was negative on the current smoke workload. It needs to be priced by an
  explicit queue objective before promotion. The first utility-per-thermal-debt
  objective is also insufficient because it misses the opportunity cost of occupying
  the GPU when decode batches may arrive during a longer prefill chunk. The first broad
  decode-opportunity cost helped the 96-token sparse setting only slightly and hurt the
  chunk256 setting, so the missing piece is a direct decode-readiness/deadline predictor,
  not more coefficient tuning. Extra-duration opportunity cost prevents one bad shrink failure mode
  but does not create new wins. Decode-unlock-delta is sharper but still too narrow; it misses
  decode batch value. The first decode-batch-value implementation adds the right accounting fields,
  but under the current zero-ready-decode gate it behaves like pure marginal prefill; it needs gate
  exposure or a direct decode-vs-prefill action comparison before another robustness run is worth it.
  Both first diagnostics are now neutral: ready-decode exposure does not alter the live frontier,
  and immediate single-decode power-cap bypass finds blocked decodes but no admissible decode
  action. The first cooling-recovery horizon action finds feasible delayed decodes and fires, but
  trades p95 for goodput/energy. Batch-level cooling recovery is reachable but still too local,
  broad serving-power-cap assimilation is harmful, and avoided-stall magnitude filtering preserves
  but does not strengthen the small cap-4 signal. Move to a selector that compares batched decode
  power-cap, batched cooling recovery, serving-power-cap, and prefill chunk choice only when the
  horizon predicts measurable decode-token or SLO-slack loss.
- The batch smoke now reaches `max_decode_batch_size: 4`, but MPC still trades away too
  much goodput versus serving-first baselines. Stateless max-weight scoring and explicit virtual
  queues both showed that ranking among currently admitted candidates is too weak. Power-capped
  execution is now the strongest action-set lead, and `sarathi-power-cap` shows the exact missing
  branch: MPC needs to compare its phase-aware mixed/debt-recovery action against a decode-first
  power-capped serving action over the same horizon. After that, map the winning action to real
  NVML/DCGM power limits or DVFS controls.

## Baselines

Keep the current local baselines:

- FIFO/no-control,
- sarathi-like chunked/decode-first no-control,
- sarathi-power-cap chunked/decode-first with RC power capping,
- power-cap-only / DVFS-only,
- reactive threshold,
- old thermal-credit decode-window,
- recent-debt MPC.

For a shareable result, add stronger serving baselines later:

- decode-first/noop,
- Sarathi-style chunked prefill/stall-free scheduling,
- DistServe/Splitwise-style prefill/decode split,
- power-cap-only or DVFS-only control,
- an offline oracle or clairvoyant MPC upper bound.

## Facility Layer

The data-center cost and water thesis needs a layer above the single GPU. The minimum
facility model should track:

- IT energy,
- cooling energy through a PUE multiplier,
- water through WUE plus optional indirect water from electricity,
- rack inlet temperature or a simple recirculation matrix,
- ambient temperature and cooling mode.

The local controller can then export a heat envelope to a rack or site scheduler:

```text
E_total = PUE(site, ambient, load) * E_IT
W_total = WUE(site, cooling_mode) * E_IT + indirect_water(site) * E_IT
```

This matters because the strongest eventual claim is not just lower GPU temperature. It
is preserving SLO-goodput under warm or cooling-constrained conditions while reducing
throttle risk, cooling cost, and water intensity.

## Falsification Tests

The idea is weakened if, after adding honest decode batching and phase-specific thermal
models, the thermal-aware controller can only lower temperature by losing SLO-goodput
against FIFO, decode-first, or Sarathi-like scheduling.

The idea is also weakened if facility accounting shows that hotspot smoothing does not
materially change cooling energy or water once PUE/WUE are modeled honestly.

The next experiment should therefore test a narrow claim:

```text
Under a matched warm start, work-conserving thermal MPC preserves decode throughput
while lowering thermal debt, max temperature, and J/request versus FIFO/no-control and
old thermal-credit scheduling.
```

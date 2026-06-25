# Thermal Scheduler Findings

Current status: credible harder-synthetic lead, not yet a proven breakthrough. The tuned
class-aware policy now wins throughput consistently under the same peak-temperature envelope,
survives shuffled phase order, and preserves hot-class work. A variable-size stochastic stream
partially replicates the effect but exposes memory/debt caveats. A controlled external-workload
harness now exists and has produced promising real-GPU subprocess probes, but sustained external
matmul exposes a thermal-debt caveat. The result is still not a proven breakthrough.

## Best Signal So Far

Source artifact: `reports/compare_mixed_control_120s_repeats_n3/`

Reference policy: `reactive60`

| Policy | Overall jobs/sec vs reactive | Debt C*s vs reactive | Matmul jobs vs reactive | Matmul Cohen's d | Memory jobs vs reactive |
|---|---:|---:|---:|---:|---:|
| `tc_mixed150` | +2.430% | +3.335 | +8.475% | 2.195 | +0.530% |
| `tc_class_guard` | +2.129% | +2.006 | +6.772% | 1.053 | +0.694% |

Interpretation: the headline throughput gain is small, but the class-level behavior is more
interesting. Thermal Credit is preserving substantially more hot `matmul` work than the reactive
threshold policy while leaving cooling-ish `memory` work almost unchanged.

## Negative Result

Source artifact: `reports/mixed_tune_strict_r1_compare/`

The stricter class-aware policy did not improve the Pareto point in its first paired run:

| Policy | Overall jobs/sec vs reactive | Debt C*s vs reactive | Matmul jobs vs reactive | J/job vs reactive |
|---|---:|---:|---:|---:|
| `tc_class_strict` | +1.709% | +0.002 | +5.467% | +7.951% |

Interpretation: stricter guarding kept the hot-class advantage but paid too much energy/latency
cost. Do not treat it as the lead candidate without more evidence.

## Current Runtime Check

Source artifacts:

- `reports/compare_mixed_control_120s_venv_n5/`
- `reports/compare_class_guard_venv_n10/`
- `reports/compare_class_guard_venv_n15/`
- `reports/compare_class_guard_light_venv_n10/`
- `reports/compare_class_guard_light_venv_n15/`
- `reports/compare_mixed_shuffled_light_venv_n10/`
- `reports/stochastic_mixed_light_duel_venv_r1to3_compare/`
- `reports/trace_mixed_light_duel_venv_r1_compare/`
- `reports/mixed_matmul_heavy_light_duel_venv_r1to3_compare/`

This set was run after creating the workspace `.venv` and installing `torch-2.11.0+cu128`.
Keep it separate from the original N=3 set because the Torch/runtime environment changed.

Aggregate means:

| Policy | Overall jobs/sec vs reactive | Debt C*s vs reactive | Matmul jobs vs reactive | Matmul Cohen's d | Memory jobs vs reactive |
|---|---:|---:|---:|---:|---:|
| `tc_mixed150` | +0.498% | +0.603 | +3.111% | 0.747 | -0.271% |
| `tc_class_guard` | +1.675% | +2.595 | +5.120% | 1.490 | +0.670% |

N=5 paired by repeat:

| Policy | Overall jobs/sec paired mean | Overall win rate | Matmul paired mean | Matmul win rate | Memory paired mean |
|---|---:|---:|---:|---:|---:|
| `tc_mixed150` | +0.563% | 3/5 | +3.376% | 3/5 | -0.226% |
| `tc_class_guard` | +1.710% | 4/5 | +5.339% | 4/5 | +0.692% |

Interpretation: the current lead is `tc_class_guard`, not `tc_mixed150`. It meets the first-pass
interesting threshold on hot-class preservation: more than 5% additional `matmul` jobs, memory
within +/-2%, same max temperature as `reactive60`, and nearly unchanged J/job (+0.199% aggregate).
The tradeoff is extra thermal debt (+2.595 C*s mean), so this is promising but not yet a
breakthrough claim.

After adding five more `reactive60` vs `tc_class_guard` duel repeats:

| Policy | N | Overall jobs/sec vs reactive | Overall paired mean | Overall win rate | Matmul jobs vs reactive | Matmul paired mean | Matmul win rate | Debt C*s vs reactive | J/job vs reactive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tc_class_guard` | 10 | +1.304% | +1.331% | 8/10 | +2.445% | +2.863% | 7/10 | +2.904 | -0.496% |

Interpretation: `tc_class_guard` still wins more often than it loses and is not just doing less
work more efficiently. However, the hot-class gain shrank below the +5% bar after N=10. This is a
real scheduling effect, but not yet a strong or "groundbreaking" result.

After adding five reversed-order duel repeats, the combined fixed-runtime evidence is:

| Policy | N | Overall jobs/sec vs reactive | Overall paired mean | Overall win rate | Matmul jobs vs reactive | Matmul paired mean | Matmul win rate | Debt C*s vs reactive | J/job vs reactive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tc_class_guard` | 15 | +1.615% | +1.647% | 12/15 | +3.875% | +4.253% | 11/15 | +1.939 | -0.141% |

Interpretation: this is the best current claim. `tc_class_guard` is consistently positive on
throughput, close to energy-neutral, same max temperature, and improves hot-class work in most
runs. It still misses the pre-declared +5% hot-class bar, so the result is promising but not yet
groundbreaking. The next step is policy tuning, not more identical repeats.

## Tuned Lead: Light Class Guard

Source artifact: `reports/compare_class_guard_light_venv_n15/`

Config: `configs/controller.thermal_credit_60_mixed_class_guard_light.yaml`

Changes versus `tc_class_guard`:

- `memory` is listed in `always_admit_classes`,
- `current_temp_delay_ms` drops from 125 ms to 100 ms,
- `max_delay_ms` drops from 125 ms to 100 ms.

N=15 fixed-runtime result, including forward and candidate-first reversed physical order:

| Policy | N | Overall jobs/sec vs reactive | Overall paired mean | Overall wins | Sign p | Matmul jobs vs reactive | Matmul paired mean | Matmul wins | Debt C*s vs reactive | J/job vs reactive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tc_class_guard_light` | 15 | +3.606% | +3.628% | 15/15 | <0.0001 | +5.570% | +5.856% | 11/15 | +0.997 | -1.279% |

Interpretation: this is the strongest result so far. It clears the +5% hot-class threshold, wins
every paired throughput repeat, survives reversed physical order, keeps max temperature essentially
unchanged (61.933 C vs 61.800 C), and improves estimated J/job. The remaining caveat is that
`memory` jobs also rose by about +3%, slightly above the +/-2% guardrail. That may be acceptable if
the claim is "more throughput under a similar peak-temperature envelope," but it weakens a narrower
claim that the scheduler only shifted hot-class work.

Control variant that did not beat the lead:

| Policy | N | Overall paired mean | Overall wins | Matmul paired mean | Memory paired mean | Debt C*s vs reactive |
|---|---:|---:|---:|---:|---:|---:|
| `tc_class_guard_light_no_memory_pass` | 3 | +1.434% | 2/3 | +6.746% | -0.114% | +4.329 |

Interpretation: reducing the delay without `always_admit_classes` preserved hot-class lift and
kept memory mix stable, but it was much weaker overall and paid more debt. The memory-pass part of
the tuned lead appears important.

## Shuffled Mix Validation

Source artifact: `reports/compare_mixed_shuffled_light_venv_n10/`

Config: `configs/experiment.mixed_shuffled_120s.yaml`

Workload shape: same broad 120s mixed budget as the original fixed-order workload, but the
`matmul`/`memory` phase order is shuffled per cycle from a fixed seed. This checks whether the lead
depends on `matmul` always preceding `memory`.

| Policy | N | Overall jobs/sec vs reactive | Overall paired mean | Overall wins | Sign p | Matmul jobs vs reactive | Matmul paired mean | Matmul wins | Memory paired mean | Debt C*s vs reactive | J/job vs reactive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tc_class_guard_light` | 10 | +2.713% | +2.737% | 10/10 | 0.0010 | +7.992% | +8.376% | 9/10 | +1.186% | +0.395 | +0.726% |

Interpretation: this is the most compelling synthetic validation so far. The lead survives
forward and candidate-first physical order on a shuffled phase schedule, keeps memory within the
pre-declared +/-2% guardrail, keeps max temperature slightly below `reactive60` on average
(61.600 C vs 62.000 C), and clears the +5% hot-class threshold. J/job is worse by +0.726%, but
that remains inside the +/-3% guardrail.

## Stochastic Mix Validation

Source artifacts:

- `reports/stochastic_mixed_light_duel_venv_r1to3_compare/`
- `reports/stochastic_mixed_light_nomem_duel_venv_r1to3_compare/`
- `reports/stochastic_mixed_light_condmem_duel_venv_r1to3_compare/`
- `reports/stochastic_mixed_light_slopemem_duel_venv_r1to3_compare/`
- `reports/stochastic_mixed_light_phasemem_duel_venv_r1to3_compare/`

Config: `configs/experiment.stochastic_mixed_120s.yaml`

Workload shape: seeded stochastic hot phases with random `matmul`/`memory` order, 3-8s hot phase
durations, optional 0.5-2s idle gaps, and per-phase matrix sizes from 6144 to 8192. This is harder
to accidentally optimize than fixed or merely shuffled two-phase cycles.

| Policy | N | Overall jobs/sec vs reactive | Overall paired mean | Overall wins | Matmul jobs vs reactive | Matmul paired mean | Memory jobs vs reactive | Memory paired mean | Debt C*s vs reactive | J/job vs reactive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tc_class_guard_light` | 3 | +4.302% | +4.471% | 2/3 | +6.557% | +7.162% | +2.809% | +2.816% | +2.676 | -0.709% |
| `tc_class_guard_light_no_memory_pass` | 3 | +0.039% | +0.034% | 1/3 | +0.556% | +0.549% | -0.350% | -0.340% | +10.008 | -0.009% |
| `tc_class_guard_light_conditional_memory` | 3 | +0.868% | +0.917% | 2/3 | +1.462% | +1.605% | +0.423% | +0.435% | +5.947 | +0.528% |
| `tc_class_guard_light_slope_memory` | 3 | +1.621% | +1.655% | 2/3 | +1.039% | +1.247% | +1.925% | +1.928% | +7.655 | +0.067% |
| `tc_class_guard_light_phase_memory` | 3 | +0.472% | +0.474% | 3/3 | -0.206% | -0.213% | +0.821% | +0.826% | +4.332 | +0.715% |

Interpretation: the lead partially replicates on a more random workload: aggregate throughput is
up, matmul lift still clears +5%, J/job remains inside the guardrail, and 2/3 paired throughput
runs win. But it is not a clean result: memory rises above the +/-2% guardrail, max temperature is
slightly higher on average, and thermal debt increases. Removing `always_admit_classes: [memory]`
does not fix the problem; it collapses the throughput/hot-class lift and spends even more debt.
A simple conditional-memory pass below 60 C stabilizes memory, but also collapses most of the
hot-class lift and still spends extra debt. The stochastic setting needs a richer policy that keeps
the memory pass when it is genuinely creating headroom, not merely when the current temperature is
below a threshold. A slope-only cooling pass has the same problem: it keeps memory near the
guardrail, but does not preserve the matmul lift and increases debt. A phase-history pass that
only admits memory after a `matmul` phase gives tiny throughput wins but also loses the matmul
advantage, so previous class alone is not enough either.

Offline decision-profile check: replaying slope estimates over the unconditional stochastic lead
shows that a threshold at `0.0 C/s` admits roughly 70-75% of memory jobs, while relaxing toward
`0.1 C/s` mostly returns to unconditional memory admission because warming slope is capped at
`0.1 C/s`. More tiny slope-threshold sweeps are unlikely to be the next high-value move.

## Trace Mix Diagnostic

Source artifact: `reports/trace_mixed_light_duel_venv_r1_compare/`

Config: `configs/experiment.trace_mixed_120s.yaml`

Workload shape: a deterministic 120s trace with explicitly scripted `matmul`, `memory`, repeated
`memory`, and idle phases. This is less random than the stochastic stream, but easier to reason
about when diagnosing whether throughput comes from hot-class preservation or extra cooling-class
work.

| Policy | N | Overall jobs/sec vs reactive | Overall paired mean | Matmul paired mean | Memory paired mean | Debt C*s vs reactive | J/job vs reactive |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tc_class_guard_light` | 1 | +2.285% | +2.285% | +0.671% | +2.915% | +14.013 | -1.553% |

Interpretation: this first trace run is a diagnostic negative for the hot-class story. Throughput
improves and J/job improves, but almost all of the class lift is in `memory`, while thermal debt is
much higher. The trace mode itself is useful because it gives a repeatable workload script for
future policy debugging, but this particular trace result does not strengthen the breakthrough
claim.

## Alternate Mix Validation

Source artifacts:

- `reports/mixed_matmul_heavy_light_duel_venv_r1to3_compare/`
- `reports/mixed_matmul_heavy_light59_duel_venv_r1to3_compare/`
- `reports/mixed_matmul_heavy_mem125_duel_venv_r1to3_compare/`

Config: `configs/experiment.mixed_matmul_heavy_120s.yaml`

Workload shape: 15s `matmul`, 5s `memory`, 4s idle/cool, repeated for 120s total.

| Policy | N | Overall jobs/sec vs reactive | Overall paired mean | Overall wins | Matmul jobs vs reactive | Matmul paired mean | Memory jobs vs reactive | Debt C*s vs reactive | J/job vs reactive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tc_class_guard_light` | 3 | +10.543% | +10.655% | 3/3 | +10.147% | +10.166% | +9.765% | +15.356 | -4.661% |
| `tc_class_guard_light59` | 3 | +7.164% | +7.196% | 3/3 | +1.949% | +2.129% | +11.916% | +7.693 | -5.679% |
| `tc_class_guard_memory_pass_125ms` | 3 | +6.451% | +6.604% | 3/3 | +6.849% | +7.179% | +6.093% | +21.675 | -2.880% |

Interpretation: the tuned policy also wins on a matmul-heavy workload, and the effect is much
larger. The caveat is also larger: it uses substantially more thermal debt. The 59 C guard lowered
extra debt but shifted the gain mostly into `memory`, which weakens the hot-class claim. The 125 ms
memory-pass variant preserved a `matmul` lift but had the worst debt. Neither variant beats the
light lead.

## External Harness Status

The repo now has a controlled external workload path:

- `locality experiment external` can repeat an arbitrary subprocess command and log each run as a
  workload job,
- `locality experiment controlled-external` runs the same repeated subprocess loop through the live
  admission controller,
- `locality experiment controlled-external-plan` runs a YAML sequence of external subprocess jobs, each
  with its own workload class, through the same live admission controller,
- each external job records admission decision metadata, latency, return code, stdout/stderr tails,
  and controller decisions in SQLite,
- `scripts/run_external_cuda_duel_repeats.ps1` runs order-balanced external CUDA duels and supports
  `-SkipCompleted`, an optional `-WarmupTargetTempC` gate, and a tighter matched-start mode via
  `-StartTempTargetC`/`-StartTempToleranceC`,
- run summaries and comparison reports now include first-job start temperature plus
  `paired_start_matched_summary.md`, making start-condition bias visible in aggregate, paired, and
  start-filtered paired tables,
- external plans can mark warmup jobs with `warmup: true`; run summaries now include
  `first_post_warmup_start_temp_c`, and comparisons write
  `paired_post_warmup_start_matched_summary.md` for matching on the first controlled phase after
  intentional in-run warmup,
- external job-only runs now get class fingerprints from `job_start`/`job_end` windows, so compare
  reports include `matmul` class aggregates even without synthetic phase markers.
- planned external runs preserve per-job `workload_class`, so mixed `matmul`/`memory` subprocess
  traces can be analyzed by class.
- `scripts/external_torch_model_job.py` adds a less synthetic external PyTorch job with
  attention, MLP, convolution, and layer-norm/residual-style kernels. The scheduler-facing
  workload classes are still `matmul` and `memory`, but phase labels now identify model-kernel
  shapes such as `attention-prefill`, `mlp-block`, `conv-vision`, and `norm-tail`.

Smoke artifact: `.tmp/controlled_external_smoke_report/`

The smoke run used `python --version`, `--policy noop`, `--provider mock`, and `--repeat-count 2`.
It completed 2/2 jobs, recorded 2 controller decisions, collected 15 mock GPU samples, and wrote
the standard report artifacts. This proves the harness works, but it is not validation evidence for
the thermal-credit claim because the subprocess was not a real GPU benchmark.

Real-GPU probe artifacts:

- `.tmp/external_cuda_probe_compare/`
- `.tmp/external_cuda_probe_compare_n2/`

Probe workload: `scripts/external_cuda_job.py --mode matmul --duration-sec 0.5 --matrix-size 2048
--precision fp16`, repeated as four external subprocess jobs with `--workload-class matmul` and
NVIDIA telemetry.

The first pair was hot enough to exercise the policies. `reactive60` delayed 2/4 jobs for 500 ms,
peaked at 65 C, and accumulated 4.976 C*s debt. `tc_class_guard_light` delayed 2/4 jobs for 200 ms,
finished the same four jobs +2.416% faster, peaked at 62 C, and accumulated 1.495 C*s debt. That is
a promising external signal.

The reversed-order pair stayed below the 60 C guard for both policies, so neither policy delayed;
it was effectively a no-op scheduler check. Across both short pairs, `tc_class_guard_light` is
+1.100% jobs/sec with lower mean max temperature and lower mean debt, but only 1/2 paired wins.
Treat this as harness validation plus a promising probe, not as external replication yet. The next
external run should use longer jobs or more repeats to keep both orderings in the active control
region.

Longer external CUDA artifacts:

- `reports/external_cuda_matmul_1p5s_n2_compare/`
- `reports/external_cuda_matmul_2s8_n2_compare/`
- `reports/external_cuda_matmul_2s8_guard150_n2_compare/`
- `reports/external_cuda_matmul_2s8_light59_n2_compare/`

Workload: `scripts/external_cuda_job.py --mode matmul --matrix-size 2048 --precision fp16`,
run as repeated external subprocess jobs with `--workload-class matmul` and NVIDIA telemetry.

The 1.5s/6-job order-balanced probe is the strongest external result so far. At N=2,
`tc_class_guard_light` completed the same 6 `matmul` jobs per run with +2.646% jobs/sec, 2/2
paired wins, same 64 C mean peak, lower thermal debt by 2.891 C*s, and lower estimated J/job by
1.225%. Class fingerprints also favored the candidate on thermal rise: average `matmul` rise was
9.417 C vs 13.083 C for `reactive60`.

Extending that same prefix to N=4 kept the aggregate positive (+1.670% jobs/sec, 3/4 paired wins,
slightly lower mean debt), but repeat 3 started cold enough that `reactive60` did not delay at all.
Do not treat the N=4 aggregate as clean evidence; use it mainly as a protocol warning that the
external duel needs a reliable active-control starting condition or longer heat load.

The hotter 2.0s/8-job probe kept both policies in the active region but weakened the claim.
`tc_class_guard_light` still won throughput at N=2 (+2.286%, 2/2 paired wins) and kept estimated
J/job roughly flat (-0.223%), but it spent substantially more thermal debt (+13.017 C*s) and had a
higher mean peak (64 C vs 63 C). Two attempted guard variants did not fix this:

| Policy | N | Jobs/sec vs reactive | Paired wins | Debt vs reactive | Max temp mean | J/job vs reactive |
|---|---:|---:|---:|---:|---:|---:|
| `tc_class_guard_light` | 2 | +2.286% | 2/2 | +13.017 C*s | 64.0 C vs 63.0 C | -0.223% |
| `tc_guard150` | 2 | +2.424% | 2/2 | +14.563 C*s | 64.5 C vs 63.5 C | +0.278% |
| `tc_light59` | 2 | +1.411% | 2/2 | +10.826 C*s | 64.0 C vs 63.5 C | +0.441% |

A debt-aware guard was added to the thermal-credit policy. When configured, it escalates guarded
classes once run-local thermal debt crosses a threshold, even if current temperature has dipped back
below the normal guard. The first config is
`configs/controller.thermal_credit_60_external_matmul_debt_guard5.yaml`.

The controller now also computes a recent-window thermal debt signal and records it in decision
metadata as `recent_thermal_debt_c_s`. This allows policies to distinguish heat burden still active
near the GPU from cumulative run history. The first recent-window config is
`configs/controller.thermal_credit_60_external_matmul_recent4_guard4p5.yaml`.

Debt-aware guard artifacts:

- `reports/external_cuda_matmul_2s8_debtguard5_n2_compare/`
- `reports/external_cuda_matmul_2s8_debtguard5_global_n2_compare/`
- `reports/external_cuda_matmul_1p5s_warm55_debtguard5_n2_compare/`
- `reports/external_cuda_matmul_2s8_recent4_guard4p5_n2_compare/`
- `reports/external_cuda_matmul_2s8_hysteresis4_n2_compare/`
- `reports/external_cuda_matmul_2s8_response_guard_n2_compare/`
- `reports/external_cuda_matmul_2s8_response_guard_warm50_n2_compare/`
- `reports/external_cuda_matmul_2s8_response_guard_start45_n2_compare/`
- `reports/external_cuda_matmul_2s8_response_guard_soft_start45_n2_compare/`
- `reports/external_cuda_matmul_2s8_response_guard_soft_debtcap6_start45_n2_compare/`
- `reports/external_cuda_matmul_2s8_response_guard_soft_debtcap5_start45_n2_compare/`
- `reports/external_cuda_matmul_2s8_response_guard_soft_debtcurve5_start45_n2_compare/`
- `reports/external_cuda_matmul_2s8_response_guard_soft_hot_debtcurve5_start45_n2_compare/`
- `reports/external_cuda_matmul_2s8_response_guard_hot_debtcurve5_headroom1_start45_n2_compare/`
- `reports/external_cuda_matmul_2s8_hot_debtcurve5_start45_exact_n8_compare/`
- `reports/external_cuda_mixedtrace_8job_hot_debtcurve5_start45_exact_n8_compare/`
- `reports/external_cuda_mixedtrace_varied8_hot_debtcurve5_start45_exact_n8_compare/`
- `reports/external_cuda_mixedtrace_varied8_cooler_start45_exact_n4_compare/`
- `reports/external_cuda_mixedtrace_varied8_condmem60_start45_exact_n4_compare/`
- `reports/external_cuda_mixedtrace_varied8_phaseguard_start45_exact_n8_compare/`
- `reports/external_cuda_mixedtrace_varied8_memresidue_start45_exact_n4_compare/`
- `reports/external_cuda_mixedtrace_varied8_phasekey_base_start45_exact_n4_compare/`
- `reports/external_cuda_mixedtrace_varied8_phasekey_base100_start45_exact_n2_compare/`
- `reports/external_cuda_mixedtrace_varied8_phasekey_base150_start45_exact_n2_compare/`
- `reports/external_cuda_mixedtrace_varied8_phaseguard_abs_start45_exact_n8_compare/`
- `reports/external_cuda_mixedtrace_varied8_phaseguard_hotmem_start45_exact_n8_compare/`
- `reports/external_cuda_mixedtrace_varied8_phaseguard_hotmem_current_start45_exact_n4_compare/`
- `reports/external_cuda_mixedtrace_varied8_phaseguard_hotmem_memresp100_start45_exact_n4_compare/`
- `reports/external_cuda_mixedtrace_varied8_phaseguard_hotmem_memresp125_start45_exact_n4_compare/`
- `reports/external_cuda_mixedtrace_varied8_phaseguard_hotmem_memmid125_start45_exact_n4_compare/`
- `.tmp/external_model_plan_smoke_report/`
- `reports/external_modeltrace_6job_hotmem_start45_exact_n2_compare/`
- `reports/external_modeltrace_hot7_hotmem_start45_band1_n2_compare/`

The initial debt guard only escalated while the current-temperature guard was also active; it still
won throughput (+2.313%) but spent more debt (+10.356 C*s). After tightening it so high debt can
delay below 60 C too, the 2.0s/8-job run became too conservative/noisy: -0.606% jobs/sec and
+9.193 C*s debt at N=2. On the warmed 1.5s/6-job protocol, `tc_debtguard5` was also not a win:
-0.638% jobs/sec, +1.012 C*s debt, +1.434% J/job. This rules out the simple cumulative-debt guard
as the next lead.

The recent-window guard (`4s` window, `4.5 C*s` threshold) was a better-shaped near miss on the
2.0s/8-job stress: -0.247% jobs/sec, -0.894 C*s mean debt, same mean peak, and +0.173% J/job at
N=2. The paired results were split: repeat 1 gained +0.619% jobs/sec but spent +10.029 C*s; repeat
2 lost -1.090% jobs/sec but saved -11.817 C*s. This is not a lead, but it is useful evidence that
recent heat burden is a better signal than cumulative run debt.

A first hysteresis/release-threshold variant was also tested. It holds `matmul` after a guard delay
until either current temperature falls to 56 C or recent-window debt falls below 3.0 C*s. On the
2.0s/8-job stress it was not a lead: +0.130% jobs/sec, +6.322 C*s debt, same mean peak, and
-0.591% J/job at N=2. The paired split was mixed: repeat 1 gained +0.803% jobs/sec but spent
+19.581 C*s; repeat 2 lost -0.546% jobs/sec and saved -6.938 C*s. Decision traces confirm that
the new hysteresis path fired, but the release thresholds were not enough to turn the sustained
external matmul workload into a clean Pareto improvement.

A direct response/headroom guard was added next. It records recent measured temperature change and
headroom to the current-temperature limit in controller-decision metadata. The first config,
`configs/controller.thermal_credit_60_external_matmul_response_guard.yaml`, delays `matmul` for
250 ms only when the job is within 1 C of the 60 C guard and temperature rose at least 0.5 C over
the recent 3s window. On the 2.0s/8-job stress, this is the current best sustained external shape:
+0.926% jobs/sec, 3/4 paired throughput wins, +0.581 C*s mean debt, +0.25 C mean peak, and +0.200%
J/job at N=4. Class fingerprints also improved: average `matmul` rise fell from 11.156 C to
9.438 C and max rise fell from 18.500 C to 17.250 C. The caveat is start-condition sensitivity:
repeat 3 started `reactive60` at 41 C and `tc_response_guard` at 46 C, which likely explains that
pair's +20.546 C*s debt penalty. Treat this as the new external lead, not as a breakthrough claim.

A follow-up `WarmupTargetTempC 50` check did not strengthen the lead. At N=2,
`tc_response_guard` was -0.137% jobs/sec, 0/2 paired wins, +15.847 C*s debt, +0.5 C mean peak,
and +1.074% J/job. The warmup gate also did not create tightly matched telemetry starts:
first-job temperatures were 42 C vs 45 C in pair 1 and 47 C vs 46 C in pair 2. Treat this as a
negative result for that warmup protocol, not as a full rejection of response/headroom control.

The runner now has a matched-start mode (`-StartTempTargetC 45 -StartTempToleranceC 1`) that warms
with short 0.2s pulses and waits if the pre-run `nvidia-smi` temperature overshoots the band. Under
that protocol, the strict `tc_response_guard` became a negative result at N=2: -0.321% jobs/sec,
0/2 paired wins, +5.777 C*s debt, +0.5 C mean peak, and +0.175% J/job. First telemetry temperatures
were much closer than the earlier warmup run (42/44 C and 45/46 C by pair), so the strict guard is
probably too conservative under matched starts.

A softer response/headroom config,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft.yaml`, only escalates
`matmul` when headroom is at most -2 C and recent 3s temperature change is at least +0.5 C, using a
150 ms response delay instead of 250 ms. This is the current matched-start throughput lead on the
2.0s/8-job external stress: at N=8 it reached +1.187% aggregate jobs/sec, +1.204% paired mean,
6/8 paired wins, and nearly unchanged J/job (-0.053%). The caveat is still thermal burden:
+4.908 C*s mean debt, +0.375 C mean peak, and slightly worse class fingerprints after extension
(average `matmul` rise 9.531 C vs 9.094 C; max rise 15.875 C vs 14.875 C). Start temperatures were
close enough to be useful, with candidate start mean 45.5 C vs 45.125 C for `reactive60` and no
gap above 2 C. Treat this as a real but modest throughput lead, not as a breakthrough.

Adding a recent-debt cap at 6.0 C*s on top of the soft response guard produced an even larger
throughput signal at N=2: +2.641% jobs/sec, 2/2 paired wins, -0.335% J/job, and lower average
`matmul` rise (9.438 C vs 12.375 C). It did not solve the debt problem: +10.074 C*s mean debt and
+0.5 C mean peak. The new start-temperature columns show why this should be treated cautiously:
the candidate averaged 45.5 C at first job vs 44.0 C for `reactive60`, and pair 1 had a 4 C start
gap that likely inflated the candidate's debt. Keep `tc_soft_debtcap6` as a high-throughput
variant to retest under stricter start matching, not as the current lead.

After fixing the policy so response-guard delays can escalate when the debt guard is active,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_debtcap5.yaml` was tested
with a 5.0 C*s recent-debt threshold and 250 ms debt delay. It fired as intended
(`thermal response debt guard` and `thermal debt guard` both appeared in the decision trace), but it
overcorrected: at N=2, `tc_soft_debtcap5` was -1.831% jobs/sec, 1/2 paired wins, +7.913 C*s mean
debt, +1.0 C mean peak, and +0.490% J/job. This rules out the simple "soft guard plus hard 5 C*s
cap" shape as the next lead.

A progressive debt-delay curve was added next: `debt_guard_delay_ms` is the base delay,
`debt_guard_delay_per_c_s_ms` adds delay per C*s above the threshold, and
`debt_guard_max_delay_ms` caps the computed delay. The first plain curve
(`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_debtcurve5.yaml`) was
not a lead at N=2: +0.058% jobs/sec, 1/2 paired wins, +4.905 C*s mean debt, unchanged mean peak,
and +0.420% J/job. Decision traces showed why: it still delayed some jobs after temperature had
fallen back near 51 C, when recent debt remained high.

A hot-only progressive curve then added `debt_guard_min_current_temp_c: 60`, so the debt guard only
fires while current temperature is still hot. This is the current strongest sustained-external
throughput lead. At N=8,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5.yaml`
reached +1.429% aggregate jobs/sec, +1.490% paired mean, 6/8 paired wins, -0.216% J/job, and lower
average `matmul` rise (5.672 C vs 7.281 C). The result is still not Pareto-clean: +4.847 C*s mean
debt, +0.5 C mean peak, higher average power, and two losing throughput pairs.

The new start-matched paired summary makes this lead more interesting but still not proven. In the
subset where first-job start temperatures were within 1 C, `tc_hot_debtcurve5` kept +1.834% mean
jobs/sec, 4/6 paired wins, -0.456 C*s mean debt, and -0.383% J/job. In the exact-start subset
(0 C gap), it kept +1.441% jobs/sec with -1.222 C*s mean debt, but only N=3. This suggests the
full-run debt penalty is partly start-condition sensitive. It is a promising sensitivity signal,
not a replacement for a larger matched-start validation.

That larger matched-start validation now exists. Using the same 2.0s/8-job external matmul stress
with `StartTempTargetC 45` and zero integer tolerance, `tc_hot_debtcurve5` reached +1.455%
aggregate jobs/sec and +1.467% paired mean at N=8, with 8/8 paired wins (one-sided sign p =
0.0039), nearly unchanged J/job (-0.025%), and lower average `matmul` rise (9.016 C vs 9.906 C).
The start-matched view is cleaner than the full aggregate: within 1 C first-job starts, N=7 kept
7/7 wins, +1.399% jobs/sec, -0.121 C*s mean debt, and -0.163% J/job. The exact telemetry-start
subset was N=5, 5/5 wins, +1.211% jobs/sec, and -0.077 C*s debt. The remaining caveats are that the
full aggregate still has +2.188 C*s mean debt due mostly to one +2 C start-temperature pair, mean
peak is +0.125 C, average power is higher, and max `matmul` rise is +0.5 C. This is the strongest
external evidence so far: a real, repeatable throughput signal under tight starts, but still a
modest effect size rather than a breakthrough claim.

A less synthetic planned external trace was added next:
`configs/external_cuda_plan.mixed_matmul_memory_8job.yaml`. It executes five 2.0s external CUDA
`matmul` jobs and three 1.0s external CUDA `memory` jobs in one controller run, preserving the
per-job class tags. Under the same exact-start protocol at N=8,
`tc_hot_debtcurve5` reached +2.274% aggregate jobs/sec and +2.278% paired mean, again with 8/8
paired wins (one-sided sign p = 0.0039). This replication is thermally cleaner than the pure
matmul run: mean debt was essentially flat (-0.036 C*s), mean max temperature was unchanged
(62.125 C vs 62.125 C), and J/job improved by -0.265%. The <=1 C start-matched subset was stronger:
N=6, 6/6 wins, +2.377% jobs/sec, -2.206 C*s debt, and -0.733% J/job. Class fingerprints show the
trade: average `matmul` rise improved (11.225 C vs 12.375 C) and `memory` phases became cooling
windows on average (-2.208 C vs +0.917 C), but max `matmul` rise worsened (17.875 C vs 17.125 C)
and average power was higher for both classes. This is the strongest real-GPU result so far because
it replicates across a mixed external job sequence, but it still needs peak/rise cleanup before it
can be called a breakthrough.

A harder varied planned trace was then added:
`configs/external_cuda_plan.mixed_varied_8job.yaml`. It changes phase order, starts with a memory
job, varies `matmul` sizes/durations, and uses multiple memory sizes. On this trace, the throughput
signal survived but the thermal shape did not. At N=8, `tc_hot_debtcurve5` reached +1.317%
aggregate jobs/sec and +1.323% paired mean with 7/8 paired wins, but mean debt worsened by
+2.391 C*s, mean peak increased by +0.25 C, average `matmul` rise worsened (12.650 C vs 10.250 C),
and max `matmul` rise worsened (16.625 C vs 15.375 C). J/job improved by -0.940%, so this is not
just wasted work, but it is a throughput-for-heat trade on this harder trace. Treat this as the
current boundary condition for the lead.

A cooler tuning probe,
`configs/controller.thermal_credit_60_external_matmul_response_guard_hot_debtcurve5_cooler.yaml`,
started the response/debt guards earlier and increased progressive debt delays. On the varied trace
at N=4 it did not solve the boundary: +2.652% paired throughput, 4/4 wins, and -0.403% J/job, but
+3.987 C*s mean debt and +0.75 C mean peak. It improved average `matmul` rise (10.150 C vs
12.100 C) but still worsened max `matmul` rise (17.500 C vs 16.500 C) and power. This rules out
"just make the hot curve more conservative" as the next obvious fix; the policy needs a more
targeted response to late-run peak/rise outliers.

A tighter headroom variant,
`configs/controller.thermal_credit_60_external_matmul_response_guard_hot_debtcurve5_headroom1.yaml`,
fires the response guard around 61 C instead of 62 C. It did not beat the lead. At N=4,
`tc_headroom1` reached +1.739% aggregate jobs/sec, +1.741% paired mean, 4/4 paired wins, -0.553%
J/job, and lower average `matmul` rise (6.344 C vs 8.344 C), but it spent +7.019 C*s mean debt,
raised mean peak by +0.5 C, and had a worse max `matmul` rise. Even within the <=1 C start-matched
subset it still spent +3.183 C*s mean debt. Treat it as a diagnostic variant, not the new lead.

A conditional-memory variant,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_condmem60.yaml`,
removed unconditional `memory` admission and only admitted `memory` immediately after `matmul` when
the current temperature was below 60 C. On the varied trace at N=4 it preserved the positive
throughput shape (+0.980% paired mean, 4/4 wins, -0.240% J/job), but did not clean up the boundary:
mean debt still worsened by +1.622 C*s, mean peak rose by +0.5 C, average `matmul` rise was slightly
worse (10.600 C vs 10.250 C), and `memory` phases warmed more on average (2.500 C vs 1.250 C).
The exact-start subset was cleaner but too small (N=2, +0.890% jobs/sec, -0.033 C*s debt). This
rules out a simple "memory only after matmul below 60 C" fix; the next policy needs to target the
late hot-phase outliers more directly.

A targeted phase-transition guard was added for that late-hot case. The new `phase_guard_*` policy
fields can delay a configured class only after a configured previous class and only when measured
heat signals cross thresholds. The first candidate,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard.yaml`,
keeps the hot-only debt curve and unconditional `memory` pass, then delays `matmul` for 220 ms when
it follows `matmul`, current temperature is at least 54 C, recent 4s debt is at least 3.5 C*s, and
recent 3s temperature change is at least 8 C.

On the varied trace at N=8, `tc_hot_debtcurve5_phaseguard` reached +1.301% aggregate jobs/sec and
+1.309% paired mean with 8/8 paired wins (one-sided sign p = 0.0039). Compared with `reactive60`,
J/job was essentially flat-to-better (-0.129%), mean peak was only +0.125 C, and the debt penalty
was +1.770 C*s. The start-matched subset is better: within <=1 C first-job starts, N=6 kept 6/6
wins, +1.530% jobs/sec, -0.760 C*s debt, and -0.038% J/job.

This improves the varied-trace boundary but does not solve it. Average `matmul` rise flipped from
worse under the plain varied-trace lead to better here (8.475 C vs 10.550 C), and average `memory`
rise also improved (0.833 C vs 2.750 C). However, max `matmul` rise is still worse (16.500 C vs
15.625 C), average power is higher for both classes, and the exact-start subset is only N=3 with
+0.765 C*s debt. Treat `tc_hot_debtcurve5_phaseguard` as the new best hard-trace candidate, not as
a breakthrough claim.

The comparison tool now writes `phase_aggregate.md` when run summaries include per-phase
fingerprints. Regenerating the phaseguard N=8 summaries exposed the exact offender:
`tc_hot_debtcurve5_phaseguard` improves end-rise on `matmul-small` (-2.250 C),
`matmul-large` (-2.750 C), `matmul-long` (-3.500 C), and `matmul-wide` (-5.750 C), but worsens
`matmul-base` by +3.875 C and +2.273 W. That means the hard-trace caveat is not a broad
`matmul` problem; it is concentrated in the first hot job after `memory-mid`.

A follow-up memory-residue diagnostic,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_memresidue.yaml`,
tested the hypothesis that the remaining max-rise issue comes from `matmul` after a `memory` phase
that did not really dissipate heat. It delays `matmul` after `memory` for 150 ms only when current
temperature is at least 49 C and recent 4s debt is at least 1.5 C*s. On the varied trace at N=4 it
was a near miss, not a lead: +1.244% paired throughput, 3/4 wins, -0.680 C*s aggregate debt, and
unchanged mean peak, but +1.060% J/job and worse max `matmul` rise (17.250 C vs 16.250 C). This
rules out memory-residue delay alone as the fix. The current hard-trace lead remains
`tc_hot_debtcurve5_phaseguard`.

A more precise phase-key diagnostic,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phasekey_base.yaml`,
keeps the original hot-only debt curve and adds a two-rule `phase_guards` list: the previous
matmul-after-matmul 220 ms guard plus a 250 ms guard only for `matmul-base` immediately after
`memory-mid`. At N=4 it won paired throughput on every repeat (+0.966% mean, 4/4 wins) and improved
class-level `matmul` shape (average rise 11.200 C -> 9.700 C; max rise 15.250 C -> 13.250 C).
However, it is not clean enough to promote: aggregate debt worsened by +1.337 C*s, J/job worsened
by +0.479%, mean max temperature rose by +0.5 C, and `matmul-base` still had higher average rise
(+0.500 C) and peak rise (+2.000 C). The exact-start subset was too small (N=2) and still had a
J/job penalty (+1.447%). This supports phase-history targeting as a useful diagnostic, but the
250 ms `matmul-base` guard is not the next N=8 lead.

Two smaller targeted-delay screens tested whether the 250 ms `matmul-base` delay was simply too
large. The 100 ms variant reached +2.671% paired throughput at N=2 and -1.896% J/job, but had no
exact telemetry-start subset, +4.367 C*s mean debt, and still raised absolute matmul peaks by up to
+1.5 C in the phase table. The 150 ms variant was more balanced (+1.061% paired throughput, 2/2
wins), but still spent +1.141 C*s debt and +0.384% J/job. These screens say the phase-key target is
useful for diagnosis, not that smaller delay alone is the fix.

The phase fingerprint/report path now records absolute phase temperatures in addition to relative
rises: average start, end, peak, and max peak temperature. That changed the interpretation of the
phaseguard caveat. A fresh varied-trace N=8 comparison,
`reports/external_cuda_mixedtrace_varied8_phaseguard_abs_start45_exact_n8_compare/`, shows
`tc_hot_debtcurve5_phaseguard` at +1.475% aggregate jobs/sec and +1.487% paired mean with 6/8
throughput wins. J/job was slightly better (-0.072%) and mean max temperature was essentially flat
(+0.125 C), but aggregate debt was still +1.110 C*s. The start-matched view is cleaner: within
<=1 C first-job telemetry starts, N=5 had 4/5 wins, +1.542% jobs/sec, -0.627 C*s debt, and +0.236%
J/job; exact-start N=3 had +1.602% jobs/sec, -0.249 C*s debt, and -0.155% J/job. The absolute phase
table shows matmul peaks are no longer the main blocker: `matmul-base` peak was -0.250 C vs
reference, `matmul-small` was flat, and the other matmul phases were only +0.125 to +0.250 C. The
remaining caveat is higher average power and warmer memory phases (`memory-mid` +3.000 C absolute
peak, `memory-tail` +1.875 C), plus debt sensitivity in pairs with larger telemetry-start gaps.
This makes `tc_hot_debtcurve5_phaseguard` the strongest hard-trace candidate so far, but still not
a clean breakthrough claim.

That diagnosis produced a better candidate:
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem.yaml`.
It keeps `memory` in `always_admit_classes`, but also includes `memory` in the current-temperature,
response, and debt guard class lists. Because those guards run before always-admit, `memory` remains
a cooling/free class when cool, while `memory-mid` and `memory-tail` get a short pause when they
enter at 60 C or hotter. On the varied trace at N=8,
`tc_hot_debtcurve5_phaseguard_hotmem` reached +1.161% aggregate jobs/sec and +1.162% paired mean
with 7/8 wins (one-sided sign p = 0.0352). This is the cleanest hard-trace thermal result so far:
mean debt improved by -1.902 C*s, mean max temperature fell by -0.5 C, and the <=1 C start-matched
subset kept 5/6 wins with +1.045% jobs/sec and -1.217 C*s debt. Absolute phase peaks also improved:
all five `matmul` phases were lower than reference by -0.125 C to -0.500 C, `memory-mid` was
-1.000 C, and `memory-tail` was -0.375 C. The remaining caveat is energy/power: J/job worsened by
+0.428%, average `matmul` power was +1.268 W, and average `memory` power was +1.671 W. Treat
`tc_hot_debtcurve5_phaseguard_hotmem` as the new hard-trace lead, but still not a final
breakthrough claim until the power/J-job cost is flattened or reproduced on a less synthetic
benchmark.

A lighter hot-memory ablation,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_current.yaml`,
kept `memory` in the current-temperature and debt guards but removed it from the response-guard
class list. At N=4, `tc_hot_debtcurve5_phaseguard_hotmem_current` still won all paired throughput
repeats (+0.880% mean) and slightly improved aggregate J/job (-0.183%) and debt (-0.227 C*s).
However, it gave back the clean phase-temperature result: `memory-mid` peaked +2.000 C hotter than
reference, `memory-tail` +1.000 C hotter, and `matmul-wide` +0.500 C hotter. This says the memory
response guard is probably part of why the full hot-memory policy lowered every absolute phase
peak. Do not promote or extend this ablation as configured; keep it as evidence that simply
removing memory response delays helps energy but weakens the thermal-cleanliness claim.

A second hot-memory ablation added config support for per-class response-guard delays, then kept
the full hot-memory guard shape while reducing only `memory` response delays from 150 ms to 100 ms:
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_memresp100.yaml`.
At N=4, `tc_hot_debtcurve5_phaseguard_hotmem_memresp100` was faster than the full hot-memory lead's
screen shape (+1.659% paired mean, 4/4 wins), but it missed the thermal bar: aggregate debt worsened
by +1.688 C*s, mean max temperature rose by +0.25 C, and exact-start pairs still spent +1.538 C*s
debt. Absolute phase peaks were no longer uniformly lower: `matmul-small` was +0.750 C,
`memory-tail` was +0.750 C, and several other phases were +0.250 C. This brackets the response
delay tradeoff: removing or shrinking memory response delay can recover throughput or energy, but
the 100 ms memory response setting is too light to preserve the clean phase-temperature result.
Do not extend it as configured.

The 125 ms per-class midpoint,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_memresp125.yaml`,
was more energy-friendly but still not thermally clean enough to promote. At N=4 it had +1.738%
paired throughput with 4/4 wins, aggregate J/job improved by -0.415%, and the exact-start subset
had -0.150 C*s debt and -0.732% J/job. But aggregate debt was still +0.424 C*s, and absolute phase
peaks were mixed: `memory-mid` was -2.750 C, but `memory-tail` was +1.500 C and several matmul
phases were +0.250 C to +0.500 C. This is a better energy/throughput trade than the 100 ms
class-wide ablation, but it still loses the full hot-memory lead's uniformly lower absolute phase
peaks.

The response-delay override now also supports `phase_key`, which enables phase-specific response
delay tuning without weakening all memory phases. The first such config,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_memmid125.yaml`,
reduced only `memory-mid` response delays to 125 ms while leaving `memory-tail` and `matmul` at
150 ms. At N=4, `tc_hot_debtcurve5_phaseguard_hotmem_memmid125` improved aggregate debt by
-0.659 C*s and J/job by -1.012% with the same mean max temperature, so it is the cleanest
energy-leaning branch so far. It is not the new lead: paired throughput was only +0.714% with 3/4
wins, and absolute phase peaks were still mixed (`matmul-large` +0.500 C, `matmul-wide` +0.250 C,
`memory-prime` +0.250 C). Keep this branch as a diagnostic for energy tuning, but the full
`tc_hot_debtcurve5_phaseguard_hotmem` remains the hard-trace lead.

Less-synthetic model-kernel probes are now available, but they do not yet replicate the hard-trace
lead. The first 6-job model trace,
`configs/external_model_plan.attention_mlp_conv_6job.yaml`, ran attention/MLP/conv/norm external
PyTorch subprocess jobs successfully under the controlled plan path, but the N=2 comparison stayed
mostly below the guard: `reactive60` had 0.000 C*s debt and max 57 C, while
`tc_hot_debtcurve5_phaseguard_hotmem` had only +0.193% paired throughput, 1/2 wins, 0.000 C*s debt,
and no real active-control signal. A pre-run 55 C warmup attempt was interrupted after producing
only partial/unpaired artifacts, and those are not used as evidence.

The hotter 7-job model trace,
`configs/external_model_plan.attention_mlp_conv_hot_7job.yaml`, adds an in-run attention warmup and
does exercise the guard intermittently. The clean N=2 comparison is
`reports/external_modeltrace_hot7_hotmem_start45_band1_n2_compare/`. It is a useful protocol
advance but a negative replication: `tc_hot_debtcurve5_phaseguard_hotmem` averaged +2.296% paired
throughput with only 1/2 wins, debt worsened by +0.758 C*s, mean max temperature rose by +0.5 C,
and J/job worsened by +0.729%. The only <=2 C start-matched pair was actually slower (-0.390%) with
higher J/job (+1.295%). Phase peaks were also mixed: `attention-long` was -1.000 C, but
`conv-vision` was +1.000 C, `mlp-block` +0.500 C, `mlp-tail` +0.500 C, and `norm-prime` +1.500 C.
This says the planned CUDA varied-trace lead has not yet generalized to model-shaped external
kernels. Re-analysis with the post-warmup start metric sharpened the result: pair 1 had a +10 C
candidate start gap at the first controlled phase, and the only <=2 C post-warmup-matched pair was
the negative one (-0.390% throughput, +1.295% J/job). The next model-trace validation needs a
stronger in-run warmup/longer plan or a different policy; the current evidence is not a
model-kernel breakthrough.

A targeted model-trace diagnostic,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_modelguard.yaml`,
adds short phase-key guards for hot `conv-vision`, `mlp-tail`, and `mlp-block` model phases. In the
N=2 hot-7 comparison at
`reports/external_modeltrace_hot7_modelguard_start45_band1_n2_compare/`, it improved aggregate debt
(-1.014 C*s) and aggregate J/job (-0.941%) with +0.877% paired throughput, but the fair
post-warmup-matched subset was only N=1 and lost throughput (-0.325%) with almost no debt
improvement (-0.016 C*s) and worse J/job (+0.816%). The guard fired where intended (`mlp-tail` in
both candidate runs and `conv-vision` once), so this is a useful diagnostic, not an extension-worthy
model-kernel lead.

Repeating the hot-7 model plan twice per run gives a harder 14-job model-kernel protocol:
`reports/external_modeltrace_hot7x2_hotmem_start45_band1_n2_compare/`. On this longer trace,
`tc_hot_debtcurve5_phaseguard_hotmem` kept a small throughput signal at N=4 (+0.689% paired,
4/4 wins, one-sided sign p = 0.0625), but it was still not Pareto-clean: aggregate debt worsened
by +1.370 C*s, mean max temperature rose by +0.25 C, and J/job was only flat (-0.060%). The
post-warmup <=2 C matched subset kept 2/2 wins at +0.379%, but still spent +2.004 C*s debt. This
is a better model-trace throughput replication than the one-cycle hot-7 run, but not a breakthrough.

A small current-temperature-delay tuning branch,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_ct150.yaml`,
raises the hot `current_temp_delay_ms` from 100 ms to 150 ms while leaving the rest of the
hot-memory policy shape unchanged. On the same hot-7x2 model trace at N=5
(`reports/external_modeltrace_hot7x2_hotmem_ct150_start45_band1_n2_compare/`), it averaged
+0.790% paired throughput with 4/5 wins, so the fifth repeat knocked it below the sign-test bar
(p = 0.1875). Aggregate debt was worse by +1.091 C*s, mean max temperature rose by +0.6 C, and
J/job worsened by +0.530%. The stricter matched subsets are more encouraging but too small:
<=1 C start-matched kept 3/3 wins at +1.244% with -0.353 C*s debt, and <=1 C post-warmup-matched
kept 2/2 wins at +1.263% with -2.282 C*s debt. Phase peaks remain mixed, especially `mlp-block`,
`mlp-tail`, and `attention-long`. Keep ct150 as the best model-trace diagnostic so far, not as a
claim.

Shuffling the 14-job model trace created the first real model-kernel lead. The shuffled plan is
`configs/external_model_plan.attention_mlp_conv_hot_7job_shuffle_a.yaml`; it keeps the same
attention/MLP/conv/norm jobs but moves memory phases around the hot blocks. In
`reports/external_modeltrace_hot7x2_shuffle_a_ct150_start45_band1_n3_compare/` (extended with
`-SkipCompleted`, so the report path says `n3` but the comparison is N=5),
`tc_hot_debtcurve5_phaseguard_hotmem_ct150` achieved +0.783% aggregate jobs/sec and +0.783% paired
mean with 5/5 wins (one-sided sign p = 0.0312). Unlike the fixed-order hot-7x2 result, the aggregate
thermal/energy metrics also moved the right direction: debt improved by -0.539 C*s, J/job improved
by -0.544%, and mean max temperature was unchanged at 61.8 C. Start-matched subsets support the
throughput signal but remain small: <=2 C first-start matched kept 4/4 wins at +0.871%, -1.396 C*s
debt, and -0.413% J/job; <=2 C post-warmup matched kept 4/4 wins at +0.677%, -0.807 C*s debt, and
-0.508% J/job. Absolute phase peaks are close but not uniformly lower: `conv-vision` was -0.2 C,
`mlp-block` -0.2 C, `mlp-tail` flat, `norm-tail` -1.4 C, while `attention-long`, `attention-warm`,
and `norm-prime` were +0.4 C. This is the best model-kernel result so far and a legitimate lead,
but it needs replication on another shuffled order or a larger N before calling it a breakthrough.

The second shuffled order is a negative replication for the broad ct150 claim. Plan
`configs/external_model_plan.attention_mlp_conv_hot_7job_shuffle_b.yaml` clusters `conv-vision` and
`mlp-tail` before `norm-prime`, then runs `attention-long`, `mlp-block`, and `norm-tail`. In
`reports/external_modeltrace_hot7x2_shuffle_b_ct150_start45_band1_n3_compare/`, ct150 was only
+0.435% paired throughput with 2/3 wins (sign p = 0.5000), while aggregate debt worsened by
+2.157 C*s, max temperature rose by +0.333 C, and J/job worsened by +1.556%. Even the <=2 C
first-start-matched subset kept only the throughput signal (+0.435%) while spending +2.157 C*s
debt and +1.570% J/job, and there were no <=2 C post-warmup-matched candidate pairs. This means the
shuffled-A result is real enough to study but not order-robust enough to call breakthrough-grade.

Two targeted repairs for shuffled-B did not fix the order sensitivity. The MLP transition guard,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_ct150_mlpguard.yaml`,
adds narrow 150 ms phase-key delays for hot `mlp-tail` after `conv-vision` and hot `mlp-block`
after `attention-long`. In
`reports/external_modeltrace_hot7x2_shuffle_b_ct150_mlpguard_start45_band1_n3_compare/`, it still
had only +0.434% paired throughput with 2/3 wins (sign p = 0.5000), aggregate debt worsened by
+1.223 C*s, max temperature rose by +0.333 C, and J/job worsened by +0.502%. Phase rises improved
for `conv-vision`, `mlp-block`, `mlp-tail`, `norm-prime`, and `norm-tail`, but run-level debt and
matched summaries stayed worse. The memory-response variant,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_ct150_memresp220.yaml`,
raises only `norm-prime`/`norm-tail` response-guard delays to 220 ms. In
`reports/external_modeltrace_hot7x2_shuffle_b_ct150_memresp220_start45_band1_n3_compare/`, it lost
all paired throughput comparisons (-0.336%, 0/3 wins), still spent +1.336 C*s aggregate debt, and
raised mean max temperature by +0.333 C despite a small aggregate J/job improvement (-0.421%).
Neither branch should be extended as configured.

The richer phase-guard primitive now supports `min_total_debt_c_s`, which lets a phase guard look at
total accumulated thermal debt instead of only the recent-window debt. This was added because
shuffle-B often admitted `mlp-block`/`attention-long` while total debt was already 4-7 C*s but
`recent_thermal_debt_c_s` had reset to 0. The first total-debt candidate,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_ct150_clusterdebt.yaml`,
delays `attention-long` after `norm-prime` and `mlp-block` after `attention-long` only when total
debt is elevated. It did not repair shuffled-B:
`reports/external_modeltrace_hot7x2_shuffle_b_ct150_clusterdebt_start45_band1_n3_compare/` showed
-0.104% paired throughput, 2/3 wins, +0.505 C*s aggregate debt, unchanged mean max temperature,
and +0.370% J/job. It improved some phase-level rises (`mlp-block` -3.833 C average rise,
`norm-tail` -1.667 C), but the overall effect is still not viable. Keep `min_total_debt_c_s` as a
tool; do not extend this clusterdebt config as written.

A broader total-debt runtime guard also failed. Config
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_ct150_totaldebt55.yaml`
lets the existing debt guard use total accumulated debt (`debt_guard_window_sec: null`) and lowers
its current-temperature floor to 55 C. On shuffled-B at
`reports/external_modeltrace_hot7x2_shuffle_b_ct150_totaldebt55_start45_band1_n3_compare/`, it
fired much more often (up to 9/14 delayed jobs) but did not recover the signal: paired throughput
was only +0.188% with 2/3 wins, aggregate debt worsened by +2.990 C*s, mean max temperature rose by
+0.333 C, and J/job worsened by +0.462%. It improved `attention-long` and `mlp-tail` average rises
but made `mlp-block` and `conv-vision` worse. This says total-debt state is useful, but a broad
low-temperature debt guard is too blunt for the model trace.

Regenerating the fixed, shuffled-A, and shuffled-B ct150 per-run reports with
`decision_summary.md` exposed the first concrete order-sensitivity mechanism. In shuffled-A, ct150
spent its delay mostly on hot attention phases: 300 ms each on `attention-long` and
`attention-warm` response guards, plus smaller current-temperature delays. In fixed order and
shuffled-B, much more delay landed on memory phases, especially `norm-tail`/`norm-prime` response
guards; shuffled-B spent 600 ms on `norm-tail` response guard and 300 ms on `norm-prime` response
guard while still admitting `attention-long` and `mlp-block` under elevated total debt. That led to
a narrow diagnostic branch,
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_ct150_nomemresp.yaml`,
which keeps ct150's 150 ms current-temperature behavior but removes `memory` from
`response_guard_classes`.

That branch improved the thermal shape but lost too much throughput. On shuffled-B at
`reports/external_modeltrace_hot7x2_shuffle_b_ct150_nomemresp_start45_band1_n3_compare/`,
extended to N=5 with `-SkipCompleted`,
`tc_hot_debtcurve5_phaseguard_hotmem_ct150_nomemresp` had -0.191% paired throughput with 3/5 wins,
-0.433 C*s aggregate debt, -0.2 C mean max temperature, and +0.276% J/job. Phase fingerprints
showed useful cleanup (`attention-long` average rise -2.5 C, `mlp-tail` -0.6 C, `norm-tail`
-0.5 C), but `attention-warm`, `conv-vision`, and `mlp-block` average rises worsened. The <=2 C
first-start-matched subset still averaged -0.199% throughput despite 3/4 wins. The <=2 C
post-warmup-matched subset was positive (+0.592%, 2/2 wins, -1.479 C*s debt, -0.491% J/job), but
N=2 is not enough evidence and the aggregate remains slower. This confirms that memory response
delays are part of the order-sensitivity problem, but simply removing them is not the fix.

A no-warmup active-start diagnostic tried to isolate the first controlled phase from the in-run
warmup job. The plan is
`configs/external_model_plan.attention_mlp_conv_hot_6job_shuffle_b_no_warmup.yaml`, and the N=5
comparison is
`reports/external_modeltrace_hot6_shuffle_b_nomemresp_start55_band1_n3_compare/` (the path says
`n3`, but the prefix was extended with `-SkipCompleted`). This run used the no-memory-response
ct150 branch against `reactive60`. It kept a small throughput/energy signal (+0.451% paired
throughput, 4/5 wins, -0.641% aggregate J/job, and -0.2 C mean max temperature), but it was not
thermally clean: aggregate debt was slightly worse (+0.097 C*s), the exact-start subset was
negative (-0.142% throughput at N=2), and the start-conditioning report still measured run starts
around 44-45 C despite the requested 55 +/- 1 C gate. The script now accepts a final in-band
reading before failing the start gate, fixing one matched-start harness bug, but this diagnostic
showed a deeper lifecycle issue: the old PowerShell gate warmed the GPU before launching the Python
controlled-experiment process, so startup time could cool the GPU before the first controlled job.

The active-start gate has now moved into `locality experiment controlled-external` and
`controlled-external-plan` via `--start-temp-target-c`, `--start-temp-tolerance-c`,
`--start-temp-warmup-command`, `--start-temp-fine-warmup-command`,
`--start-temp-poll-sec`, `--start-temp-overshoot-poll-sec`, and
`--start-temp-max-cycles`. The
controlled runner records the accepted in-band telemetry sample before job one and resets the run
start timestamp after gate completion, so throughput duration does not include warmup time. Smoke
artifact `reports/start_gate_smoke_v2/` proves the fix on real NVIDIA telemetry: the gate accepted
49 C for a 50 +/- 1 C target, `first_job_start_temp_c` was 49 C, the first controller decision saw
49 C, and reported duration was 2.412 s rather than the 40 s gate wait. A corrected one-pair
model-trace smoke,
`reports/external_modeltrace_hot6_shuffle_b_nomemresp_ingate55_v2_band1_n1_compare/`, had matched
starts at 54 C vs 55 C and removed the false huge throughput jump that appeared before duration
reset. The corrected result is small and not extension-worthy by itself: +0.134% paired throughput,
-0.022 C*s debt, unchanged 62 C peak, and +1.617% J/job for
`tc_hot_debtcurve5_phaseguard_hotmem_ct150_nomemresp`.

Retesting the actual ct150 lead under the fixed in-process gate strengthens the throughput signal
but does not clear the breakthrough bar. On shuffled-A with the original in-run warmup plan,
`reports/external_modeltrace_hot7x2_shuffle_a_ct150_ingate45_band1_n3_compare/` was extended to
N=5. `tc_hot_debtcurve5_phaseguard_hotmem_ct150` averaged +0.895% paired throughput with 4/5 wins,
-0.577 C*s aggregate debt, and +0.2 C mean max temperature, but J/job worsened by +0.572% and the
post-warmup-matched subset was too small/mixed (N=3 at <=2 C, +0.594% throughput, -0.543 C*s debt,
+1.075% J/job). This confirms the earlier shuffled-A lead was not only a pre-launch-gate artifact,
but it also shows the warmup phase still creates post-warmup matching ambiguity.

To remove that ambiguity, a no-warmup shuffled-A plan was added:
`configs/external_model_plan.attention_mlp_conv_hot_6job_shuffle_a_no_warmup.yaml`. Under a 55 +/- 1
C in-process start gate, `reports/external_modeltrace_hot6_shuffle_a_ct150_ingate55_band1_n3_compare/`
showed a smaller but cleaner thermal direction: +0.486% paired throughput with 2/3 wins, -1.381 C*s
aggregate debt, -0.333 C mean max temperature, and +0.945% J/job. Exact-start N=1 was negative
(-0.165% throughput, +0.749 C*s debt), so this is not a claim. The 55 C no-warmup gate also exposed
a harness tuning issue: 0.25s warmup pulses could time out, while 1.0s pulses reached the band but
often bounced between roughly 43 C and 61 C before settling. The gate is now correct, but the
warmup controller is still crude.

The PowerShell duel wrapper now accepts fractional `-StartTempPollSec`, so the next 55 C active-start
run can try longer warmup pulses with faster post-overshoot polling to catch cooldown through the
target band. Prefer the in-process CLI gate for new runs, for example
`--start-temp-target-c 54 --start-temp-tolerance-c 3 --start-temp-poll-sec 0.5
--start-temp-overshoot-poll-sec 0.05` plus a short fine warmup pulse around 0.10 s. This is a
protocol fix only; do not count gate-stability tests as thermal-policy evidence.

Controlled external runs now also accept `--max-temp-abort-c`. The guard samples telemetry before
each external job/serving phase, records the guard sample into SQLite, and aborts before launching
the next job if the primary GPU temperature is at or above the ceiling. On abort, the runner still
finalizes the run and writes a partial analysis report. Use this for matched hot serving checks
instead of relying only on policy behavior; a conservative local ceiling such as 62 C is enough for
the current short probes.

Two MLP-energy cleanup variants tested whether the ct150 lead's J/job penalty could be repaired by
adding phase-key delays only to hot `mlp-block`/`mlp-tail` phases. Config
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_ct150_mlpenergy.yaml`
adds a 220 ms guard, while
`configs/controller.thermal_credit_60_external_matmul_response_guard_soft_hot_debtcurve5_phaseguard_hotmem_ct150_mlpenergy170.yaml`
uses a 170 ms guard. On the same no-warmup shuffled-A 55 C active-start protocol, neither should be
extended. The 220 ms version cleaned aggregate debt (-0.344 C*s), max temp (-0.334 C), and J/job
(-0.667%), but lost throughput (-0.068%, 1/3 wins). The 170 ms midpoint was worse: -0.122%
throughput, +0.537 C*s debt, unchanged max temp, and +0.299% J/job, with one bad pair at +6.373 C*s
debt. The sweep summary is
`reports/external_modeltrace_hot6_shuffle_a_active55_energy_sweep_robustness/`: plain ct150 remains
the best active-start choice among these three (+0.486%, 2/3 wins, -1.381 C*s debt), even though it
still fails the energy/Pareto bar.

The focused corrected-gate ledger,
`reports/external_modeltrace_ct150_ingate_robustness/`, summarizes the two ct150 in-process-gate
model-trace reports: paired N=8, +0.741% weighted throughput, 6/8 wins, worst report +0.486%, but
0 Pareto-clean reports. That is a meaningful testing signal, not a breakthrough.

The comparison robustness ledger now makes this order-sensitivity easier to see without manually
reading every report. New CLI command:

```powershell
locality summarize-comparisons --comparison <report-or-comparison.json> --out <out-dir>
```

It writes `comparison_robustness.md`/`.json`, grouping existing `comparison.json` files by policy
and reporting paired N, weighted mean jobs/sec delta, worst per-report jobs/sec delta, paired wins,
significant-report count, Pareto-clean-report count, clean debt/J-job/max-temperature counts, and
the selected first-start/post-warmup matched subsets. On the focused hot-7x2 model-trace ledger,
`reports/external_modeltrace_hot7x2_ct150_robustness/`,
`tc_hot_debtcurve5_phaseguard_hotmem_ct150` is throughput-positive across fixed/shuffled reports
(3 reports, paired N=13, +0.706% weighted jobs/sec, worst report +0.435%, 11/13 wins), but only
1/3 reports is Pareto-clean and the clean counts are 1/3 for debt, J/job, and max temperature. That
confirms ct150 is a lead-shaped diagnostic, not a breakthrough-grade claim.

The broad all-report ledger, `reports/all_comparison_robustness/`, is a triage view across mixed
protocol generations, not a direct statistical claim. It still gives useful direction: the
`tc_hot_debtcurve5` family has the best multi-report external-throughput robustness so far
(6 reports, paired N=48, +1.717% weighted jobs/sec, worst report +1.323%, 45/48 wins, 5 significant
reports), but it is clean on debt/max-temperature in only 2/6 reports. `tc_class_guard_light` is the
largest throughput mover (4 reports, paired N=40, +3.342%, 40/40 wins), but has 0 Pareto-clean
reports and 0/4 clean debt reports. The current research problem is therefore not finding any
throughput lift; it is finding a lift that stays clean across order, start temperature, debt, and
energy.

Per-run analysis now also writes `decision_summary.json` and `decision_summary.md`. These group
controller decisions by decision/reason/workload class/phase key and include count, total delay,
average delay, average current temperature, average total/recent debt, average recent temperature
change, and average headroom. Use this before creating the next model-trace guard: the question is
not merely how many jobs were delayed, but whether a guard is firing on the same phase/state
conditions in the good and bad orderings.

Warmup-gated external artifact:

- `reports/external_cuda_matmul_1p5s_warm55_n2_compare/`

Using `-WarmupTargetTempC 55` made the 1.5s/6-job protocol enter active control in both physical
orders. `tc_class_guard_light` still won throughput consistently (+2.687%, 2/2 paired wins), with
same mean peak (63 C) and lower J/job (-1.664%), but mean debt was higher by +3.214 C*s because one
pair paid +8.496 C*s while the other saved -2.067 C*s. This is a stronger external throughput
signal than the cold-start probe, but still not a clean Pareto improvement.

Interpretation: the external subprocess harness is working and finds real policy differences, but
the current light policy is not yet a breakthrough on sustained external matmul. It can trade less
delay for more throughput, yet under heavier heat it often pays for that with extra thermal debt.
The simple debt guard was not enough, and the first hysteresis variant did not solve the sustained
matmul case. Direct response/headroom control is more promising because it makes delay strength
depend on measured warming near the guard rather than only cumulative/recent debt. The strict
version over-delayed under matched starts; the soft version restores throughput but still spends
extra debt. Hard 5 C*s debt capping overcorrected. A hot-only progressive debt curve is the best
shape so far because it preserves more throughput and lowers average `matmul` rise. The stricter
N=8 exact-start matmul validation shows a repeatable real-GPU throughput improvement with
flat-to-lower debt in the <=1 C matched subset. The planned mixed external trace strengthens the
case: it repeats the 8/8 throughput-win shape at a larger +2.278% paired lift while keeping mean
debt, mean peak, and J/job flat-to-better. The result is now meaningfully beyond a single synthetic
schedule. The varied planned trace is the current boundary: throughput still improves, but debt and
`matmul` rise get worse. The first cooler and conditional-memory tuning attempts did not fix that
boundary. The phase-transition guard is the first varied-trace candidate to preserve the 8/8
throughput-win shape while improving average `matmul` rise and the <=1 C start-matched debt subset,
but max `matmul` rise and power remain unresolved. The first phase-key-specific follow-up improved
class-level `matmul` rise but did not cleanly solve energy. Adding absolute phase-temperature
fingerprints showed the old `matmul-base` caveat was partly a relative-rise artifact: the fresh
phaseguard N=8 keeps absolute matmul peaks within roughly +/-0.25 C while preserving a +1.5%
throughput signal, but it still warms memory phases, raises average power, and has debt-sensitive
pairs when telemetry starts are not tightly matched. Adding hot-memory guards then produced the
cleanest hard-trace point so far: +1.16% paired throughput, 7/8 wins, lower debt, lower mean max
temperature, and lower absolute peaks for every phase on the varied external trace. The remaining
barrier is energy/power, not peak temperature. A lighter current/debt-only hot-memory ablation
lowered J/job at N=4, but reintroduced hotter memory phase peaks, so the response component appears
important to the current thermal cleanliness. A 100 ms memory-only response-delay variant improved
throughput but also reintroduced extra debt and hotter phase peaks; the 125 ms class-wide variant
improved energy but remained phase-mixed. A phase-specific `memory-mid` 125 ms variant improved
energy/debt while weakening the throughput win shape. This is promising and real, but not yet a
breakthrough claim. The new model-kernel external trace is the current reality check: the harness
now reaches less synthetic kernels, and ct150 has produced the first model-trace lead on shuffled-A.
The claim is still not final because fixed-order hot-7x2 was mixed and shuffled-B was a negative
replication with worse debt and J/job. First-order repairs targeting `mlp` transitions or hotter
memory response did not solve shuffled-B, and the first total-debt guards also failed to recover the
throughput/debt shape.

## LLM-Style Serving Update

As of 2026-06-13, the strongest active evidence path is the minimal LLM-style serving
simulator rather than further ct150 delay tuning. The hot matrix in
`reports/llm_serving_hot_matrix/matrix_summary.md` uses request arrivals,
prefill/decode phases, useful SLO-goodput, p95/p99 latency proxies, thermal debt,
throttle-risk, energy/token, dynamic facility energy, and water proxy metrics. The
facility layer now reports effective PUE/WUE from ambient excess and average hotspot
excess over the debt threshold; it is still a proxy, not a cooling digital twin. After
switching the simulator prediction path to an RC/exponential thermal model and adding
the predictive headroom policy, the matrix has strong simulator support: 28/30 scenarios
support the claim, with Wilson 95% support interval 0.787-0.982.
Under the configured facility proxy, `thermal-headroom-mpc` also improves mean useful
output tokens per facility kWh from 157,175 to 659,531 and useful output tokens per
liter from 142,268 to 597,424 versus reactive. These are simulator/resource-accounting
numbers, not measured data-center savings, but they give the project the right
cost-and-water evaluation axis.

The phase-aware result is more important than the plain token-bucket result. The
original thermal-credit-window policy beat plain thermal-credit but was still too
serial. After adding `thermal-headroom-mpc`, a short-horizon action-scoring variant
that uses immediate RC-predicted action temperature, virtual thermal-debt penalty,
decode-batch value, prefill-unlock value, and SLO urgency, the hot matrix moved from
moderate to strong simulator support: 28/30 scenarios support the claim, with Wilson
95% support interval 0.787-0.982. `thermal-headroom-mpc` beats `thermal-credit-window`
in 28/30 direct comparisons and raises mean useful goodput from 0.095 to 0.216 req/s
while keeping mean thermal debt below reactive (46.737 C*s vs 53.731 C*s) and mean max
temperature near the same envelope (60.493 C vs 61.048 C). Treat this as stronger
simulator evidence that the breakthrough mechanism, if it exists, is not generic
thermal delay. It is predictive headroom spending: spend heat on short prefill chunks
when they unlock future decode occupancy, and price that spend against thermal debt.

The external LLM phase smoke bridge is alive but not proof: the paired reactive and
thermal-credit smoke summaries both reached only 51-52 C, had zero thermal debt, and
made zero delayed decisions. They validate the real CUDA prefill/decode reporting path
and provide phase fingerprints, but the matrix remains simulator evidence until a
matched hot external serving trace exercises the controller.

A first bounded hot external LLM phase probe now exercises the real controller:
`external_llm_phase_hot_probe_reactive` delayed 1/8 decisions, reached 61 C, and
accrued 3.997 C*s of debt; `external_llm_phase_hot_probe_thermal_credit` delayed 3/8
decisions, reached 59 C, accrued 1.685 C*s, and admitted all four decode jobs via the
phase-aware `always-admit workload class` path while delaying three prefill jobs. This
is the right qualitative mechanism, but not yet a publishable performance comparison.
The report now separates post-delay job-start temperature from pre-delay admission
temperature: thermal-credit is job-start cooler because it delays before launch. The
single pair is first-admission matched within 2 C (reactive 56 C, thermal-credit 58 C)
but not post-warmup-admission matched (reactive 55 C, thermal-credit 51 C). Collect N>1
hot pairs using the admission-matched tables, and target tighter post-warmup admission
matching before treating external deltas as evidence.

A no-internal-warmup plan now exists at
`configs/external_model_plan.llm_prefill_decode_hot_probe_nowarm.yaml` so the external
start gate, not a measured warmup job, can create the hot starting condition. First gate
calibration attempts showed the problem is pulse sizing: a 1.0 s MLP pulse often jumps
past a tight 54-58 C band, while a 0.35 s pulse barely reached 46 C over 12 cycles. Next
try an intermediate 0.6-0.75 s coarse pulse, a short fine pulse around 0.10 s, a wider
admission-start target, and `--start-temp-overshoot-poll-sec 0.05` before collecting N>1
nowarm pairs.

An adaptive coarse/fine start gate is now implemented for controlled external runs. The
first no-warm adaptive pair completed but is not evidence for the policy: reactive
started/admitted at 57 C and delayed 2/7 jobs, while thermal-credit started/admitted at
52 C and delayed 0/7 jobs. The raw no-warm adaptive comparison is Pareto-clean only
because the candidate was much cooler, so keep it as a gate-calibration datapoint.

A lower-threshold no-warmup 54 C matched diagnostic is negative for the current live
external thermal-credit controller. In the admission-matched pair, reactive admitted
the first controlled job at 54 C while thermal-credit admitted at 53 C. Thermal-credit
delayed only one prefill and always-admitted decode, but ended slower and thermally
worse: -0.529% jobs/sec, +3.517 C*s debt, +3.487% estimated J/job, and +2 C max
temperature versus `external_llm_phase_nowarm54_reactive_match53`. The combined
external LLM robustness ledger across the hot-probe comparison and this matched 54 C
comparison is also negative for the old live `thermal_credit` policy: paired N=2,
-1.612% mean jobs/sec, 0/2 wins, and 0 Pareto-clean reports. This does not falsify the
new simulator mechanism; it falsifies the simpler live controller as a breakthrough
candidate. The next external implementation needs the predictive action-value logic,
not just decode always-admit plus prefill guards.

That predictive external implementation now exists as a minimal admission-policy port:
`thermal-headroom-mpc` can be used by controlled external runs through
`configs/controller.thermal_headroom_mpc_54_llm_phase_nowarm.yaml`. Because the external
runner has a fixed job order rather than an internal batch scheduler, this is not a full
serving scheduler yet. It estimates per-class action temperature rise, values decode and
prefill phases, prices thermal debt, and delays decode when the estimated action would
exceed the thermal envelope instead of always admitting it.

The first two external MPC probes are not wins. The v1 config was exactly
admission-matched with reactive at 54 C and gained +1.211% jobs/sec, but it made zero
delayed decisions and was thermally dirty: +4.007 C*s debt, +3.331% estimated J/job,
and +4 C max temperature versus `external_llm_phase_nowarm54_reactive_match53`. The
v2 debtguard config (`configs/controller.thermal_headroom_mpc_54_llm_phase_nowarm_debtguard.yaml`)
did exercise control, delaying 4/7 jobs for 850 ms and lowering peak from 60 C to 58 C,
but it lost throughput (-2.678%) and still had +3.543 C*s debt versus reactive. The
lesson is sharper now: fixed-order admission control can price headroom, but the main
thermal offender is the MLP prefill peak. A publishable scheduler likely needs either
true chunked prefill/job-shaping in the external path or an action model fitted to
phase peak rise, not just average class rise.

A v3 peak-fit config was added at
`configs/controller.thermal_headroom_mpc_54_llm_phase_nowarm_peakfit.yaml`, but its
first attempted run did not start the controlled workload. The 54 +/-1 C start gate
bounced between under-heated samples and overshoots up to 62 C for 40 cycles, then
failed. That is a protocol finding, not a policy result: use a shorter fine warmup
pulse, around 0.10 s, a wider gate, and fast post-overshoot polling before testing v3.

External analysis now reports logical LLM request metrics in addition to raw subprocess
job metrics. This matters because a chunked external plan can create more jobs without
serving more requests. `external_llm_phase_nowarm54_chunked_mlp_reactive_wide2` tested
shell-level MLP prefill chunking by splitting `req1-prefill-mlp` into three 0.5 s
subprocess jobs. The request-level comparison caught the trap: raw jobs/sec rose
(0.329 vs 0.315), but logical request/sec fell (0.110 vs 0.135), p95 request latency
worsened (17.890 s vs 12.783 s), thermal debt exploded (+13.535 C*s), and max
temperature rose to 63 C. This is not evidence against chunked prefill as a serving
idea; it is evidence that subprocess-level chunking is the wrong mechanism. Chunking
has to happen inside the serving/runtime loop so it can preserve batching and avoid
process-launch overhead.

An in-process burst mechanism was added to `scripts/external_torch_model_job.py` so a
single MLP subprocess can run active GPU work in smaller bursts while preserving one
logical prefill job. The first cold sanity run,
`external_llm_phase_inprocess_burst_mlp_reactive_cold`, is also not a win versus the
unchunked reactive 54 C diagnostic: logical request/sec fell from 0.135 to 0.128, p95
request latency worsened from 12.783 s to 13.760 s, max temperature rose from 56 C to
62 C, and debt rose from 2.018 to 5.483 C*s. Estimated J/request improved slightly
(330.352 to 324.262 J/request), but the temperature/debt hit makes it non-Pareto. Treat
this as evidence that naive burst sleeps inside one kernel job still do not capture the
SARATHI/vLLM mechanism; the chunk size has to be chosen by a serving scheduler that can
co-schedule decode work during the gap.

A request-aware external serving runner now exists for that next step. The new CLI path,
`locality experiment controlled-external-serving`, reads
`configs/external_serving_plan.llm_prefill_decode_hot_probe_nowarm.yaml` as logical
requests with arrival times, prefill phase lists, and decode phase lists. Unlike the old
fixed-order `controlled-external-plan`, it maintains a ready queue and can run `fifo`,
`decode-first`, `phase-aware`, or `decode-window` scheduling while still using the live
admission controller, SQLite telemetry, and normal analysis reports. `decode-window` is
a minimal SARATHI-inspired heuristic: it protects ready decode work but releases a
ready prefill after `--decode-window-prefill-wait-sec`, so it can test decode batching
pressure without unbounded prefill starvation. Unit tests verify that a decode made
ready by one request can run before another request's prefill, that `phase-aware` mode
can reorder around a delayed candidate without sleeping, and that `decode-window`
respects the prefill wait budget. A bounded
`noop`/mock-provider CLI smoke completed 3/3 requests and 7/7 jobs, proving the command
and report path, but it is not policy evidence because it did not run a matched thermal
comparison.
Analysis and comparison reports now surface this scheduler metadata directly:
`summary.md` has an "External Serving Scheduler" section, and `compare-runs` includes
the scheduler name, decode-window wait budget, reorder count, and actual scheduler
sleep in both `comparison.md` and `aggregate.md`. This prevents future serving
comparisons from hiding whether a candidate actually used phase-aware scheduling
freedom or prefill-starvation budget.

The calibration bridge from measured external phase peaks to predictive MPC config now
exists too. `locality calibrate-mpc --summary ...` reads `summary.json`/`phase_fingerprints`
artifacts and writes `thermal_headroom_mpc_calibrated.yaml`, `calibration.json`, and
`calibration.md`, using `max_peak_temp_rise_c` plus a safety margin as the action-rise
estimate. Future serving traces also use the phase label in the job id when available,
so labels such as `req1-prefill-mlp` become controller-visible phase keys instead of
collapsing to coarse `req1-prefill`. The first artifact,
`reports/external_mpc_calibration_nowarm54_reactive_match53/`, calibrated seven phase
keys from the matched 54 C reactive baseline: `req1-prefill-mlp` is the largest action
at 14.5 C after margin, versus 9.5 C for `req0-prefill-attention` and 5.5 C for
`req2-prefill-attention`. Replay on the same recorded trace admitted all seven jobs
because the MLP decision happened at 42 C, leaving 1.2 C of action credit under the 57 C
limit. Treat this as config plumbing evidence only; the useful test is a matched hot
serving run where the same calibrated MLP action is evaluated near 54 C.

Replay can now run counterfactual hot-start checks with `--temperature-offset-c` without
heating the GPU. This leaves the recorded run intact but adds the offset to replay-visible
GPU temperatures and writes a distinct policy name such as
`thermal-headroom-mpc-temp-offset-p4c`. On the calibrated matched-54 trace,
`reports/external_mpc_calibration_nowarm54_reactive_match53_replay_offset_p4/` delayed
5/7 decisions: `req1-prefill-mlp` was delayed because its calibrated action predicted
60.5 C, while `req0-prefill-attention` and `req2-prefill-attention` were still admitted.
Offsets +8 C and +12 C delayed all 7/7 decisions. This proves the calibrated controller
will act in hot-start regimes, but it also warns that the current peak-fit config may be
conservative, especially for decode-norm phases.

The next candidate should use the decode-friendly calibration path. The calibrator now
defaults `soft_debt_guard_classes` to `prefill` rather than `prefill, decode`, matching
the serving thesis that decode work should be protected unless the action itself exceeds
the thermal envelope. A fresh variant at
`reports/external_mpc_calibration_nowarm54_reactive_match53_decodefriendly/` uses a
60 C action limit and prefill-only soft debt guard. In hot-start counterfactual replay
it is much more selective: +4 C delays only `req1-prefill-mlp` (1/7 delayed) while
admitting all decode phases; +6 C delays `req0-decode-norm-0` and `req1-prefill-mlp`
(2/7); +8 C delays three actions. This is still only replay, but it is the first
external MPC config whose offline behavior matches the intended mechanism instead of
turning into a serial brake.

The first real hot serving probe of that decode-friendly path is
`reports/external_serving_decodefriendly_hot_v1_comparison/`. It is N=1 per leg, so it
is evidence for direction rather than a claim. The strongest point was not MPC yet:
`decodewindow_tc54` retained FIFO-level useful throughput (0.133 vs 0.132 LLM req/s),
reduced thermal debt from 10.476 to 1.401 C*s, capped max temperature at 56 C instead
of 61 C, and slightly improved estimated energy per request (348.633 vs
351.137 J/request). It made one delay decision but bypassed it with ready work, so actual
scheduler sleep stayed 0 ms. `phaseaware_mpc_decodefriendly` also preserved throughput
and cut p95 request latency to 9.299 s, admitted every decode phase, and avoided actual
sleep, but it reached 60 C and kept 5.445 C*s of debt. With three requests per leg, the
reported p95 and p99 request latency proxies are the same nearest-rank tail request in
this probe. This keeps the broader
thermal-headroom scheduling thesis alive while falsifying the current calibrated MPC as
the best immediate candidate. Replicate `decodefirst_noop`, `decodewindow_tc54`, and
`phaseaware_mpc_decodefriendly` at N>=3 before making any public claim; if MPC still
trails decode-window, combine the decode-window prefill wait budget with a stricter
MLP action-rise model.

That combined candidate now exists as
`reports/external_mpc_calibration_decodewindow_hot_v1_prefill_schedulable/`. It calibrates
from both the matched 54 C reactive trace and the first hot MPC trace, raises
`req1-prefill-mlp` action rise to 17.5 C, and sets `unlock_prefill_mode: none` so
prefills remain schedulable under thermal headroom/debt while decode classes stay
protected. Offline replay on the prior hot MPC run delayed only `req1-prefill-mlp` at
43 C and admitted every decode phase. The first real smoke,
`reports/external_serving_decodewindow_mpc_prefill_schedulable_v1_comparison/`, is the
best frontier-looking point so far: 0.142 LLM req/s versus 0.132 for FIFO/no-control,
17.334 s p95/p99 request latency versus 22.538 s, 54 C max temperature versus 61 C,
0.000 C*s debt versus 10.476 C*s, and 318.552 J/request versus 351.137. It made one
delay decision, bypassed it with ready work, and slept 0 ms. Caveat: the first controller
decision was 53 C, but that was a delayed prefill; the first admitted/job-start
temperature was 37 C. This is promising mechanism evidence, not clean matched-hot proof.
The next validation should compare `decodewindow_tc54` and
`decodewindow_mpc_prefill_schedulable` at N>=3 with first admitted/job-start matching or
a tighter gate.

The start-condition protocol now has two additional guardrails. First, report analysis
excludes `start_temperature_gate` samples from run physics metrics while still reporting
how many were excluded, so pre-run gate telemetry cannot inflate max temperature, debt,
energy, or phase fingerprints. Second, `--start-temp-stable-samples` can require multiple
consecutive in-band gate samples. The gate now records every pre-run sample with
accepted/rejected metadata, so failed gates leave a protocol trace instead of an empty
database. A stable 48 +/-1 C probe with two required samples did not launch: it rejected
transient high readings and mostly sat around 43-45 C under the current 0.35 s / 0.08 s
MLP pulse recipe. A follow-up adaptive-pulse protocol probe with conservative 0.04-0.20 s
MLP pulses also did not launch, reaching only 44 C after 30 cycles. These are useful
protocol failures, not policy evidence. The next proof should either target a lower
stable band around 44-45 C for all policies, or improve closed-loop warmup/hold control
before claiming matched hot starts. The gate supports adaptive warmup command templates:
if the warmup command contains `{duration_sec}` and
`--start-temp-adaptive-warmup-sec-per-c` is set, each pulse duration is scaled from the
current C deficit and clamped by min/max duration options. It also supports
`--start-temp-hold-warmup-command` plus hold min/max/gain options for a small in-band
maintenance pulse between consecutive stable samples.

The first stable low-band serving diagnostic is
`reports/external_serving_stable44_v1_comparison/`. It is useful because both completed
runs started admitted work at 43 C. `decodewindow_tc54_adaptive` reduced thermal debt
from 7.814 to 5.426 C*s and max temperature from 61 C to 60 C versus `fifo_noop`, and
it improved the three-request tail latency proxy from 23.407 s to 16.457 s. But it lost
useful throughput (0.115 vs 0.128 LLM req/s) and worsened estimated energy/request
(354.214 vs 334.589 J/request) because 2.378 s became actual scheduler sleep. The hybrid
MPC candidate did not launch under the same protocol: it saw transient in-band samples
but could not hold two consecutive 43-45 C readings. Treat this as protocol progress and
a decode-window tradeoff datapoint, not a breakthrough result. Also, later probes showed
non-experiment graphics load in `nvidia-smi`, including an active game process; close
unrelated GPU users before collecting public evidence. Controlled external runs now log a
`gpu_environment_preflight` event before start gating, and reports show pre-run GPU
temperature, power, utilization, memory, and a warning when the GPU is already busy.

The clean rerun is `reports/external_serving_stable44_v2_comparison/`. All three legs
had `Warning | none` in GPU preflight and first admitted/job-start temperatures of 43 C.
It is a negative for the current external controllers: `fifo_noop` achieved 0.146 LLM
req/s, 60 C max, 6.897 C*s debt, and 311.522 J/request; `decodewindow_tc54` improved the
three-request tail-latency proxy but fell to 0.121 LLM req/s, 7.120 C*s debt, and
327.581 J/request; `decodewindow_mpc_prefill_schedulable` collapsed to 0.035 LLM req/s
and 582.305 J/request after 53.2 s of actual scheduler sleep. The failure mode is clear:
the hybrid delayed `req1-prefill-mlp` 137 times because the calibrated 17.5 C monolithic
MLP action exceeded the envelope. This falsifies the current calibration as a public
candidate and points to action shaping/chunked prefill as the next real research step.

A first cold real-telemetry serving-order baseline is now recorded in
`reports/external_serving_cold_fifo_vs_decode_first_noop_v2/`. It compares the same
logical request plan under `fifo` and `decode-first` with `noop` admission control.
Decode-first used 3 priority reorders, kept logical request/sec essentially unchanged
(0.135 vs 0.135), cut p95 request latency from 22.186 s to 9.252 s, lowered thermal
debt from 3.540 to 2.503 C*s, held max temperature at 57 C, and slightly reduced
estimated J/request (312.285 to 311.562). This is not a thermal-headroom breakthrough
because it is a cold N=1 scheduler-order baseline with no thermal policy, but it proves
the request-aware harness can expose useful serving effects that the fixed-order plan
could not.

## Next Validation

Next, run validation that is harder to accidentally optimize than any synthetic schedule:

- do not extend the first two external `thermal-headroom-mpc` configs as evidence; v1 is
  throughput-positive but thermally dirty, while v2 delays but remains slower and still dirtier
  than reactive;
- do not count the first `thermal_headroom_mpc_peakfit` attempt as evidence because no controlled
  jobs ran; fix the start gate first with a shorter fine pulse, wider matching band, and
  `--start-temp-overshoot-poll-sec 0.05`;
- do not extend subprocess-level MLP chunking as configured; it increases raw job count but loses
  logical LLM request/sec and worsens debt/peak, so the next chunking attempt must be in-process
  or vLLM-style rather than separate shell jobs;
- do not treat the first in-process MLP burst probe as a win; it slightly reduced estimated
  J/request but lost logical request/sec and worsened debt/peak, so useful chunking must expose
  the idle gaps to a decode-window scheduler instead of sleeping inside a single request;
- use `controlled-external-serving` for the next real CUDA comparison instead of the fixed-order
  plan; run the same request plan under `fifo`, `decode-first`, `decode-window`, and
  `phase-aware`/MPC once the start gate is stable enough for matched hot starts; include
  `--max-temp-abort-c 62` on all real GPU runs so a bad calibration cannot run away;
- for matched starts, use `--start-temp-stable-samples 2` or stronger; if the current pulse
  recipe cannot hold the requested band, lower the target band or improve the warmup controller
  before running policy comparisons;
- prefer an adaptive warmup command with `--duration-sec {duration_sec}` plus
  `--start-temp-adaptive-warmup-sec-per-c`, `--start-temp-adaptive-warmup-min-sec`, and
  `--start-temp-adaptive-warmup-max-sec` before doing more manual pulse-duration sweeps;
- use `--start-temp-hold-warmup-command` for stable-sample protocols that reach the band but
  cool out before the next sample; tune the hold pulse separately from the below-band warmup;
- before evidence runs, close unrelated GPU graphics/compute processes; the controlled external
  report now records a GPU preflight warning, so reject or rerun any comparison whose preflight
  shows nontrivial background utilization or high idle power;
- treat the cold `fifo` vs `decode-first` noop run as a baseline only; the next proof needs matched
  hot starts and a thermal policy that improves or preserves these serving-order gains while
  reducing debt/throttle risk;
- fit action-temperature estimates from phase peak rise before running more N>1 external MPC
  batches; `reports/external_mpc_calibration_nowarm54_reactive_match53/` is the first
  generated calibration artifact, but it still needs matched hot serving evaluation;
- keep the new hot matrix as simulator evidence only until the predictive policy is calibrated
  against matched external prefill/decode telemetry; the current calibration report still shows
  real external LLM probes are lower-power and mixed than the simulator assumptions;
- continue less-synthetic model-kernel validation with `scripts/external_torch_model_job.py`; the
  first active hot-7 trace is a negative replication, not a breakthrough,
- lengthen the external CUDA probe enough that both physical orders cross the guard temperature,
- add an active-control starting protocol or warmup gate for external duels so cold starts do not
  dilute paired results,
- use the in-process start gate, not the legacy pre-launch PowerShell gate, for start-gated
  external comparisons; the fixed smoke shows report-level first controlled samples now match the
  target band and gate warmup is excluded from throughput duration,
- improve the in-process start-gate warmup controller before doing more 55 C no-warmup sweeps;
  0.25s pulses often cannot reach the band, while 1.0s pulses can overshoot to about 61-62 C; use
  a short fine pulse and `--start-temp-overshoot-poll-sec 0.05` or `0.10` so the gate can catch
  cooldown through the target band,
- use `paired_post_warmup_start_matched_summary.md` for external plans with intentional in-run
  warmup; the first hot-7 model trace shows the candidate's apparent win is not robust after
  post-warmup start matching,
- do not extend `tc_hot_debtcurve5_phaseguard_hotmem_modelguard` as configured; it reduces aggregate
  debt on the hot-7 model trace but the only fair post-warmup-matched pair is slightly slower and
  less energy-efficient,
- treat `tc_hot_debtcurve5_phaseguard_hotmem_ct150` as order-sensitive: shuffled-A reached 5/5
  paired wins with lower aggregate debt and J/job, but fixed-order hot-7x2 remained mixed and
  shuffled-B was a negative replication,
- treat the corrected-gate ct150 evidence as confirmatory but still not breakthrough-grade:
  shuffled-A at N=5 kept a throughput/debt signal, and no-warmup active-start shuffled-A kept a
  smaller debt signal, but corrected-gate robustness is only 6/8 wins with 0 Pareto-clean reports,
- do not extend `tc_hot_debtcurve5_phaseguard_hotmem_ct150_mlpenergy` or
  `tc_hot_debtcurve5_phaseguard_hotmem_ct150_mlpenergy170`; targeted MLP delays traded away the
  already-small throughput edge and did not produce a robust Pareto-clean point,
- do not extend `tc_hot_debtcurve5_phaseguard_hotmem_ct150_mlpguard` or
  `tc_hot_debtcurve5_phaseguard_hotmem_ct150_memresp220` as configured; both failed to repair
  shuffled-B,
- do not extend `tc_hot_debtcurve5_phaseguard_hotmem_ct150_clusterdebt` as configured; the new
  `min_total_debt_c_s` primitive is useful, but this first total-debt guard lost throughput and
  still worsened debt on shuffled-B,
- do not extend `tc_hot_debtcurve5_phaseguard_hotmem_ct150_totaldebt55` as configured; using total
  debt broadly below the reactive threshold delayed too much, worsened aggregate debt, and did not
  preserve a reliable throughput edge,
- do not extend `tc_hot_debtcurve5_phaseguard_hotmem_ct150_nomemresp` as configured; removing
  memory response guards cleaned debt/peaks on shuffled-B but turned paired throughput negative and
  worsened `conv-vision` rise,
- do not treat the no-warmup active-start nomemresp probes as a repair; the pre-fix N=5 kept a
  small throughput edge but had invalid cold report starts, and the corrected in-process-gate N=1
  was only +0.134% with worse J/job,
- use `locality summarize-comparisons` after each small batch of comparison reports; the focused hot-7x2
  ledger currently says ct150 is throughput-positive but thermally/order fragile, while the
  all-report ledger says `tc_hot_debtcurve5` remains the strongest broad throughput family but still
  lacks debt/max-temperature robustness,
- inspect `decision_summary.md` for new controlled runs before adding another guard knob; compare
  guard reason/phase counts and average debt/headroom between positive and negative orderings,
- the next model-trace candidate should target ct150's order sensitivity with richer state than
  simple phase-key delays, or improve post-warmup start matching before running more variants,
- tune a debt-aware external candidate that can preserve the 1.5s/6-job throughput/debt win while
  avoiding the 2.0s/8-job debt blow-up,
- keep `tc_hot_debtcurve5` as the current sustained-external throughput lead, but do not claim
  Pareto improvement until debt and peak are flattened,
- use `paired_start_matched_summary.md` as a standard readout before trusting external-duel
  throughput deltas,
- extend planned external traces beyond the first mixed `matmul`/`memory` shape: vary phase order,
  memory placement, matrix sizes, and possibly include a real benchmark command if available,
- tune the next candidate against the exact-start N=8 caveats: keep the 8/8 throughput win shape,
  but reduce average power and max `matmul` rise,
- treat the varied planned trace as the main hard test for the next policy; the current lead wins
  throughput there but fails the thermal-cleanliness bar,
- avoid merely increasing all hot-curve delays; the `tc_hot_debtcurve5_cooler` probe spent more
  debt and peak while preserving throughput,
- deprioritize `tc_headroom1` unless a later run shows the tighter response headroom can reduce
  debt; its first N=4 result was faster but thermally worse than the lead,
- deprioritize `tc_hot_debtcurve5_condmem60` unless a larger exact-start subset unexpectedly
  improves it; the first N=4 result preserved throughput but still raised debt and peak,
- keep `tc_hot_debtcurve5_phaseguard_hotmem` as the current hard-trace candidate because it has
  7/8 paired throughput wins, lower aggregate debt, lower mean max temperature, and lower absolute
  phase peaks on the varied external trace; tune or diagnose it further before claiming Pareto
  cleanliness because J/job and average power are still slightly worse,
- use `phase_aggregate.md` with absolute peak columns before trying the next varied-trace knob; for
  the hot-memory lead the remaining offender is power/J-job, not absolute peak temperature,
- do not extend `tc_hot_debtcurve5_phaseguard_hotmem_current` as configured; it reduces aggregate
  J/job at N=4 but gives back the lower absolute memory-phase peaks that made the full hot-memory
  guard compelling,
- do not extend `tc_hot_debtcurve5_phaseguard_hotmem_memresp100` as configured; it increases
  throughput but worsens aggregate debt and loses the uniformly lower absolute phase peaks,
- do not extend `tc_hot_debtcurve5_phaseguard_hotmem_memresp125` as configured; it improves J/job
  but leaves aggregate debt higher and `memory-tail` hotter,
- keep `tc_hot_debtcurve5_phaseguard_hotmem_memmid125` as an energy-tuning diagnostic, not the
  hard-trace lead; it improves debt and J/job but has weaker paired throughput and mixed phase
  peaks,
- deprioritize `tc_hot_debtcurve5_memresidue`; it reduced aggregate debt in the first N=4 varied
  probe but worsened max `matmul` rise and J/job,
- do not extend `tc_hot_debtcurve5_phasekey_base`, `phasekey_base100`, or `phasekey_base150` as
  configured; targeted `matmul-base` delay preserves throughput but does not cleanly improve debt
  or energy,
- retest `tc_soft_debtcap6` only with stricter start matching; the N=2 throughput is strong but pair
  1 had a 4 C start-temperature gap,
- tune `tc_hot_debtcurve5` toward a cleaner Pareto point, likely by reducing peak/debt without
  giving up the +1.49% paired throughput lift,
- move beyond simple cumulative-debt guarding: test direct headroom/rise-rate control based on
  per-job temperature response or recent-window debt,
- treat cumulative thermal debt as an evidence/reporting metric, not a standalone MPC liveness
  guard; the aborted stable44 chunked-MLP run delayed cool 42 C prefills indefinitely because total
  debt stayed above 3 C*s while recent-window debt had recovered to about 0.13 C*s,
- rerun the stable44 chunked-MLP candidate with `soft_debt_guard_debt_source: recent` before judging
  chunked prefill; the partial run admitted the first two MLP chunks and failed on guard release,
  not on chunk action feasibility,
- the first stable44 chunked four-leg matrix is weak-positive for the recent-debt MPC direction but
  not publishable: versus chunked FIFO/no-control it kept throughput roughly flat (+1.0% LLM req/s),
  cut debt from 3.320 to 1.771 C*s, lowered max temperature from 58 to 57 C, and lowered estimated
  J/request from 342.447 to 332.053, while p95 request latency worsened from 22.370s to 23.197s and
  first job start was 1 C cooler,
- keep the old `thermal-credit54` decode-window policy as a negative baseline for this chunked plan:
  it delayed 92/101 decisions, slept 11.274s, dropped LLM req/s to 0.068, raised debt to 4.588 C*s,
  and increased estimated J/request to 396.033,
- repeat the chunked four-leg matrix with shuffled order or tighter start matching before claiming
  a real effect; the current result is a repaired-liveness and directionality signal, not a
  breakthrough,
- do not use exact integer start matching (`--start-temp-tolerance-c 0`) as the default protocol:
  the shuffled exact44 matrix completed MPC and reactive at exact 44 C, then failed FIFO after 240
  gate samples because the GPU plateaued around 45 C; use 44 +/- 1 C with shuffled repeats unless
  the gate gets a smarter cooldown/crossing detector,
- treat the exact44 partial comparison as a caution against overclaiming the recent-debt MPC: with
  both completed legs starting at 44 C, MPC reduced debt versus reactive54 (2.643 vs 4.474 C*s) but
  worsened max temperature (59 vs 57 C), p95 request latency (27.603s vs 23.649s), and estimated
  J/request (357.930 vs 339.350),
- the shuffled seed8 practical-start partial matrix strengthens the direction but still is not
  proof: recent-debt MPC beat FIFO/no-control on LLM req/s (0.117 vs 0.115), request p95
  (21.946s vs 22.398s), max temperature (59 vs 61 C), debt (2.467 vs 9.588 C*s), and estimated
  J/request (336.380 vs 346.061), but the MPC leg started 2 C cooler and the reactive54 leg timed
  out in the start gate,
- keep the seed8 thermal-credit leg as another negative baseline: `decodewindow_tc54` lowered debt
  versus FIFO but lost useful throughput (0.111 vs 0.115 req/s), worsened p95 request latency
  (23.393s vs 22.398s), and worsened estimated J/request (350.209 vs 346.061),
- the stable44 chunked matrix runner now records failed legs and compares completed legs by default;
  this is a protocol safeguard, not evidence. Use `--stop-on-failure` only when a failed leg should
  invalidate the entire matrix,
- narrow the current claim to "chunked recent-debt MPC repairs liveness and avoids the thermal-credit
  serial-brake collapse"; it still needs a better action scorer or stronger repeated evidence before
  it becomes a shareable throughput/cooling breakthrough,
- the second deep-research report reframes the next candidate clearly: stop treating thermal credit
  as a hand-tuned token bucket and implement a hierarchical constrained controller. The inner layer
  should convert RC-model headroom into a short-horizon power/concurrency budget; the scheduler layer
  should be work-conserving, decode-preserving, and SLO-aware,
- add the work-conserving invariant before more GPU repeats: if a decode queue is non-empty and at
  least one decode action is thermally feasible, the scheduler should not sleep. Prefill chunk size
  should become the thermal control knob, chosen as the largest chunk that preserves future decode
  feasibility under the RC forecast,
- the first implementation of that invariant is now in the LLM serving simulator:
  `thermal-headroom-mpc` selects feasible decode before admitted prefill, reports
  `mpc_feasible_decode_slot_count` and `mpc_decode_preserving_bypass_count`, and logs effective
  headroom inputs from slope, sensor lag, model margin, predicted action power, and safe power
  allowance,
- the CPU-only `reports/llm_serving_mpc_workconserving_smoke/` run proves the new invariant is
  active but not enough: MPC recorded 495 feasible-decode slots and 127 decode-preserving bypasses,
  yet still trailed FIFO/no-control on goodput (0.346 vs 0.565 req/s) and p95 latency (53.900s vs
  24.528s). It did cut debt versus FIFO (106.485 vs 264.548 C*s) and max temperature (63.939 vs
  71.152 C), but it remains far from a Pareto breakthrough,
- do not overread that smoke: its `max_decode_batch_size` was 1, so it validates no-idle decode
  selection, not decode batching. The next simulator proof needs `max_decode_batch_size > 1` and an
  action scorer that spends headroom on decode batch growth before nonfinal prefill,
- thermally checked decode batch growth is now implemented in the simulator: MPC grows decode
  batches only while the combined batch's effective predicted temperature remains under the safe
  envelope, and it reports decode-batch growth plus thermal-reject counters,
- the CPU-only `reports/llm_serving_mpc_batch_smoke/` run validates the mechanism but is still a
  negative for the breakthrough claim. MPC reached max decode batch size 4, recorded 94 decode batch
  growth actions, 39 decode-preserving bypasses, and 1 thermal batch-growth reject. However, it still
  trailed FIFO/no-control badly on goodput (0.233 vs 1.315 req/s) and p95 latency (38.864s vs
  11.445s), while carrying much higher debt than `thermal-credit-window` (74.109 vs 11.217 C*s),
- the current simulator bottleneck has shifted: MPC no longer simply serial-brakes decode, but it
  camps near the safe temperature ceiling and repeatedly delays prefill. The next scorer should add
  debt recovery and queue-pressure terms so it can decide when to admit nonfinal prefill, when to
  accept a smaller decode batch, and when to cool without destroying SLO-goodput,
- a first debt-pressure/queue-pressure scorer is now implemented and tested. In the CPU-only
  `llm_serving_mpc_debt_pressure_sweep`, the best diagnostic setting (`recover20q08`) preserved
  no-recovery MPC goodput (0.233 req/s) while lowering debt from 74.109 to 54.591 C*s by rejecting
  98 decode-batch growth opportunities against a debt-recovery target. This is useful mechanism
  evidence, but still not a breakthrough because p95 latency stayed high and energy/output-token
  worsened,
- the next simulator improvement should move from scalar queue credit to prefill utility per debt:
  rank each prefill by future decode unlocked, SLO urgency, and predicted debt growth. The current
  controller knows when to shrink decode batches for debt recovery, but not yet which prefill is
  most worth spending recovered headroom on,
- the first prefill utility-per-debt implementation is now present and tested, but the CPU-only
  `llm_serving_mpc_prefill_utility_sweep` was a negative diagnostic. Utility scoring did not beat
  the debt-pressure-only setting: the best goodput/p95 point remained `utility_off` at 0.233 req/s
  and 39.457s p95. The next version should value deadline-sensitive decode that can join imminent
  batches, not raw future decode chunks alone,
- the deadline-sensitive prefill utility version is now present and tested. It values imminent
  decode chunks that can join a batch before SLO slack disappears, adds deadline urgency and
  batch-join factors to the utility-per-debt score, and uses that score in both primary MPC
  selection and mixed-prefill ordering. In the CPU-only
  `llm_serving_mpc_deadline_utility_sweep`, the best diagnostic setting (`deadline_med`) preserved
  14 good requests and 0.233 req/s goodput while reducing p95 latency from 39.457s to 38.553s,
  thermal debt from 54.591 to 54.025 C*s, and joules/output-token from 2.049 to 2.024 versus
  utility-off MPC. This is a small positive mechanism result, not a breakthrough,
- the uploaded deep research report supports the current direction but raises the bar: frame the
  scheduler as hierarchical constrained control, with an inner RC-predictive MPC converting
  headroom into a feasible power/concurrency budget and an outer max-weight or Lyapunov-style
  queue controller handling admission, batching, deadline pressure, fairness, and virtual queues
  for thermal debt, power, and water/cooling budgets. Treat thermal credit as a derived budget,
  not the core theory,
- the same report argues that publishable data-center cost and water claims need rack/site models:
  ambient temperature, PUE/WUE multipliers, recirculation or heat-coupling matrices, and baselines
  such as Sarathi/DistServe/SCORPIO plus thermal-aware placement/routing. A single-GPU result can
  motivate mechanism, but not prove cooling-cost or water reduction,
- the first thermal-aware adaptive prefill chunking implementation is present but disabled by
  default. It can shrink already-ready MPC prefill chunks to fit the hard RC-predicted thermal
  envelope, and it can create larger chunks when the GPU is cool and decode pressure is absent.
  In `llm_serving_mpc_adaptive_chunk_sweep`, however, it was a negative result on the current
  smoke workload: good requests fell from 14 to 8 while joules/output-token worsened from 2.024
  to at least 2.246, even though thermal debt dropped from 54.025 to roughly 15.9 C*s. This
  falsifies "make chunks smaller when hot" as a standalone breakthrough path for this workload,
- a first max-weight / Lyapunov-style MPC scoring mode is implemented and tested but disabled by
  default. It keeps the hard RC feasibility gates and decode-first rule, then ranks admissible
  actions with phase value, queue pressure, deadline pressure, headroom, predicted debt growth,
  and energy cost. In `llm_serving_mpc_max_weight_sweep`, `mw_balanced` preserved 14 good
  requests and lowered joules/output-token from 2.024 to 2.004, but worsened p95 latency from
  38.553s to 43.064s and slightly increased debt. Variants that lowered debt or energy more
  aggressively lost at least one good request. This says the right abstraction is present, but
  stateless scalar weights are not enough; the next version needs explicit virtual queues updated
  over time,
- a first explicit virtual-queue MPC scoring mode is also implemented and tested but disabled by
  default. It updates SLO, thermal-debt, and energy queues once per scheduling decision, then uses
  those queues as dynamic multipliers while preserving the hard RC gates and decode-first rule.
  In `llm_serving_mpc_virtual_queue_sweep`, all virtual-queue variants lost one good request:
  best variants reduced debt from 54.025 to 52.329 C*s and joules/output-token from 2.024 to
  2.011, but fell from 14 to 13 good requests. This suggests the current limitation is not just
  memoryless scoring; ranking among already admitted candidates is too weak. The controller likely
  needs virtual queues to change the action set itself: admission, target decode batch size,
  prefill chunk target, routing, or power cap over a horizon,
- power-capped execution is now implemented and enabled in the main MPC batch smoke. This is the
  first positive action-set result: instead of idling when full-power execution would exceed the
  RC-predicted safe envelope, MPC can admit the phase at a lower-power/slower sublinear-throughput
  point. In `llm_serving_mpc_power_cap_sweep`, the promoted setting (`min_fraction=0.20`,
  `speed_exponent=0.25`) increased good requests from 14 to 15, completed requests from 21 to 23,
  goodput from 0.233 to 0.250 req/s, and lowered joules/output-token from 2.024 to 1.834 versus
  the previous deadline-utility MPC smoke. Thermal debt stayed essentially flat (54.025 to
  54.079 C*s), and max temp rose from 61.993 C to 62.046 C, still inside the configured 0.10 C
  uncertainty margin. This is not a breakthrough against FIFO, but it is the clearest mechanism
  signal so far: under a tight thermal envelope, lower-power useful work can beat idle delay,
- a new `power-cap-only` baseline has been added to isolate whether that signal is merely
  power/DVFS control. It keeps FIFO-style ordering while allowing the same lower-power/slower
  execution action when full-power work would violate the RC envelope. In the main batch smoke,
  `power-cap-only` completed all 30 requests but only 8 were within SLO (0.157 req/s goodput),
  with 67.581 C*s debt. MPC reached 15 good requests (0.250 req/s) with lower debt
  (54.079 C*s). This is an important falsification result: power capping alone is not enough on
  this trace; the phase-aware scheduling layer is contributing useful work,
- `reactive-threshold` is now included in the main LLM smoke comparison. The narrow claim
  "thermal-aware MPC beats reactive thresholding under the configured thermal guardrail" is
  supported on this trace: MPC improves goodput by 87.8% versus reactive (0.250 vs 0.133 req/s)
  while lowering thermal debt by 30.961 C*s. The broader breakthrough claim is still not
  supported because FIFO/no-control remains much faster when allowed to run hot,
- `reports/llm_serving_powercap_validation_matrix/` is the first bounded multi-seed validation
  of the power-cap result. Across three seeds and two safe-temperature settings, the verdict is
  conditional/exploratory: MPC supports the reactive-baseline claim in 4/6 scenarios and beats the
  harder thermal-safe baseline in 4/6 scenarios. Mean goodput was highest among thermal-safe
  controllers for MPC (0.284 req/s) versus power-cap-only (0.259), reactive (0.229), and
  thermal-credit-window (0.207). Mean good requests were also highest for MPC (15.167 vs 9.333
  for power-cap-only). This strengthens the "not just power capping" mechanism claim, but it is
  still not a breakthrough because FIFO/no-control averaged 1.154 req/s and the confidence
  intervals are wide,
- the matrix failure pattern is concentrated in seed 17 at both safe limits. In those two regimes,
  power-cap-only beats MPC on goodput and debt (`0.603 vs 0.360 req/s`, `41.154 vs 53.165 C*s` at
  safe 62.5 C; `0.592 vs 0.359 req/s`, `46.609 vs 59.071 C*s` at safe 62.0 C). This suggests a
  new controller gap: when low-power FIFO-style batching is already thermally safe and
  deadline-superior, MPC should relax its debt-recovery/mixed-scheduling behavior instead of
  forcing the phase-aware path,
- `reports/llm_serving_fifo_cap_bypass_pressure_matrix/` is the first positive repair for that
  gap. The default-off FIFO power-cap bypass now has audit metadata plus three guards learned from
  the deep-research report and diagnostics: only bypass when the FIFO prefill is urgent, the decode
  backlog is thin (`max_ready_decodes=1`), and the best ready decode is not already too urgent
  (`max_decode_deadline_pressure=0.80`). Across the same six validation scenarios, mean MPC
  goodput improves from 0.284 to 0.351 req/s, mean good requests from 15.167 to 17.167, mean p95
  latency from 36.772s to 33.808s, and mean joules/output-token from 1.824 to 1.695 while mean
  thermal debt falls slightly from 67.778 to 67.639 C*s. The seed-17 failures improve from 17->19
  and 15->19 good requests, while the old seed23/safe62 negative case is neutralized with zero
  bypasses. This is a strong action-set signal, not yet a breakthrough: seed13 still buys goodput
  with more debt than the strict paired 5% guard allows,
- `reports/llm_serving_sparse_delegate_validation_matrix/` is the strongest bounded LLM-serving
  result so far. The key fix is a sparse-load delegate that uses observed arrival timestamps, not
  elapsed simulation time, so high-load traces do not falsely become "sparse" after thermal delays.
  When the observed arrival span indicates low realized load (`<=1.10` rps after a 5 s observation
  window), MPC delegates to FIFO power-cap scheduling; otherwise it uses the pressure-gated
  phase-aware path. Across the same six validation scenarios, the matrix verdict moves from
  `conditional` to `supports`: support rate vs reactive is 6/6, predictive-headroom win rate vs
  thermal-credit-window is 6/6, and hard-baseline win rate is 4/6. Mean MPC goodput improves to
  0.380 req/s, mean debt falls to 65.450 C*s, p95 latency proxy falls to 32.782 s, and
  joules/output-token falls to 1.634. This should be framed as a thermal-safe/cooling-constrained
  serving result, not universal FIFO dominance: unconstrained FIFO remains much faster but violates
  the configured safe-temperature envelope,
- `reports/llm_serving_sparse_delegate_robustness_matrix/` expands that result to 25 bounded
  scenarios: five seeds, three arrival-rate regimes, two safe-temperature limits, and two ambient
  temperatures through the matrix's new `ambient_temp_values_c` axis. The result remains positive
  and is now marked `strong`: support rate vs reactive is 24/25 with Wilson 95% CI 0.805-0.993,
  predictive-headroom win rate vs thermal-credit-window is 24/25, and hard-baseline win rate is
  20/25. Mean sparse-delegate MPC goodput is 0.320 req/s versus 0.159 for reactive, 0.181 for
  power-cap-only, and 0.188 for thermal-credit-window; mean debt is 69.802 C*s versus 91.941,
  81.461, and 24.422 C*s respectively. This is the first result strong enough to motivate a
  shareable thermal-safe serving claim. The remaining caveat is important: unconstrained FIFO still
  averages 1.215 req/s and 1.145 J/output-token, but it violates the configured safe envelope with
  mean max temperature 69.086 C. The claim must remain "thermal-safe/cooling-constrained useful
  goodput," not universal throughput dominance,
- the GitHub deep-research report's throttle-hysteresis recommendation is now represented in the
  LLM serving simulator. `thermal.throttle_hysteresis_c` makes throttling sticky until temperature
  falls below `throttle_temp_c - throttle_hysteresis_c`, duration slowdown uses that sticky state,
  and reports now include throttle residency plus throttle-risk residency in seconds,
- the GitHub deep-research report also reinforces the core theoretical framing: thermal credit
  should be a derived RC-feasibility budget, not the scheduler itself. The simulator already exposes
  `thermal_headroom_power_allow_w`, effective temperature with sensor lag/model margin, and
  virtual-queue score modes, but the latest diagnostics show the remaining weak boundary is an
  action-set/mode-selector problem rather than a scalar-score problem,
- `reports/llm_serving_sparse_fullspeed_margin_sweep/` is a negative diagnostic for the new
  sparse full-speed branch. Margins from 0.0 C to 0.5 C recorded 222-281 full-speed sparse
  decisions but left mean goodput, good requests, debt, and joules/output-token unchanged; `scn-0003`
  also remained below reactive goodput and above reactive debt. Do not tune this margin further,
  because it mostly duplicates `power-cap-only` behavior when the FIFO action is already one-step
  safe,
- `reports/llm_serving_mpc_score_mode_weak_scenarios/` tested max-weight and explicit
  virtual-queue scoring on the exact weak boundary (`scn-0000`, `scn-0003`, `scn-0004`,
  `scn-0009`, `scn-0017`). Both modes were identical to existing sparse-delegate MPC on those
  scenarios: 0.463585 mean goodput, 48.736 C*s mean debt, 4/5 support vs reactive, and 0/5
  power-cap goodput wins. This does not falsify Lyapunov control; it shows the sparse delegate
  takes over before the scorer can matter. The next fix should change the sparse action set or
  mode selector, not max-weight coefficients,
- `reports/llm_serving_sparse_raw_fullspeed_weak_diagnostic/` is another negative selector
  diagnostic. Allowing sparse full-speed FIFO based on raw one-step temperature instead of
  effective lag/margin temperature worsened the weak scenarios: mean goodput fell to 0.443 req/s
  and mean debt rose to 51.059 C*s. It heats to the raw safe edge, creates later delays, and does
  not repair `scn-0003`. Keep `thermal_headroom_mpc_sparse_fifo_full_speed_temp_source: raw` as a
  default-off audit hook only,
- `reports/llm_serving_chunk256_sparse_delegate_robustness_matrix/` is a positive prefill-granularity
  diagnostic, but not a clean dominance upgrade. With `prefill_chunk_tokens=256`, the 25-scenario
  verdict remains `supports` with `strong` evidence: support vs reactive stays 24/25 and
  predictive-headroom wins stay 24/25. Mean MPC goodput improves from 0.320 to 0.332 req/s, mean
  good requests from 16.32 to 16.84, p95 proxy from 35.303s to 34.446s, debt from 69.802 to
  69.572 C*s, and J/output-token from 1.701 to 1.676. The caveat is that the same chunk setting
  strengthens `power-cap-only`, so hard-baseline wins fall from 20/25 to 19/25. The mechanism
  lesson is strong: prefill chunk size is a schedulable thermal resource. The next version should
  choose chunk size online rather than freeze a global 96 or 256 token value,
- a default-off online target chunk selector is now implemented and tested. It can try a bounded
  target prefill size only when decode pressure, debt pressure, observed arrival rate, and the RC
  effective-temperature forecast allow it; reports now expose ready-prefill chunk shrink/growth
  counters. `reports/llm_serving_gated_target_chunk256_diagnostic/` tested a target of 256 tokens
  gated to observed arrival <=1.3 rps. It improved mean MPC goodput from 0.320 to 0.327 req/s and
  lowered debt from 69.802 to 69.524 C*s, but support fell from 24/25 to 23/25 because `scn-0004`
  lost the reactive guard. Keep this selector default-off; the next action-set version must compare
  larger chunks against phase-aware MPC and FIFO/power-cap actions directly,
- the corrected target-candidate action-set test is a clean negative for fixed target chunks.
  `reports/llm_serving_target_candidate_fixed_robustness_matrix/` preserves the existing adaptive
  prefill action and lets a 256-token target chunk compete as an extra candidate. The matrix remains
  exactly at the sparse-delegate result: 24/25 support vs reactive, 24/25 predictive-headroom wins,
  20/25 hard-baseline wins, 0.320 req/s mean MPC goodput, 69.802 C*s debt, and 1.701
  J/output-token. Audit counters show why: 17 target candidates were evaluated and 0 won. This
  means the next chunking work should not sweep fixed target sizes; it should derive chunk and
  decode-batch actions from marginal useful-work-per-thermal-cost under the RC feasibility boundary,
- a first default-off marginal prefill action mode is now implemented and tested. Instead of a
  fixed target, it enumerates a small online chunk set and compares alternatives by useful prefill
  utility per predicted thermal-debt cost. `reports/llm_serving_marginal_prefill_robustness_matrix/`
  shows this is active but not promotable: 113 marginal candidates were evaluated and 6 won, while
  the 25-scenario verdict stayed at 24/25 support, 20/25 hard-baseline wins, and 24/25
  predictive-headroom wins. Mean debt improved slightly from 69.802 to 69.678 C*s and p95 proxy
  from 35.303s to 35.171s, but mean goodput fell from 0.320 to 0.318 req/s and J/output-token rose
  from 1.701 to 1.704. The mechanism diagnosis is important: accepted actions were larger/full
  prefill chunks that unlock decode but can occupy the GPU under power cap. Marginal thermal-density
  scoring needs a queue-occupancy or decode-opportunity cost before it is worth promoting,
- marginal prefill scoring now has default-off occupancy/decode-opportunity cost terms. With
  `thermal_headroom_mpc_prefill_marginal_decode_opportunity_cost_c_s_per_slot=64.0`,
  `reports/llm_serving_marginal_opportunity_robustness_matrix/` is a small positive mechanism
  result against the sparse-delegate baseline: support stays 24/25, hard-baseline wins stay 20/25,
  mean MPC goodput rises from 0.320 to 0.323 req/s, p95 proxy falls from 35.303s to 34.846s, and
  debt falls from 69.802 to 69.743 C*s. The cost is tiny but real: J/output-token worsens from
  1.701 to 1.703, and the remaining weak `scn-0003` worsens. The action audit shows the mechanism
  changed behavior: 172 candidates evaluated, 33 wins, 10 growths, and 23 shrinks. Treat this as
  evidence that decode-opportunity cost belongs in the objective, not as a promoted breakthrough,
- combining the same opportunity-cost marginal scorer with the stronger global chunk256 diagnostic
  is a negative interaction. `reports/llm_serving_chunk256_marginal_opportunity_robustness_matrix/`
  keeps support at 24/25 but falls below plain chunk256: mean MPC goodput drops from 0.332 to
  0.329 req/s, debt rises from 69.572 to 70.036 C*s, p95 proxy worsens from 34.446s to 34.749s,
  J/output-token worsens from 1.676 to 1.683, and hard-baseline wins remain 19/25. The marginal
  action only shrank chunks in this regime (23 wins, 23 shrinks, 0 growths), so do not pursue
  chunk256 plus broad opportunity cost without a better predictor of actual decode readiness,
- an `extra_duration` opportunity-cost mode is now implemented to avoid rewarding shorter chunks
  merely because the baseline action is long. `reports/llm_serving_chunk256_marginal_extra_duration_robustness_matrix/`
  is neutral: it evaluates 61 marginal candidates, accepts 0, and exactly recovers the plain
  chunk256 sparse-delegate result (24/25 support, 19/25 hard-baseline wins, 0.332 req/s goodput,
  69.572 C*s debt, 34.446s p95 proxy, 1.676 J/output-token). This confirms the broad
  opportunity-cost shrink behavior was harmful, but extra-duration alone is only a guardrail, not
  a new frontier,
- a sharper `decode_unlock_delta` opportunity-cost mode is now implemented and tested. It compares
  estimated time-to-decode-unlock for a candidate prefill path against the baseline chunk path, so
  full-prompt growth that unlocks decode sooner pays no penalty while shrink candidates that delay
  unlock do. `reports/llm_serving_marginal_decode_unlock_robustness_matrix/` is not promotable:
  support remains 24/25 and hard-baseline wins remain 20/25, but mean MPC goodput slips from
  0.320 to 0.319 req/s, debt improves from 69.802 to 69.652 C*s, p95 improves from 35.303s to
  35.154s, and J/output-token worsens from 1.701 to 1.703. It evaluated 123 marginal candidates
  and accepted 6, all growths. The next opportunity model should estimate lost decode batching
  value, not just first decode-unlock time,
- a default-off `decode_batch_value` opportunity-cost mode is now implemented and tested. It
  estimates lost decode opportunity from expected decode tokens that could be served while a
  candidate prefill occupies the GPU, this request's decode tokens delayed by a worse unlock path,
  deadline pressure, and decode batch-efficiency loss. `reports/llm_serving_marginal_decode_batch_value_robustness_matrix/`
  is a negative but useful diagnostic: support remains 24/25, hard-baseline wins remain 20/25,
  and predictive-headroom wins remain 24/25, but the mean MPC point is effectively the original
  pure marginal result (0.318 req/s goodput, 69.678 C*s debt, 35.171s p95 proxy, 1.704
  J/output-token). It evaluated 113 candidates and accepted the same 6 growths, with no shrinks.
  The mechanism was mostly hidden by `thermal_headroom_mpc_prefill_target_max_ready_decodes=0`,
  so the ready-decode part of the cost rarely entered the comparison. Keep the primitive, but the
  next useful action is gate exposure or a direct low-power decode-vs-prefill action comparison
  under the same RC boundary,
- the ready-decode exposure diagnostic confirmed that simply raising
  `thermal_headroom_mpc_prefill_target_max_ready_decodes` from 0 to 1 does not change the
  robustness frontier. `reports/llm_serving_marginal_decode_batch_value_ready_decode_exposure_matrix/`
  exactly matches the zero-ready-decode run: 24/25 support, 20/25 hard-baseline wins, 0.318 req/s
  mean MPC goodput, 69.678 C*s debt, 35.171s p95 proxy, and 1.704 J/output-token. The live
  scheduler still does not present ready-decode marginal cases often enough for this term to matter,
- a default-off blocked-decode power-cap bypass is now implemented and instrumented. It directly
  compares a delayed decode against the selected prefill by asking whether the power-cap-only path
  can admit the decode under the same RC envelope. `reports/llm_serving_blocked_decode_powercap_robustness_matrix/`
  is a clean negative/neutral diagnostic: it exactly recovers sparse-delegate metrics, with 31
  blocked decode candidates across five scenarios, 0 power-cap-only admissible blocked decodes,
  0 bypasses, and 0 utility rejects. This means the observed blocked decodes are physically
  infeasible as immediate single-decode actions, not merely under-prioritized. The next action
  should compare `idle dt + decode batch` vs `power-capped decode batch now` vs
  `power-capped prefill chunk now` over one RC horizon,
- a first default-off decode cooling-recovery horizon action is now implemented and tested. It can
  choose `idle dt + decode` when a short RC-predicted cooling interval makes a blocked decode
  feasible. `reports/llm_serving_decode_cooling_recovery_robustness_matrix/` is a real mechanism
  but not promotable: support remains 24/25 and hard-baseline wins remain 20/25, mean MPC p95
  improves from 35.303s to 35.130s and debt is basically unchanged (69.802 to 69.799 C*s), but
  goodput slips from 0.320 to 0.319 req/s and J/output-token worsens from 1.701 to 1.706. The
  action saw 20 candidates, found 20 cooling-feasible plans, and scheduled 5 recoveries. It helped
  goodput in two fired scenarios and hurt three. The important lesson is not "tune the cooling
  delay"; it is that horizon recovery must operate on decode batches, not one decode chunk at a
  time,
- the batch-level cooling-recovery diagnostic confirms the mechanism but still does not move the
  frontier. `reports/llm_serving_decode_batch_cooling_recovery_robustness_matrix/` planned
  four-decode recovery batches in the same five fired scenarios, but the aggregate point stayed
  effectively unchanged from single-decode recovery: mean MPC goodput 0.319 req/s, debt
  69.799 C*s, p95 proxy 35.130s, and 1.706 J/output-token. The useful lesson is that delayed
  batch recovery is reachable but too rare/local as a standalone action; do not tune the delay
  window further,
- the second GitHub/deep-research report sharpened the falsification standard: beating reactive is
  not enough. The controller must be compared against serving-aware baselines inspired by
  Sarathi/DistServe/SCORPIO, with thermal headroom treated as an RC-derived action-feasibility
  boundary and facility cost tracked through PUE/WUE-style accounting,
- adding `sarathi-like` to the sparse-delegate robustness matrix preserves the original strong
  support result, but only because that baseline is thermally unsafe under the configured envelope.
  `reports/llm_serving_sparse_delegate_sarathi_robustness_matrix/` shows `sarathi-like` at
  0.416 req/s mean goodput versus 0.320 for MPC, but with 240.327 C*s mean debt and 70.556 C mean
  max temperature versus MPC's 69.802 C*s and 62.448 C. It exceeds the safe temperature in 25/25
  scenarios and the safe+1 C feasibility margin in 24/25, so it is a useful stress baseline, not a
  thermal-safe competitor,
- `sarathi-power-cap` is now the important hard baseline. It combines decode-first/chunked-prefill
  ordering with the same RC power-cap actuator used by `power-cap-only`. In
  `reports/llm_serving_sparse_delegate_sarathi_powercap_robustness_matrix/`, the verdict drops to
  `conditional`: support versus reactive remains 24/25 and predictive-headroom wins versus
  `thermal-credit-window` remain 24/25, but hard-baseline wins fall to 10/25. `sarathi-power-cap`
  slightly beats MPC mean goodput (0.324 vs 0.320 req/s) and p95 (34.125s vs 35.303s) while spending
  more mean debt (82.005 vs 69.802 C*s). This is the best falsification boundary so far: the next
  MPC must absorb the decode-first power-capped serving action without giving back its lower
  thermal debt,
- a first default-off serving-power-cap candidate is now implemented inside MPC. It compares the
  selected MPC/sparse action with a decode-first/chunked-prefill power-capped serving action and
  only schedules it when the configured utility-per-debt and extra-debt guards pass. The broad
  strict-debt version is negative: `reports/llm_serving_serving_powercap_strict_matrix/` fires
  roughly 138 times per scenario, lowers mean goodput to 0.288 req/s, raises debt to
  71.435 C*s, and drops support to 22/25. The bounded utility-ratio version is a small positive
  mechanism result: `reports/llm_serving_serving_powercap_ratio1_cap4_matrix/` schedules only
  1.04 serving-power-cap actions per scenario on average and improves mean MPC goodput from
  0.320 to 0.322 req/s, p95 from 35.303s to 35.103s, J/output-token from 1.701 to 1.695, and
  useful tokens/L from 1.114M to 1.120M, with mean debt rising only from 69.802 to 69.934 C*s.
  Hard-baseline wins remain 10/25, so this is not a frontier breakthrough yet. The next trigger
  should fire on predicted decode/SLO stall prevention rather than generic local utility density,
- the serving-power-cap candidate now has a default-off stall gate. In
  `reports/llm_serving_serving_powercap_stall0_cap4_matrix/`, the gate requires the candidate to
  preserve ready decode work that would otherwise be skipped by a selected non-decode action. It
  preserves the cap-4 result almost exactly while making the mechanism cleaner: mean goodput stays
  0.322 req/s, p95 stays 35.103s, J/output-token stays 1.695, and useful tokens/L stays 1.120M.
  The audit shifts from generic utility/debt rejects to semantic stall rejects: 0.96 schedules per
  scenario, 129.32 stall rejects, 0.36 utility rejects, and 0.04 debt rejects. A stricter
  deadline-pressure gate at 0.5 was too aggressive and recovered the baseline. The next trigger
  should estimate avoided stall magnitude in lost decode tokens or SLO slack, not apply a fixed
  deadline-pressure cutoff,
- the avoided-stall magnitude gate is now implemented and tested. It estimates avoided decode
  tokens, selected non-decode duration, SLO slack consumed, and an avoided-stall score for each
  serving-power-cap candidate. `reports/llm_serving_serving_powercap_stall_tokens8_cap4_matrix/`
  requires at least one full 8-token decode chunk saved. The result is neutral but clarifying:
  support remains 24/25, hard-baseline wins remain 10/25, mean goodput stays 0.322 req/s, p95
  stays 35.103s, debt stays 69.934 C*s, and J/output-token stays 1.695. The new magnitude gate
  rejects only 0.12 candidates per scenario, so tiny symbolic stall wins were not the main
  problem. The next action needs to make the thermal action itself batch-preserving: compare
  `power-capped decode batch now` against `cooling delay + decode batch`, `power-capped prefill
  chunk`, and the current selected MPC action under one RC horizon,
- `reports/llm_serving_hysteretic_throttle_smoke/` is a diagnostic, not a breakthrough result. With
  `throttle_temp_c=63.0` and `throttle_hysteresis_c=1.0`, FIFO/no-control delivered far more raw
  goodput than MPC (0.851 vs 0.250 req/s, 26 vs 15 good requests) but spent 82.0 s in sticky
  throttle and 86.5 s in throttle-risk residency. Reactive thresholding avoided sticky throttle
  but spent 113.5 s in the risk band and reached only 8 good requests. `power-cap-only` avoided
  throttle risk too, but reached only 8 good requests and 0.157 req/s. MPC spent 0.0 s throttled
  and 0.5 s at risk while cutting thermal debt from 203.002 to 54.079 C*s. This gives a cleaner
  safety/cooling metric for future warm-regime claims, but it does not close the SLO-goodput gap,
- therefore, keep all current cost/water language as motivation until the facility model is in
  place; the current single-GPU simulator can only support local thermal/energy mechanism claims,
- use trace mode to design diagnostic scripts where class mix and phase history are explicit,
- run longer trials or multiple shuffled seeds so one seed cannot dominate,
- add a debt-aware tuned candidate that caps or penalizes thermal debt more explicitly,
- tune the hysteresis/release-threshold guard only if it uses measured recovery/headroom rather than
  fixed thresholds alone,
- replace unconditional `memory` always-admit with a richer cooling-class pass, likely using direct
  measured headroom creation; current-temperature-only, slope-only, and previous-phase-only
  conditions were not enough,
- keep max temperature within 1 C of `reactive60`,
- keep J/job within 3% of `reactive60`,
- keep paired throughput win rate at least 70%,
- and either keep `matmul` jobs at least 5% above `reactive60` with memory within +/-2%, or state
  the broader claim as general throughput improvement rather than hot-class-only preservation.

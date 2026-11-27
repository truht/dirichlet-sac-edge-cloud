# Configuration of every experiment, and why parameters differ between runs

The paper reports results from many runs made at different times. This file
answers two questions a reader of the paper will have:

1. Which simulator configuration produced each table and figure?
2. Why do some simulator parameters have different values in different
   experiments, and in earlier exploratory runs?

Parameters that are not mentioned here are identical in all experiments,
except for the differences listed in Sections 1 and 3
(14 edge hosts with the Jetson TX2 profile, the dual CPU/GPU AI-workload
model of the ATC 2026 paper, WLAN/WAN model, task generator, reward weights
`w1=w2=w3=1`, CVaR `beta=0.90`, and the controller hyperparameters printed in
`drl_controller/config.py`).

## 1. Result tables and the groups that produced them

All SAC+TD3 groups use the controller in `drl_controller/` unless a variant is
named. The full list of parameters per group is `experiments/experiments.csv`;
the configuration of a group is generated with `experiments/make_config.py`.

| Result in the paper | Group(s) | Devices | Episodes | Seeds | Battery depletion factor |
|---|---|---|---|---|---|
| Table conv, Fig conv; "Proposed" rows of Table baseline; Fig pareto | `prod-300/600/900/1200/2000` | 300 / 600 / 900 / 1200 / 2000 | 250 | 6 | 130 / 185 / 240 / 295 / 442 |
| Table baseline (heuristic columns) | baseline-neighbor: 4 policies × 5 scales | 300 ... 2000 | 400 | 6 | 180 / 260 / 300 / 340 / 500, plus an energy floor of 5% (Section 3) |
| Table ablation (with TD3) | `prod-900` | 900 | 250 | 6 | 240 |
| Table ablation (without TD3) | `ablation-noTD3-900` | 900 | 250 | 6 | 240 |
| Extended 500-episode check (Section "Controlled TD3 ablation") | `500ep-withTD3-900`, `500ep-noTD3-900` | 900 | 500 | 6 | 240 |
| Table rq1 (Gaussian+Softmax) | Dirichlet arm: `prod-900`; Gaussian arm: `gaussoftmax-900` | 900 | 250 | 6 | 240 / **300** |
| Table rq5 (PPO) | SAC+TD3 arm: `prod-900`; PPO arm: `ppo-900` | 900 | 250 | 6 | 240 / **300** |
| Table rq4 (unseen scales) | `rq4-300/600/1200/2000`, compared with `prod-<scale>` | 300 / 600 / 1200 / 2000 | 50 (evaluation) | 6 | 130 / 185 / 295 / 442 |
| Table rq6 (perturbations) | `rq6-arrival-down/up`, `rq6-netdelay-down/up`, `rq6-tasksize-down/up` | 900 | 50 (evaluation) | 6 | 240 |
| Control for the 240/300 difference (paper, Limitations, paragraph "Evaluation fairness") | `depl300-900` | 900 | 250 | 6 | 300 |

Perturbations of Table rq6, relative to the baseline value in parentheses:

| Condition | Changed parameter(s) |
|---|---|
| Arrival −20% | `poisson_interarrival` 2.5 (2.0) |
| Arrival +33% | `poisson_interarrival` 1.5 (2.0) |
| Delay −25% | `wan_propagation_delay` 0.075 (0.1), `lan_internal_delay` 0.00375 (0.005) |
| Delay +25% | `wan_propagation_delay` 0.125 (0.1), `lan_internal_delay` 0.00625 (0.005) |
| Task size −25% | `task_length` 18 (24), `gpu_flops` 22500 (30000) |
| Task size +25% | `task_length` 30 (24), `gpu_flops` 37500 (30000) |

The differences in the depletion factor between the two arms of Tables rq1 and
rq5 (240 vs 300) are discussed in Section 4.

## 2. Three generations of the simulator configuration

Because the study was run in stages, the simulator configuration changed
between the first exploratory runs and the final runs. Only generation C
produced the numbers of the result tables.

| | Generation A (exploratory, August 2026) | Generation B (charge–discharge tuning, late August – September 2026) | Generation C (final, all reported results) |
|---|---|---|---|
| `vram_mb` per host | 8192 | 1300 | 1300 |
| `gpu_flops` (inference task) | 10178 | 30000 | 30000 |
| Battery model | reset to full at the start of every episode (class documentation of that version) | continuous across episodes, with charging | continuous across episodes, drain only |
| `charge_rate_fraction` | no `energy_model` block in the file | 0.22 | 0.0 |
| `depletion_factor` | no `energy_model` block in the file | 5.0 | per scale (Section 1) |
| Used for | early exploratory runs | diagnostic and tuning runs (e.g. diag3, the first 300/900-device runs) | production, ablation, robustness (all rows of Section 1) |
| In the paper | not reported | Table chrono, row 3 (design tuning only) | all result tables |

The first release of this repository contained the generation-A configuration.
This version contains generation C, which produced the reported results.

### Why each parameter changed

The reasons below are taken from the comments that were written in the
configuration files when the changes were made.

* **`vram_mb` 8192 → 1300.** The comment written in the configuration when the
  value was changed says only "reduced from 8192, matches validated ablation
  hybrid config". In all final runs the dropped tasks are out-of-memory (VRAM)
  drops: the `dead` counter, which counts drops caused by an exhausted battery,
  is zero in all production, ablation, rq1, rq5 and depl300 logs, so the drop
  numbers in the paper are VRAM drops only. The value 1300 MB does not model
  the real 8 GB of a TX2; it is a simulation parameter, and the VRAM limit is
  the constraint that produces the reported drops.
* **`gpu_flops` 10178 → 30000.** The comment written with the change says:
  increased about 3× from 10178, "verified to create a real routing skew".
* **Battery model, A → B.** The first charge–discharge smoke test (2026-08-29)
  showed hosts dying and dead-task drops dominating for more than 116 episodes
  without recovery. `charge_rate_fraction` was raised 0.145 → 0.22 and
  `depletion_factor` 0.9 → 5.0 to obtain a recoverable depletion.
* **Battery model, B → C.** The final runs use no charging and a depletion
  factor sized per number of devices so that the budget does not bind (the
  paper states this in Section "Experimental Setup"). With these values no host
  died in any run we checked: the `dead` counter is 0 in all 6 seeds × 250
  episodes of every production scale (300, 600, 900, 1200, 2000).

## 3. Differences between the SAC runs and the heuristic baselines

The heuristic baselines were run with the simulator's `baseline_app`, not the
learning controller, and their configuration was calibrated separately. All
differences are listed here.

| Item | SAC+TD3 (`scripts/drl_app/config`) | Baselines (`scripts/baseline_app/config`) |
|---|---|---|
| `depletion_factor` per scale 300 / 600 / 900 / 1200 / 2000 | 130 / 185 / 240 / 295 / 442 | 180 / 260 / 300 / 340 / 500 |
| Energy floor (`energy_floor_fraction`) | not set (0) | 0.05 |
| SLA `max_delay_requirement` | 0.1 s | 0.3 s |
| `file_log_enabled` | true | false |
| Episodes | 250 | 400 |
| `charge_rate_fraction`, `vram_mb`, `gpu_flops`, `idle_power_fraction` | 0.0, 1300, 30000, 0.10 | same |

Notes:

* The baseline depletion factor was calibrated so that the most loaded host
  survives all 400 episodes without being flagged dead while still draining
  enough to differ between hosts (comment in the baseline configuration;
  calibrated in short dedicated runs on 2026-09-19). The 5% floor
  keeps a drained host at 5% of capacity instead of dead, so for the baselines
  a zero dead count is guaranteed by the floor and not only observed.
* The SLA was raised from 0.1 s to 0.3 s in the baseline configuration on
  2026-09-19, because the 0.1 s requirement is not compatible with the 222 ms
  minimum latency of the 30000-MFLOP task. The SAC configuration still has
  0.1 s. The reported drop metric is the sum of VRAM drops and dead-host
  drops (the logs print `drops=N(dead=…,vram=…)`), which does not depend on the
  SLA; we did not test whether the SLA affects the other reported metrics.
* The heuristic columns of Table baseline come from the "baseline-neighbor" run
  set (400 episodes, 6 seeds). An earlier set of baseline runs used the
  generation-B battery settings (`charge_rate_fraction` 0.22,
  `depletion_factor` 5.0): in it hosts die and `GPU_LOAD_BASED` shows tens of
  thousands of dead-host drops per episode (about 63 000 at 900 devices, last
  50 episodes, 6 seeds). Those runs are not the source of Table baseline, whose
  numbers match the baseline-neighbor set, and they are not part of this
  repository.

## 4. The depletion factor 240 vs 300 in Tables rq1 and rq5

The Dirichlet arm of Tables rq1 and rq5 is the production run (`prod-900`,
depletion 240). The Gaussian+Softmax arm and the PPO arm were run later with
depletion 300. Since no host died in any of these runs (`dead` is 0 in all
seeds of `prod-900`, `ablation-noTD3-900`, `gaussoftmax-900`, `ppo-900` and
`depl300-900`), the battery does not constrain the policy in either setting.
To check whether 240 vs 300 matters, we ran the production controller with
depletion 300 (`depl300-900`; the paper reports this comparison in the Limitations section, paragraph "Evaluation fairness"):

| Metric (last 50 episodes, 6 seeds) | `prod-900` (240) | `depl300-900` (300) |
|---|---|---|
| avg. CVaR (ms) | 257.8 | 257.5 |
| edge-balance | 0.9898 | 0.9915 |
| cloud share (%) | 6.2 | 6.2 |
| drops per episode | 329.1 | 320.6 |

The differences are small compared with the effects reported between arms in
Tables rq1 and rq5. The paper reports this comparison with a Welch's t-test
for the drop count (329.1 to 320.6, p = 0.63, d = -0.29) and states that no
other metric shifts significantly.

## 5. How the numbers in the paper were checked against the logs

On 2026-11-27 the numbers of the following tables were recomputed from the
per-episode training logs (mean over the last 50 episodes of each seed, then
over 6 seeds) and compared with the paper: Table conv, the "Proposed" rows of
Table baseline, Tables ablation, rq1, rq5, rq4 and rq6, and the heuristic
columns of Table baseline for GPU_LOAD_BASED, LATENCY_BASED and COMBINED at 300
and 900 devices. All agree with the printed values.

For comparison, the recomputed values of the older generation-B runs of the
900-device scale are very different (for instance about 56 000 drops per
episode and a diverging critic), so the reported numbers do not come from
those runs.

The RANDOM column and the heuristic cells at 600, 1200 and 2000 devices, the
statistical tests and the figures are as printed in the paper. See
`REPRODUCE.md`, Section 10.

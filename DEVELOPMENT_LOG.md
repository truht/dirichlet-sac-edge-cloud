# Development log

This log records how the controller, the simulator configuration and the
experiments evolved between 23 August and 20 October 2026, with the values of
the parameters before and after each change. It complements
`CONFIG_BY_EXPERIMENT.md` (which experiment used which configuration) and
`REPRODUCE.md` (how to run them).

**How this log was compiled.** It was reconstructed after the fact, not kept
as a contemporaneous notebook. The sources are (i) the dated comments in the
source files (`drl_controller/config.py`, `reward.py`, `sac/agent.py`,
`sac/networks.py`, `train.py`, the Java sources and the XML configuration
files), (ii) the chronology table of the manuscript (Table "chrono", cited
below as "chrono row N"), and (iii) the start dates printed in the headers of
the simulator logs and the modification dates of the run directories and logs.
Each entry says which kind of source it rests on. Where no date is recorded
the entry says so.

Source tags: **[code]** dated comment in the source, **[runs]** header or
modification date of the run files, **[chrono N]** row N of the manuscript
table.

## 1. Timeline

| Date (2026) | What happened | Source |
|---|---|---|
| 23 Aug | First SAC runs with the original environment (configuration generation A: `vram_mb` 8192, `gpu_flops` 10178, battery reset every episode). Sweeps of the reward weight `w1` (values 0.1, 0.3, 0.5, 1.0; 3 seeds each) and of the target-entropy scale (3 seeds each). | [runs], [chrono 1, 2] |
| 28 Aug | Controlled ablation of the reward weights `w2` and `w3` (groups A and B). | [runs], [chrono 4] |
| 29 Aug | Charge-discharge battery model introduced (generation B). A first smoke test showed dead hosts dominating the drops for more than 116 episodes without recovery, so `charge_rate_fraction` was raised from 0.145 to 0.22 and `depletion_factor` from 0.9 to 5.0. `vram_mb` 1300 and `gpu_flops` 30000 appear in the same charge-discharge test (their comments are labelled "CHARGE-DISCHARGE TEST"). 400-episode protocol adopted. | [code], [runs], [chrono 3] |
| 30 Aug | Heuristic baselines with a battery that persists across episodes (first baseline set). | [code], [runs] |
| 19 Sep | Baseline orchestrator reworked: neighbour fallback, GPU/latency criteria computed on the same track as the learning controller, VRAM gate, SLA raised from 0.1 s to 0.3 s (the 0.1 s requirement is incompatible with the 222 ms minimum latency at `gpu_flops` 30000), drain-only battery with a depletion factor sized per device count. The neighbour fallback removes the collapse of LATENCY_BASED and COMBINED to 100% cloud found in the earlier baseline runs, whose comparisons were discarded. | [code], [chrono 5] |
| 20 Sep | Battery state of the baselines saved and restored so that a run can resume after a machine reboot. The 120-run baseline matrix with the neighbour fallback (the set used in the result tables) starts. | [code], [runs] |
| 22 Sep | First run with detailed critic logging (diag1): critic loss 1.7k to 320k, fairness 0.90 to 0.42, drops 0 to 24k, which pointed to off-policy overestimation. | [code], [chrono 9] |
| 23 Sep | Fix round 1: reward scale, Huber critic loss, lower critic learning rate, gradient clipping, wider bound on the automatic temperature (diag2). The first widening of the temperature bound turned out to be itself the problem. 12 runs at 300 and 900 devices (6 seeds each) and 18 runs of the second set of SAC runs at 300, 600 and 900 devices started. | [code], [runs], [chrono 8] |
| 25 Sep | Diagnostics added for the concentration sum before the ceiling. | [code] |
| 26 Sep | Reward redesigned: each component standardised before weighting (Section 2.3). Input of the fairness term changed from the remaining battery to the energy drained since the start of the episode. The change was based on the 18 completed runs of 400 episodes from 23 to 25 Sep. | [code] |
| 27 Sep | Normalisation statistics frozen when the warm-up ends (diag9); concentration floor raised from 1e-3 to 1.0 (diag12 and diag13 saw log-probabilities above 1000); automatic temperature removed and replaced by the fixed value 0.0224 (diag14); sum ceiling tightened from 30 to 18 (diag14); differentiable concentration penalty added (diag15). | [code], [chrono 10 to 13] |
| 28 Sep | Adaptive weight for the concentration penalty (dual ascent, diag16). TD3 mechanisms added: delayed updates and target-policy smoothing on the simplex (diag17). | [code], [chrono 14, 15] |
| 29 Sep | Offline-RL transition logging added. Final build of the simulator (19:55). Pilot runs at 1200 and 2000 devices (29 to 30 Sep); production runs at 300 and 900 devices start. | [code], [runs] |
| 29 Sep to 4 Oct | Production runs at 300, 600, 900, 1200 and 2000 devices (6 seeds each, 250 episodes). | [runs], [chrono 16] |
| 5 to 7 Oct | Controlled TD3 ablation at 900 devices (`policy_delay` 1, no smoothing; 6 seeds) and the depletion control (`depletion_factor` 300; 6 seeds). | [runs], [chrono 17] |
| 6 to 11 Oct | Extended 500-episode runs with and without TD3. | [runs] |
| 8 Oct | Gaussian+Softmax policy option added (`policy_type`) for the action-parameterisation ablation. | [code] |
| 9 to 10 Oct | Gaussian+Softmax and PPO ablation runs at 900 devices (6 seeds each). PPO controller added. | [runs] |
| 15 Oct | Last runs of the 120-run baseline matrix finish. Evaluation mode without updates (`eval_only`) added; perturbation runs (arrival rate, delays, task size) start. | [runs] |
| 19 to 20 Oct | Evaluation of the 900-device policy at 300, 600, 1200 and 2000 devices. | [runs] |

The first baseline set (battery persisting across episodes, charge rate 0.22,
depletion factor 5.0) and the pre-fix baseline runs were not used for any
result table and are not part of this repository.

## 2. History of the parameters

### 2.1 Simulator and environment

| Parameter | Value history | Source |
|---|---|---|
| `vram_mb` per host | 8192 (generation A) to 1300 (29 Aug) | [code] |
| `gpu_flops` of the inference task | 10178 to 30000 (29 Aug) | [code] |
| `charge_rate_fraction` | 0.145 (default) to 0.22 (29 Aug, generation B) to 0.0 (final runs) | [code], [runs] |
| `depletion_factor` | 0.9 (default) to 5.0 (29 Aug, generation B) to a value per device count: 130 / 185 / 240 / 295 / 442 (final SAC runs); 180 / 260 / 300 / 340 / 500 with a 5% energy floor (baselines, 19 Sep) | [code], [runs] |
| Battery model | reset to full at the start of every episode, then continuous across episodes | [code] |
| SLA `max_delay_requirement` (baselines) | 0.1 s to 0.3 s (19 Sep); the SAC configuration keeps 0.1 s | [code] |
| Switch from generation B to the final configuration | between the runs diag3 (generation B) and diag4 (final); exact date not recorded | [runs] |

### 2.2 Controller

| Parameter | Value history | Source |
|---|---|---|
| Critic loss | squared error to Huber (23 Sep) | [code] |
| Reward scale | none to 0.01 (23 Sep). The raw reward measured over six earlier runs (2400 episode samples) ranged from about -550 to -130 with mean -359. | [code] |
| Critic learning rate | a single rate to a lower critic rate, 1e-4 against 3e-4 for the actor (23 Sep) | [code] |
| Gradient-norm clip | none to 10 (23 Sep) | [code] |
| Bound on the automatic temperature | upper bound of log alpha widened to 5, then recomputed to about -1.1 (23 Sep); automatic tuning removed entirely on 27 Sep | [code] |
| Entropy temperature | automatic to fixed 0.0224 (27 Sep) | [code] |
| Concentration floor | 1e-3 to 1.0 (27 Sep) | [code] |
| Concentration ceiling | per-entry cap of 50 (did not help; alpha rose about 1.9x every 20 episodes) to a cap on the row sum, 30, to 18 (27 Sep) | [code], [chrono 12] |
| Concentration penalty | none to a fixed weight 0.01 (27 Sep) to a weight adapted by dual ascent: starts at 0.01, step 0.001, range [0.001, 1.0] (28 Sep) | [code] |
| Update delay and target smoothing | none to `policy_delay` 2, sigma 0.02, clip 0.05 (28 Sep) | [code] |
| Episodes per run | 400 (generation-B runs and baselines); 250 (production, the TD3 ablation, the depletion control and the Gaussian+Softmax and PPO ablations; also diag14 and diag17); 500 (extended runs); 50 (evaluations). The other diagnostic runs differ in length. | [runs] |

### 2.3 Reward

| Parameter | Value history | Source |
|---|---|---|
| Weights `w1`, `w2`, `w3` on raw scales | `w1` 0.01, then 0.1, then 0.5; `w2` = `w3` = 1.0. In the exploratory sweep (23 Aug onwards) `w1` took the values 0.1, 0.3, 0.5, 1.0 and 0.5 was retained. | [code], [chrono 1] |
| Reward form (26 Sep) | components on raw scales to each component standardised before weighting, weights `w1` = `w2` = `w3` = 1.0 | [code] |
| Reason for the change | on 18 completed runs of 400 episodes, CVaR made up 97.5 to 99.3% of the magnitude of the raw reward at 300, 600 and 900 devices, while the drop count, the component that varies most with the policy, made up under 2%. | [code] |
| Standardisation statistics | running mean and variance (decay 0.999, epsilon 1e-4); from 27 Sep frozen at the values measured under random actions when the warm-up ends. A tracker that kept adapting followed the drifting policy and diluted the drop penalty (drops rose from about 250 to 450 up to 1000 to 1600 over 190 episodes). | [code] |
| Fairness term | Jain index of the remaining battery to Jain index of the energy drained since the start of the episode (26 Sep) | [code] |

## 3. Experiment groups and their dates

| Group | Purpose | Dates | Source |
|---|---|---|---|
| `w1` sweep, target-entropy sweep | exploratory phase (chrono rows 1 and 2) | from 23 Aug | [runs] |
| ablation of `w2`, `w3` | chrono row 4 | 28 Aug | [runs] |
| first heuristic baselines | superseded | 30 Aug to 5 Oct | [runs] |
| generation-B SAC runs, 300 and 900 devices | chrono row 8 | 23 Sep | [runs] |
| second SAC runs, 300 / 600 / 900 devices (400 episodes) | basis of the reward redesign | 23 to 25 Sep | [runs] |
| diagnostic runs diag1 to diag18 | chrono rows 9 to 15 | 22 Sep to 29 Sep | [runs], [code] |
| pilot runs at 1200 and 2000 devices | check before production | 29 to 30 Sep | [runs] |
| `prod-*` | production, 5 scales × 6 seeds | 29 Sep to 4 Oct | [runs] |
| `ablation-noTD3-900` | chrono row 17 | 5 to 6 Oct | [runs] |
| `depl300-900` | depletion control | 6 to 7 Oct | [runs] |
| `500ep-*` | extended runs | 6 to 11 Oct | [runs] |
| `gaussoftmax-900`, `ppo-900` | action-parameterisation and algorithm ablations | 9 to 10 Oct | [runs] |
| baseline-neighbor, 4 policies × 5 scales × 6 seeds | heuristic columns of the baseline table | 20 Sep to 15 Oct | [runs] |
| `rq6-*` | perturbation robustness | 15 to 16 Oct | [runs] |
| `rq4-*` | unseen scales | 19 to 20 Oct | [runs] |

Dates in Section 3 are the start date printed in the simulator log header of
seed 1 and the date of the last modification of the logs of the group; they
bound the period of a group but are not per-run records. Start dates of some diagnostic
runs: diag4 25 Sep, diag6 26 Sep, diag9 26 Sep, diag14 27 Sep, diag16 28 Sep.
The others were not checked individually.

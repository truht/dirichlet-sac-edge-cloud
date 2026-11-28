# How to reproduce the experiments

This file explains how every result in the paper is produced, and how this
repository maps to the runs that generated the reported numbers. It should be
read together with `CONFIG_BY_EXPERIMENT.md`, which lists the exact parameters
of every experiment group and explains why they differ between groups.

## 1. Why there are several configurations

The experiments in the paper were not produced by one single run. They were
produced over several months by a sequence of runs (diagnostic runs, pilots,
production runs, ablations, robustness evaluations), and some simulator
parameters were changed between the exploratory phase and the final runs
(see Table "chrono" in the paper, and Section 2 of `CONFIG_BY_EXPERIMENT.md`).
All numbers reported in the result tables come from the **final** configuration
generation ("generation C" in `CONFIG_BY_EXPERIMENT.md`). The configuration
that was published in the first release of this repository was an earlier
generation; it has been replaced by the final one.

## 2. Architecture of a run

One run is a pair of processes talking over a local TCP socket:

* the **Java simulator** (EdgeCloudSim, `edgecloudsim-ai/`) is the server and
  waits for the controller to connect;
* the **Python controller** (`drl_controller/train.py`) is the client; it
  receives the state, returns the routing matrix and trains the SAC+TD3 agent.

Each (experiment group, scale, seed) used its own working directory, with its
own copy of both programs, and its own port. The port must be identical in
`drl_controller/config.py` (`port`) and in the Java command line.
The number of episodes is set by the Java command line. When the simulator
finishes it closes the socket. If `max_episodes` in `config.py` is larger than
the Java value (the default is 400, and the production runs used 250), the
Python process ends with
`ConnectionError: EdgeCloudSim closed the connection unexpectedly` after the
last episode; this is expected. If the two values are equal, as in the
Gaussian+Softmax, PPO, 500-episode and evaluation runs, it ends normally with
`training finished`.

## 3. Build (JDK 21)

The results were produced with JDK 21.0.10. From `edgecloudsim-ai/`:

```sh
CP="lib/cloudsim-7.0.0-alpha.jar:lib/commons-math3-3.6.1.jar:lib/colt.jar"
mkdir -p bin
# SAC+TD3 controller side
javac -nowarn -classpath "$CP" -sourcepath src \
  src/edu/boun/edgecloudsim/applications/drl_app/DRLMainApp.java -d bin
# non-learning heuristics
javac -nowarn -classpath "$CP" -sourcepath src \
  src/edu/boun/edgecloudsim/applications/baseline_app/BaselineMainApp.java -d bin
```

Python requires PyTorch and NumPy. The controller runs on CPU (`device` in
`config.py` is `cpu`).

## 4. Generate the configuration of one experiment group

`scripts/drl_app/config/` holds the production configuration of the 900-device
scale. Every other group differs from it in a handful of values, listed in
`experiments/experiments.csv`. To produce the configuration directory of a group:

```sh
python3 experiments/make_config.py --group prod-300 --out /tmp/cfg_prod300
python3 experiments/make_config.py --all --out /tmp/cfgs      # one folder per group
```

The generated files were compared with the configuration directories used by
the original runs (seed 1 of each of the 21 groups). All values are identical;
the only difference is one comment line of `default_config.properties`, from
which a reference to an internal document was removed.

## 5. SAC+TD3 runs (production, ablations, controls)

Groups: `prod-{300,600,900,1200,2000}`, `ablation-noTD3-900`, `500ep-*`, `depl300-900`.
Six seeds per group; use one port per run. Example for scale 900:

```sh
# 1) simulator (starts first and waits for the controller)
cd <run_dir>/edgecloudsim-ai/scripts/drl_app
java -classpath "../../bin:../../lib/cloudsim-7.0.0-alpha.jar:../../lib/commons-math3-3.6.1.jar:../../lib/colt.jar" \
  edu.boun.edgecloudsim.applications.drl_app.DRLMainApp \
  config/default_config.properties config/edge_devices.xml config/applications.xml \
  ../../sim_results/drl_app 7421 250
# arguments: config edgeDevices applications outputFolder port maxEpisodes

# 2) controller (about 20 s later), in a copy of drl_controller/ whose
#    config.py has the same port
cd <run_dir>/drl_controller
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 train.py
```

Do not use `scripts/drl_app/runner.sh` unchanged for these runs: it uses the
4-argument form, which falls back to the compiled defaults (port 6003 and
5000 episodes) and would not match the port in `drl_controller/config.py`.
Use the 6-argument form shown above.

The Java side prints a header such as
`#devices: 900 - Max_Episodes: 250 - Port: 7421`, which shows the number of
devices, the episode count and the port of a run.

* Episodes: 250 for `prod-*`, `ablation-noTD3-900`, `gaussoftmax-900`, `ppo-900`,
  `depl300-900`; 500 for `500ep-*`. The Java argument sets the length of the
  run. `max_episodes` in `config.py` is 400 by default; it was left at 400 for
  the production, no-TD3 and `depl300-900` runs, and set to the same value as
  the Java argument for the Gaussian+Softmax, PPO and 500-episode runs.
* `ablation-noTD3-900` and `500ep-noTD3-900` use the production controller with
  `policy_delay=1`, `target_smoothing_sigma=0.0`, `target_smoothing_clip=0.0`
  in `config.py` (see `python_overrides` in `experiments/experiments.csv`).
* `500ep-withTD3-900` is the production controller with `max_episodes=500`.
* Each run writes `checkpoints/latest.pt` and the transition dataset in
  `transitions/` inside its `drl_controller/` directory.

## 6. Ablation controllers

* Gaussian+Softmax (Table rq1): `drl_controller/variants/rq1_gaussian_softmax/`
  contains the four files that differ from the production controller
  (`config.py`, `train.py`, `sac/agent.py`, `sac/networks.py`). Copy them over
  a copy of `drl_controller/`; run as in Section 5 (group `gaussoftmax-900`).
* PPO (Table rq5): `drl_controller/variants/rq5_ppo/` contains `config.py`,
  `sac/networks.py`, `sac/ppo_agent.py` and `train_ppo.py`. Run
  `python3 train_ppo.py` instead of `train.py` (group `ppo-900`).

## 7. Frozen-policy evaluations (Tables rq4 and rq6)

Groups `rq4-*` and `rq6-*` train nothing. They evaluate the policy trained by
`prod-900` for the **same seed** for 50 episodes:

1. copy `prod-900-s<seed>/drl_controller/checkpoints/latest.pt` into the
   `checkpoints/` directory of the evaluation run
   (we verified that all 60 evaluation checkpoints are
   byte-identical to the corresponding `prod-900` checkpoint);
2. use the files in `drl_controller/variants/rq4_rq6_eval/` (`config.py` has
   `eval_only=True`, `max_episodes=50`, `save_transitions=False`; `train.py`
   skips every update and checkpoint write when `eval_only` is set);
3. run the simulator with 50 episodes and the group's configuration from
   `make_config.py` (`rq4-*` change the number of devices and the depletion
   factor of the scale; `rq6-*` change arrival rate, delays or task size, see
   `CONFIG_BY_EXPERIMENT.md`).

## 8. Heuristic baselines (Table baseline)

The four heuristics (`GPU_LOAD_BASED`, `LATENCY_BASED`, `COMBINED`, `RANDOM`)
are implemented in `src/edu/boun/edgecloudsim/baseline/` and started by
`BaselineMainApp`. The numbers in the paper come from the
"baseline-neighbor" variant (the variant where a host that violates the
policy's criterion falls back to a neighbouring host before the cloud), with
400 episodes and 6 seeds per (scale, policy). Their configuration is in
`scripts/baseline_app/config/` (one `default_config_<N>.properties` and one
`edge_devices_<N>.xml` per scale). The original launcher is included verbatim
as `scripts/baseline_app/run_baseline_neighbor_full.sh` (it uses home-directory
paths of the machine it ran on, which you need to adapt). A single run is:

```sh
cd edgecloudsim-ai/scripts/baseline_app
java -classpath "../../bin:../../lib/cloudsim-7.0.0-alpha.jar:../../lib/commons-math3-3.6.1.jar:../../lib/colt.jar" \
  edu.boun.edgecloudsim.applications.baseline_app.BaselineMainApp \
  config/default_config_900.properties config/edge_devices_900.xml config/applications.xml \
  <output_dir> GPU_LOAD_BASED 1 400
# arguments: config edgeDevices applications outputFolder policy seed maxEpisodes
```

Note on the files in `scripts/baseline_app/`: the matrix launcher uses the
per-scale files `default_config_<N>.properties` and `edge_devices_<N>.xml`
(for 600 devices it uses `default_config.properties`, as in the original
script). The generic `edge_devices.xml` and the single-run `runner.sh` in the
same folder are leftovers of the earlier charge–discharge generation
(`charge_rate_fraction` 0.22, `depletion_factor` 5.0) and must not be used to
reproduce Table baseline.

## 9. Reference values for checking a reproduction

Mean over the last 50 training episodes and 6 seeds of the production runs.
These equal the values printed in the paper; we recomputed them from the
per-episode console logs written by `train.py` during training (these text
logs are not part of the released raw-log archive, which holds the simulator
logs and the transition dataset):

| Devices | alpha_0 | edge-balance | avg. CVaR (ms) | cloud share (%) | drops / episode |
|---|---|---|---|---|---|
| 300 | 17.003 | 0.9951 | 287.7 | 6.0 | 0.007 |
| 600 | 17.027 | 0.9918 | 260.0 | 6.1 | 10.2 |
| 900 | 17.035 | 0.9898 | 257.8 | 6.2 | 329.1 |
| 1200 | 17.067 | 0.9919 | 262.5 | 6.2 | 2083.6 |
| 2000 | 17.056 | 0.9894 | 328.4 | 6.1 | 25647.9 |

Heuristic baselines at 900 devices (paper Table baseline): GPU_LOAD_BASED
CVaR 241.6 ms and 1000.8 drops; LATENCY_BASED 408.8 ms and 238.4 drops;
COMBINED 408.7 ms and 234.5 drops.

## 10. Consistency checks and provenance

Checks made on 2026-11-27 on the runs of August to October 2026:

* The Python controller in `drl_controller/` is the code of all production
  runs. Only comments and docstrings were edited before release (to remove
  references to internal notes); the syntax trees of the code are identical.
* The Java sources were compiled and compared, class by class, with the
  builds used in the runs, and match. Two differences are known.
  `EdgeEnergyManager` is the version that also serves the baselines: it adds an
  optional `energy_floor_fraction` (default 0.0, not set in any SAC
  configuration), statistics getters and state save/load methods that the SAC
  controller does not call. With the floor at 0 the battery arithmetic is the
  same as in the version used by the SAC runs. In the baseline build, the
  socket classes of the learning controller differ; the heuristics do not use
  them.
* The configuration generator reproduces the values of the original
  configuration directories of 21 experiment groups exactly (the generated
  files differ only in one comment line).
* The numbers of Tables conv, baseline ("Proposed" rows), ablation, rq1, rq5,
  rq4 and rq6 were recomputed from the raw per-episode logs and match the paper.
  In Table baseline, the GPU_LOAD_BASED, LATENCY_BASED and COMBINED columns
  were recomputed at 300 and 900 devices and match.

Provenance of the commands and of the remaining numbers:

* The launch commands in Sections 5 to 8 are taken from the launch scripts
  that were kept (the SAC and RQ6 launchers and
  `scripts/baseline_app/run_baseline_neighbor_full.sh`; only the last one is
  included in this repository) and from the header that the simulator prints
  at the start of each run. The launch scripts of the production, ablation and
  PPO runs were not kept.
* The RANDOM column and the 600/1200/2000-device cells of Table baseline, the
  statistical tests (t, p, d) and the figures are as printed in the paper.

## 11. Hyperparameters and environment settings

The same tables are available as a stand-alone file, `HYPERPARAMETERS.md`.

The values below are those of `drl_controller/config.py` and of the controller
and simulator sources in this repository. They are the same in all production
runs; the settings that change between experiment groups are listed in
`CONFIG_BY_EXPERIMENT.md` and `experiments/experiments.csv`.

**Controller (SAC with a Dirichlet policy, TD3 mechanisms)**

| Item | Value |
|---|---|
| Actor | MLP, 2 hidden layers of 256 units (ReLU); output: concentration of a Dirichlet distribution for each of the N rows (N x (N+1) = 14 x 15 = 210 outputs) |
| Concentration | `softplus(x) + 1.0` (floor 1.0); each row is rescaled so that its sum does not exceed 18 (`CONCENTRATION_SUM_CEILING`) |
| Critics | two Q-networks, each an MLP with 2 hidden layers of 256 units (ReLU) on the concatenated state and action |
| Optimiser | Adam; actor learning rate 3e-4, critic learning rate 1e-4 |
| Discount factor | 0.99 |
| Target-network update rate | 0.005 |
| Replay buffer / batch size / warm-up | 100 000 transitions / 256 / 1 000 steps |
| Temperature | fixed, 0.0224 (no temperature loss) |
| Critic loss | Huber (smooth L1, beta = 1) summed over the two critics |
| Gradient-norm clip | 10 (actor and critics) |
| Delayed updates | actor, concentration weight and target networks every 2 critic updates (`policy_delay`) |
| Target-policy smoothing | Gaussian noise, sigma 0.02, clipped to +/-0.05; entries clamped to at least 1e-8; rows renormalised |
| Concentration penalty | target row sum 17.0; weight starts at 0.01, adapted by dual ascent (step 0.001, range [0.001, 1.0]) |
| Reward scale | 0.01 (applied to the scalar reward before it enters the replay buffer) |

**Reward**

| Item | Value |
|---|---|
| Components | CVaR (beta = 0.90) of the response times of the tasks completed in a decision slot; inverse Jain fairness of the energy drained by each host since the start of the episode; number of dropped tasks in the slot |
| Normalisation | each component standardised with a running mean and variance (exponential moving average, decay 0.999, epsilon 1e-4) that is estimated during the random-action warm-up and frozen when learning starts |
| Weights | w1 = w2 = w3 = 1.0 |

**Environment (production configuration, `scripts/drl_app/config`)**

| Item | Value |
|---|---|
| Edge hosts / actions | 14 hosts (Jetson TX2 profile) plus the cloud; state of 71 values (14 hosts x 5 values: queue length, free CPU %, free GPU %, free RAM GB, remaining battery %; plus the elapsed fraction of the episode) |
| Time | episode of 10 simulated minutes with 1 minute of warm-up; one routing decision every 5 s (108 decision slots per episode) |
| `vram_mb` per host | 1300 |
| `gpu_flops` of the inference task | 30000 (`task_length` 24) |
| Task arrival | Poisson, `poisson_interarrival` = 2 (seconds) |
| Network | `wan_propagation_delay` 0.1 s, `lan_internal_delay` 0.005 s |
| Battery | `idle_power_fraction` 0.10, `charge_rate_fraction` 0.0, `depletion_factor` 130 / 185 / 240 / 295 / 442 for 300 / 600 / 900 / 1200 / 2000 devices |
| SLA (`max_delay_requirement`) | 0.1 s |
| Episodes | 250 (400 for the heuristic baselines) |
| Seeds | 6 per group |

## 12. Development history and which code produced which results

The controller and the simulator were developed iteratively over nearly two
months (about eight weeks, from August to October 2026): each instability
described in the manuscript was diagnosed, fixed in the code, and then checked
with new runs before the next change. The exploratory and diagnostic runs of
the chronology therefore used intermediate versions of the code, together with
the simulator configuration generations A and B described in
`CONFIG_BY_EXPERIMENT.md`.

Only the final version of the code is released here. The production controller
was frozen in late September 2026 and was used, unchanged, for the production
runs, the TD3 ablation, the 500-episode runs and the depletion control. The
Gaussian+Softmax and PPO ablations and the frozen-policy evaluations use small
variants of it, added in October 2026 (the files that differ are in
`drl_controller/variants/`). The heuristic baselines run on the simulator's
`baseline_app`. The dated comments in `drl_controller/config.py`,
`drl_controller/sac/agent.py` and `drl_controller/reward.py` record the
successive changes (for example the standardisation of the reward components
on 26 September, and the target-policy smoothing and the concentration penalty
on 27 and 28 September), so that the intermediate stages can be reconstructed
from the comments if needed. The intermediate versions themselves are not part
of this release.

The complete log, with the values of the parameters before and after each
change, the dates, and the experiment groups run at each stage, is in
`DEVELOPMENT_LOG.md`. The released production controller corresponds to the
state after the change of 28 September 2026; the October items are the
variants in `drl_controller/variants/`.

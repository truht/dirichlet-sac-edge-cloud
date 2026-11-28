# Hyperparameters and environment settings

The values below are those of `drl_controller/config.py` and of the controller
and simulator sources in this repository. They are the same in all production
runs; the settings that change between experiment groups are listed in
`CONFIG_BY_EXPERIMENT.md` and `experiments/experiments.csv`. How to run each
experiment is in `REPRODUCE.md`, and the dated history of how these values were
reached is in `DEVELOPMENT_LOG.md`.

## Controller (SAC with a Dirichlet policy, TD3 mechanisms)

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

## Reward

| Item | Value |
|---|---|
| Components | CVaR (beta = 0.90) of the response times of the tasks completed in a decision slot; inverse Jain fairness of the energy drained by each host since the start of the episode; number of dropped tasks in the slot |
| Normalisation | each component standardised with a running mean and variance (exponential moving average, decay 0.999, epsilon 1e-4) that is estimated during the random-action warm-up and frozen when learning starts |
| Weights | w1 = w2 = w3 = 1.0 |

## Environment (production configuration, `edgecloudsim-ai/scripts/drl_app/config`)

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

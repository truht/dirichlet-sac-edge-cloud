"""PPO agent for the RQ5 ablation baseline: isolates the LEARNING ALGORITHM
(on-policy PPO vs. this project's off-policy SAC+TD3) as the single changed
variable, holding the Dirichlet action parameterization fixed (reuses
sac.networks.Actor completely unchanged -- same trunk, same concentration
head, same CONCENTRATION_FLOOR). This mirrors every other ablation in this
project (change exactly one thing, hold the rest fixed): the RQ1 ablation
(sac/gaussoftmax_actor.py, if present) changes the action parameterization
and holds the algorithm fixed; this one does the opposite.

Unlike SACAgent (sac/agent.py), there is:
  - no replay buffer (on-policy: every update uses only the single episode
    just collected, then that data is discarded -- never replayed);
  - no target networks, no twin critics (single state-value V(s) instead,
    see sac.networks.ValueNetwork);
  - no fixed/auto-tuned temperature (PPO's exploration comes from the
    policy's own entropy bonus term in the objective, not a separate
    SAC-style entropy-constrained Bellman target);
  - CRITICALLY, no concentration-sum ceiling/penalty/dual-ascent (lambda_c).
    That whole machinery (sac/agent.py's conc_target/conc_lambda, developed
    across diag9-17 of this project's chronology) was built specifically to
    counter OFF-POLICY Q-overestimation: a replay buffer lets the critic be
    queried on increasingly out-of-distribution actions as the actor
    sharpens away from the data it was trained on (Fujimoto et al. 2018's
    extrapolation error), which is what pushed alpha0 to climb unbounded
    behind a Q_pi that was itself inflated. PPO has no replay buffer and a
    hard trust-region constraint (the clipped surrogate) on how far the
    policy is allowed to move per update using only on-policy data -- the
    mechanism that produced the alpha0 pathology structurally does not
    exist here, so forcing the same fix on would confound this ablation
    rather than controlling it.

alpha0 (Dirichlet concentration sum) is still computed and returned every
update as a PASSIVE diagnostic (no penalty, no gradient, no effect on the
loss) -- whether it drifts unboundedly on its own under on-policy training
the way it did under off-policy SAC (this project's diag9-17) is itself an
informative result either way, and the paper should report whatever is
actually observed rather than assume one outcome.

Hyperparameters below (clip_eps, gae_lambda, value/entropy coefficients,
epoch count, minibatch size) are the literature-standard PPO defaults
(Schulman et al., "Proximal Policy Optimization Algorithms", 2017) -- NOT
individually swept/calibrated for this environment the way every SAC-side
hyperparameter in this codebase was (see config.py's Config class and its
extensive diagnostic chronology). This asymmetry is a deliberate, documented
baseline-fairness caveat for the paper (SAC's hyperparameters benefit from
~17 rounds of logged diagnosis; PPO's do not) -- not an oversight.
"""

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Dirichlet

from sac.networks import Actor, ValueNetwork, CONCENTRATION_SUM_CEILING


class PPOAgent:
    def __init__(self, state_dim, num_nodes, hidden_dim=256,
                 gamma=0.99, gae_lambda=0.95, clip_eps=0.2,
                 value_coef=0.5, entropy_coef=0.01,
                 lr=3e-4, grad_clip_norm=10.0,
                 epochs=10, minibatch_size=32, device="cpu"):
        self.device = torch.device(device)
        self.num_nodes = num_nodes
        self.num_cols = num_nodes + 1
        self.action_dim = num_nodes * self.num_cols
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.grad_clip_norm = grad_clip_norm
        self.epochs = epochs
        self.minibatch_size = minibatch_size

        self.actor = Actor(state_dim, num_nodes, hidden_dim).to(self.device)
        self.value_net = ValueNetwork(state_dim, hidden_dim).to(self.device)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=lr)
        self.value_optim = optim.Adam(self.value_net.parameters(), lr=lr)

    def select_action(self, state):
        """Returns (matrix[N,N+1] float32 ndarray, log_prob float,
        value float, conc_diag dict) for one state. Always stochastic --
        PPO collects on-policy data, there is no separate deterministic
        eval-only path used during training (unlike SACAgent.select_action's
        deterministic= flag, not needed here)."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            matrix, log_prob_t, conc_diag, _ = self.actor.sample(state_t)
            value_t = self.value_net(state_t)
        return (matrix.squeeze(0).cpu().numpy(),
                float(log_prob_t.squeeze(0).item()),
                float(value_t.squeeze(0).item()),
                conc_diag)

    def compute_gae(self, rewards, values, dones, last_value):
        """Standard backward-recursive GAE(lambda) (Schulman et al. 2016).
        rewards/values/dones are same-length python lists for one episode;
        last_value bootstraps the final step (0.0 if the episode genuinely
        ended, i.e. dones[-1] is True -- EdgeCloudSim episodes are always
        fixed-length and terminate with done=True, never truncated, so this
        is always 0.0 in practice here, kept as an explicit parameter for
        correctness/clarity rather than hardcoding that assumption in)."""
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        values_ext = values + [last_value]
        for t in reversed(range(T)):
            delta = rewards[t] + self.gamma * values_ext[t + 1] * (1.0 - dones[t]) - values_ext[t]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + np.array(values, dtype=np.float32)
        return advantages, returns

    def update(self, states, actions, old_log_probs, advantages, returns):
        """One PPO update: K epochs of shuffled-minibatch SGD over a single
        episode's full trajectory. This project's socket protocol
        (protocol.py) frames exactly one episode per training signal with
        no cross-episode persistence on the Java side -- unlike the
        original PPO paper's multi-episode rollout batches, each update()
        call here is scoped to one episode's ~100-110 decision steps."""
        states_t = torch.as_tensor(np.stack(states), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(np.stack(actions), dtype=torch.float32, device=self.device)
        old_log_probs_t = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        # Advantage normalization -- standard PPO implementation practice
        # (not part of the formal objective), stabilizing gradient scale
        # across episodes of very different raw-return magnitude.
        adv_mean, adv_std = advantages_t.mean(), advantages_t.std()
        advantages_t = (advantages_t - adv_mean) / (adv_std + 1e-8)

        T = states_t.shape[0]
        idx = np.arange(T)

        policy_loss_sum = value_loss_sum = entropy_sum = 0.0
        ppo_clip_frac_sum = approx_kl_sum = 0.0
        alpha0_mean_sum = 0.0
        alpha0_max_running = 0.0
        n_minibatches = 0

        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for start in range(0, T, self.minibatch_size):
                mb_idx = idx[start:start + self.minibatch_size]
                mb_states = states_t[mb_idx]
                mb_actions = actions_t[mb_idx].view(-1, self.num_nodes, self.num_cols)
                mb_old_log_probs = old_log_probs_t[mb_idx]
                mb_advantages = advantages_t[mb_idx]
                mb_returns = returns_t[mb_idx]

                # Re-derive the CURRENT policy's distribution at these states
                # and evaluate the OLD (already-taken) actions under it --
                # this is PPO's importance-ratio step, not a fresh sample.
                # _concentration() is Actor's "private" helper (leading
                # underscore); reused directly here rather than via
                # Actor.sample() because sample() always draws a NEW action,
                # which is wrong for this step (PPO needs log_prob of the
                # GIVEN old action under the current parameters).
                concentration, row_sum = self.actor._concentration(mb_states)
                dist = Dirichlet(concentration)
                new_log_prob = dist.log_prob(mb_actions).mean(dim=-1)  # mean over rows, matching Actor.sample's own convention
                entropy = dist.entropy().mean(dim=-1)

                ratio = torch.exp(new_log_prob - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_pred = self.value_net(mb_states).squeeze(-1)
                value_loss = F.mse_loss(value_pred, mb_returns)

                entropy_bonus = entropy.mean()
                total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_bonus

                self.actor_optim.zero_grad()
                self.value_optim.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip_norm)
                torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.grad_clip_norm)
                self.actor_optim.step()
                self.value_optim.step()

                with torch.no_grad():
                    ppo_clip_frac = ((ratio - 1.0).abs() > self.clip_eps).float().mean().item()
                    approx_kl = (mb_old_log_probs - new_log_prob).mean().item()
                policy_loss_sum += policy_loss.item()
                value_loss_sum += value_loss.item()
                entropy_sum += entropy_bonus.item()
                ppo_clip_frac_sum += ppo_clip_frac
                approx_kl_sum += approx_kl
                alpha0_mean_sum += row_sum.mean().item()
                alpha0_max_running = max(alpha0_max_running, row_sum.max().item())
                n_minibatches += 1

        n = max(n_minibatches, 1)
        return {
            "policy_loss": policy_loss_sum / n,
            "value_loss": value_loss_sum / n,
            "entropy": entropy_sum / n,
            "ppo_clip_frac": ppo_clip_frac_sum / n,
            "approx_kl": approx_kl_sum / n,
            # Passive diagnostic only -- see module docstring. NOT the same
            # quantity as ppo_clip_frac above (that's PPO's own ratio-clip
            # fraction); this is whether the Dirichlet concentration sum
            # exceeds CONCENTRATION_SUM_CEILING (networks.py), kept distinct
            # (conc_clip_frac, not clip_frac) to avoid ambiguity in logs.
            "alpha0_mean": alpha0_mean_sum / n,
            "alpha0_max": alpha0_max_running,
            "conc_clip_frac": float(alpha0_max_running > CONCENTRATION_SUM_CEILING),
        }

    def save(self, path, episode):
        torch.save({
            "episode": episode,
            "actor": self.actor.state_dict(),
            "value_net": self.value_net.state_dict(),
            "actor_optim": self.actor_optim.state_dict(),
            "value_optim": self.value_optim.state_dict(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.value_net.load_state_dict(ckpt["value_net"])
        self.actor_optim.load_state_dict(ckpt["actor_optim"])
        self.value_optim.load_state_dict(ckpt["value_optim"])
        return ckpt["episode"]

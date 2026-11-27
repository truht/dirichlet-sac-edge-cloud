"""Entry point for the RQ5 ablation baseline: PPO in place of this
project's off-policy SAC+TD3, Dirichlet action parameterization held fixed
(see sac/ppo_agent.py's module docstring for the full design rationale).
Sibling to train.py (SAC), not a modification of it -- the two share
protocol.py/reward.py/sac.networks.Actor unchanged, but the control flow
differs enough (on-policy rollout-then-update vs. SAC's per-step update)
that forking into a separate entry point is cleaner than branching train.py.

DEVIATION FROM SAC's train.py, documented here for whoever writes this up
in the paper's Method/Experimental-Setup section: SAC's "warmup" is woven
into its replay-buffer-filling phase (cfg.warmup_steps transitions of
uniform-random Dirichlet(1,...,1) actions, spanning however many episodes
that takes). PPO has no replay buffer to fill, so there is no equivalent
multi-episode warmup -- instead, EPISODE 1 ONLY is a single dedicated
random-action episode (same uniform Dirichlet(1,...,1) distribution SAC's
own warmup uses), whose sole purpose is to anchor/freeze RewardNorms
against genuinely-random behavior (see reward.py's EMANorm.freeze docstring
for why this anchor matters) -- its data is logged for dataset consistency
but NOT used for a PPO update. Episodes 2..max_episodes (249 of the 250
total) are real on-policy PPO training. This means the two arms' reward
normalizers are anchored comparably (both frozen against random behavior),
even though the anchoring mechanism's shape differs slightly (many
random *steps* for SAC vs. exactly one random *episode* for PPO).
"""

import dataclasses
import json
import os
import sys

import numpy as np

from config import PPOConfig
from protocol import EdgeCloudSimClient
from reward import RewardNorms, compute_reward, jain_fairness
from sac.ppo_agent import PPOAgent

sys.stdout.reconfigure(line_buffering=True)


def extract_energy(state, num_nodes):
    return [state[i * 5 + 4] for i in range(num_nodes)]


def run_random_warmup_episode(client, cfg, episode, msg, norms):
    """Episode 1 only -- see module docstring. Anchors/freezes RewardNorms
    against genuinely-random behavior, mirroring SAC's warmup anchor, then
    discards the data (not used for any PPO gradient update)."""
    num_nodes = msg["num_nodes"]
    state = np.array(msg["state"], dtype=np.float32)
    energy_start = extract_energy(state, num_nodes)
    time_slot = 0
    while True:
        matrix = np.random.dirichlet(np.ones(num_nodes + 1), size=num_nodes)
        time_slot += 1
        client.send_action(episode, time_slot, matrix.tolist())
        msg = client.recv_message()
        if msg["type"] != "transition":
            raise RuntimeError(f"Expected transition, got {msg['type']}")
        next_state = np.array(msg["next_state"], dtype=np.float32)
        energy_now = extract_energy(next_state, num_nodes)
        drained = [s - n for s, n in zip(energy_start, energy_now)]
        compute_reward(msg["completed_latencies_ms"], drained, msg["drop_count"],
                        cfg.cvar_beta, cfg.w1, cfg.w2, cfg.w3, norms)
        done = msg["done"]
        if done:
            break
    norms.freeze_all()
    print(f"[drl_controller:ppo] episode {episode}: random-warmup complete "
          f"({time_slot} slots), RewardNorms frozen")


def run_episode(client, cfg, agent, episode, msg, norms):
    """Collects one full on-policy episode, computes GAE, runs one PPO
    update, and returns a stats dict for logging (same metric set as
    train.py's run_episode where applicable, for direct comparability in
    the paper's tables)."""
    num_nodes = msg["num_nodes"]
    state = np.array(msg["state"], dtype=np.float32)
    energy_start = extract_energy(state, num_nodes)

    cvar_sum = fairness_sum = 0.0
    drop_total = drop_dead_total = drop_vram_total = 0
    cloud_total = edge_total = 0
    time_slot = 0
    matrix_sum = np.zeros((num_nodes, num_nodes + 1), dtype=np.float64)
    norm_cvar_sum = norm_fair_sum = norm_drop_sum = 0.0

    states, actions, old_log_probs, values, rewards, dones = [], [], [], [], [], []
    trans_next_states = []
    trans_behavior_types, trans_cvar_raw, trans_fairness_raw, trans_drop_raw = [], [], [], []

    while True:
        matrix, log_prob, value, conc_diag = agent.select_action(state)
        time_slot += 1
        matrix_sum += matrix
        client.send_action(episode, time_slot, matrix.tolist())

        msg = client.recv_message()
        if msg["type"] != "transition":
            raise RuntimeError(f"Expected transition, got {msg['type']}")

        next_state = np.array(msg["next_state"], dtype=np.float32)
        energy_now = extract_energy(next_state, num_nodes)
        drained = [s - n for s, n in zip(energy_start, energy_now)]
        reward, cvar, fairness, norm_cvar, norm_inv_fair, norm_drop = compute_reward(
            msg["completed_latencies_ms"], drained, msg["drop_count"],
            cfg.cvar_beta, cfg.w1, cfg.w2, cfg.w3, norms,
        )
        reward *= cfg.reward_scale if hasattr(cfg, "reward_scale") else 1.0
        cvar_sum += cvar
        fairness_sum += fairness
        norm_cvar_sum += norm_cvar
        norm_fair_sum += norm_inv_fair
        norm_drop_sum += norm_drop
        drop_total += msg["drop_count"]
        drop_dead_total += msg["drop_dead_count"]
        drop_vram_total += msg["drop_vram_count"]
        cloud_total += msg["cloud_routed_count"]
        edge_total += msg["edge_routed_count"]
        done = msg["done"]

        states.append(state)
        actions.append(matrix.flatten())
        old_log_probs.append(log_prob)
        values.append(value)
        rewards.append(reward)
        dones.append(float(done))
        trans_next_states.append(next_state)
        trans_behavior_types.append(1)  # always on-policy for PPO, no warmup-vs-learned split mid-run
        trans_cvar_raw.append(cvar)
        trans_fairness_raw.append(fairness)
        trans_drop_raw.append(msg["drop_count"])

        state = next_state
        if done:
            break

    # Bootstrap value for the final step -- EdgeCloudSim episodes always
    # terminate with done=True (fixed-length, never truncated mid-episode),
    # so the true bootstrap target is 0.0; kept explicit (not hardcoded
    # inside compute_gae) for clarity, see PPOAgent.compute_gae's docstring.
    last_value = 0.0
    advantages, returns = agent.compute_gae(rewards, values, dones, last_value)
    upd = agent.update(states, actions, old_log_probs, advantages, returns)

    if cfg.save_transitions:
        core_path = os.path.join(cfg.transitions_dir, f"ep_{episode:05d}.npz")
        np.savez_compressed(
            core_path,
            states=np.stack(states),
            actions=np.stack(actions),
            rewards=np.array(rewards, dtype=np.float32),
            next_states=np.stack(trans_next_states),
            dones=np.array(dones, dtype=bool),
        )
        meta_path = os.path.join(cfg.transitions_dir, f"ep_{episode:05d}_meta.npz")
        np.savez_compressed(
            meta_path,
            behavior_log_probs=np.array(old_log_probs, dtype=np.float32),
            behavior_types=np.array(trans_behavior_types, dtype=np.int8),
            cvar_raw=np.array(trans_cvar_raw, dtype=np.float32),
            fairness_raw=np.array(trans_fairness_raw, dtype=np.float32),
            drop_raw=np.array(trans_drop_raw, dtype=np.int32),
        )

    routed_total = cloud_total + edge_total
    edge_incoming = matrix_sum[:, :num_nodes].sum(axis=0)
    edge_total_mass = edge_incoming.sum()
    if edge_total_mass > 1e-9:
        edge_balance = jain_fairness(edge_incoming)
        edge_share_min = float(edge_incoming.min() / edge_total_mass)
        edge_share_max = float(edge_incoming.max() / edge_total_mass)
    else:
        edge_balance = 1.0
        edge_share_min = edge_share_max = 0.0

    return {
        "slots": time_slot,
        "return": float(np.sum(rewards)),
        "avg_cvar_ms": cvar_sum / time_slot,
        "avg_fairness": fairness_sum / time_slot,
        "drop_total": drop_total,
        "drop_dead_total": drop_dead_total,
        "drop_vram_total": drop_vram_total,
        "cloud_fraction": (cloud_total / routed_total) if routed_total > 0 else 0.0,
        "edge_balance": edge_balance,
        "edge_share_min": edge_share_min,
        "edge_share_max": edge_share_max,
        "norm_cvar": norm_cvar_sum / time_slot,
        "norm_fair": norm_fair_sum / time_slot,
        "norm_drop": norm_drop_sum / time_slot,
        **upd,  # policy_loss, value_loss, entropy, ppo_clip_frac, approx_kl, alpha0_mean, alpha0_max, conc_clip_frac
    }


def write_manifest(cfg, num_nodes, state_dim, last_episode):
    manifest = {
        "config": dataclasses.asdict(cfg),
        "algorithm": "PPO (RQ5 ablation baseline -- Dirichlet actor held fixed, see sac/ppo_agent.py)",
        "num_nodes": num_nodes,
        "state_dim": state_dim,
        "action_dim": num_nodes * (num_nodes + 1),
        "last_episode": last_episode,
        "note": "episode 1 is a random-action warmup episode (anchors RewardNorms), "
                "not used for any PPO update -- see train_ppo.py module docstring.",
    }
    path = os.path.join(cfg.transitions_dir, "manifest.json")
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[drl_controller:ppo] wrote dataset manifest to {path}")


def main():
    cfg = PPOConfig()
    # reward_scale doesn't exist on PPOConfig (PPO's own advantage
    # normalization inside PPOAgent.update already keeps gradient scale
    # well-conditioned -- see that module's docstring); kept as a
    # no-op-safe attribute check in run_episode above rather than adding an
    # unused field here, so a stray reference never silently does the
    # wrong thing.
    client = EdgeCloudSimClient(cfg.host, cfg.port)
    print(f"[drl_controller:ppo] connected to EdgeCloudSim at {cfg.host}:{cfg.port}")

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(cfg.checkpoint_dir, "latest.pt")
    if cfg.save_transitions:
        os.makedirs(cfg.transitions_dir, exist_ok=True)

    agent = None
    norms = RewardNorms()
    episode = 0

    try:
        for episode in range(1, cfg.max_episodes + 1):
            msg = client.recv_message()
            if msg["type"] != "episode_start":
                raise RuntimeError(f"Expected episode_start, got {msg['type']}")

            if agent is None:
                num_nodes = msg["num_nodes"]
                state_dim = msg["state_dim"]
                agent = PPOAgent(state_dim, num_nodes, hidden_dim=cfg.hidden_dim,
                                  gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
                                  clip_eps=cfg.clip_eps, value_coef=cfg.value_coef,
                                  entropy_coef=cfg.entropy_coef, lr=cfg.lr,
                                  grad_clip_norm=cfg.grad_clip_norm,
                                  epochs=cfg.epochs, minibatch_size=cfg.minibatch_size,
                                  device=cfg.device)
                if os.path.exists(checkpoint_path):
                    loaded_episode = agent.load(checkpoint_path)
                    print(f"[drl_controller:ppo] resumed weights from {checkpoint_path} "
                          f"(saved at episode {loaded_episode})")

            if episode == 1:
                run_random_warmup_episode(client, cfg, episode, msg, norms)
            else:
                stats = run_episode(client, cfg, agent, episode, msg, norms)
                print(f"[episode {episode:4d}] slots={stats['slots']:4d} "
                      f"return={stats['return']:10.3f} "
                      f"avg_cvar={stats['avg_cvar_ms']:8.2f}ms "
                      f"avg_fairness={stats['avg_fairness']:.3f} "
                      f"drops={stats['drop_total']:5d}(dead={stats['drop_dead_total']:5d},vram={stats['drop_vram_total']:5d}) "
                      f"cloud%={stats['cloud_fraction'] * 100:5.1f} "
                      f"edge_balance={stats['edge_balance']:.3f} "
                      f"edge_share=[{stats['edge_share_min']*100:4.1f}%,{stats['edge_share_max']*100:4.1f}%] "
                      f"policy_loss={stats['policy_loss']:9.4f} "
                      f"value_loss={stats['value_loss']:9.4f} "
                      f"entropy={stats['entropy']:7.3f} "
                      f"ppo_clip_frac={stats['ppo_clip_frac']:.3f} "
                      f"approx_kl={stats['approx_kl']:8.5f} "
                      f"alpha0={stats['alpha0_mean']:6.2f}(max={stats['alpha0_max']:6.2f}) "
                      f"conc_clip_frac={stats['conc_clip_frac']:.0f} "
                      f"norm_cvar={stats['norm_cvar']:7.3f} "
                      f"norm_fair={stats['norm_fair']:7.3f} "
                      f"norm_drop={stats['norm_drop']:7.3f}")

                if episode % cfg.checkpoint_every == 0:
                    agent.save(checkpoint_path, episode)
    except KeyboardInterrupt:
        print("[drl_controller:ppo] interrupted, sending early-stop shutdown")
        client.send_shutdown()
    finally:
        if agent is not None:
            agent.save(checkpoint_path, episode)
            print(f"[drl_controller:ppo] saved checkpoint to {checkpoint_path} (episode {episode})")
            if cfg.save_transitions:
                write_manifest(cfg, num_nodes, state_dim, episode)
        client.close()

    print("[drl_controller:ppo] training finished")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
train_rl_agent.py
=================
Trains PPO/SAC reinforcement learning policies using the hybrid reward wrapper
combining task-objective, smoothness, predictability, and AIRL naturalness.
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import scipy.fft as fft
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, StopTrainingOnNoModelImprovement
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, SRC_DIR)
for sub in ["environment", "dataset", "training"]:
    sys.path.insert(0, os.path.join(SRC_DIR, sub))

from ur5e_rl_env import Ur5eRLEnv
from hybrid_reward_wrapper import HybridRewardWrapper

MODEL_PATH = os.path.abspath(os.path.join(SRC_DIR, "environment", "environment_definition", "right_ur5e_gripper_2fg7.xml"))
ACTION_MODE = "velocity"
ALGORITHM = "PPO"
TRAIN_STEPS = 2_000_000

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.environ.get("UR_RL_RESULTS_DIR", os.path.join(BASE_DIR, "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)

EVAL_FREQ = 5_000
N_EVAL_EPISODES = 10
PATIENCE = 20
MIN_DELTA = 0.5

def jerk_sequence(tcp_pos: np.ndarray, dt: float) -> np.ndarray:
    """Computes 3rd-order central finite differences jerk sequence."""
    N = len(tcp_pos)
    jerk = np.zeros_like(tcp_pos)
    if N < 5:
        return jerk
    for t in range(2, N - 2):
        jerk[t] = (tcp_pos[t+2] - 2*tcp_pos[t+1]
                   + 2*tcp_pos[t-1] - tcp_pos[t-2]) / (2.0 * dt**3)
    return jerk

def compute_sparc(tcp_positions: np.ndarray, dt: float = 0.01,
                  fc: float = 10.0, amp_th: float = 0.05) -> float:
    """Computes Spectral Arc Length (SPARC) smoothness metric on velocity profile."""
    if len(tcp_positions) < 4:
        return 0.0
    velocity = np.diff(tcp_positions, axis=0) / dt
    speed = np.linalg.norm(velocity, axis=1)

    N = len(speed)
    spectrum = np.abs(fft.rfft(speed)) / N
    freqs = fft.rfftfreq(N, d=dt)

    max_amp = np.max(spectrum)
    if max_amp < 1e-8:
        return 0.0
    spectrum_norm = spectrum / max_amp

    mask = (freqs <= fc) & (spectrum_norm >= amp_th)
    if not np.any(mask):
        return 0.0

    spec_filtered = spectrum_norm[mask]
    freq_filtered = freqs[mask]

    d_freq = np.diff(freq_filtered)
    d_amp = np.diff(spec_filtered)
    arc_len = -np.sum(np.sqrt(d_freq**2 + d_amp**2))
    return float(arc_len)

class MetricsCallback(BaseCallback):
    """Callback recording per-episode distance, SPARC, jerk, cross-track error, and total reward."""

    def __init__(self, dt: float = 0.01, verbose: int = 0):
        super().__init__(verbose)
        self.dt = dt
        self._tcp_positions: list = []
        self._joint_positions: list = []
        self._initial_tcp: np.ndarray | None = None
        self._target_tcp: np.ndarray | None = None
        
        self.ep_distances: list = []
        self.ep_sparc: list = []
        self.ep_jerk: list = []
        self.ep_cross_track: list = []
        self.ep_rewards: list = []
        self._current_ep_reward: float = 0.0

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]

        current_tcp = np.array(info["current_tcp"], dtype=np.float32)
        current_joints = np.array(info["current_joints"], dtype=np.float32)

        if self._initial_tcp is None:
            self._initial_tcp = current_tcp.copy()
            self._target_tcp = current_tcp.copy()
            self._tcp_positions = [current_tcp.copy()]
            self._joint_positions = [current_joints.copy()]
            self._current_ep_reward = 0.0
        else:
            self._tcp_positions.append(current_tcp.copy())
            self._joint_positions.append(current_joints.copy())

        self._current_ep_reward += float(self.locals["rewards"][0])

        done = self.locals["dones"][0]
        if done:
            positions = np.array(self._tcp_positions)
            T = len(positions)

            target = info.get("target_tcp", positions[-1])
            final_dist = float(np.linalg.norm(positions[-1] - target))

            joint_positions = np.array(self._joint_positions)
            sparc = compute_sparc(joint_positions, dt=self.dt)

            jerk_arr = jerk_sequence(joint_positions, self.dt)
            jerk_mags = np.linalg.norm(jerk_arr, axis=1)
            if T >= 5:
                valid_jerk = jerk_mags[2:T-2]
                mean_jerk = float(np.mean(valid_jerk))
            else:
                mean_jerk = 0.0

            line_vec = target - self._initial_tcp
            line_len = np.linalg.norm(line_vec)
            if line_len > 1e-5:
                cross_errors = [
                    np.linalg.norm(np.cross(P - self._initial_tcp, line_vec)) / line_len
                    for P in positions
                ]
                mean_cross_track = float(np.mean(cross_errors))
            else:
                mean_cross_track = 0.0

            self.ep_distances.append(final_dist)
            self.ep_sparc.append(sparc)
            self.ep_jerk.append(mean_jerk)
            self.ep_cross_track.append(mean_cross_track)
            self.ep_rewards.append(self._current_ep_reward)

            if self.verbose > 0:
                ep = len(self.ep_distances)
                print(f"  [Ep {ep:4d}] R={self._current_ep_reward:.1f} | dist={final_dist:.4f}m | SPARC={sparc:.3f} | "
                      f"jerk_mean={mean_jerk:.3f} | CTE={mean_cross_track:.4f}m")

            self._tcp_positions = []
            self._joint_positions = []
            self._initial_tcp = None
            self._target_tcp = None

        return True

    def save_plots(self, phase: str):
        """Generates and saves summary evaluation metrics plot after training."""
        if not self.ep_distances:
            return

        fig, axes = plt.subplots(3, 2, figsize=(14, 15))
        fig.suptitle(f"RL Training Metrics — Phase: {phase.upper()}", fontsize=14, fontweight="bold")

        episodes = np.arange(1, len(self.ep_distances) + 1)

        def smooth(y, w=20):
            if len(y) < w:
                return y
            return np.convolve(y, np.ones(w) / w, mode="valid")

        # Distance to Target
        ax = axes[0, 0]
        ax.plot(episodes, self.ep_distances, alpha=0.3, color="steelblue", linewidth=0.8)
        sm = smooth(self.ep_distances)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="steelblue", linewidth=2, label="Moving Avg (20 ep)")
        ax.axhline(0.02, color="green", linestyle="--", linewidth=1, label="Success Threshold (2cm)")
        ax.set_title("Distance to Target (Final)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Distance (m)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # SPARC Smoothness
        ax = axes[0, 1]
        ax.plot(episodes, self.ep_sparc, alpha=0.3, color="darkorange", linewidth=0.8)
        sm = smooth(self.ep_sparc)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="darkorange", linewidth=2, label="Moving Avg (20 ep)")
        ax.set_title("SPARC Smoothness\n(closer to 0 = smoother)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("SPARC")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Mean Jerk
        ax = axes[1, 0]
        ax.plot(episodes, self.ep_jerk, alpha=0.3, color="crimson", linewidth=0.8)
        sm = smooth(self.ep_jerk)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="crimson", linewidth=2, label="Moving Avg (20 ep)")
        ax.set_title("Mean Jerk — Raw Magnitude\n(lower = smoother)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Jerk Magnitude")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Cross-Track Error
        ax = axes[1, 1]
        ax.plot(episodes, self.ep_cross_track, alpha=0.3, color="mediumpurple", linewidth=0.8)
        sm = smooth(self.ep_cross_track)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="mediumpurple", linewidth=2, label="Moving Avg (20 ep)")
        ax.set_title("Mean Cross-Track Error\n(predictability, lower = linear path)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("CTE (m)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Episode Reward
        ax = axes[2, 0]
        ax.plot(episodes, self.ep_rewards, alpha=0.3, color="forestgreen", linewidth=0.8)
        sm = smooth(self.ep_rewards)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="forestgreen", linewidth=2, label="Moving Avg (20 ep)")
        ax.set_title("Total Episode Reward")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        axes[2, 1].axis("off")

        plt.tight_layout()
        plot_path = os.path.join(RESULTS_DIR, f"rl_metrics_{phase}.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"  Saved metrics plots to: {plot_path}")

def load_ga_weights(filepath):
    if os.path.exists(filepath):
        try:
            weights = np.loadtxt(filepath, skiprows=1)
            return weights
        except Exception as e:
            print(f"Error loading GA weights from {filepath}: {e}")
    return None

def main():
    parser = argparse.ArgumentParser(description="Train RL agent with Hybrid Reward")
    parser.add_argument("--phase", type=str, required=True, choices=["picking", "displacing", "placing"])
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    args = parser.parse_args()

    phase = args.phase
    total_steps = args.steps
    print(f"--- Training RL agent ({ALGORITHM}) for phase: {phase.upper()} ---")

    DIR_MODELS = os.path.join(RESULTS_DIR, "trained_models")
    DIR_CHECKPOINTS = os.path.join(RESULTS_DIR, "policy_checkpoints")
    DIR_PLOTS = os.path.join(RESULTS_DIR, "analysis_plots")
    DIR_ANIMATIONS = os.path.join(RESULTS_DIR, "simulation_animations")
    DIR_METRICS = os.path.join(RESULTS_DIR, "metrics_and_logs")
    DIR_TB = os.path.join(RESULTS_DIR, "tensorboard_logs")

    for d in [DIR_MODELS, DIR_CHECKPOINTS, DIR_PLOTS, DIR_ANIMATIONS, DIR_METRICS, DIR_TB]:
        os.makedirs(d, exist_ok=True)

    weights_path = os.path.join(DIR_METRICS, f"best_reward_weights_ga_{phase}.txt")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(RESULTS_DIR, f"best_reward_weights_ga_{phase}.txt")

    reward_weights = load_ga_weights(weights_path)

    if reward_weights is not None:
        print(f"Loaded GA weights: w_obj={reward_weights[0]:.4f}  w_smooth={reward_weights[1]:.4f}  "
              f"w_pred={reward_weights[2]:.4f}  w_irl={reward_weights[3]:.4f}")
    else:
        print("No GA weights found. Using default reward function weights.")

    def make_env():
        env = Ur5eRLEnv(model_path=MODEL_PATH, action_mode=ACTION_MODE, dt=0.01, reward_weights=reward_weights)
        if reward_weights is not None and len(reward_weights) >= 4 and reward_weights[3] > 0:
            w_irl = reward_weights[3]
            reward_net_path = os.path.join(DIR_MODELS, f"AIRL_{phase}_reward_net.pt")
            if not os.path.exists(reward_net_path):
                reward_net_path = os.path.join(RESULTS_DIR, f"AIRL_{phase}_reward_net.pt")
            
            irl_stats_path = os.path.join(DIR_METRICS, f"irl_stats_{phase}.json")
            if not os.path.exists(irl_stats_path):
                irl_stats_path = os.path.join(RESULTS_DIR, f"irl_stats_{phase}.json")

            if os.path.exists(reward_net_path):
                try:
                    reward_net = torch.load(reward_net_path, weights_only=False, map_location=torch.device('cpu'))
                    env = HybridRewardWrapper(env, reward_net, w_irl=w_irl, irl_stats_path=irl_stats_path)
                    print(f"  Activated Hybrid IRL Wrapper (w_irl={w_irl:.4f})")
                except Exception as e:
                    print(f"  Could not load IRL reward network: {e}")
        return env

    venv = DummyVecEnv([make_env])
    eval_env = DummyVecEnv([make_env])

    metrics_cb = MetricsCallback(dt=0.01, verbose=0)
    stop_cb = StopTrainingOnNoModelImprovement(max_no_improvement_evals=PATIENCE, min_evals=5, verbose=1)
    
    best_model_dir = os.path.join(DIR_CHECKPOINTS, f"best_{phase}")
    os.makedirs(best_model_dir, exist_ok=True)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=os.path.join(DIR_TB, f"tb_logs_RL_{phase}"),
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
        render=False,
        callback_after_eval=stop_cb,
        verbose=1
    )

    tb_log = os.path.join(DIR_TB, f"tb_logs_RL_{phase}")
    if ALGORITHM == "PPO":
        model = PPO("MlpPolicy", venv, verbose=0, tensorboard_log=tb_log, n_steps=2048, batch_size=64, n_epochs=10)
    elif ALGORITHM == "SAC":
        model = SAC("MlpPolicy", venv, verbose=0, tensorboard_log=tb_log)
    else:
        raise ValueError("Unknown algorithm specified.")

    print(f"Training {ALGORITHM} for up to {total_steps} steps...")
    model.learn(total_timesteps=total_steps, callback=[metrics_cb, eval_cb], tb_log_name=f"{ALGORITHM}_{phase}")

    policy_path = os.path.join(DIR_MODELS, f"{ALGORITHM}_{phase}_{ACTION_MODE}_agent")
    model.save(policy_path)
    print(f"Final policy saved to: {policy_path}.zip")
    print(f"Best model saved to: {best_model_dir}/best_model.zip")

    metrics_cb.save_plots(phase)
    print("\n=== RL Agent Training Completed ===")

if __name__ == "__main__":
    main()

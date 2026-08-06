#!/usr/bin/env python3
"""
ac_gan_irl_pipeline.py
======================
Executes the multi-stage AC-GAN / AIRL imitation learning pipeline
for specified functional task phases (picking, displacing, placing).
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch

from stable_baselines3 import DDPG, PPO
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv

try:
    from imitation.algorithms.adversarial.gail import GAIL
    from imitation.algorithms.adversarial.airl import AIRL
    from imitation.rewards.reward_nets import BasicRewardNet
    from imitation.util.networks import RunningNorm
    from imitation.data import rollout
except ImportError:
    print("Error: 'imitation' package is required. Install via `pip install imitation`.")
    exit(1)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, SRC_DIR)
for sub in ["environment", "dataset", "training"]:
    sys.path.insert(0, os.path.join(SRC_DIR, sub))

from ur5e_rl_env import Ur5eRLEnv
from trajectory_dataset import load_expert_trajectories

# Directory and Environment Configurations
MODEL_PATH = os.path.abspath(os.path.join(SRC_DIR, "environment", "environment_definition", "right_ur5e_gripper_2fg7.xml"))
ACTION_MODE = "velocity"
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
RESULTS_DIR = os.environ.get("UR_RL_RESULTS_DIR", os.path.join(BASE_DIR, "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)

class ImitationCallback:
    """Callback for tracking mean episodic reward during adversarial imitation training."""
    def __init__(self, learner):
        self.learner = learner
        self.rewards = []

    def __call__(self, round_num: int):
        if hasattr(self.learner, 'ep_info_buffer') and len(self.learner.ep_info_buffer) > 0:
            mean_reward = np.mean([ep_info["r"] for ep_info in self.learner.ep_info_buffer])
            self.rewards.append(mean_reward)
        else:
            self.rewards.append(self.rewards[-1] if self.rewards else 0.0)

def plot_pipeline_results(phase, acgan_rewards, irl_rewards):
    """Plots and saves mean episode reward curves for AC-GAN and AIRL training stages."""
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(f"AC-GAN-IRL Pipeline Progress — Phase: {phase.upper()}", fontsize=14, fontweight='bold')

    def smooth(y, w=20):
        return np.convolve(y, np.ones(w)/w, mode='valid') if len(y) > w else y

    # Subplot 1: AC-GAN Stage
    axes[0].plot(acgan_rewards, color='#4FC3F7', alpha=0.4)
    if len(acgan_rewards) > 20:
        axes[0].plot(np.arange(len(smooth(acgan_rewards))) + 20, smooth(acgan_rewards), color='#4FC3F7', linewidth=2)
    axes[0].set_title("Phase 1: AC-GAN Generator (DDPG) - Reward")
    axes[0].set_xlabel("Training Rounds")
    axes[0].set_ylabel("Mean Episode Reward")
    axes[0].grid(alpha=0.2)

    # Subplot 2: AIRL Stage
    axes[1].plot(irl_rewards, color='#FFD54F', alpha=0.4)
    if len(irl_rewards) > 20:
        axes[1].plot(np.arange(len(smooth(irl_rewards))) + 20, smooth(irl_rewards), color='#FFD54F', linewidth=2)
    axes[1].set_title("Phase 3: AIRL Refinement - Reward")
    axes[1].set_xlabel("Training Rounds")
    axes[1].set_ylabel("Mean Episode Reward")
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f"training_pipeline_{phase}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ Pipeline reward plot saved to: {path}")

def make_env():
    return Ur5eRLEnv(model_path=MODEL_PATH, action_mode=ACTION_MODE, dt=0.01)

def main():
    parser = argparse.ArgumentParser(description="Train AC-GAN-IRL Pipeline")
    parser.add_argument("--phase", type=str, required=True, choices=['picking', 'displacing', 'placing'])
    args = parser.parse_args()
    
    phase = args.phase
    print(f"--- Running AC-GAN-IRL pipeline for phase: {phase.upper()} ---")
    
    rng = np.random.default_rng(42)

    # 0. Load expert trajectories
    base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/expert_trajectories_dataset/"))
    csv_pattern = os.path.join(base_dir, "**", f"{phase}_*.csv")
    real_trajectories = load_expert_trajectories(csv_pattern)
    
    if not real_trajectories:
        print(f"No expert trajectories found matching pattern: {csv_pattern}")
        return
    print(f"[{phase.upper()}] Loaded {len(real_trajectories)} real expert trajectories.")

    venv = DummyVecEnv([make_env])

    # 1. PHASE 1: AC-GAN (DDPG Generator Training)
    print("\n=== PHASE 1: Training DDPG Generator (AC-GAN) ===")
    n_actions = venv.action_space.shape[-1]
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
    
    learner_ddpg = DDPG("MlpPolicy", venv, action_noise=action_noise, batch_size=64, learning_rate=3e-4)
    ac_gan_reward_net = BasicRewardNet(venv.observation_space, venv.action_space, normalize_input_layer=RunningNorm, use_state=True, use_action=False)

    ac_gan_trainer = GAIL(
        demonstrations=real_trajectories,
        demo_batch_size=1024,
        gen_replay_buffer_capacity=2048,
        n_disc_updates_per_round=4,
        venv=venv,
        gen_algo=learner_ddpg,
        reward_net=ac_gan_reward_net,
        allow_variable_horizon=True
    )
    
    acgan_cb = ImitationCallback(learner_ddpg)
    
    AC_GAN_TRAIN_STEPS = 50
    ac_gan_trainer.train(AC_GAN_TRAIN_STEPS, callback=acgan_cb)

    # 2. PHASE 2: Synthetic Dataset Augmentation
    print("\n=== PHASE 2: Sampling Synthetic Demonstrations ===")
    virtual_trajectories = rollout.generate_trajectories(
        policy=learner_ddpg,
        venv=venv,
        sample_until=rollout.make_sample_until(min_timesteps=10000, min_episodes=len(real_trajectories)),
        rng=rng
    )
    
    print(f"Generated {len(virtual_trajectories)} synthetic trajectories.")
    mixed_trajectories = real_trajectories + virtual_trajectories
    print(f"Augmented dataset ready. Total trajectories: {len(mixed_trajectories)}")

    # 3. PHASE 3: Probabilistic Inverse Reinforcement Learning (AIRL)
    print("\n=== PHASE 3: Learning Reward Function (AIRL) ===")
    learner_irl = PPO("MlpPolicy", venv, batch_size=64, learning_rate=3e-4, n_epochs=10)
    final_reward_net = BasicRewardNet(venv.observation_space, venv.action_space, normalize_input_layer=RunningNorm, use_state=True, use_action=False)

    irl_trainer = AIRL(
        demonstrations=mixed_trajectories,
        demo_batch_size=1024,
        gen_replay_buffer_capacity=2048,
        n_disc_updates_per_round=4,
        venv=venv,
        gen_algo=learner_irl,
        reward_net=final_reward_net,
        allow_variable_horizon=True
    )

    irl_cb = ImitationCallback(learner_irl)

    IRL_TRAIN_STEPS = 500_000
    irl_trainer.train(IRL_TRAIN_STEPS, callback=irl_cb)

    # 4. Save results
    plot_pipeline_results(phase, acgan_cb.rewards, irl_cb.rewards)
    reward_net_path = os.path.join(RESULTS_DIR, f"AIRL_{phase}_reward_net.pt")
    torch.save(final_reward_net, reward_net_path)
    print(f"\n[SUCCESS] Saved AC-GAN-IRL reward network to: {reward_net_path}")

if __name__ == "__main__":
    main()

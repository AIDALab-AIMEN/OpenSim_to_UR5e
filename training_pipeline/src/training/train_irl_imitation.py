#!/usr/bin/env python3
"""
train_irl_imitation.py
======================
Trains AIRL reward networks and policy generators using adversarial state-only imitation.
Includes train/validation dataset splitting and metric logging.
"""

import os
import sys
import numpy as np
import argparse
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.ppo import MlpPolicy
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
import json
import subprocess

try:
    from imitation.algorithms.adversarial.airl import AIRL
    from imitation.rewards.reward_nets import BasicRewardNet
    from imitation.util.networks import RunningNorm
    from imitation.algorithms import bc
    import imitation.util.logger as im_logger
except ImportError:
    print("Error: 'imitation' package is required. Install via `pip install imitation`.")
    exit(1)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))
sys.path.insert(0, SRC_DIR)
for sub in ["environment", "dataset", "training"]:
    sys.path.insert(0, os.path.join(SRC_DIR, sub))

from ur5e_rl_env import Ur5eRLEnv
from trajectory_dataset import load_expert_trajectories, split_trajectories

MODEL_PATH = os.path.abspath(os.path.join(SRC_DIR, "environment", "environment_definition", "right_ur5e_gripper_2fg7.xml"))
ACTION_MODE = "velocity"
METHOD = "AIRL"
TRAIN_STEPS = 1000000

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.environ.get("UR_RL_RESULTS_DIR", os.path.join(BASE_DIR, "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)

class RandomTargetWrapper(gym.Wrapper):
    """Wrapper that samples random expert initial and target conditions for each reset."""
    def __init__(self, env, expert_initials):
        super().__init__(env)
        self.expert_initials = expert_initials

    def reset(self, *, seed=None, options=None):
        if options is None:
            options = {}
        idx = np.random.randint(len(self.expert_initials))
        options.update(self.expert_initials[idx])
        return super().reset(seed=seed, options=options)

def make_env(expert_initials):
    def _init():
        env = Ur5eRLEnv(model_path=MODEL_PATH, action_mode=ACTION_MODE, dt=0.01, terminate_on_collision=False)
        return RandomTargetWrapper(env, expert_initials)
    return _init

def extract_initials(trajectories):
    expert_initials = []
    for traj in trajectories:
        obs_0 = traj["obs"][0] if isinstance(traj, dict) else traj.obs[0]
        expert_initials.append({
            "initial_qpos": obs_0[:6],
            "initial_tcp": obs_0[6:9],
            "target_tcp": obs_0[9:12]
        })
    return expert_initials

def main():
    parser = argparse.ArgumentParser(description="Train AIRL reward network using State-Only imitation with Train/Val Split")
    parser.add_argument("--phase", type=str, required=True, choices=['picking', 'displacing', 'placing'])
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    phase = args.phase
    print(f"--- Training {METHOD} for phase: {phase.upper()} (Action Mode = {ACTION_MODE}) ---")
    print(f"--- Dataset Split: Train Ratio = {args.train_ratio}, Seed = {args.seed} ---")
    
    DIR_MODELS = os.path.join(RESULTS_DIR, "trained_models")
    DIR_CHECKPOINTS = os.path.join(RESULTS_DIR, "policy_checkpoints")
    DIR_PLOTS = os.path.join(RESULTS_DIR, "analysis_plots")
    DIR_ANIMATIONS = os.path.join(RESULTS_DIR, "simulation_animations")
    DIR_METRICS = os.path.join(RESULTS_DIR, "metrics_and_logs")
    DIR_TB = os.path.join(RESULTS_DIR, "tensorboard_logs")

    for d in [DIR_MODELS, DIR_CHECKPOINTS, DIR_PLOTS, DIR_ANIMATIONS, DIR_METRICS, DIR_TB]:
        os.makedirs(d, exist_ok=True)

    base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/expert_trajectories_dataset/"))
    csv_pattern = os.path.join(base_dir, "**", f"{phase}_*.csv")
    
    trajectories = load_expert_trajectories(csv_pattern)
    if not trajectories:
        print(f"No expert trajectories found for phase {phase}.")
        return
        
    train_trajs, val_trajs, train_idx, val_idx = split_trajectories(trajectories, train_ratio=args.train_ratio, seed=args.seed)
    print(f"Total Demonstrations: {len(trajectories)} -> Train: {len(train_trajs)}, Val: {len(val_trajs)}")
    
    split_info = {
        "phase": phase,
        "total_trajectories": len(trajectories),
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "train_indices": train_idx,
        "val_indices": val_idx
    }
    split_file = os.path.join(DIR_METRICS, f"dataset_split_info_{phase}.json")
    with open(split_file, "w") as f:
        json.dump(split_info, f, indent=4)
    print(f"Dataset split info saved to {split_file}")
    
    train_initials = extract_initials(train_trajs)
    val_initials = extract_initials(val_trajs) if val_trajs else train_initials

    venv = DummyVecEnv([make_env(train_initials)])
    val_venv = DummyVecEnv([make_env(val_initials)])

    learner = PPO(
        env=venv,
        policy=MlpPolicy,
        batch_size=64,
        ent_coef=0.01,
        learning_rate=3e-4,
        n_epochs=10,
        tensorboard_log=os.path.join(DIR_TB, f"tb_logs_IRL_{phase}")
    )

    print("--- Starting Behavioral Cloning (BC) pre-training on TRAIN split ---")
    rng = np.random.default_rng(args.seed)
    bc_trainer = bc.BC(
        observation_space=venv.observation_space,
        action_space=venv.action_space,
        demonstrations=train_trajs,
        rng=rng,
        policy=learner.policy,
    )
    bc_trainer.train(n_epochs=20)
    bc_policy_path = os.path.join(DIR_MODELS, f"BC_{phase}_{ACTION_MODE}_policy")
    learner.save(bc_policy_path)
    print(f"--- BC pre-training completed and saved to {bc_policy_path}.zip ---")

    with torch.no_grad():
        if hasattr(learner.policy, 'log_std'):
            learner.policy.log_std.fill_(-1.0)
            print("--- Restored exploration (std) to ~0.36 for AIRL ---")

    reward_net = BasicRewardNet(
        venv.observation_space, 
        venv.action_space, 
        normalize_input_layer=RunningNorm,
        use_state=True,
        use_action=False,
        use_next_state=False,
        use_done=False
    )

    log_dir = os.path.join(DIR_TB, f"tb_logs_IRL_{phase}")
    custom_logger = im_logger.configure(
        folder=log_dir, 
        format_strs=["stdout", "tensorboard", "csv"]
    )

    irl_trainer = AIRL(
        demonstrations=train_trajs,
        demo_batch_size=min(1024, sum(len(t.obs) for t in train_trajs)),
        gen_replay_buffer_capacity=2048,
        n_disc_updates_per_round=1,
        venv=venv,
        gen_algo=learner,
        reward_net=reward_net,
        allow_variable_horizon=True,
        custom_logger=custom_logger
    )

    print("Evaluating pre-training agent performance:")
    train_reward_pre, train_std_pre = evaluate_policy(learner, venv, n_eval_episodes=min(5, len(train_initials)))
    val_reward_pre, val_std_pre = evaluate_policy(learner, val_venv, n_eval_episodes=min(5, len(val_initials)))
    print(f"  -> Train (In-Sample): {train_reward_pre:.2f} +/- {train_std_pre:.2f}")
    print(f"  -> Val (Out-Of-Sample): {val_reward_pre:.2f} +/- {val_std_pre:.2f}")

    print(f"Training {METHOD} for {TRAIN_STEPS} steps...")
    
    def irl_callback(round_num: int):
        plot_now = False
        if round_num > 0:
            if round_num <= 50 and round_num % 5 == 0:
                plot_now = True
            elif round_num > 50 and round_num % 20 == 0:
                plot_now = True

        if plot_now:
            temp_reward_path = os.path.join(DIR_MODELS, f"AIRL_{phase}_reward_net.pt")
            torch.save(reward_net, temp_reward_path)
            
            temp_policy_path = os.path.join(DIR_CHECKPOINTS, f"AIRL_{phase}_policy_round_{round_num:03d}")
            learner.save(temp_policy_path)
            
            plot_script = os.path.join(REPO_ROOT, "visualization_scripts", "policy_evaluation", "plot_airl_reward_learning.py")
            try:
                subprocess.Popen([sys.executable, plot_script, "--results_dir", RESULTS_DIR, "--phase", phase, "--round", str(round_num)])
            except Exception as e:
                print(f"  -> [Callback] Plot execution error: {e}")
                
            sim_script = os.path.join(REPO_ROOT, "visualization_scripts", "policy_evaluation", "run_policy_rollout.py")
            gif_path = os.path.join(DIR_ANIMATIONS, f"airl_{phase}_sim_round_{round_num:03d}.gif")
            try:
                subprocess.Popen([sys.executable, sim_script, "--policy", temp_policy_path, "--phase", phase, "--episodes", "1", "--save_gif", gif_path])
            except Exception as e:
                print(f"  -> [Callback] Simulation GIF error: {e}")

    irl_trainer.train(TRAIN_STEPS, callback=irl_callback)

    print("Evaluating post-training agent performance:")
    mean_reward_train, std_reward_train = evaluate_policy(learner, venv, n_eval_episodes=min(5, len(train_initials)))
    mean_reward_val, std_reward_val = evaluate_policy(learner, val_venv, n_eval_episodes=min(5, len(val_initials)))
    print(f"  -> Train (In-Sample): {mean_reward_train:.2f} +/- {std_reward_train:.2f}")
    print(f"  -> Val (Out-Of-Sample): {mean_reward_val:.2f} +/- {std_reward_val:.2f}")

    policy_path = os.path.join(DIR_MODELS, f"{METHOD}_{phase}_{ACTION_MODE}_policy")
    reward_net_path = os.path.join(DIR_MODELS, f"AIRL_{phase}_reward_net.pt")
    
    learner.save(policy_path)
    torch.save(reward_net, reward_net_path)
    print(f"RL policy saved to {policy_path}.zip")
    print(f"Reward network saved to {reward_net_path}")

    print("\nGenerating analysis plots...")
    plot_script = os.path.join(REPO_ROOT, "visualization_scripts", "policy_evaluation", "plot_airl_reward_learning.py")
    try:
        subprocess.run([sys.executable, plot_script, "--results_dir", RESULTS_DIR, "--phase", phase], check=True)
    except Exception as e:
        print(f"Error running analysis plots: {e}")

    print("\nGenerating training GIF...")
    gif_script = os.path.join(REPO_ROOT, "visualization_scripts", "policy_evaluation", "convert_policy_gifs_to_stroboscopic.py")
    try:
        subprocess.run([sys.executable, gif_script, "--results_dir", RESULTS_DIR, "--phase", phase], check=True)
    except Exception as e:
        print(f"Error generating training GIF: {e}")

    csv_path = os.path.join(log_dir, "progress.csv")
    metrics_path = os.path.join(DIR_METRICS, "training_metrics.txt")
    
    if os.path.exists(csv_path):
        import pandas as pd
        try:
            df = pd.read_csv(csv_path)
            last_row = df.iloc[-1]
            
            with open(metrics_path, "w") as f:
                f.write(f"=== Final AIRL Training Metrics ({phase.upper()}) ===\n")
                f.write(f"Mean Reward Post-Train (In-Sample): {mean_reward_train:.2f} +/- {std_reward_train:.2f}\n")
                f.write(f"Mean Reward Post-Train (Out-Of-Sample): {mean_reward_val:.2f} +/- {std_reward_val:.2f}\n")
                f.write("\n--- Discriminator Metrics ---\n")
                if "disc/disc_acc" in last_row: f.write(f"Overall Accuracy (disc_acc): {last_row['disc/disc_acc']:.3f}\n")
                if "disc/disc_acc_expert" in last_row: f.write(f"Expert Accuracy (disc_acc_expert): {last_row['disc/disc_acc_expert']:.3f}\n")
                if "disc/disc_acc_gen" in last_row: f.write(f"Generator Accuracy (disc_acc_gen): {last_row['disc/disc_acc_gen']:.3f}\n")
                if "disc/disc_loss" in last_row: f.write(f"Discriminator Loss (disc_loss): {last_row['disc/disc_loss']:.3f}\n")
                
                f.write("\n--- Generator (PPO) Metrics ---\n")
                if "gen/train/explained_variance" in last_row: f.write(f"Explained Variance: {last_row['gen/train/explained_variance']:.3f}\n")
                if "gen/train/approx_kl" in last_row: f.write(f"Approx KL Divergence: {last_row['gen/train/approx_kl']:.5f}\n")
                if "gen/train/entropy_loss" in last_row: f.write(f"Entropy Loss: {last_row['gen/train/entropy_loss']:.3f}\n")
                
            print(f"✓ Metrics saved to {metrics_path}")
        except Exception as e:
            print(f"Could not write metrics text file: {e}")

if __name__ == "__main__":
    main()

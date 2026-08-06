#!/usr/bin/env python3
"""
run_policy_rollout.py
=====================
Simulates trained RL/IRL policies in MuJoCo.
By default (headless), generates and saves simulation rollout GIFs for all policy checkpoints 
in the most recent training run (saved to simulation_animations/).
Pass `--mujoco-visual` (or `--visual`) to view interactive simulation rollouts live in a GUI window.
"""

import argparse
import glob
import os
import sys
import time
from PIL import Image
from stable_baselines3 import PPO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
UR_RL_SRC  = os.path.join(REPO_ROOT, "training_pipeline", "src")
DEFAULT_RESULTS_BASE = os.path.join(REPO_ROOT, "training_pipeline", "results")

sys.path.insert(0, UR_RL_SRC)
for sub in ["environment", "dataset", "training"]:
    sys.path.insert(0, os.path.join(UR_RL_SRC, sub))

from ur5e_rl_env import Ur5eRLEnv
from train_irl_imitation import RandomTargetWrapper
from trajectory_dataset import load_expert_trajectories

def get_results_folders(base_dir=DEFAULT_RESULTS_BASE):
    if not os.path.exists(base_dir):
        return []
    entries = [os.path.join(base_dir, d) for d in os.listdir(base_dir)]
    folders = [d for d in entries if os.path.isdir(d)]
    folders.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return folders

def find_all_policies_in_folder(folder_path, phase=None):
    """Finds all policy .zip models in policy_checkpoints and trained_models."""
    zips = []
    for sub in ["policy_checkpoints", "trained_models"]:
        dir_path = os.path.join(folder_path, sub)
        if os.path.exists(dir_path):
            for f in sorted(os.listdir(dir_path)):
                if f.endswith(".zip"):
                    if phase and phase.lower() not in f.lower():
                        continue
                    zips.append(os.path.join(dir_path, f))
    return zips

def run_single_rollout(policy_path, phase="displacing", episodes=1, save_gif=None, use_viewer=False):
    """Simulates a policy rollout and renders live GUI or saves a GIF animation."""
    print(f"\n--- Simulating Policy: {os.path.basename(policy_path)} ---")
    
    base_dir = os.path.join(REPO_ROOT, "data", "expert_trajectories_dataset")
    csv_pattern = os.path.join(base_dir, "**", f"{phase}_*.csv")
    trajectories = load_expert_trajectories(csv_pattern)
    
    expert_initials = []
    if trajectories:
        for traj in trajectories:
            obs_0 = traj["obs"][0] if isinstance(traj, dict) else traj.obs[0]
            expert_initials.append({
                "initial_qpos": obs_0[:6],
                "initial_tcp": obs_0[6:9],
                "target_tcp": obs_0[9:12]
            })
            
    model_path = os.path.join(UR_RL_SRC, "environment", "environment_definition", "right_ur5e_gripper_2fg7.xml")
    
    env = Ur5eRLEnv(model_path=model_path, action_mode="velocity", dt=0.01, render=use_viewer, terminate_on_collision=False)
    if expert_initials:
        env = RandomTargetWrapper(env, expert_initials)

    try:
        model = PPO.load(policy_path)
    except Exception as e:
        print(f"Failed to load policy model {policy_path}: {e}")
        env.close()
        return

    renderer = None
    if not use_viewer:
        import mujoco
        try:
            renderer = mujoco.Renderer(env.unwrapped.model, height=480, width=640)
        except Exception as e:
            print(f"Warning: Could not initialize offline renderer: {e}")

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        step = 0
        total_reward = 0
        frames = []
        
        if not use_viewer and renderer is not None:
            renderer.update_scene(env.unwrapped.data)
            frame = renderer.render()
            frames.append(Image.fromarray(frame))
        elif use_viewer and env.unwrapped.mj.viewer is not None:
            env.unwrapped.mj.viewer.sync()

        while not (done or truncated):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            
            if not use_viewer and renderer is not None:
                if step % 4 == 0 or (done or truncated):
                    renderer.update_scene(env.unwrapped.data)
                    frame = renderer.render()
                    frames.append(Image.fromarray(frame))
            elif use_viewer:
                if env.unwrapped.mj.viewer is not None:
                    env.unwrapped.mj.viewer.sync()
                time.sleep(0.01)

        print(f"  Episode {ep+1}/{episodes} completed -> Steps: {step}, Reward: {total_reward:.2f}")

        if not use_viewer and save_gif and frames:
            os.makedirs(os.path.dirname(save_gif), exist_ok=True)
            try:
                frames[0].save(save_gif, save_all=True, append_images=frames[1:], duration=40, loop=0)
                print(f"  ✓ Simulation GIF saved to: {save_gif}")
                
                # Automatically generate corresponding stroboscopic image from the recorded GIF
                try:
                    from core.convert_policy_gifs_to_stroboscopic import process_gif
                    process_gif(save_gif)
                except Exception as e_strobe:
                    print(f"  ⚠️ Error generating stroboscopic image for {save_gif}: {e_strobe}")
            except Exception as e:
                print(f"  ⚠️ Error saving GIF {save_gif}: {e}")

    env.close()
    if renderer is not None:
        try:
            renderer.close()
        except Exception:
            pass

def main():
    parser = argparse.ArgumentParser(description="Simulate RL/IRL Policy Rollout in MuJoCo")
    parser.add_argument("--policy", type=str, default=None, help="Path to specific policy model .zip file")
    parser.add_argument("--phase", type=str, default="displacing", choices=['picking', 'displacing', 'placing'])
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes per rollout (default: 1)")
    parser.add_argument("--save_gif", "--save-gif", dest="save_gif", type=str, default=None, help="Specific path to save simulation rollout GIF")
    parser.add_argument("--mujoco-visual", "--visual", "--viewer", dest="mujoco_visual", action="store_true", help="Launch interactive live MuJoCo GUI viewer")
    parser.add_argument("--results-dir", "--results_dir", dest="results_dir", default=DEFAULT_RESULTS_BASE, help="Base path to training results directory")
    parser.add_argument("--all", action="store_true", help="Process ALL training result folders instead of just the most recent")
    args = parser.parse_args()

    use_viewer = args.mujoco_visual

    if args.policy:
        target_gif = args.save_gif
        if not use_viewer and not target_gif:
            policy_dir = os.path.dirname(args.policy)
            parent_dir = os.path.dirname(policy_dir)
            anim_dir = os.path.join(parent_dir, "simulation_animations")
            base_name = os.path.basename(args.policy).replace(".zip", "").lower()
            if "policy_round_" in base_name:
                base_name = base_name.replace("policy_round_", "sim_round_")
            elif not base_name.endswith("_sim") and not "sim_round_" in base_name:
                base_name = f"{base_name}_sim"
            target_gif = os.path.join(anim_dir, f"{base_name}.gif")

        run_single_rollout(
            policy_path=args.policy,
            phase=args.phase,
            episodes=args.episodes,
            save_gif=target_gif,
            use_viewer=use_viewer
        )
    else:
        folders = get_results_folders(args.results_dir)
        if not folders:
            print(f"Error: No results folders found in {args.results_dir}")
            sys.exit(1)

        selected_folders = folders if args.all else [folders[0]]

        for fdir in selected_folders:
            print(f"\nProcessing results folder: {os.path.basename(fdir)}")
            policies = find_all_policies_in_folder(fdir, phase=args.phase)
            if not policies:
                print(f"No policy .zip files found in {fdir}")
                continue

            anim_dir = os.path.join(fdir, "simulation_animations")
            os.makedirs(anim_dir, exist_ok=True)

            for pol in policies:
                base_name = os.path.basename(pol).replace(".zip", "")
                
                out_name = base_name.lower()
                if "policy_round_" in out_name:
                    out_name = out_name.replace("policy_round_", "sim_round_")
                elif not out_name.endswith("_sim"):
                    out_name = f"{out_name}_sim"

                out_gif = os.path.join(anim_dir, f"{out_name}.gif")

                run_single_rollout(
                    policy_path=pol,
                    phase=args.phase,
                    episodes=args.episodes,
                    save_gif=out_gif,
                    use_viewer=use_viewer
                )

if __name__ == "__main__":
    main()

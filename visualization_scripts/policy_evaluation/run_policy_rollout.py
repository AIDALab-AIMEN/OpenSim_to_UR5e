#!/usr/bin/env python3
"""
run_policy_rollout.py
=====================
Simulates trained RL/IRL policies in the MuJoCo simulation environment.
"""

import argparse
import glob
import os
import sys
import time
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

def auto_find_policy(phase="displacing"):
    """Automatically locates the most recent model .zip file in training_pipeline/results/."""
    folders = get_results_folders()
    for fdir in folders:
        pattern = os.path.join(fdir, "**", f"*{phase}*.zip")
        zips = sorted(glob.glob(pattern, recursive=True), key=os.path.getmtime, reverse=True)
        if zips:
            return zips[0]
        zips_all = sorted(glob.glob(os.path.join(fdir, "**", "*.zip"), recursive=True), key=os.path.getmtime, reverse=True)
        if zips_all:
            return zips_all[0]
            
    zips_base = sorted(glob.glob(os.path.join(DEFAULT_RESULTS_BASE, "**", "*.zip"), recursive=True), key=os.path.getmtime, reverse=True)
    if zips_base:
        return zips_base[0]
    return None

def main():
    parser = argparse.ArgumentParser(description="Simulate RL/IRL Policy Rollout in MuJoCo")
    parser.add_argument("--policy", type=str, default=None, help="Path to policy model .zip file. If omitted, finds the latest policy automatically.")
    parser.add_argument("--phase", type=str, default="displacing", choices=['picking', 'displacing', 'placing'])
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to simulate (default: 5)")
    parser.add_argument("--save_gif", type=str, default=None, help="Path to save simulation rollout GIF (e.g., output.gif)")
    args = parser.parse_args()

    policy_path = args.policy
    if policy_path is None:
        policy_path = auto_find_policy(args.phase)
        if policy_path is None:
            print("Error: No --policy specified and no model .zip found in training_pipeline/results/")
            sys.exit(1)
        print(f"Automatically selected policy: {policy_path}")

    print(f"Loading policy model: {policy_path}")
    
    base_dir = os.path.join(REPO_ROOT, "data", "expert_trajectories_dataset")
    csv_pattern = os.path.join(base_dir, "**", f"{args.phase}_*.csv")
    
    trajectories = load_expert_trajectories(csv_pattern)
    
    expert_initials = []
    if trajectories:
        for traj in trajectories:
            if isinstance(traj, dict):
                obs_0 = traj["obs"][0]
            else:
                obs_0 = traj.obs[0]
            expert_initials.append({
                "initial_qpos": obs_0[:6],
                "initial_tcp": obs_0[6:9],
                "target_tcp": obs_0[9:12]
            })
    
    model_path = os.path.join(UR_RL_SRC, "environment", "environment_definition", "right_ur5e_gripper_2fg7.xml")
    
    use_viewer = not bool(args.save_gif)
    env = Ur5eRLEnv(model_path=model_path, action_mode="velocity", dt=0.01, render=use_viewer, terminate_on_collision=False)
    if expert_initials:
        env = RandomTargetWrapper(env, expert_initials)

    try:
        model = PPO.load(policy_path)
    except Exception as e:
        print(f"Failed to load policy model {policy_path}: {e}")
        return

    renderer = None
    if args.save_gif:
        import mujoco
        try:
            renderer = mujoco.Renderer(env.unwrapped.model, height=480, width=640)
            print("Offline renderer initialized.")
        except Exception as e:
            print(f"Warning: Could not initialize offline renderer: {e}")

    print("\n--- Simulation Started ---")
    if use_viewer:
        print("Close the MuJoCo viewer window or press Ctrl+C to terminate.")
    
    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        step = 0
        total_reward = 0
        frames = []
        
        if args.save_gif and renderer is not None:
            renderer.update_scene(env.unwrapped.data)
            frame = renderer.render()
            from PIL import Image
            frames.append(Image.fromarray(frame))
        elif use_viewer and env.unwrapped.mj.viewer is not None:
            env.unwrapped.mj.viewer.sync()
        
        while not (done or truncated):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            
            if args.save_gif and renderer is not None:
                if step % 4 == 0 or (done or truncated):
                    renderer.update_scene(env.unwrapped.data)
                    frame = renderer.render()
                    frames.append(Image.fromarray(frame))
            elif use_viewer:
                if env.unwrapped.mj.viewer is not None:
                    env.unwrapped.mj.viewer.sync()
                time.sleep(0.01)

        print(f"Episode {ep+1} completed -> Steps: {step}, Total Reward (raw): {total_reward:.2f}")

        if args.save_gif and frames:
            print(f"Saving GIF with {len(frames)} frames to {args.save_gif}...")
            try:
                frames[0].save(args.save_gif, save_all=True, append_images=frames[1:], duration=40, loop=0)
                print(f"✓ GIF saved successfully to {args.save_gif}")
            except PermissionError:
                fallback_gif = os.path.abspath(os.path.basename(args.save_gif))
                print(f"⚠️ Permission error on '{args.save_gif}'. Saving to current directory: {fallback_gif}")
                frames[0].save(fallback_gif, save_all=True, append_images=frames[1:], duration=40, loop=0)
                print(f"✓ GIF saved successfully to {fallback_gif}")
            break

    env.close()
    if renderer is not None:
        renderer.close()

if __name__ == "__main__":
    main()

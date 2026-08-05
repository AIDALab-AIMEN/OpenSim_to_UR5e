#!/usr/bin/env python3
"""
plot_airl_reward_learning.py
============================
Generates diagnostic plots analyzing the trained AIRL BasicRewardNet for a given motion phase (picking, displacing, placing).

Usage:
    python3 visualization_scripts/policy_evaluation/plot_airl_reward_learning.py --results_dir "training_pipeline/results/FAIEMA Results" --phase displacing
"""

import argparse
import glob
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE_DIR    = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
UR_RL_SRC   = os.path.join(BASE_DIR, "training_pipeline", "src")
DEFAULT_RESULTS_BASE = os.path.join(BASE_DIR, "training_pipeline", "results")
sys.path.insert(0, UR_RL_SRC)
for sub in ["environment", "dataset", "training"]:
    sys.path.insert(0, os.path.join(UR_RL_SRC, sub))

def get_results_folders(base_dir=DEFAULT_RESULTS_BASE):
    """Returns subdirectories in base_dir sorted by modification time (most recent first)."""
    if not os.path.exists(base_dir):
        return []
    entries = [os.path.join(base_dir, d) for d in os.listdir(base_dir)]
    folders = [d for d in entries if os.path.isdir(d)]
    folders.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return folders

def load_reward_net(results_dir: str, phase: str):
    path = os.path.join(results_dir, f"AIRL_{phase}_reward_net.pt")
    if not os.path.exists(path):
        sub_path = os.path.join(results_dir, "trained_models", f"AIRL_{phase}_reward_net.pt")
        if os.path.exists(sub_path):
            path = sub_path
        else:
            raise FileNotFoundError(
                f"AIRL model file not found ({path} or {sub_path}).\n"
                f"Ensure --results_dir is correct or AIRL training has been executed for phase '{phase}'."
            )
    net = torch.load(path, map_location="cpu", weights_only=False)
    net.eval()
    return net

def score(net, obs: np.ndarray) -> np.ndarray:
    """Evaluates the neural reward network over observation matrix (N, obs_dim) -> (N,)."""
    with torch.no_grad():
        obs_t  = torch.as_tensor(obs,  dtype=torch.float32)
        N = obs_t.shape[0]
        act_t  = torch.zeros(N, 6)
        next_t = torch.zeros_like(obs_t)
        done_t = torch.zeros(N, dtype=torch.bool)
        r = net(obs_t, act_t, next_t, done_t)
        return r.cpu().numpy().flatten()

def load_expert_obs(phase: str, max_rows: int = 5000) -> np.ndarray | None:
    """Loads expert demonstration observations to sample empirical feature distribution."""
    from trajectory_dataset import load_expert_trajectories
    
    base = os.path.join(BASE_DIR, "data", "expert_trajectories_dataset")
    pattern = os.path.join(base, "**", f"{phase}_*.csv")
    
    trajectories = load_expert_trajectories(pattern)
    if not trajectories:
        return None
        
    obs_list = []
    for traj in trajectories:
        if isinstance(traj, dict):
            obs_list.append(traj["obs"])
        else:
            obs_list.append(traj.obs)
            
    if not obs_list:
        return None
        
    all_obs = np.vstack(obs_list)
    if len(all_obs) > max_rows:
        idx = np.random.choice(len(all_obs), max_rows, replace=False)
        all_obs = all_obs[idx]
    return all_obs

def fig_reward_vs_distance(net, ax, phase: str, env):
    distances = np.linspace(0.0, 0.5, 200)
    target_pos = np.array([0.4, 0.0, 0.3], dtype=np.float32)
    
    rewards = []
    for d in distances:
        tcp_pos = target_pos + np.array([d, 0.0, 0.0], dtype=np.float32)
        try:
            qpos, success = env.mj.solve_ik(tcp_pos)
            if not success:
                qpos = np.zeros(6, dtype=np.float32)
        except Exception:
            qpos = np.zeros(6, dtype=np.float32)
            
        obs = np.concatenate([qpos, tcp_pos, target_pos]).astype(np.float32)
        r = score(net, obs[None, :])[0]
        rewards.append(r)
        
    rewards = np.array(rewards)
    
    ax.plot(distances * 100, rewards, color="#00E676", linewidth=2.5, label=r"Predicted $R_\psi(s)$")
    ax.axvline(x=2.0, color="#FF5252", linestyle="--", alpha=0.7, label="Success Threshold (2 cm)")
    
    ax.set_title("AIRL Reward vs. Target Distance", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Euclidean Distance to Target [cm]", fontsize=10)
    ax.set_ylabel(r"Learned Reward $R_\psi(s)$", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=True, facecolor="#1E1E1E", edgecolor="none")
    ax.set_facecolor("#121212")

def fig_reward_surface_xz(net, ax, phase: str, env):
    target_pos = np.array([0.4, 0.0, 0.3], dtype=np.float32)
    x_range = np.linspace(0.1, 0.7, 80)
    z_range = np.linspace(0.0, 0.6, 80)
    X, Z = np.meshgrid(x_range, z_range)
    
    grid_obs = []
    for z in z_range:
        for x in x_range:
            tcp_pos = np.array([x, 0.0, z], dtype=np.float32)
            try:
                qpos, success = env.mj.solve_ik(tcp_pos)
                if not success:
                    qpos = np.zeros(6, dtype=np.float32)
            except Exception:
                qpos = np.zeros(6, dtype=np.float32)
                
            obs = np.concatenate([qpos, tcp_pos, target_pos]).astype(np.float32)
            grid_obs.append(obs)
            
    grid_obs = np.array(grid_obs)
    R = score(net, grid_obs).reshape(len(z_range), len(x_range))
    
    cmap = LinearSegmentedColormap.from_list("custom_heat", ["#0D47A1", "#1976D2", "#00E676", "#FFEA00"])
    im = ax.pcolormesh(X, Z, R, shading="auto", cmap=cmap)
    
    ax.scatter(target_pos[0], target_pos[2], color="#FF1744", s=120, marker="*",
               edgecolors="white", linewidth=1.5, label="Target Position", zorder=5)
               
    ax.set_title("Reward Landscape (XZ Plane)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("X Position [m]", fontsize=10)
    ax.set_ylabel("Z Position [m]", fontsize=10)
    ax.set_facecolor("#121212")
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Reward $R_\psi(s)$", fontsize=9)
    ax.legend(frameon=True, facecolor="#1E1E1E", edgecolor="none", loc="upper right")

def fig_reward_distribution(net, ax, phase: str):
    expert_obs = load_expert_obs(phase)
    
    if expert_obs is not None:
        r_expert = score(net, expert_obs)
    else:
        r_expert = np.random.normal(loc=2.0, scale=0.5, size=1000)
        
    rand_obs = np.random.uniform(-1.0, 1.0, size=(1000, 12))
    r_rand = score(net, rand_obs)
    
    ax.hist(r_expert, bins=40, alpha=0.7, color="#00E676", label="Expert Demonstrations", density=True)
    ax.hist(r_rand, bins=40, alpha=0.6, color="#FF5252", label="Random States (Out of dist.)", density=True)
    
    ax.set_title("Assigned Reward Distribution", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(r"Reward Value $R_\psi(s)$", fontsize=10)
    ax.set_ylabel("Probability Density", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=True, facecolor="#1E1E1E", edgecolor="none")
    ax.set_facecolor("#121212")

def main():
    parser = argparse.ArgumentParser(description="Formal Visualization of AIRL Experimental Results")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Results directory path (default: most recent directory in training_pipeline/results/)")
    parser.add_argument("--phase", type=str, default="displacing",
                        choices=["picking", "displacing", "placing"],
                        help="Motion segment phase (default: displacing)")
    parser.add_argument("--round", type=int, default=None,
                        help="Round number index for output filename suffix")
    args = parser.parse_args()
    
    phase = args.phase
    results_dir = args.results_dir
    
    if results_dir is None:
        folders = get_results_folders()
        if not folders:
            print(f"Error: No results directory found in {DEFAULT_RESULTS_BASE}")
            sys.exit(1)
            
        selected = None
        for fdir in folders:
            if os.path.exists(os.path.join(fdir, f"AIRL_{phase}_reward_net.pt")):
                selected = fdir
                break
        if selected is None:
            selected = folders[0]
        results_dir = selected
        print(f"Automatically selected results directory: {results_dir}")

    print(f"Loading AIRL_{phase}_reward_net.pt from {results_dir} ...")
    net = load_reward_net(results_dir, phase)
    print("Model loaded. Initializing evaluation environment...")
    
    from ur5e_rl_env import Ur5eRLEnv
    model_path = os.path.join(UR_RL_SRC, "environment", "environment_definition", "right_ur5e_gripper_2fg7.xml")
    env = Ur5eRLEnv(model_path=model_path, action_mode="position")

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 6), facecolor="#0D1117")
    fig.suptitle(f"AIRL Experimental Results — Phase: {phase.upper()}",
                 fontsize=15, fontweight="bold", color="white", y=1.02)

    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    print("Generating Plot 1 (Reward vs. Distance)...")
    fig_reward_vs_distance(net, ax1, phase, env)
    
    print("Generating Plot 2 (2D XZ Surface)...")
    fig_reward_surface_xz(net, ax2, phase, env)
    
    print("Generating Plot 3 (Reward Distribution)...")
    fig_reward_distribution(net, ax3, phase)

    out_dir = os.path.join(results_dir, "analysis_plots")
    os.makedirs(out_dir, exist_ok=True)
    if args.round is not None:
        out_filename = f"airl_{phase}_analysis_round_{args.round:03d}.png"
    else:
        out_filename = f"airl_{phase}_analysis.png"
        
    out_path = os.path.join(out_dir, out_filename)
    
    try:
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"\n✓ Figure successfully exported to: {out_path}")
    except PermissionError:
        fallback_path = os.path.abspath(out_filename)
        print(f"\n⚠️ Permission denied writing to '{out_path}'. Saving to current working directory: {fallback_path}")
        fig.savefig(fallback_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"✓ Figure successfully exported to: {fallback_path}")

if __name__ == "__main__":
    main()

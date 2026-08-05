#!/usr/bin/env python3
"""
plot_airl_reward_learning.py
============================
Generates formal diagnostic plots analyzing the trained AIRL BasicRewardNet for a given motion phase (picking, displacing, placing).
Uses real expert demonstrations and forward kinematics to accurately plot spatial reward profiles, reward landscapes, and discriminative gap distributions.

Usage:
    python3 visualization_scripts/policy_evaluation/plot_airl_reward_learning.py --phase displacing
"""

import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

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

def compute_tcp_positions(obs_batch, env):
    """Calculates actual Cartesian TCP positions using MuJoCo Forward Kinematics."""
    import mujoco
    tcp_positions = []
    target_positions = []
    for obs in obs_batch:
        qpos = obs[:6]
        target = obs[9:12]
        
        for i, (jid, qadr) in enumerate(env.joint_info):
            env.data.qpos[qadr] = qpos[i]
        mujoco.mj_kinematics(env.model, env.data)
        
        tcp_pos = env._get_tcp_pos()
        tcp_positions.append(tcp_pos)
        target_positions.append(target)
    return np.array(tcp_positions), np.array(target_positions)

def fig_reward_vs_distance(net, ax, phase: str, env, obs_dim: int = 12):
    """Plot 1: Spatial Reward Profile vs Euclidean distance to target."""
    expert_obs = load_expert_obs(phase)
    if expert_obs is None or len(expert_obs) == 0:
        ax.set_title("No expert demonstrations found", color="red")
        ax.set_facecolor("#0D1117")
        return

    traj = expert_obs[:1000, :obs_dim].astype(np.float32)
    rewards = score(net, traj)
    
    tcp_pos, target_pos = compute_tcp_positions(traj, env)
    distances = np.linalg.norm(tcp_pos - target_pos, axis=1)
    
    sort_idx = np.argsort(distances)
    distances = distances[sort_idx]
    rewards = rewards[sort_idx]
    
    ax.plot(distances, rewards, color="#4FC3F7", linewidth=2.5, alpha=0.9, label=r"AIRL $R_\psi(s)$")
    ax.axvline(0.08, color="#EF9A9A", linestyle="--", linewidth=1.5, label="Success Threshold (8 cm)")
    ax.set_xlabel("Distance TCP → Target (m)", fontsize=11)
    ax.set_ylabel("AIRL Reward (raw)", fontsize=11)
    ax.set_title("IRL Reward vs Distance to Target", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.set_facecolor("#0D1117")

def fig_reward_surface_xz(net, ax, phase: str, env, obs_dim: int = 12):
    """Plot 2: 2D Reward Landscape (XZ plane)."""
    import scipy.interpolate
    expert_obs = load_expert_obs(phase)
    if expert_obs is None or len(expert_obs) == 0:
        return

    obs_batch = expert_obs.copy()
    np.random.seed(42)
    noise = np.random.normal(0, 0.4, size=obs_batch[:, :6].shape)
    obs_batch[:, :6] += noise
    obs_batch = np.vstack([obs_batch, expert_obs])
    
    rewards = score(net, obs_batch)
    tcp_pos, target_pos = compute_tcp_positions(obs_batch, env)
    
    X = tcp_pos[:, 0]
    Z = tcp_pos[:, 2]
    target_x = target_pos[0, 0]
    target_z = target_pos[0, 2]
    
    xi = np.linspace(X.min(), X.max(), 100)
    zi = np.linspace(Z.min(), Z.max(), 100)
    xi, zi = np.meshgrid(xi, zi)
    
    try:
        ri = scipy.interpolate.griddata((X, Z), rewards, (xi, zi), method='cubic')
        cmap = LinearSegmentedColormap.from_list("airl", ["#1a1a2e", "#4FC3F7", "#E1F5FE"])
        im = ax.contourf(xi, zi, ri, levels=30, cmap=cmap)
        plt.colorbar(im, ax=ax, label="AIRL Reward")
    except Exception:
        im = ax.scatter(X, Z, c=rewards, cmap="viridis", s=10)
        plt.colorbar(im, ax=ax)
        
    ax.scatter([target_x], [target_z], color="#EF9A9A", s=120, zorder=5, label="Target", marker="*")
    ax.set_xlabel("TCP X Position (m)", fontsize=11)
    ax.set_ylabel("TCP Z Position (m)", fontsize=11)
    ax.set_title("AIRL Reward Landscape (XZ plane)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_facecolor("#0D1117")

def fig_reward_distribution(net, ax, phase: str, obs_dim: int = 12):
    """Plot 3: Discriminative Capacity (Histogram & Discriminative Gap)."""
    expert_obs = load_expert_obs(phase)
    if expert_obs is not None and expert_obs.shape[1] >= obs_dim:
        expert_obs = expert_obs[:, :obs_dim].astype(np.float32)
        r_expert = score(net, expert_obs)
        ax.hist(r_expert, bins=50, color="#4FC3F7", alpha=0.75,
                label="Expert Demos", density=True)
        has_expert = True
        
        N_bad = len(expert_obs)
        obs_bad = expert_obs.copy()
        np.random.seed(99)
        obs_bad[:, :6] += np.random.normal(0, 0.25, size=(N_bad, 6))
        
        r_bad = score(net, obs_bad)
        ax.hist(r_bad, bins=50, color="#EF5350", alpha=0.75,
                label="Degraded Trajectories", density=True)
    else:
        has_expert = False
        ax.set_title("No expert data", color="red")

    ax.set_xlabel("AIRL Reward (raw)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Reward Distribution: Expert vs Degraded", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_facecolor("#0D1117")

    if has_expert:
        gap = float(np.mean(r_expert) - np.mean(r_bad))
        ax.text(0.97, 0.95, f"Discriminative Gap: {gap:+.3f}",
                transform=ax.transAxes, ha="right", va="top",
                color="white", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="#263238", ec="#4FC3F7"))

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
            if os.path.exists(os.path.join(fdir, f"AIRL_{phase}_reward_net.pt")) or \
               os.path.exists(os.path.join(fdir, "trained_models", f"AIRL_{phase}_reward_net.pt")):
                selected = fdir
                break
        if selected is None:
            selected = folders[0]
        results_dir = selected
        print(f"Automatically selected results directory: {results_dir}")

    print(f"Loading AIRL_{phase}_reward_net.pt from {results_dir} ...")
    net = load_reward_net(results_dir, phase)
    print("Model loaded. Initializing kinematic evaluation environment...")
    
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

    print("Generating Plot 1 (Reward vs Distance)...")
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

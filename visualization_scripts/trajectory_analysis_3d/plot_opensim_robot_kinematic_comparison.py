#!/usr/bin/env python3
"""
plot_opensim_robot_kinematic_comparison.py
===========================================
Generates 3D static trajectory plots comparing OpenSim human and robot joint body points.
Saves multi-angle high-resolution 3D figures for segmented and full experimental trajectories.
"""

import argparse
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

def resolve_csv_file(repo_root: str, session: str, v_dir: str, part: str) -> str | None:
    if part == "full_trajectory":
        candidates = [
            os.path.join(repo_root, "dataset_processing", "opensim_ik", "full_trajectories", "joint_csv", session, v_dir, "ik_kinematics_v3.csv"),
            os.path.join(repo_root, "data", "raw_opensim_dataset", session, v_dir, "ik_kinematics_v3.csv"),
            os.path.join(repo_root, "data", "intermediate_retargeted_dataset", "clean_retargeted", session, v_dir, "ik_kinematics_v3.csv"),
            os.path.join(repo_root, "data", "intermediate_retargeted_dataset", session, v_dir, "ik_kinematics_v3.csv"),
        ]
    else:
        candidates = [
            os.path.join(repo_root, "dataset_processing", "opensim_ik", "segmented_trajectories", "joint_csv", session, v_dir, f"{part}.csv"),
            os.path.join(repo_root, "data", "raw_opensim_dataset", session, v_dir, f"{part}.csv"),
            os.path.join(repo_root, "data", "intermediate_retargeted_dataset", "clean_retargeted", session, v_dir, f"{part}.csv"),
            os.path.join(repo_root, "data", "intermediate_retargeted_dataset", session, v_dir, f"{part}.csv"),
        ]

    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return None

def plot_trajectory(csv_path: str, out_dir: str, session: str, v_dir: str, part: str):
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    body_points = {
        'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z'),
        'Shoulder': ('Shoulder_R_Robot_X', 'Shoulder_R_Robot_Y', 'Shoulder_R_Robot_Z'),
        'Elbow': ('Elbow_R_Robot_X', 'Elbow_R_Robot_Y', 'Elbow_R_Robot_Z'),
        'Wrist': ('Wrist_R_Robot_X', 'Wrist_R_Robot_Y', 'Wrist_R_Robot_Z')
    }

    colors = {'Pelvis': 'red', 'Shoulder': 'blue', 'Elbow': 'green', 'Wrist': 'orange'}

    plotted_any = False
    for name, (x_col, y_col, z_col) in body_points.items():
        if x_col in df.columns and y_col in df.columns and z_col in df.columns:
            plotted_any = True
            ax.plot(df[x_col], df[y_col], df[z_col], label=name, color=colors[name], linewidth=2, alpha=0.7)
            ax.scatter(df[x_col].iloc[0], df[y_col].iloc[0], df[z_col].iloc[0], color=colors[name], s=50, marker='o')
            ax.scatter(df[x_col].iloc[-1], df[y_col].iloc[-1], df[z_col].iloc[-1], color=colors[name], s=50, marker='s')

    if not plotted_any:
        plt.close(fig)
        return

    title_part = "Full Trajectory" if part == "full_trajectory" else part.capitalize()
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'3D Body Point Trajectories (Robot Frame) — {session}/{v_dir} ({title_part})')
    ax.legend()
    ax.grid(True)

    os.makedirs(out_dir, exist_ok=True)

    main_out = os.path.join(out_dir, 'trajectories_3d.png')
    plt.savefig(main_out, dpi=150, bbox_inches='tight')

    for angle in [0, 90]:
        ax.view_init(elev=20, azim=angle)
        plt.savefig(os.path.join(out_dir, f'trajectories_3d_angle_{angle}.png'), dpi=150, bbox_inches='tight')

    print(f"  ✓ Saved 3D trajectory figures ({part}) to: {out_dir}")
    plt.close(fig)

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))

    parser = argparse.ArgumentParser(description="Plot 3D OpenSim Robot Kinematic Comparison")
    parser.add_argument("--session", type=str, default=None, help="Target session (e.g. session_20260408)")
    parser.add_argument("--v_dir", type=str, default=None, help="Target version directory (e.g. v01)")
    args = parser.parse_args()

    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    segments = ["picking", "displacing", "placing", "full_trajectory"]

    target_sessions = {args.session: range(1, 16) if args.session == "session_20260408" else range(1, 86)} if args.session and args.session in recording_sessions else recording_sessions

    found_any = False
    for session, trial_versions in target_sessions.items():
        versions = [int(args.v_dir.replace('v', ''))] if args.v_dir and args.v_dir.startswith('v') and args.v_dir[1:].isdigit() else trial_versions
        for idx in versions:
            v_dir = f"v{idx:02d}"
            for part in segments:
                csv_path = resolve_csv_file(repo_root, session, v_dir, part)
                if not csv_path:
                    continue

                found_any = True
                out_dir = os.path.join(repo_root, "generated_figures", "sessions", session, v_dir, "trajectory_analysis_3d", part)
                plot_trajectory(csv_path, out_dir, session, v_dir, part)

    if not found_any:
        print("Warning: No kinematic CSV files found.")

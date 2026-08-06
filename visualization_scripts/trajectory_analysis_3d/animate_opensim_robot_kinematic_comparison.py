#!/usr/bin/env python3
"""
animate_opensim_robot_kinematic_comparison.py
=============================================
Generates 3D animated GIF comparisons of OpenSim human and robot body point kinematics.
Calculates temporal evolution across picking, displacing, placing, and full trajectories.
"""

import argparse
import os
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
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

def animate_trajectory(csv_file: str, out_dir: str, session: str, v_dir: str, part: str):
    df = pd.read_csv(csv_file)
    if df.empty or 'Time' not in df.columns:
        return

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    points = {
        'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z', 'red', 'o'),
        'Shoulder': ('Shoulder_R_Robot_X', 'Shoulder_R_Robot_Y', 'Shoulder_R_Robot_Z', 'blue', 's'),
        'Elbow': ('Elbow_R_Robot_X', 'Elbow_R_Robot_Y', 'Elbow_R_Robot_Z', 'green', '^'),
        'Wrist': ('Wrist_R_Robot_X', 'Wrist_R_Robot_Y', 'Wrist_R_Robot_Z', 'orange', 'd'),
        'TCP': ('TCP_R_Robot_X', 'TCP_R_Robot_Y', 'TCP_R_Robot_Z', 'purple', 'x')
    }

    tracers = {}
    for name, (x, y, z, color, marker) in points.items():
        if x in df.columns:
            tracers[name], = ax.plot([], [], [], color=color, linewidth=2, alpha=0.7, label=name)
            tracers[name + '_point'], = ax.plot([], [], [], marker=marker, color=color, 
                                                    markersize=8, linestyle='none')

    all_x, all_y, all_z = [], [], []
    for name, (x, y, z, color, marker) in points.items():
        if x in df.columns:
            all_x.extend(df[x].dropna())
            all_y.extend(df[y].dropna())
            all_z.extend(df[z].dropna())

    if all_x:
        ax.set_xlim(min(all_x), max(all_x))
        ax.set_ylim(min(all_y), max(all_y))
        ax.set_zlim(min(all_z), max(all_z))

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    title_part = "Full Trajectory" if part == "full_trajectory" else part.capitalize()
    ax.set_title(f'Temporal Evolution of Body Points ({title_part}) — {session}/{v_dir}')
    ax.legend()
    ax.grid(True)

    time_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes, fontsize=12, 
                        bbox=dict(boxstyle='round', facecolor='white'))

    def animate(frame):
        for name, (x, y, z, color, marker) in points.items():
            if x in df.columns and name in tracers:
                x_data = df[x].iloc[:frame+1]
                y_data = df[y].iloc[:frame+1]
                z_data = df[z].iloc[:frame+1]

                tracers[name].set_data(x_data, y_data)
                tracers[name].set_3d_properties(z_data)

                tracers[name + '_point'].set_data([x_data.iloc[-1]], [y_data.iloc[-1]])
                tracers[name + '_point'].set_3d_properties([z_data.iloc[-1]])

        time_text.set_text(f'Time: {df["Time"].iloc[frame]:.3f} s')
        return list(tracers.values()) + [time_text]

    total_time = df['Time'].iloc[-1] - df['Time'].iloc[0]
    num_frames = len(df)
    fps = num_frames / total_time if total_time > 0 else 20

    # blit=False is mandatory for 3D Axes to prevent rendering deadlocks
    anim = FuncAnimation(fig, animate, frames=num_frames, interval=1000/fps, blit=False)

    os.makedirs(out_dir, exist_ok=True)
    if part == "full_trajectory":
        out_file = os.path.join(out_dir, 'full_trajectory_kinematic_animation.gif')
    else:
        out_file = os.path.join(out_dir, f'trajectory_{part}_animation.gif')
    
    print(f"  Rendering 3D animation ({num_frames} frames) -> {out_file}")
    writer = PillowWriter(fps=fps)
    anim.save(out_file, writer=writer)
    print(f"  ✓ Saved: {out_file}")

    plt.close(fig)

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))

    parser = argparse.ArgumentParser(description="Animate 3D OpenSim Robot Kinematic Comparison")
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
                csv_file = resolve_csv_file(repo_root, session, v_dir, part)
                if not csv_file:
                    continue

                found_any = True
                out_dir = os.path.join(repo_root, "generated_figures", "sessions", session, v_dir, "trajectory_analysis_3d", part)
                animate_trajectory(csv_file, out_dir, session, v_dir, part)

    if not found_any:
        print("Warning: No kinematic comparison CSV files found.")

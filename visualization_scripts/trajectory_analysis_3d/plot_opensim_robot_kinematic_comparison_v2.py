#!/usr/bin/env python3
"""
plot_opensim_robot_kinematic_comparison_v2.py
==============================================
Generates interactive 3D HTML trajectory plots using Plotly for OpenSim human and robot joint body points.
Saves interactive 3D figures for segmented (picking, displacing, placing) and full experimental trajectories.
"""

import argparse
import os
import pandas as pd
import plotly.graph_objects as go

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

def plot_interactive_trajectory(csv_path: str, out_dir: str, session: str, v_dir: str, part: str):
    df = pd.read_csv(csv_path)
    if df.empty:
        return

    body_points = {
        'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z'),
        'Right Shoulder': ('Shoulder_R_Robot_X', 'Shoulder_R_Robot_Y', 'Shoulder_R_Robot_Z'),
        'Right Elbow': ('Elbow_R_Robot_X', 'Elbow_R_Robot_Y', 'Elbow_R_Robot_Z'),
        'Right Wrist': ('Wrist_R_Robot_X', 'Wrist_R_Robot_Y', 'Wrist_R_Robot_Z')
    }
    if 'TCP_R_Robot_X' in df.columns:
        body_points['TCP'] = ('TCP_R_Robot_X', 'TCP_R_Robot_Y', 'TCP_R_Robot_Z')

    fig = go.Figure()

    plotted_any = False
    for name, (x, y, z) in body_points.items():
        if x in df.columns and y in df.columns and z in df.columns:
            plotted_any = True
            fig.add_trace(go.Scatter3d(
                x=df[x], y=df[y], z=df[z],
                mode='lines+markers',
                name=name,
                line=dict(width=3),
                marker=dict(size=2),
                opacity=0.8
            ))

    if not plotted_any:
        return

    title_part = "Full Trajectory" if part == "full_trajectory" else part.capitalize()
    fig.update_layout(
        title=f'Interactive 3D Body Point Trajectories ({title_part}) — {session}/{v_dir}',
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)',
            aspectmode='data'
        ),
        width=1000,
        height=800
    )

    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "interactive_3d_trajectories.html")
    fig.write_html(out_file)
    print(f"  ✓ Saved interactive HTML ({part}) to: {out_file}")

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))

    parser = argparse.ArgumentParser(description="Plot Interactive 3D OpenSim Robot Kinematic Comparison")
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
                plot_interactive_trajectory(csv_path, out_dir, session, v_dir, part)

    if not found_any:
        print("Warning: No kinematic CSV files found.")

#!/usr/bin/env python3
"""
plot_robot_silhouette_stroboscopic.py
======================================
Generates 3D stroboscopic silhouette images of UR5e robot motion.
"""

import csv
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v

def load_data(filepath):
    with open(filepath, 'r') as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

def g(frame, key, fallback_key=None, default=0.0):
    if key in frame:
        return frame[key]
    if fallback_key and fallback_key in frame:
        return frame[fallback_key]
    return default

def get_points_for_frame(frame):
    """Extracts elevated robot joint points for a single frame safely."""
    P = np.zeros(3)

    H_real      = np.array([g(frame, 'shoulder_x', 'robot_shoulder_x'), g(frame, 'shoulder_y', 'robot_shoulder_y'), g(frame, 'shoulder_z', 'robot_shoulder_z')])
    H_false     = np.array([g(frame, 'auxiliar_shoulder_x', 'robot_shoulder_x'), g(frame, 'auxiliar_shoulder_y', 'robot_shoulder_y'), g(frame, 'auxiliar_shoulder_z', 'robot_shoulder_z')])
    H_false_rot = np.array([g(frame, 'auxiliar_vertical_shoulder_x', 'robot_shoulder_x'), g(frame, 'auxiliar_vertical_shoulder_y', 'robot_shoulder_y'), g(frame, 'auxiliar_vertical_shoulder_z', 'robot_shoulder_z')])
    W           = np.array([g(frame, 'wrist_x', 'gripper_wrist_1_x'), g(frame, 'wrist_y', 'gripper_wrist_1_y'), g(frame, 'wrist_z', 'gripper_wrist_1_z')])

    H_rob   = np.array([g(frame, 'robot_shoulder_x'), g(frame, 'robot_shoulder_y'), g(frame, 'robot_shoulder_z')])
    C_elevated   = np.array([g(frame, 'elbow_elevated_x', 'robot_elbow_def_x'), g(frame, 'elbow_elevated_y', 'robot_elbow_def_y'), g(frame, 'elbow_elevated_z', 'robot_elbow_def_z')])
    W1_elevated  = np.array([g(frame, 'wrist_1_elevated_x', 'gripper_wrist_1_x'), g(frame, 'wrist_1_elevated_y', 'gripper_wrist_1_y'), g(frame, 'wrist_1_elevated_z', 'gripper_wrist_1_z')])
    W2_elevated  = np.array([g(frame, 'wrist_2_elevated_x', 'gripper_wrist_2_x'), g(frame, 'wrist_2_elevated_y', 'gripper_wrist_2_y'), g(frame, 'wrist_2_elevated_z', 'gripper_wrist_2_z')])
    W3_elevated  = np.array([g(frame, 'wrist_3_elevated_x', 'gripper_wrist_3_x'), g(frame, 'wrist_3_elevated_y', 'gripper_wrist_3_y'), g(frame, 'wrist_3_elevated_z', 'gripper_wrist_3_z')])
    Tool0_elevated = np.array([g(frame, 'tool0_elevated_x', 'robot_tool0_x'), g(frame, 'tool0_elevated_y', 'robot_tool0_y'), g(frame, 'tool0_elevated_z', 'robot_tool0_z')])
    TCP_elevated   = np.array([g(frame, 'tcp_elevated_x', 'robot_tcp_target_x'), g(frame, 'tcp_elevated_y', 'robot_tcp_target_y'), g(frame, 'tcp_elevated_z', 'robot_tcp_target_z')])

    W_mag = np.linalg.norm(W)
    if W_mag > 1e-6:
        u      = normalize(W)
        v      = normalize(H_false     - np.dot(H_false,     u) * u)
        v_vert = normalize(H_false_rot - np.dot(H_false_rot, u) * u)
        n_vert = np.cross(u, v_vert)

        def derot(pt):
            return np.dot(pt, u)*u + np.dot(pt, v_vert)*v + np.dot(pt, n_vert)*n_vert

        H_rob_d   = derot(H_rob)
        C_elevated_d = derot(C_elevated)
        W1_elevated_d = derot(W1_elevated)
        W2_elevated_d = derot(W2_elevated)
        W3_elevated_d = derot(W3_elevated)
        Tool0_elevated_d = derot(Tool0_elevated)
        TCP_elevated_d = derot(TCP_elevated)
    else:
        H_rob_d = H_rob
        C_elevated_d = C_elevated
        W1_elevated_d = W1_elevated
        W2_elevated_d = W2_elevated
        W3_elevated_d = W3_elevated
        Tool0_elevated_d = Tool0_elevated
        TCP_elevated_d = TCP_elevated

    pts_orig = {
        'robot_final_elevated': np.vstack([P, H_rob_d, C_elevated_d, W1_elevated_d, W2_elevated_d, W3_elevated_d, Tool0_elevated_d, TCP_elevated_d]),
    }
    return pts_orig

def setup_ax(ax):
    ax.set_xlim([-0.8, 0.8])
    ax.set_ylim([-0.8, 0.8])
    ax.set_zlim([-0.2, 1.0])
    ax.set_axis_off()

def resolve_csv_file(repo_root: str, session: str, v_dir: str, traj: str) -> str | None:
    candidates = [
        os.path.join(repo_root, "dataset_processing", "opensim_ik", "segmented_trajectories", "robot_frame_csv", session, v_dir, f"{traj}.csv"),
        os.path.join(repo_root, "data", "intermediate_retargeted_dataset", "clean_retargeted", session, v_dir, f"{traj}.csv"),
        os.path.join(repo_root, "data", "intermediate_retargeted_dataset", session, v_dir, f"{traj}.csv"),
        os.path.join(repo_root, "data", "intermediate_retargeted_dataset", "optuna_runs", session, v_dir, f"{traj}.csv"),
    ]
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return None

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))
    
    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    trajectories = ["picking", "displacing", "placing"]

    found_any = False
    for session, trial_versions in recording_sessions.items():
        for i in trial_versions:
            v_dir = f"v{i:02d}"
            for traj in trajectories:
                csv_file = resolve_csv_file(repo_root, session, v_dir, traj)

                if not csv_file:
                    continue

                found_any = True
                data = load_data(csv_file)

                fig = plt.figure(figsize=(8, 8))
                fig.patch.set_alpha(0.0)

                ax2 = fig.add_subplot(projection='3d')
                setup_ax(ax2)

                fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
                
                print(f"Generating stroboscopic silhouette image (robot) for {session}/{v_dir}/{traj}...")
                
                num_frames = len(data)
                min_alpha = 0.05
                max_alpha = 1.0
                step = max(1, num_frames // 35) 
                
                for idx in range(0, num_frames, step):
                    is_last = (idx >= num_frames - step)
                    if is_last:
                        idx = num_frames - 1

                    pts = get_points_for_frame(data[idx])
                    arr = pts['robot_final_elevated']
                    
                    alpha = min_alpha + (max_alpha - min_alpha) * (idx / max(1, num_frames - 1))
                    lw = 4.0 if idx == num_frames - 1 else 2.0
                    
                    ax2.plot(arr[:, 0], arr[:, 1], arr[:, 2], 
                             marker='p', linestyle='-', color='magenta', 
                             linewidth=lw, alpha=alpha, markersize=4)
                             
                    if is_last:
                        break

                graphs_dir = os.path.join(repo_root, "generated_figures", "sessions", session, v_dir, "skeleton_silhouettes", traj)
                os.makedirs(graphs_dir, exist_ok=True)

                out = os.path.join(graphs_dir, f'single_robot_{traj}_stroboscopic.png')
                plt.savefig(out, transparent=True, bbox_inches='tight', pad_inches=0, dpi=300)
                print(f"Stroboscopic image saved to: {out}")
                plt.close(fig)

    if not found_any:
        print("Warning: No matching CSV trajectory files found in data/intermediate_retargeted_dataset/")

#!/usr/bin/env python3
"""
animate_skeleton_silhouettes.py
==============================
Generates animated 3D GIFs comparing human and robot skeleton trajectories frame by frame.
Generates full multi-skeleton comparisons (with workspace axes) as well as single-skeleton
animations (without axes / clean background) for real human, virtual human, and target robot.
Localizes coordinates from retargeted CSV files across experimental sessions.
"""

import argparse
import csv
import os
import matplotlib.animation as animation
import matplotlib.pyplot as plt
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
    """Extracts 3D Cartesian coordinates of human and robot joints per frame safely."""
    P = np.zeros(3)

    # Human Kinematic Chain
    H_real      = np.array([g(frame, 'shoulder_x', 'robot_shoulder_x'), g(frame, 'shoulder_y', 'robot_shoulder_y'), g(frame, 'shoulder_z', 'robot_shoulder_z')])
    H_false     = np.array([g(frame, 'auxiliar_shoulder_x', 'robot_shoulder_x'), g(frame, 'auxiliar_shoulder_y', 'robot_shoulder_y'), g(frame, 'auxiliar_shoulder_z', 'robot_shoulder_z')])
    H_false_rot = np.array([g(frame, 'auxiliar_vertical_shoulder_x', 'robot_shoulder_x'), g(frame, 'auxiliar_vertical_shoulder_y', 'robot_shoulder_y'), g(frame, 'auxiliar_vertical_shoulder_z', 'robot_shoulder_z')])
    W           = np.array([g(frame, 'wrist_x', 'gripper_wrist_1_x'), g(frame, 'wrist_y', 'gripper_wrist_1_y'), g(frame, 'wrist_z', 'gripper_wrist_1_z')])
    TCP         = np.array([g(frame, 'tcp_x', 'robot_tcp_target_x'), g(frame, 'tcp_y', 'robot_tcp_target_y'), g(frame, 'tcp_z', 'robot_tcp_target_z')])
    TCP_rot     = np.array([g(frame, 'tcp_vertical_x', 'robot_tcp_target_x'), g(frame, 'tcp_vertical_y', 'robot_tcp_target_y'), g(frame, 'tcp_vertical_z', 'robot_tcp_target_z')])

    # Initial Robot Chain
    H_rob   = np.array([g(frame, 'robot_shoulder_x'), g(frame, 'robot_shoulder_y'), g(frame, 'robot_shoulder_z')])
    C_rob   = np.array([g(frame, 'robot_elbow_x', 'robot_elbow_def_x'), g(frame, 'robot_elbow_y', 'robot_elbow_def_y'), g(frame, 'robot_elbow_z', 'robot_elbow_def_z')])
    W1_rob  = np.array([g(frame, 'robot_wrist_1_x', 'gripper_wrist_1_x'), g(frame, 'robot_wrist_1_y', 'gripper_wrist_1_y'), g(frame, 'robot_wrist_1_z', 'gripper_wrist_1_z')])
    W2_rob  = np.array([g(frame, 'robot_wrist_2_x', 'gripper_wrist_2_x'), g(frame, 'robot_wrist_2_y', 'gripper_wrist_2_y'), g(frame, 'robot_wrist_2_z', 'gripper_wrist_2_z')])
    W3_rob  = np.array([g(frame, 'robot_wrist_3_x', 'gripper_wrist_3_x'), g(frame, 'robot_wrist_3_y', 'gripper_wrist_3_y'), g(frame, 'robot_wrist_3_z', 'gripper_wrist_3_z')])
    TCP_ik  = np.array([g(frame, 'robot_tcp_ik_x', 'robot_tcp_target_x'), g(frame, 'robot_tcp_ik_y', 'robot_tcp_target_y'), g(frame, 'robot_tcp_ik_z', 'robot_tcp_target_z')])

    # Final Robot Chain (Arm Only)
    C_rot   = np.array([g(frame, 'robot_elbow_rotated_x', 'robot_elbow_def_x'), g(frame, 'robot_elbow_rotated_y', 'robot_elbow_def_y'), g(frame, 'robot_elbow_rotated_z', 'robot_elbow_def_z')])
    W1f     = np.array([g(frame, 'robot_wrist_1_final_x', 'gripper_wrist_1_x'), g(frame, 'robot_wrist_1_final_y', 'gripper_wrist_1_y'), g(frame, 'robot_wrist_1_final_z', 'gripper_wrist_1_z')])
    W2f     = np.array([g(frame, 'robot_wrist_2_final_x', 'gripper_wrist_2_x'), g(frame, 'robot_wrist_2_final_y', 'gripper_wrist_2_y'), g(frame, 'robot_wrist_2_final_z', 'gripper_wrist_2_z')])
    W3f     = np.array([g(frame, 'robot_wrist_3_final_x', 'gripper_wrist_3_x'), g(frame, 'robot_wrist_3_final_y', 'gripper_wrist_3_y'), g(frame, 'robot_wrist_3_final_z', 'gripper_wrist_3_z')])
    TCP_ref = np.array([g(frame, 'robot_tcp_target_x'), g(frame, 'robot_tcp_target_y'), g(frame, 'robot_tcp_target_z')])

    # Final Robot Chain (Arm + Gripper)
    C_final   = np.array([g(frame, 'robot_elbow_def_x'), g(frame, 'robot_elbow_def_y'), g(frame, 'robot_elbow_def_z')])
    W1_gripper     = np.array([g(frame, 'gripper_wrist_1_x'), g(frame, 'gripper_wrist_1_y'), g(frame, 'gripper_wrist_1_z')])
    W2_gripper     = np.array([g(frame, 'gripper_wrist_2_x'), g(frame, 'gripper_wrist_2_y'), g(frame, 'gripper_wrist_2_z')])
    W3_gripper     = np.array([g(frame, 'gripper_wrist_3_x'), g(frame, 'gripper_wrist_3_y'), g(frame, 'gripper_wrist_3_z')])
    Tool0 = np.array([g(frame, 'robot_tool0_x'), g(frame, 'robot_tool0_y'), g(frame, 'robot_tool0_z')])

    # Elevated Final Robot Chain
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
        n      = np.cross(u, v)
        v_vert = normalize(H_false_rot - np.dot(H_false_rot, u) * u)
        n_vert = np.cross(u, v_vert)

        H_real_rot = np.dot(H_real, u)*u + np.dot(H_real, v)*v_vert + np.dot(H_real, n)*n_vert

        def derot(pt):
            return np.dot(pt, u)*u + np.dot(pt, v_vert)*v + np.dot(pt, n_vert)*n

        H_rob_d   = derot(H_rob)
        C_rob_d   = derot(C_rob)
        W1_rob_d  = derot(W1_rob)
        W2_rob_d  = derot(W2_rob)
        W3_rob_d  = derot(W3_rob)
        TCP_ik_d  = derot(TCP_ik)
        C_rot_d   = derot(C_rot)
        W1f_d     = derot(W1f)
        W2f_d     = derot(W2f)
        W3f_d     = derot(W3f)
        TCP_ref_d = derot(TCP_ref)
        C_final_d = derot(C_final)
        W1_gripper_d = derot(W1_gripper)
        W2_gripper_d = derot(W2_gripper)
        W3_gripper_d = derot(W3_gripper)
        Tool0_d = derot(Tool0)
        C_elevated_d = derot(C_elevated)
        W1_elevated_d = derot(W1_elevated)
        W2_elevated_d = derot(W2_elevated)
        W3_elevated_d = derot(W3_elevated)
        Tool0_elevated_d = derot(Tool0_elevated)
        TCP_elevated_d = derot(TCP_elevated)
    else:
        H_real_rot = H_real
        H_rob_d = H_rob; C_rob_d = C_rob
        W1_rob_d = W1_rob; W2_rob_d = W2_rob; W3_rob_d = W3_rob; TCP_ik_d = TCP_ik
        C_rot_d = C_rot
        W1f_d = W1f; W2f_d = W2f; W3f_d = W3f; TCP_ref_d = TCP_ref
        C_final_d = C_final
        W1_gripper_d = W1_gripper
        W2_gripper_d = W2_gripper
        W3_gripper_d = W3_gripper
        Tool0_d = Tool0
        C_elevated_d = C_elevated
        W1_elevated_d = W1_elevated
        W2_elevated_d = W2_elevated
        W3_elevated_d = W3_elevated
        Tool0_elevated_d = Tool0_elevated
        TCP_elevated_d = TCP_elevated

    pts_rot = {
        'real_human':  np.vstack([P, H_real_rot, W, TCP_rot]),
        'false_human': np.vstack([P, H_false_rot, W, TCP_rot]),
        'initial_robot':      np.vstack([P, H_rob, C_rob,  W1_rob, W2_rob, W3_rob, TCP_ik]),
        'final_robot_no_gripper':      np.vstack([P, H_rob, C_rot,  W1f,    W2f,    W3f,    Tool0]),
        'final_robot_with_gripper':      np.vstack([P, H_rob, C_final,  W1_gripper,    W2_gripper,    W3_gripper,  Tool0,  TCP_ref]),
        'elevated_final_robot':          np.vstack([P, H_rob, C_elevated, W1_elevated, W2_elevated, W3_elevated, Tool0_elevated, TCP_elevated]),
    }
    pts_orig = {
        'real_human':  np.vstack([P, H_real, W, TCP]),
        'false_human': np.vstack([P, H_false, W, TCP]),
        'initial_robot':      np.vstack([P, H_rob_d, C_rob_d,  W1_rob_d, W2_rob_d, W3_rob_d, TCP_ik_d]),
        'final_robot_no_gripper':      np.vstack([P, H_rob_d, C_rot_d,  W1f_d,    W2f_d,    W3f_d,    Tool0_d]),
        'final_robot_with_gripper':      np.vstack([P, H_rob_d, C_final_d,  W1_gripper_d,    W2_gripper_d,    W3_gripper_d,  Tool0_d,  TCP_ref_d]),
        'elevated_final_robot':          np.vstack([P, H_rob_d, C_elevated_d, W1_elevated_d, W2_elevated_d, W3_elevated_d, Tool0_elevated_d, TCP_elevated_d]),
    }
    return pts_rot, pts_orig

def setup_ax_workspace(ax, title=''):
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('X (m)', fontsize=8)
    ax.set_ylabel('Y (m)', fontsize=8)
    ax.set_zlabel('Z (m)', fontsize=8)
    ax.set_xlim([-0.8, 0.8])
    ax.set_ylim([-0.8, 0.8])
    ax.set_zlim([-0.2, 1.0])
    ax.tick_params(labelsize=7)

def setup_ax_clean(ax):
    ax.set_xlim([-0.8, 0.8])
    ax.set_ylim([-0.8, 0.8])
    ax.set_zlim([-0.2, 1.0])
    ax.set_axis_off()

def make_lines(ax):
    styles = [
        ('o',  '-',  'steelblue',      1.5, 'Real Human'),
        ('s',  '--', 'cornflowerblue', 1.2, 'Virtual Human'),
        ('^',  '-',  'tomato',         1.8, 'Initial Robot'),
        ('s',  '-',  'sienna',         3.5, 'Robot at Proportional TCP (Arm + Gripper)'),
        ('D',  '-',  'darkorange',     1.5, 'Robot at Proportional TCP (Arm Only)'),
        ('p',  '-',  'magenta',        2.8, 'Target Elevated Robot')
    ]
    lines = []
    labels = []
    for marker, ls, color, lw, label in styles:
        l, = ax.plot([], [], [], marker=marker, linestyle=ls, color=color,
                     linewidth=lw, markersize=4, label=label)
        lines.append(l)
        labels.append(label)
        
    order = [0, 1, 2, 4, 3, 5]
    ordered_lines = [lines[idx] for idx in order]
    ordered_labels = [labels[idx] for idx in order]
    
    ax.legend(ordered_lines, ordered_labels, fontsize=9, loc='upper right')
    return lines

def update_lines(lines, pts):
    names = ['real_human', 'false_human', 'initial_robot', 'final_robot_with_gripper', 'final_robot_no_gripper', 'elevated_final_robot']
    for line, name in zip(lines, names):
        arr = pts[name]
        line.set_data(arr[:, 0], arr[:, 1])
        line.set_3d_properties(arr[:, 2])

def create_single_skeleton_animation(data, out_path, skeleton_key, color, marker, lw=3.0):
    fig = plt.figure(figsize=(8, 8))
    fig.patch.set_alpha(0.0)
    ax = fig.add_subplot(projection='3d')
    setup_ax_clean(ax)
    
    line, = ax.plot([], [], [], marker=marker, linestyle='-', color=color, linewidth=lw, markersize=4)

    def animate_single(frame_idx):
        _, pts_orig = get_points_for_frame(data[frame_idx])
        arr = pts_orig[skeleton_key]
        line.set_data(arr[:, 0], arr[:, 1])
        line.set_3d_properties(arr[:, 2])
        return [line]

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ani = animation.FuncAnimation(fig, animate_single, frames=len(data), interval=50, blit=False)
    ani.save(out_path, writer='pillow', fps=20)
    plt.close(fig)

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
    
    parser = argparse.ArgumentParser(description="Animate Skeleton Silhouettes")
    parser.add_argument("--session", type=str, default=None, help="Target session (e.g. session_20260408)")
    parser.add_argument("--v_dir", type=str, default=None, help="Target version directory (e.g. v01)")
    args = parser.parse_args()

    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    target_sessions = {args.session: range(1, 16) if args.session == "session_20260408" else range(1, 86)} if args.session and args.session in recording_sessions else recording_sessions
    trajectories = ["picking", "displacing", "placing"]
    
    found_any = False
    for session, trial_versions in target_sessions.items():
        versions = [int(args.v_dir.replace('v', ''))] if args.v_dir and args.v_dir.startswith('v') and args.v_dir[1:].isdigit() else trial_versions
        for i in versions:
            v_dir = f"v{i:02d}"
            for traj in trajectories:
                csv_file = resolve_csv_file(repo_root, session, v_dir, traj)

                if not csv_file:
                    continue

                found_any = True
                data = load_data(csv_file)
                graphs_dir = os.path.join(repo_root, "generated_figures", "sessions", session, v_dir, "skeleton_silhouettes", traj)
                os.makedirs(graphs_dir, exist_ok=True)

                # 1. Combined multi-skeleton animation (with workspace axes)
                fig = plt.figure(figsize=(8, 8))
                ax2 = fig.add_subplot(projection='3d')
                setup_ax_workspace(ax2, '3D Workspace')
                lines_orig = make_lines(ax2)

                def animate(frame_idx):
                    _, pts_orig = get_points_for_frame(data[frame_idx])
                    update_lines(lines_orig, pts_orig)
                    return lines_orig

                fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
                print(f"Generating combined GIF animation for {session}/{v_dir}/{traj}...")
                ani = animation.FuncAnimation(fig, animate, frames=len(data), interval=50, blit=False)
                out_combined = os.path.join(graphs_dir, f'silhouettes_{traj}_animation.gif')
                ani.save(out_combined, writer='pillow', fps=20)
                print(f"  ✓ Saved combined animation to: {out_combined}")
                plt.close(fig)

                # 2. Single Real Human animation (clean, no axes)
                out_real_human = os.path.join(graphs_dir, f'single_real_human_{traj}_animation.gif')
                print(f"Generating single real human GIF animation for {session}/{v_dir}/{traj}...")
                create_single_skeleton_animation(data, out_real_human, 'real_human', color='darkorange', marker='o', lw=3.0)
                print(f"  ✓ Saved real human animation to: {out_real_human}")

                # 3. Single Virtual Human animation (clean, no axes)
                out_virtual_human = os.path.join(graphs_dir, f'single_virtual_human_{traj}_animation.gif')
                print(f"Generating single virtual human GIF animation for {session}/{v_dir}/{traj}...")
                create_single_skeleton_animation(data, out_virtual_human, 'false_human', color='cornflowerblue', marker='s', lw=3.0)
                print(f"  ✓ Saved virtual human animation to: {out_virtual_human}")

                # 4. Single Robot animation (clean, no axes)
                out_robot = os.path.join(graphs_dir, f'single_robot_{traj}_animation.gif')
                print(f"Generating single robot GIF animation for {session}/{v_dir}/{traj}...")
                create_single_skeleton_animation(data, out_robot, 'elevated_final_robot', color='magenta', marker='p', lw=3.0)
                print(f"  ✓ Saved robot animation to: {out_robot}")

    if not found_any:
        print("Warning: No matching CSV trajectory files found in data/intermediate_retargeted_dataset/")

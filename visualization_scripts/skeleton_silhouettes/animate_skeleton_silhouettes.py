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

def get_points_for_frame(frame):
    """Extracts 3D Cartesian coordinates of human and robot joints per frame."""
    P = np.zeros(3)

    # ── Human Kinematic Chain ───────────────────────────────────────────
    H_real      = np.array([frame['shoulder_x'],               frame['shoulder_y'],               frame['shoulder_z']])
    H_falso     = np.array([frame['auxiliar_shoulder_x'],         frame['auxiliar_shoulder_y'],         frame['auxiliar_shoulder_z']])
    H_falso_rot = np.array([frame['auxiliar_vertical_shoulder_x'],  frame['auxiliar_vertical_shoulder_y'],  frame['auxiliar_vertical_shoulder_z']])
    W           = np.array([frame['wrist_x'],               frame['wrist_y'],               frame['wrist_z']])
    TCP         = np.array([frame['tcp_x'],                  frame['tcp_y'],                  frame['tcp_z']])
    TCP_rot     = np.array([frame['tcp_vertical_x'],           frame['tcp_vertical_y'],           frame['tcp_vertical_z']])

    # ── Initial Robot Chain ─────────────────────────────────────────────
    H_rob   = np.array([frame['robot_shoulder_x'],   frame['robot_shoulder_y'],   frame['robot_shoulder_z']])
    C_rob   = np.array([frame['robot_elbow_x'],     frame['robot_elbow_y'],     frame['robot_elbow_z']])
    W1_rob  = np.array([frame['robot_wrist_1_x'], frame['robot_wrist_1_y'], frame['robot_wrist_1_z']])
    W2_rob  = np.array([frame['robot_wrist_2_x'], frame['robot_wrist_2_y'], frame['robot_wrist_2_z']])
    W3_rob  = np.array([frame['robot_wrist_3_x'], frame['robot_wrist_3_y'], frame['robot_wrist_3_z']])
    TCP_ik  = np.array([frame['robot_tcp_ik_x'],   frame['robot_tcp_ik_y'],   frame['robot_tcp_ik_z']])

    # ── Final Robot Chain (Arm Only) ────────────────────────────────────
    C_rot   = np.array([frame['robot_elbow_rotated_x'],    frame['robot_elbow_rotated_y'],    frame['robot_elbow_rotated_z']])
    W1f     = np.array([frame['robot_wrist_1_final_x'], frame['robot_wrist_1_final_y'], frame['robot_wrist_1_final_z']])
    W2f     = np.array([frame['robot_wrist_2_final_x'], frame['robot_wrist_2_final_y'], frame['robot_wrist_2_final_z']])
    W3f     = np.array([frame['robot_wrist_3_final_x'], frame['robot_wrist_3_final_y'], frame['robot_wrist_3_final_z']])
    TCP_ref = np.array([frame['robot_tcp_target_x'], frame['robot_tcp_target_y'], frame['robot_tcp_target_z']])

    # ── Final Robot Chain (Arm + Gripper) ───────────────────────────────
    C_final   = np.array([frame['robot_elbow_def_x'],    frame['robot_elbow_def_y'],    frame['robot_elbow_def_z']])
    W1_gripper     = np.array([frame['gripper_wrist_1_x'],   frame['gripper_wrist_1_y'],   frame['gripper_wrist_1_z']])
    W2_gripper     = np.array([frame['gripper_wrist_2_x'],   frame['gripper_wrist_2_y'],   frame['gripper_wrist_2_z']])
    W3_gripper     = np.array([frame['gripper_wrist_3_x'],   frame['gripper_wrist_3_y'],   frame['gripper_wrist_3_z']])
    Tool0 = np.array([frame['robot_tool0_x'], frame['robot_tool0_y'], frame['robot_tool0_z']])

    # ── Elevated Final Robot Chain ──────────────────────────────────────
    C_elevado   = np.array([frame.get('elbow_elevated_x', frame['robot_elbow_def_x']), frame.get('elbow_elevated_y', frame['robot_elbow_def_y']), frame.get('elbow_elevated_z', frame['robot_elbow_def_z'])])
    W1_elevado  = np.array([frame.get('wrist_1_elevated_x', frame['gripper_wrist_1_x']), frame.get('wrist_1_elevated_y', frame['gripper_wrist_1_y']), frame.get('wrist_1_elevated_z', frame['gripper_wrist_1_z'])])
    W2_elevado  = np.array([frame.get('wrist_2_elevated_x', frame['gripper_wrist_2_x']), frame.get('wrist_2_elevated_y', frame['gripper_wrist_2_y']), frame.get('wrist_2_elevated_z', frame['gripper_wrist_2_z'])])
    W3_elevado  = np.array([frame.get('wrist_3_elevated_x', frame['gripper_wrist_3_x']), frame.get('wrist_3_elevated_y', frame['gripper_wrist_3_y']), frame.get('wrist_3_elevated_z', frame['gripper_wrist_3_z'])])
    Tool0_elevado = np.array([frame.get('tool0_elevated_x', frame['robot_tool0_x']), frame.get('tool0_elevated_y', frame['robot_tool0_y']), frame.get('tool0_elevated_z', frame['robot_tool0_z'])])
    TCP_elevado   = np.array([frame.get('tcp_elevated_x', frame['robot_tcp_target_x']), frame.get('tcp_elevated_y', frame['robot_tcp_target_y']), frame.get('tcp_elevated_z', frame['robot_tcp_target_z'])])

    W_mag = np.linalg.norm(W)
    if W_mag > 1e-6:
        u      = normalize(W)
        v      = normalize(H_falso     - np.dot(H_falso,     u) * u)
        n      = np.cross(u, v)
        v_vert = normalize(H_falso_rot - np.dot(H_falso_rot, u) * u)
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
        C_elevado_d = derot(C_elevado)
        W1_elevado_d = derot(W1_elevado)
        W2_elevado_d = derot(W2_elevado)
        W3_elevado_d = derot(W3_elevado)
        Tool0_elevado_d = derot(Tool0_elevado)
        TCP_elevado_d = derot(TCP_elevado)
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
        C_elevado_d = C_elevado
        W1_elevado_d = W1_elevado
        W2_elevado_d = W2_elevado
        W3_elevado_d = W3_elevado
        Tool0_elevado_d = Tool0_elevado
        TCP_elevado_d = TCP_elevado

    pts_rot = {
        'real_human':  np.vstack([P, H_real_rot, W, TCP_rot]),
        'false_human': np.vstack([P, H_falso_rot, W, TCP_rot]),
        'initial_robot':      np.vstack([P, H_rob, C_rob,  W1_rob, W2_rob, W3_rob, TCP_ik]),
        'final_robot_no_gripper':      np.vstack([P, H_rob, C_rot,  W1f,    W2f,    W3f,    Tool0]),
        'final_robot_with_gripper':      np.vstack([P, H_rob, C_final,  W1_gripper,    W2_gripper,    W3_gripper,  Tool0,  TCP_ref]),
        'elevated_final_robot':          np.vstack([P, H_rob, C_elevado, W1_elevado, W2_elevado, W3_elevado, Tool0_elevado, TCP_elevado]),
    }
    pts_orig = {
        'real_human':  np.vstack([P, H_real, W, TCP]),
        'false_human': np.vstack([P, H_falso, W, TCP]),
        'initial_robot':      np.vstack([P, H_rob_d, C_rob_d,  W1_rob_d, W2_rob_d, W3_rob_d, TCP_ik_d]),
        'final_robot_no_gripper':      np.vstack([P, H_rob_d, C_rot_d,  W1f_d,    W2f_d,    W3f_d,    Tool0_d]),
        'final_robot_with_gripper':      np.vstack([P, H_rob_d, C_final_d,  W1_gripper_d,    W2_gripper_d,    W3_gripper_d,  Tool0_d,  TCP_ref_d]),
        'elevated_final_robot':          np.vstack([P, H_rob_d, C_elevado_d, W1_elevado_d, W2_elevado_d, W3_elevado_d, Tool0_elevado_d, TCP_elevado_d]),
    }
    return pts_rot, pts_orig

def setup_ax(ax, title, azimuthal=False):
    ax.set_title('', fontsize=10)
    ax.set_xlabel('X (m)', fontsize=8)
    ax.set_ylabel('Y (m)', fontsize=8)
    ax.set_zlabel('Z (m)', fontsize=8)
    ax.set_xlim([-0.8, 0.8])
    ax.set_ylim([-0.8, 0.8])
    ax.set_zlim([-0.2, 1.0])
    ax.tick_params(labelsize=7)
    if azimuthal:
        ax.view_init(elev=90, azim=-90)
        ax.set_zlabel('')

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

if __name__ == '__main__':
    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    trajectories = ["picking", "displacing", "placing"]
    for session, trial_versions in recording_sessions.items():
        for i in trial_versions:
            v_dir = f"v{i:02d}"
            for traj in trajectories:
                script_dir = f"dataset_processing/opensim_ik/segmented_trajectories/cartesian_transformed/{session}/{v_dir}"
                csv_file = os.path.join(script_dir, f'{traj}.csv')

                if not os.path.exists(csv_file):
                    continue

                data = load_data(csv_file)

                fig = plt.figure(figsize=(8, 8))
                ax2 = fig.add_subplot(projection='3d')
                setup_ax(ax2, '3D Workspace')
                lines_orig = make_lines(ax2)

                def animate(frame_idx):
                    _, pts_orig = get_points_for_frame(data[frame_idx])
                    update_lines(lines_orig, pts_orig)
                    return lines_orig

                fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
                print(f"Generating GIF animation for {session}/{v_dir}/{traj}...")
                ani = animation.FuncAnimation(fig, animate, frames=len(data), interval=50, blit=False)
                graphs_dir = f"generated_figures/sessions/{session}/{v_dir}/skeleton_silhouettes/{traj}"
                os.makedirs(graphs_dir, exist_ok=True)

                out = os.path.join(graphs_dir, f'silhouettes_{traj}_animation.gif')
                ani.save(out, writer='pillow', fps=20)
                print(f"Animation saved to: {out}")
                plt.close(fig)

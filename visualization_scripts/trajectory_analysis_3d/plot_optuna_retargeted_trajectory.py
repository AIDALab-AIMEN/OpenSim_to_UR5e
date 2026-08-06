import csv
import glob
import os
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

def load_data(filepath):
    with open(filepath, 'r') as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

def get_points_for_frame(ref_frame, opt_frame):
    H_ref   = np.array([ref_frame.get('robot_shoulder_x', 0), ref_frame.get('robot_shoulder_y', 0), ref_frame.get('robot_shoulder_z', 0)])
    C_ref   = np.array([ref_frame.get('robot_elbow_def_x', 0), ref_frame.get('robot_elbow_def_y', 0), ref_frame.get('robot_elbow_def_z', 0)])
    W1_ref  = np.array([ref_frame.get('gripper_wrist_1_x', 0), ref_frame.get('gripper_wrist_1_y', 0), ref_frame.get('gripper_wrist_1_z', 0)])
    W2_ref  = np.array([ref_frame.get('gripper_wrist_2_x', W1_ref[0]), ref_frame.get('gripper_wrist_2_y', W1_ref[1]), ref_frame.get('gripper_wrist_2_z', W1_ref[2])])
    W3_ref  = np.array([ref_frame.get('gripper_wrist_3_x', W2_ref[0]), ref_frame.get('gripper_wrist_3_y', W2_ref[1]), ref_frame.get('gripper_wrist_3_z', W2_ref[2])])
    Tool_ref = np.array([ref_frame.get('robot_tool0_x', 0), ref_frame.get('robot_tool0_y', 0), ref_frame.get('robot_tool0_z', 0)])
    TCP_ref = np.array([ref_frame.get('robot_tcp_target_x', 0), ref_frame.get('robot_tcp_target_y', 0), ref_frame.get('robot_tcp_target_z', 0)])
    
    H_opt   = np.array([opt_frame['Shoulder_X'], opt_frame['Shoulder_Y'], opt_frame['Shoulder_Z']])
    C_opt   = np.array([opt_frame['Elbow_X'], opt_frame['Elbow_Y'], opt_frame['Elbow_Z']])
    W1_opt  = np.array([opt_frame['Wrist1_X'], opt_frame['Wrist1_Y'], opt_frame['Wrist1_Z']])
    W2_opt  = np.array([opt_frame['Wrist2_X'], opt_frame['Wrist2_Y'], opt_frame['Wrist2_Z']])
    W3_opt  = np.array([opt_frame['Wrist3_X'], opt_frame['Wrist3_Y'], opt_frame['Wrist3_Z']])
    Tool0_opt = np.array([opt_frame['Tool0_X'], opt_frame['Tool0_Y'], opt_frame['Tool0_Z']])
    TCP_opt = np.array([opt_frame['TCP_X'], opt_frame['TCP_Y'], opt_frame['TCP_Z']])

    Base_opt = np.array([opt_frame['Base_X'], opt_frame['Base_Y'], opt_frame['Base_Z']])

    pts = {
        'reference': np.vstack([H_ref, C_ref, W1_ref, W2_ref, W3_ref, Tool_ref, TCP_ref]),
        'optimized': np.vstack([Base_opt, H_opt, C_opt, W1_opt, W2_opt, W3_opt, Tool0_opt, TCP_opt])
    }
    return pts

def setup_ax(ax):
    ax.set_title('', fontsize=10)
    ax.set_xlabel('X (m)', fontsize=8)
    ax.set_ylabel('Y (m)', fontsize=8)
    ax.set_zlabel('Z (m)', fontsize=8)
    ax.set_xlim([-0.8, 0.8])
    ax.set_ylim([-0.8, 0.8])
    ax.set_zlim([-0.2, 1.0])
    ax.tick_params(labelsize=6)

def make_lines(ax):
    styles = [
        ('o', '--', 'gray', 1.5, 'Reference (Target)'),
        ('s', '-', 'green', 2.0, 'Optimized Robot')
    ]
    lines = []
    for marker, ls, color, lw, label in styles:
        l, = ax.plot([], [], [], marker=marker, linestyle=ls, color=color,
                     linewidth=lw, markersize=5, label=label)
        lines.append(l)
    ax.legend(fontsize=9, loc='upper right')
    return lines

def update_lines(lines, pts):
    names = ['reference', 'optimized']
    for line, name in zip(lines, names):
        arr = pts[name]
        line.set_data(arr[:, 0], arr[:, 1])
        line.set_3d_properties(arr[:, 2])

def find_latest_trajectory_file(base_dir, traj_name):
    pattern = os.path.join(base_dir, f"{traj_name}_robot_trajectory_*.csv")
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=os.path.getmtime)

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))

    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    trajectories = ["picking", "displacing", "placing"]

    for session, trial_versions in recording_sessions.items():
        for idx in trial_versions:
            v_dir = f"v{idx:02d}"
            for traj in trajectories:
                folder_dir = os.path.join(repo_root, "data", "intermediate_retargeted_dataset", "optuna_runs", session, v_dir, traj)
                if not os.path.exists(folder_dir):
                    folder_dir = os.path.join(repo_root, "data", "intermediate_retargeted_dataset", "optuna_runs", session, v_dir)
                
                ref_file = os.path.join(folder_dir, f'{traj}.csv')
                opt_file = find_latest_trajectory_file(folder_dir, traj)

                if not os.path.exists(ref_file) or not opt_file:
                    continue
                
                print(f"Generating animation for {session}/{v_dir} - {traj}")
                ref_data = load_data(ref_file)
                opt_data = load_data(opt_file)
                min_len = min(len(ref_data), len(opt_data))
                
                fig = plt.figure(figsize=(8, 8))
                ax = fig.add_subplot(projection='3d')
                setup_ax(ax)
                lines = make_lines(ax)

                def animate(frame_idx):
                    pts = get_points_for_frame(ref_data[frame_idx], opt_data[frame_idx])
                    update_lines(lines, pts)
                    return lines

                fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
                ani = animation.FuncAnimation(fig, animate, frames=min_len, interval=50, blit=False)
                
                out_dir = os.path.join(repo_root, "generated_figures", "sessions", session, v_dir, "skeleton_silhouettes", traj)
                os.makedirs(out_dir, exist_ok=True)

                out_name = os.path.basename(opt_file).replace('.csv', '_animation.gif')
                out_path = os.path.join(out_dir, out_name)
                
                ani.save(out_path, writer='pillow', fps=20)
                plt.close(fig)
                print(f"  Animation saved to: {out_path}\n")

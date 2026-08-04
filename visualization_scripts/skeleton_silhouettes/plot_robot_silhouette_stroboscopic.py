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

def get_points_for_frame(frame):
    """Extracts target robot joint points for a single frame."""
    P = np.zeros(3)

    H_real      = np.array([frame['hombro_x'],               frame['hombro_y'],               frame['hombro_z']])
    H_falso     = np.array([frame['hombro_falso_x'],         frame['hombro_falso_y'],         frame['hombro_falso_z']])
    H_falso_rot = np.array([frame['hombro_falso_rotado_x'],  frame['hombro_falso_rotado_y'],  frame['hombro_falso_rotado_z']])
    W           = np.array([frame['muñeca_x'],               frame['muñeca_y'],               frame['muñeca_z']])
    TCP         = np.array([frame['tcp_x'],                  frame['tcp_y'],                  frame['tcp_z']])

    H_rob   = np.array([frame['hombro_robot_x'],   frame['hombro_robot_y'],   frame['hombro_robot_z']])

    C_elevado   = np.array([frame.get('codo_elevado_x', frame['codo_robot_def_x']), frame.get('codo_elevado_y', frame['codo_robot_def_y']), frame.get('codo_elevado_z', frame['codo_robot_def_z'])])
    W1_elevado  = np.array([frame.get('muñeca_1_elevada_x', frame['muñeca_1_gripper_x']), frame.get('muñeca_1_elevada_y', frame['muñeca_1_gripper_y']), frame.get('muñeca_1_elevada_z', frame['muñeca_1_gripper_z'])])
    W2_elevado  = np.array([frame.get('muñeca_2_elevada_x', frame['muñeca_2_gripper_x']), frame.get('muñeca_2_elevada_y', frame['muñeca_2_gripper_y']), frame.get('muñeca_2_elevada_z', frame['muñeca_2_gripper_z'])])
    W3_elevado  = np.array([frame.get('muñeca_3_elevada_x', frame['muñeca_3_gripper_x']), frame.get('muñeca_3_elevada_y', frame['muñeca_3_gripper_y']), frame.get('muñeca_3_elevada_z', frame['muñeca_3_gripper_z'])])
    Tool0_elevado = np.array([frame.get('tool0_elevado_x', frame['tool0_robot_x']), frame.get('tool0_elevado_y', frame['tool0_robot_y']), frame.get('tool0_elevado_z', frame['tool0_robot_z'])])
    TCP_elevado   = np.array([frame.get('tcp_elevado_x', frame['tcp_robot_objetivo_x']), frame.get('tcp_elevado_y', frame['tcp_robot_objetivo_y']), frame.get('tcp_elevado_z', frame['tcp_robot_objetivo_z'])])

    W_mag = np.linalg.norm(W)
    if W_mag > 1e-6:
        u      = normalize(W)
        v      = normalize(H_falso     - np.dot(H_falso,     u) * u)
        v_vert = normalize(H_falso_rot - np.dot(H_falso_rot, u) * u)
        n_vert = np.cross(u, v_vert)

        def derot(pt):
            return np.dot(pt, u)*u + np.dot(pt, v_vert)*v + np.dot(pt, n_vert)*n_vert

        H_rob_d   = derot(H_rob)
        C_elevado_d = derot(C_elevado)
        W1_elevado_d = derot(W1_elevado)
        W2_elevado_d = derot(W2_elevado)
        W3_elevado_d = derot(W3_elevado)
        Tool0_elevado_d = derot(Tool0_elevado)
        TCP_elevado_d = derot(TCP_elevado)
    else:
        H_rob_d = H_rob
        C_elevado_d = C_elevado
        W1_elevado_d = W1_elevado
        W2_elevado_d = W2_elevado
        W3_elevado_d = W3_elevado
        Tool0_elevado_d = Tool0_elevado
        TCP_elevado_d = TCP_elevado

    pts_orig = {
        'robot_final_elevado': np.vstack([P, H_rob_d, C_elevado_d, W1_elevado_d, W2_elevado_d, W3_elevado_d, Tool0_elevado_d, TCP_elevado_d]),
    }
    return pts_orig

def setup_ax(ax):
    ax.set_xlim([-0.8, 0.8])
    ax.set_ylim([-0.8, 0.8])
    ax.set_zlim([-0.2, 1.0])
    ax.set_axis_off()

if __name__ == '__main__':
    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    trajectories = ["picking", "displacing", "placing"]

    for session, trial_versions in recording_sessions.items():
        for i in trial_versions:
            v_dir = f"v{i:02d}"
            for traj in trajectories:
                script_dir = f"dataset_processing/opensim_ik/segmented_trajectories/cartesian_transformed/{session}/{v_dir}"
                archivo_csv = os.path.join(script_dir, f'{traj}.csv')

                if not os.path.exists(archivo_csv):
                    continue

                data = load_data(archivo_csv)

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

                    pts_orig = get_points_for_frame(data[idx])
                    arr = pts_orig['robot_final_elevado']
                    
                    alpha = min_alpha + (max_alpha - min_alpha) * (idx / max(1, num_frames - 1))
                    lw = 3.0 if idx == num_frames - 1 else 1.5
                    
                    ax2.plot(arr[:, 0], arr[:, 1], arr[:, 2], 
                             marker='p', linestyle='-', color='magenta', 
                             linewidth=lw, alpha=alpha, markersize=4)
                             
                    if is_last:
                        break

                graphs_dir = f"generated_figures/sessions/{session}/{v_dir}/skeleton_silhouettes/{traj}"
                os.makedirs(graphs_dir, exist_ok=True)

                out = os.path.join(graphs_dir, f'single_silhouette_{traj}_stroboscopic.png')
                plt.savefig(out, transparent=True, bbox_inches='tight', pad_inches=0, dpi=300)
                print(f"Stroboscopic image saved to: {out}")
                plt.close(fig)

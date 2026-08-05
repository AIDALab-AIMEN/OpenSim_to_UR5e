import csv
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

def load_data(filepath):
    with open(filepath, 'r') as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

def get_points_for_frame(frame):
    """Extracts virtual human joint points for a single frame."""
    P = np.zeros(3)

    H_falso_rot = np.array([frame['auxiliar_vertical_shoulder_x'],  frame['auxiliar_vertical_shoulder_y'],  frame['auxiliar_vertical_shoulder_z']])
    W           = np.array([frame['wrist_x'],               frame['wrist_y'],               frame['wrist_z']])
    TCP_rot     = np.array([frame['tcp_vertical_x'],           frame['tcp_vertical_y'],           frame['tcp_vertical_z']])

    return {
        'virtual_human': np.vstack([P, H_falso_rot, W, TCP_rot])
    }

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
                
                print(f"Generating stroboscopic silhouette image (virtual human) for {session}/{v_dir}/{traj}...")
                
                num_frames = len(data)
                min_alpha = 0.05
                max_alpha = 1.0
                step = max(1, num_frames // 35) 
                
                for idx in range(0, num_frames, step):
                    is_last = (idx >= num_frames - step)
                    if is_last:
                        idx = num_frames - 1

                    pts = get_points_for_frame(data[idx])
                    arr = pts['virtual_human']
                    
                    alpha = min_alpha + (max_alpha - min_alpha) * (idx / max(1, num_frames - 1))
                    lw = 3.0 if idx == num_frames - 1 else 1.5
                    
                    ax2.plot(arr[:, 0], arr[:, 1], arr[:, 2], 
                             marker='s', linestyle='-', color='cornflowerblue', 
                             linewidth=lw, alpha=alpha, markersize=4)
                             
                    if is_last:
                        break

                graphs_dir = f"generated_figures/sessions/{session}/{v_dir}/skeleton_silhouettes/{traj}"
                os.makedirs(graphs_dir, exist_ok=True)

                out = os.path.join(graphs_dir, f'single_virtual_human_{traj}_stroboscopic.png')
                plt.savefig(out, transparent=True, bbox_inches='tight', pad_inches=0, dpi=300)
                print(f"Stroboscopic image saved to: {out}")
                plt.close(fig)

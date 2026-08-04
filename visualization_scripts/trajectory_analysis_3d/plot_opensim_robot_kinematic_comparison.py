import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}

for session, trial_versions in recording_sessions.items():
    for idx in trial_versions:
        v_dir = f"v{idx:02d}"
        csv_path = f'dataset_processing/opensim_ik/full_trajectories/joint_csv/{session}/{v_dir}/ik_kinematics_v3.csv'
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)

        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        body_points = {
            'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z'),
            'Shoulder': ('Hombro_R_Robot_X', 'Hombro_R_Robot_Y', 'Hombro_R_Robot_Z'),
            'Elbow': ('Codo_R_Robot_X', 'Codo_R_Robot_Y', 'Codo_R_Robot_Z'),
            'Wrist': ('Muneca_R_Robot_X', 'Muneca_R_Robot_Y', 'Muneca_R_Robot_Z')
        }

        colors = {'Pelvis': 'red', 'Shoulder': 'blue', 'Elbow': 'green', 'Wrist': 'orange'}

        for name, (x_col, y_col, z_col) in body_points.items():
            if x_col in df.columns:
                ax.plot(df[x_col], df[y_col], df[z_col], label=name, color=colors[name], linewidth=2, alpha=0.7)
                ax.scatter(df[x_col].iloc[0], df[y_col].iloc[0], df[z_col].iloc[0], color=colors[name], s=50, marker='o')
                ax.scatter(df[x_col].iloc[-1], df[y_col].iloc[-1], df[z_col].iloc[-1], color=colors[name], s=50, marker='s')

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('3D Body Point Trajectories (Robot Frame)')
        ax.legend()
        ax.grid(True)

        out_dir = f"generated_figures/sessions/{session}/{v_dir}/trajectory_analysis_3d/full_trajectory"
        os.makedirs(out_dir, exist_ok=True)

        plt.savefig(f'{out_dir}/trajectories_3d.png', dpi=150, bbox_inches='tight')

        for angle in [0, 90]:
            ax.view_init(elev=20, azim=angle)
            plt.savefig(f'{out_dir}/trajectories_3d_angle_{angle}.png', dpi=150, bbox_inches='tight')

        plt.close()

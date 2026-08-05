import os
import pandas as pd
import plotly.graph_objects as go

recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}

for session, trial_versions in recording_sessions.items():
    for idx in trial_versions:
        v_dir = f"v{idx:02d}"
        csv_path = f'dataset_processing/opensim_ik/full_trajectories/joint_csv/{session}/{v_dir}/ik_kinematics_v3.csv'
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)

        body_points = {
            'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z'),
            'Right Shoulder': ('Shoulder_R_Robot_X', 'Shoulder_R_Robot_Y', 'Shoulder_R_Robot_Z'),
            'Right Elbow': ('Elbow_R_Robot_X', 'Elbow_R_Robot_Y', 'Elbow_R_Robot_Z'),
            'Right Wrist': ('Wrist_R_Robot_X', 'Wrist_R_Robot_Y', 'Wrist_R_Robot_Z')
        }

        fig = go.Figure()

        for name, (x, y, z) in body_points.items():
            if x in df.columns:
                fig.add_trace(go.Scatter3d(
                    x=df[x], y=df[y], z=df[z],
                    mode='lines+markers',
                    name=name,
                    line=dict(width=3),
                    marker=dict(size=2),
                    opacity=0.8
                ))

        fig.update_layout(
            title='Interactive 3D Body Point Trajectories',
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)',
                aspectmode='data'
            ),
            width=1000,
            height=800
        )

        out_dir = f"generated_figures/sessions/{session}/{v_dir}/trajectory_analysis_3d/full_trajectory"
        os.makedirs(out_dir, exist_ok=True)
            
        fig.write_html(f"{out_dir}/interactive_3d_trajectories.html")

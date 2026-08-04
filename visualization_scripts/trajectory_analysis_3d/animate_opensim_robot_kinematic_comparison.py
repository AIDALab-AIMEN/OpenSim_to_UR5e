import os
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
segments = ["picking", "displacing", "placing"]

for session, trial_versions in recording_sessions.items():
    for idx in trial_versions:
        v_dir = f"v{idx:02d}"
        for part in segments:
            archivo_csv = f'dataset_processing/opensim_ik/segmented_trajectories/joint_csv/{session}/{v_dir}/{part}.csv'

            if not os.path.exists(archivo_csv):
                continue

            df = pd.read_csv(archivo_csv)

            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')

            puntos = {
                'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z', 'red', 'o'),
                'Shoulder': ('Hombro_R_Robot_X', 'Hombro_R_Robot_Y', 'Hombro_R_Robot_Z', 'blue', 's'),
                'Elbow': ('Codo_R_Robot_X', 'Codo_R_Robot_Y', 'Codo_R_Robot_Z', 'green', '^'),
                'Wrist': ('Muneca_R_Robot_X', 'Muneca_R_Robot_Y', 'Muneca_R_Robot_Z', 'orange', 'd'),
                'TCP': ('TCP_R_Robot_X', 'TCP_R_Robot_Y', 'TCP_R_Robot_Z', 'purple', 'x')
            }

            trazadores = {}
            for name, (x, y, z, color, marker) in puntos.items():
                if x in df.columns:
                    trazadores[name], = ax.plot([], [], [], color=color, linewidth=2, alpha=0.7, label=name)
                    trazadores[name + '_point'], = ax.plot([], [], [], marker=marker, color=color, 
                                                            markersize=8, linestyle='none')

            todas_x, todas_y, todas_z = [], [], []
            for name, (x, y, z, color, marker) in puntos.items():
                if x in df.columns:
                    todas_x.extend(df[x])
                    todas_y.extend(df[y])
                    todas_z.extend(df[z])

            if todas_x:
                ax.set_xlim(min(todas_x), max(todas_x))
                ax.set_ylim(min(todas_y), max(todas_y))
                ax.set_zlim(min(todas_z), max(todas_z))

            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.set_title(f'Temporal Evolution of Body Points ({part.capitalize()})')
            ax.legend()
            ax.grid(True)

            time_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes, fontsize=12, 
                                bbox=dict(boxstyle='round', facecolor='white'))

            def animate(frame):
                for name, (x, y, z, color, marker) in puntos.items():
                    if x in df.columns and name in trazadores:
                        x_data = df[x].iloc[:frame+1]
                        y_data = df[y].iloc[:frame+1]
                        z_data = df[z].iloc[:frame+1]

                        trazadores[name].set_data(x_data, y_data)
                        trazadores[name].set_3d_properties(z_data)

                        trazadores[name + '_point'].set_data([x_data.iloc[-1]], [y_data.iloc[-1]])
                        trazadores[name + '_point'].set_3d_properties([z_data.iloc[-1]])

                time_text.set_text(f'Time: {df["Time"].iloc[frame]:.3f} s')
                return list(trazadores.values()) + [time_text]

            total_time = df['Time'].iloc[-1] - df['Time'].iloc[0]
            num_frames = len(df)
            fps = num_frames / total_time if total_time > 0 else 20

            anim = FuncAnimation(fig, animate, frames=len(df), interval=1000/fps, blit=False, repeat=True)
            out_dir = f'generated_figures/sessions/{session}/{v_dir}/trajectory_analysis_3d/{part}'
            os.makedirs(out_dir, exist_ok=True)
            anim.save(f'{out_dir}/trajectory_{part}.gif', writer=PillowWriter(fps=fps))
            print(f"GIF saved to '{out_dir}/trajectory_{part}.gif'")
            plt.close()

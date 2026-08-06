import csv
import glob
import os
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

point_marker_info = {
    'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z', 'red', 'o'),
    'Shoulder': ('Shoulder_R_Robot_X', 'Shoulder_R_Robot_Y', 'Shoulder_R_Robot_Z', 'blue', 's'),
    'Elbow': ('Elbow_R_Robot_X', 'Elbow_R_Robot_Y', 'Elbow_R_Robot_Z', 'green', '^'),
    'Wrist': ('Wrist_R_Robot_X', 'Wrist_R_Robot_Y', 'Wrist_R_Robot_Z', 'orange', 'd'),
    'TCP': ('TCP_R_Robot_X', 'TCP_R_Robot_Y', 'TCP_R_Robot_Z', 'purple', 'x')
}

def read_joint_trajectory(csv_file, x_col, y_col, z_col):
    time_seq = []
    x_seq, y_seq, z_seq = [], [], []
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if x_col in row and y_col in row and z_col in row:
                try:
                    t = float(row['Time'])
                    x = float(row[x_col])
                    y = float(row[y_col])
                    z = float(row[z_col])
                    time_seq.append(t)
                    x_seq.append(x)
                    y_seq.append(y)
                    z_seq.append(z)
                except (ValueError, TypeError):
                    pass
    return np.array(time_seq), np.array(x_seq), np.array(y_seq), np.array(z_seq)

def generate_movement_analysis(base_dir, version_folders, movement_type, num_points=100):
    joint_data = {joint: [] for joint in point_marker_info.keys()}
    
    for i in version_folders:
        folder = os.path.join(base_dir, f"v{i:02d}")
        csv_file = os.path.join(folder, f"{movement_type}.csv")
        if not os.path.exists(csv_file):
            continue
            
        for joint, (x_col, y_col, z_col, _, _) in point_marker_info.items():
            t, x, y, z = read_joint_trajectory(csv_file, x_col, y_col, z_col)
            if len(t) > 1:
                t_norm = (t - t[0]) / (t[-1] - t[0])
                t_target = np.linspace(0, 1, num_points)
                x_interp = np.interp(t_target, t_norm, x)
                y_interp = np.interp(t_target, t_norm, y)
                z_interp = np.interp(t_target, t_norm, z)
                joint_data[joint].append(np.column_stack((x_interp, y_interp, z_interp)))
                
    return joint_data

def plot_trajectory_analysis(ax, joint_data):
    mean_trajectories = {}
    
    for joint, trajectories in joint_data.items():
        if not trajectories:
            continue
        
        color = point_marker_info[joint][3]
        marker = point_marker_info[joint][4]
        
        data = np.array(trajectories) 
        mean_traj = np.mean(data, axis=0)
        mean_trajectories[joint] = mean_traj
        
        max_traj = np.max(data, axis=0)
        min_traj = np.min(data, axis=0)
        
        ax.plot(mean_traj[:, 0], mean_traj[:, 1], mean_traj[:, 2], 
                color=color, linewidth=3, label=f'{joint} Mean')
        
        ax.scatter(mean_traj[::10, 0], mean_traj[::10, 1], mean_traj[::10, 2], 
                color=color, marker=marker, s=50)
        
        ax.plot(max_traj[:, 0], max_traj[:, 1], max_traj[:, 2], 
                color=color, linewidth=1, alpha=0.3, linestyle='--')
        ax.plot(min_traj[:, 0], min_traj[:, 1], min_traj[:, 2], 
                color=color, linewidth=1, alpha=0.3, linestyle='--')
        
        for j in range(0, len(mean_traj), 5):
            ax.plot([min_traj[j, 0], max_traj[j, 0]], 
                    [min_traj[j, 1], max_traj[j, 1]], 
                    [min_traj[j, 2], max_traj[j, 2]], 
                    color=color, alpha=0.1)

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.legend()
    ax.grid(True)
    
    return mean_trajectories

def generate_mean_trajectory_gif(mean_trajectories, output_path, mov_name, num_points=100, fps=20):
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    tracers = {}
    for name in mean_trajectories.keys():
        color = point_marker_info[name][3]
        marker = point_marker_info[name][4]
        tracers[name], = ax.plot([], [], [], color=color, linewidth=2, alpha=0.7, label=name)
        tracers[name + '_point'], = ax.plot([], [], [], marker=marker, color=color, 
                                             markersize=8, linestyle='none')
    
    all_x, all_y, all_z = [], [], []
    for name, mean_traj in mean_trajectories.items():
        all_x.extend(mean_traj[:, 0])
        all_y.extend(mean_traj[:, 1])
        all_z.extend(mean_traj[:, 2])
    
    margin = 0.05
    ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
    ax.set_ylim(min(all_y) - margin, max(all_y) + margin)
    ax.set_zlim(min(all_z) - margin, max(all_z) + margin)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Temporal Evolution - Mean Trajectory - {mov_name.capitalize()}')
    ax.legend()
    ax.grid(True)
    
    progress_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes, fontsize=12, 
                                bbox=dict(boxstyle='round', facecolor='white'))
    
    def animate(frame):
        for name, mean_traj in mean_trajectories.items():
            x_data = mean_traj[:frame+1, 0]
            y_data = mean_traj[:frame+1, 1]
            z_data = mean_traj[:frame+1, 2]
            
            tracers[name].set_data(x_data, y_data)
            tracers[name].set_3d_properties(z_data)
            
            tracers[name + '_point'].set_data([x_data[-1]], [y_data[-1]])
            tracers[name + '_point'].set_3d_properties([z_data[-1]])
        
        pct = (frame + 1) / num_points * 100
        progress_text.set_text(f'Progress: {pct:.0f}%')
        return list(tracers.values()) + [progress_text]
    
    print(f"  Generating GIF with {num_points} frames at {fps} FPS...")
    anim = FuncAnimation(fig, animate, frames=num_points, interval=1000/fps, blit=False, repeat=True)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    print(f"  -> GIF saved to {output_path}")
    plt.close()

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, "../../dataset_processing/opensim_ik/segmented_trajectories/joint_csv"))
    
    apr_8_evens = [i for i in range(1, 16) if i % 2 == 0]
    apr_8_odds = [i for i in range(1, 16) if i % 2 == 1]
    may_4_evens = [i for i in range(1, 86) if i % 2 == 0]
    may_4_odds = [i for i in range(1, 86) if i % 2 == 1]

    dates_evens = {"session_20260408": apr_8_evens, "session_20260504": may_4_evens}
    dates_odds = {"session_20260408": apr_8_odds, "session_20260504": may_4_odds}
    dates = [dates_evens, dates_odds]

    output_dir = os.path.abspath(os.path.join(current_dir, "../../generated_figures/3d_point_clouds"))
    os.makedirs(output_dir, exist_ok=True)
    
    movements = ['displacing', 'picking', 'placing']
    
    for mov in movements:
        for date_dict in dates:
            for date_str, versions in date_dict.items():
                print(f"--- Generating 3D point cloud analysis for: {mov} ({date_str}) ---")
                side = "left" if date_dict[date_str][0] % 2 == 0 else "right"
                arm_dir = "left_arm" if side == "left" else "right_arm"
                target_out_dir = os.path.join(output_dir, date_str, mov, arm_dir)
                os.makedirs(target_out_dir, exist_ok=True)
                joint_data = generate_movement_analysis(os.path.join(base_dir, date_str), versions, mov)
                
                fig = plt.figure(figsize=(12, 10))
                ax = fig.add_subplot(111, projection='3d')
                ax.set_title(f'Mean Trajectory and Bounding Envelope - {mov.capitalize()}')
                
                mean_trajectories = plot_trajectory_analysis(ax, joint_data)

                output_plot = os.path.join(target_out_dir, f"{mov}_{side}_trajectory_analysis.png")
                plt.savefig(output_plot, dpi=300, bbox_inches='tight')
                print(f"  -> Plot saved to {output_plot}")
                
                for angle in [0, 90]:
                    ax.view_init(elev=20, azim=angle)
                    rotated_path = os.path.join(target_out_dir, f"{mov}_{side}_trajectory_analysis_angle_{angle}.png")
                    plt.savefig(rotated_path, dpi=300, bbox_inches='tight')
                    print(f"  -> Azimuth view {angle}° saved to {rotated_path}")
                
                ax.view_init(elev=90, azim=0)
                top_path = os.path.join(target_out_dir, f"{mov}_{side}_trajectory_analysis_top.png")
                plt.savefig(top_path, dpi=300, bbox_inches='tight')
                print(f"  -> Top view saved to {top_path}")
                
                plt.close()
                
                if mean_trajectories:
                    gif_path = os.path.join(target_out_dir, f"{mov}_{side}_trajectory_mean_animation.gif")
                    generate_mean_trajectory_gif(mean_trajectories, gif_path, mov)

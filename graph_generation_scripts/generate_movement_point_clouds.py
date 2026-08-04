import os
import glob
import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter

# Código de colores y marcadores del script original
puntos_info = {
    'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z', 'red', 'o'),
    'Hombro': ('Hombro_R_Robot_X', 'Hombro_R_Robot_Y', 'Hombro_R_Robot_Z', 'blue', 's'),
    'Codo': ('Codo_R_Robot_X', 'Codo_R_Robot_Y', 'Codo_R_Robot_Z', 'green', '^'),
    'Muñeca': ('Muneca_R_Robot_X', 'Muneca_R_Robot_Y', 'Muneca_R_Robot_Z', 'orange', 'd'),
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
    joint_data = {joint: [] for joint in puntos_info.keys()}
    
    # for i in range(1, 16):
    for i in version_folders:
        folder = os.path.join(base_dir, f"V{i}")
        csv_file = os.path.join(folder, f"{movement_type}.csv")
        if not os.path.exists(csv_file):
            continue
            
        for joint, (x_col, y_col, z_col, _, _) in puntos_info.items():
            t, x, y, z = read_joint_trajectory(csv_file, x_col, y_col, z_col)
            if len(t) > 1:
                # Interpolar en una base normalizada de 0 a 1 (porcentaje de trayectoria)
                t_norm = (t - t[0]) / (t[-1] - t[0])
                t_target = np.linspace(0, 1, num_points)
                x_interp = np.interp(t_target, t_norm, x)
                y_interp = np.interp(t_target, t_norm, y)
                z_interp = np.interp(t_target, t_norm, z)
                joint_data[joint].append(np.column_stack((x_interp, y_interp, z_interp)))
                
    return joint_data

def plot_trajectory_analysis(ax, joint_data):
    """Dibuja la trayectoria promedio y envolventes en el eje 3D dado.
    Devuelve un diccionario con las trayectorias medias por articulación."""
    mean_trajectories = {}
    
    for joint, trajectories in joint_data.items():
        if not trajectories:
            continue
        
        color = puntos_info[joint][3]
        marker = puntos_info[joint][4]
        
        # Convertir lista a array 3D: (num_trayectorias, num_puntos, 3)
        data = np.array(trajectories) 
        
        # Promedio
        mean_traj = np.mean(data, axis=0)
        mean_trajectories[joint] = mean_traj
        
        # Desviación máxima y mínima para "bandas"
        max_traj = np.max(data, axis=0)
        min_traj = np.min(data, axis=0)
        
        # Dibujar la media con línea gruesa
        ax.plot(mean_traj[:, 0], mean_traj[:, 1], mean_traj[:, 2], 
                color=color, linewidth=3, label=f'{joint} Promedio')
        
        # Dibujar marcadores en la media para identificar fácilmente
        ax.scatter(mean_traj[::10, 0], mean_traj[::10, 1], mean_traj[::10, 2], 
                color=color, marker=marker, s=50)
        
        # Visualizar las bandas marcando máximas desviaciones con líneas más finas y transparentes
        ax.plot(max_traj[:, 0], max_traj[:, 1], max_traj[:, 2], 
                color=color, linewidth=1, alpha=0.3, linestyle='--')
        ax.plot(min_traj[:, 0], min_traj[:, 1], min_traj[:, 2], 
                color=color, linewidth=1, alpha=0.3, linestyle='--')
        
        # Para mayor claridad visual (banda en 3D), unimos max y min con líneas finas tipo "costillas"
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
    """Genera un GIF animado mostrando la evolución temporal de la trayectoria promedio."""
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Inicializar trazadores
    trazadores = {}
    for nombre in mean_trajectories.keys():
        color = puntos_info[nombre][3]
        marker = puntos_info[nombre][4]
        trazadores[nombre], = ax.plot([], [], [], color=color, linewidth=2, alpha=0.7, label=nombre)
        trazadores[nombre + '_punto'], = ax.plot([], [], [], marker=marker, color=color, 
                                                  markersize=8, linestyle='none')
    
    # Configurar límites considerando todos los puntos
    todas_x, todas_y, todas_z = [], [], []
    for nombre, mean_traj in mean_trajectories.items():
        todas_x.extend(mean_traj[:, 0])
        todas_y.extend(mean_traj[:, 1])
        todas_z.extend(mean_traj[:, 2])
    
    margin = 0.05
    ax.set_xlim(min(todas_x) - margin, max(todas_x) + margin)
    ax.set_ylim(min(todas_y) - margin, max(todas_y) + margin)
    ax.set_zlim(min(todas_z) - margin, max(todas_z) + margin)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(f'Evolución temporal - Trayectoria promedio - {mov_name.capitalize()}')
    ax.legend()
    ax.grid(True)
    
    progress_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes, fontsize=12, 
                               bbox=dict(boxstyle='round', facecolor='white'))
    
    def animate(frame):
        for nombre, mean_traj in mean_trajectories.items():
            # Trayectoria hasta el momento
            x_data = mean_traj[:frame+1, 0]
            y_data = mean_traj[:frame+1, 1]
            z_data = mean_traj[:frame+1, 2]
            
            trazadores[nombre].set_data(x_data, y_data)
            trazadores[nombre].set_3d_properties(z_data)
            
            # Posición actual
            trazadores[nombre + '_punto'].set_data([x_data[-1]], [y_data[-1]])
            trazadores[nombre + '_punto'].set_3d_properties([z_data[-1]])
        
        pct = (frame + 1) / num_points * 100
        progress_text.set_text(f'Progreso: {pct:.0f}%')
        return list(trazadores.values()) + [progress_text]
    
    print(f"  Generando GIF con {num_points} frames a {fps} FPS...")
    anim = FuncAnimation(fig, animate, frames=num_points, interval=1000/fps, blit=False, repeat=True)
    anim.save(output_path, writer=PillowWriter(fps=fps))
    print(f"  -> GIF guardado en {output_path}")
    plt.close()

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(current_dir, "../dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory_csv"))
    
    abr_8_pares = [i for i in range(1, 16) if i%2 == 0]
    abr_8_impares = [i for i in range(1, 16) if i%2 == 1]
    may_4_pares = [i for i in range(1, 86) if i%2 == 0]
    may_4_impares = [i for i in range(1, 86) if i%2 == 1]

    # fechas = {"8-abr-2026": [i for i in range(1, 16) if i%2 == 0], "8-abr-2026": [i for i in range(1, 16) if i%2 == 1], "4-may-2026": [i for i in range(1, 86) if i%2 == 0], "4-may-2026": [i for i in range(1, 86) if i%2 == 1]}
    fechas_pares = {"8-abr-2026": abr_8_pares, "4-may-2026": may_4_pares}
    fechas_impares = {"8-abr-2026": abr_8_impares, "4-may-2026": may_4_impares}
    fechas = [fechas_pares, fechas_impares]

    output_dir = os.path.abspath(os.path.join(current_dir, "../graphs/PointClouds"))
    os.makedirs(output_dir, exist_ok=True)
    
    movements = ['displacing', 'picking', 'placing']
    
    for mov in movements:
        for fecha_dict in fechas:
            for fecha, versions in fecha_dict.items():
                print(f"--- Generando análisis para: {mov} ---")

                # Aquí pasamos base_dir, ya que generate_movement_analysis se encarga de iterar por V1-V15 internamente
                os.makedirs(os.path.join(output_dir, fecha), exist_ok=True)
                joint_data = generate_movement_analysis(base_dir + f"/{fecha}", versions, mov)
                
                # ============================================================
                # 1) Gráfico estático principal (vista por defecto)
                # ============================================================
                fig = plt.figure(figsize=(12, 10))
                ax = fig.add_subplot(111, projection='3d')
                ax.set_title(f'Trayectoria promedio y envolvente máxima - {mov.capitalize()}')
                
                mean_trajectories = plot_trajectory_analysis(ax, joint_data)
                
                left_right = "left" if fecha_dict[fecha][0]%2 == 0 else "right"

                output_plot = os.path.join(output_dir, f"{fecha}/{mov}_{left_right}_trajectory_analysis.png")
                plt.savefig(output_plot, dpi=300, bbox_inches='tight')
                print(f"  -> Gráfico guardado en {output_plot}")
                
                # ============================================================
                # 2) Imágenes rotadas (2 ángulos azimutales + vista cenital)
                # ============================================================
                for angle in [0, 90]:
                # for angle in [0, 90, 180, 270]:
                    ax.view_init(elev=20, azim=angle)
                    rotated_path = os.path.join(output_dir, f"{fecha}/{mov}_{left_right}_trajectory_analysis_angulo_{angle}.png")
                    plt.savefig(rotated_path, dpi=300, bbox_inches='tight')
                    print(f"  -> Vista azimut {angle}° guardada en {rotated_path}")
                
                # Vista cenital (desde arriba)
                ax.view_init(elev=90, azim=0)
                cenital_path = os.path.join(output_dir, f"{fecha}/{mov}_{left_right}_trajectory_analysis_cenital.png")
                plt.savefig(cenital_path, dpi=300, bbox_inches='tight')
                print(f"  -> Vista cenital guardada en {cenital_path}")
                
                plt.close()
                
                # ============================================================
                # 3) GIF animado de la trayectoria promedio
                # ============================================================
                if mean_trajectories:
                    gif_path = os.path.join(output_dir, f"{fecha}/{mov}_{left_right}_trajectory_mean_animation.gif")
                    generate_mean_trajectory_gif(mean_trajectories, gif_path, mov)

# if __name__ == "__main__":
#     current_dir = os.path.dirname(os.path.abspath(__file__))
#     base_dir = os.path.join(current_dir, "IRL_Dataset", "IK_processed")
#     output_dir = os.path.join(os.path.dirname(base_dir), "PointClouds")
#     os.makedirs(output_dir, exist_ok=True)
    
#     movements = ['displacing', 'picking', 'placing']
    
#     for mov in movements:
#         print(f"--- Generando análisis para: {mov} ---")
#         # Aquí pasamos base_dir, ya que generate_movement_analysis se encarga de iterar por V1-V15 internamente
#         joint_data = generate_movement_analysis(base_dir, mov)
        
#         # ============================================================
#         # 1) Gráfico estático principal (vista por defecto)
#         # ============================================================
#         fig = plt.figure(figsize=(12, 10))
#         ax = fig.add_subplot(111, projection='3d')
#         ax.set_title(f'Trayectoria promedio y envolvente máxima - {mov.capitalize()}')
        
#         mean_trajectories = plot_trajectory_analysis(ax, joint_data)
        
#         output_plot = os.path.join(output_dir, f"{mov}_trajectory_analysis.png")
#         plt.savefig(output_plot, dpi=300, bbox_inches='tight')
#         print(f"  -> Gráfico guardado en {output_plot}")
        
#         # ============================================================
#         # 2) Imágenes rotadas (4 ángulos azimutales + vista cenital)
#         # ============================================================
#         for angle in [0, 90, 180, 270]:
#             ax.view_init(elev=20, azim=angle)
#             rotated_path = os.path.join(output_dir, f"{mov}_trajectory_analysis_angulo_{angle}.png")
#             plt.savefig(rotated_path, dpi=300, bbox_inches='tight')
#             print(f"  -> Vista azimut {angle}° guardada en {rotated_path}")
        
#         # Vista cenital (desde arriba)
#         ax.view_init(elev=90, azim=0)
#         cenital_path = os.path.join(output_dir, f"{mov}_trajectory_analysis_cenital.png")
#         plt.savefig(cenital_path, dpi=300, bbox_inches='tight')
#         print(f"  -> Vista cenital guardada en {cenital_path}")
        
#         plt.close()
        
#         # ============================================================
#         # 3) GIF animado de la trayectoria promedio
#         # ============================================================
#         if mean_trajectories:
#             gif_path = os.path.join(output_dir, f"{mov}_trajectory_mean_animation.gif")
#             generate_mean_trajectory_gif(mean_trajectories, gif_path, mov)

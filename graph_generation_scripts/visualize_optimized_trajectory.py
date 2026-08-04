import glob
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

def load_data(filepath):
    with open(filepath, 'r') as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

def get_points_for_frame(ref_frame, opt_frame):
    # Puntos de referencia (Objetivo) extraidos de la trayectoria original
    H_ref   = np.array([ref_frame.get('hombro_robot_x', 0), ref_frame.get('hombro_robot_y', 0), ref_frame.get('hombro_robot_z', 0)])
    C_ref   = np.array([ref_frame.get('codo_robot_def_x', 0), ref_frame.get('codo_robot_def_y', 0), ref_frame.get('codo_robot_def_z', 0)])
    W1_ref  = np.array([ref_frame.get('muñeca_1_gripper_x', 0), ref_frame.get('muñeca_1_gripper_y', 0), ref_frame.get('muñeca_1_gripper_z', 0)])
    W2_ref  = np.array([ref_frame.get('muñeca_2_gripper_x', W1_ref[0]), ref_frame.get('muñeca_2_gripper_y', W1_ref[1]), ref_frame.get('muñeca_2_gripper_z', W1_ref[2])])
    W3_ref  = np.array([ref_frame.get('muñeca_3_gripper_x', W2_ref[0]), ref_frame.get('muñeca_3_gripper_y', W2_ref[1]), ref_frame.get('muñeca_3_gripper_z', W2_ref[2])])
    Tool_ref = np.array([ref_frame.get('tool0_robot_x', 0), ref_frame.get('tool0_robot_y', 0), ref_frame.get('tool0_robot_z', 0)])
    TCP_ref = np.array([ref_frame.get('tcp_robot_objetivo_x', 0), ref_frame.get('tcp_robot_objetivo_y', 0), ref_frame.get('tcp_robot_objetivo_z', 0)])
    
    # Puntos del robot optimizado extraidos de la nueva trayectoria
    H_opt   = np.array([opt_frame['Shoulder_X'], opt_frame['Shoulder_Y'], opt_frame['Shoulder_Z']])
    C_opt   = np.array([opt_frame['Elbow_X'], opt_frame['Elbow_Y'], opt_frame['Elbow_Z']])
    W1_opt  = np.array([opt_frame['Wrist1_X'], opt_frame['Wrist1_Y'], opt_frame['Wrist1_Z']])
    W2_opt  = np.array([opt_frame['Wrist2_X'], opt_frame['Wrist2_Y'], opt_frame['Wrist2_Z']])
    W3_opt  = np.array([opt_frame['Wrist3_X'], opt_frame['Wrist3_Y'], opt_frame['Wrist3_Z']])
    Tool0_opt = np.array([opt_frame['Tool0_X'], opt_frame['Tool0_Y'], opt_frame['Tool0_Z']])
    TCP_opt = np.array([opt_frame['TCP_X'], opt_frame['TCP_Y'], opt_frame['TCP_Z']])

    Base_opt = np.array([opt_frame['Base_X'], opt_frame['Base_Y'], opt_frame['Base_Z']])

    pts = {
        'referencia': np.vstack([H_ref, C_ref, W1_ref, W2_ref, W3_ref, Tool_ref, TCP_ref]),
        'optimizado': np.vstack([Base_opt, H_opt, C_opt, W1_opt, W2_opt, W3_opt, Tool0_opt, TCP_opt])
    }
    return pts

def setup_ax(ax, title):
    ax.set_title('', fontsize=10)
    ax.set_xlabel('X', fontsize=8); ax.set_ylabel('Y', fontsize=8); ax.set_zlabel('Z', fontsize=8)
    ax.set_xlim([-0.8, 0.8]); ax.set_ylim([-0.8, 0.8]); ax.set_zlim([-0.2, 1.0])
    ax.tick_params(labelsize=6)

def make_lines(ax):
    styles = [
        ('o', '--', 'gray', 1.5, 'Referencia (Target)'),
        ('s', '-', 'green', 2.0, 'Robot Optimizado')
    ]
    lines = []
    for marker, ls, color, lw, label in styles:
        l, = ax.plot([], [], [], marker=marker, linestyle=ls, color=color,
                     linewidth=lw, markersize=5, label=label)
        lines.append(l)
    ax.legend(fontsize=9, loc='upper right')
    return lines

def update_lines(lines, pts):
    names = ['referencia', 'optimizado']
    for line, name in zip(lines, names):
        arr = pts[name]
        line.set_data(arr[:, 0], arr[:, 1])
        line.set_3d_properties(arr[:, 2])

def find_latest_trajectory_file(base_dir, traj_name):
    pattern = os.path.join(base_dir, f"{traj_name}_trayectoria_robot_*.csv")
    files = glob.glob(pattern)
    if not files:
        return None
    # Devuelve el archivo modificado mas recientemente
    return max(files, key=os.path.getmtime)

if __name__ == '__main__':
    fechas_grabacion = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    trayectorias = ["picking", "displacing", "placing"]

    for fecha, versions in fechas_grabacion.items():
        for i in versions:
            for traj in trayectorias:
                folder_dir = f"data/intermediate_retargeted_dataset/optuna_runs/{fecha}/V{i}"
                
                ref_file = os.path.join(folder_dir, f'{traj}.csv')
                opt_file = find_latest_trajectory_file(folder_dir, traj)

                # Si no existe alguno de los dos, se omite
                if not os.path.exists(ref_file) or not opt_file:
                    continue
                
                print(f"Generando animación para {fecha}/V{i} - {traj}")
                print(f"  Ref: {ref_file}")
                print(f"  Opt: {opt_file}")

                ref_data = load_data(ref_file)
                opt_data = load_data(opt_file)
                
                # Asegurar misma longitud de iteracion (idealmente son identicos en len)
                min_len = min(len(ref_data), len(opt_data))
                
                fig = plt.figure(figsize=(8, 8))
                ax = fig.add_subplot(projection='3d')
                setup_ax(ax, 'Comparación de Siluetas 3D: Referencia vs Robot Optimizado')
                lines = make_lines(ax)

                def animate(frame_idx):
                    pts = get_points_for_frame(ref_data[frame_idx], opt_data[frame_idx])
                    update_lines(lines, pts)
                    time_val = opt_data[frame_idx].get('Time', ref_data[frame_idx].get('Time', 0.0))
                    # fig.suptitle(f'Frame {frame_idx} | t = {time_val:.3f} s\n'
                    #              f'Carpeta: {fecha}/V{i} - {traj}', fontsize=10)
                    return lines

                fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
                ani = animation.FuncAnimation(fig, animate, frames=min_len, interval=50, blit=False)
                
                out_name = os.path.basename(opt_file).replace('.csv', '_animacion.gif')
                out_path = os.path.join(folder_dir, out_name)
                
                ani.save(out_path, writer='pillow', fps=20)
                plt.close(fig)
                print(f"  Animación guardada en: {out_path}\n")

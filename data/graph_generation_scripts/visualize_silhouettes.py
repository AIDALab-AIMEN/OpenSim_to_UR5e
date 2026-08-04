import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v

def load_data(filepath):
    with open(filepath, 'r') as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

def get_points_for_frame(frame):
    """Extrae todos los puntos necesarios para un frame."""
    P = np.zeros(3)

    # ── Puntos humanos ──────────────────────────────────────────────────────
    H_real      = np.array([frame['hombro_x'],               frame['hombro_y'],               frame['hombro_z']])
    H_falso     = np.array([frame['hombro_falso_x'],         frame['hombro_falso_y'],         frame['hombro_falso_z']])
    H_falso_rot = np.array([frame['hombro_falso_rotado_x'],  frame['hombro_falso_rotado_y'],  frame['hombro_falso_rotado_z']])
    W           = np.array([frame['muñeca_x'],               frame['muñeca_y'],               frame['muñeca_z']])
    TCP         = np.array([frame['tcp_x'],                  frame['tcp_y'],                  frame['tcp_z']])
    TCP_rot     = np.array([frame['tcp_rotado_x'],           frame['tcp_rotado_y'],           frame['tcp_rotado_z']])

    # ── Cadena robot Inicial ─────────────────
    H_rob   = np.array([frame['hombro_robot_x'],   frame['hombro_robot_y'],   frame['hombro_robot_z']])
    C_rob   = np.array([frame['codo_robot_x'],     frame['codo_robot_y'],     frame['codo_robot_z']])
    W1_rob  = np.array([frame['muñeca_1_robot_x'], frame['muñeca_1_robot_y'], frame['muñeca_1_robot_z']])
    W2_rob  = np.array([frame['muñeca_2_robot_x'], frame['muñeca_2_robot_y'], frame['muñeca_2_robot_z']])
    W3_rob  = np.array([frame['muñeca_3_robot_x'], frame['muñeca_3_robot_y'], frame['muñeca_3_robot_z']])
    TCP_ik  = np.array([frame['tcp_robot_ik_x'],   frame['tcp_robot_ik_y'],   frame['tcp_robot_ik_z']])

    # ── Cadena robot FINAL sin Gripper ──────────────────────────────────────────────────
    C_rot   = np.array([frame['codo_robot_rotado_x'],    frame['codo_robot_rotado_y'],    frame['codo_robot_rotado_z']])
    W1f     = np.array([frame['muñeca_1_robot_final_x'], frame['muñeca_1_robot_final_y'], frame['muñeca_1_robot_final_z']])
    W2f     = np.array([frame['muñeca_2_robot_final_x'], frame['muñeca_2_robot_final_y'], frame['muñeca_2_robot_final_z']])
    W3f     = np.array([frame['muñeca_3_robot_final_x'], frame['muñeca_3_robot_final_y'], frame['muñeca_3_robot_final_z']])
    TCP_ref = np.array([frame['tcp_robot_objetivo_x'], frame['tcp_robot_objetivo_y'], frame['tcp_robot_objetivo_z']])

    # ── Cadena robot FINAL con Gripper ──────────────────────────────────────────────────
    C_final   = np.array([frame['codo_robot_def_x'],    frame['codo_robot_def_y'],    frame['codo_robot_def_z']])
    W1_gripper     = np.array([frame['muñeca_1_gripper_x'],   frame['muñeca_1_gripper_y'],   frame['muñeca_1_gripper_z']])
    W2_gripper     = np.array([frame['muñeca_2_gripper_x'],   frame['muñeca_2_gripper_y'],   frame['muñeca_2_gripper_z']])
    W3_gripper     = np.array([frame['muñeca_3_gripper_x'],   frame['muñeca_3_gripper_y'],   frame['muñeca_3_gripper_z']])
    Tool0 = np.array([frame['tool0_robot_x'], frame['tool0_robot_y'], frame['tool0_robot_z']])

    # ── Cadena robot FINAL Elevado ──────────────────────────────────────────────────────
    C_elevado   = np.array([frame.get('codo_elevado_x', frame['codo_robot_def_x']), frame.get('codo_elevado_y', frame['codo_robot_def_y']), frame.get('codo_elevado_z', frame['codo_robot_def_z'])])
    W1_elevado  = np.array([frame.get('muñeca_1_elevada_x', frame['muñeca_1_gripper_x']), frame.get('muñeca_1_elevada_y', frame['muñeca_1_gripper_y']), frame.get('muñeca_1_elevada_z', frame['muñeca_1_gripper_z'])])
    W2_elevado  = np.array([frame.get('muñeca_2_elevada_x', frame['muñeca_2_gripper_x']), frame.get('muñeca_2_elevada_y', frame['muñeca_2_gripper_y']), frame.get('muñeca_2_elevada_z', frame['muñeca_2_gripper_z'])])
    W3_elevado  = np.array([frame.get('muñeca_3_elevada_x', frame['muñeca_3_gripper_x']), frame.get('muñeca_3_elevada_y', frame['muñeca_3_gripper_y']), frame.get('muñeca_3_elevada_z', frame['muñeca_3_gripper_z'])])
    Tool0_elevado = np.array([frame.get('tool0_elevado_x', frame['tool0_robot_x']), frame.get('tool0_elevado_y', frame['tool0_robot_y']), frame.get('tool0_elevado_z', frame['tool0_robot_z'])])
    TCP_elevado   = np.array([frame.get('tcp_elevado_x', frame['tcp_robot_objetivo_x']), frame.get('tcp_elevado_y', frame['tcp_robot_objetivo_y']), frame.get('tcp_elevado_z', frame['tcp_robot_objetivo_z'])])


    # ── Base vectorial del plano rotado (para H_real_rot y des-rotaciones) ──
    W_mag = np.linalg.norm(W)
    if W_mag > 1e-6:
        u      = normalize(W)
        v      = normalize(H_falso     - np.dot(H_falso,     u) * u)
        n      = np.cross(u, v)
        v_vert = normalize(H_falso_rot - np.dot(H_falso_rot, u) * u)
        n_vert = np.cross(u, v_vert)

        # Hombro real rotado al plano vertical
        H_real_rot = np.dot(H_real, u)*u + np.dot(H_real, v)*v_vert + np.dot(H_real, n)*n_vert

        # De-rotación: plano vertical → espacio 3D original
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

    # ── Diccionarios de puntos ──────────────────────────────────────────────
    # Plano rotado vertical (coordenadas ya en el plano)
    pts_rot = {
        'humano_real':  np.vstack([P, H_real_rot, W, TCP_rot]),
        'humano_falso': np.vstack([P, H_falso_rot, W, TCP_rot]),
        'robot_inicial':      np.vstack([P, H_rob, C_rob,  W1_rob, W2_rob, W3_rob, TCP_ik]),
        'robot_final_sin_gripper':      np.vstack([P, H_rob, C_rot,  W1f,    W2f,    W3f,    Tool0]),
        'robot_final_con_gripper':      np.vstack([P, H_rob, C_final,  W1_gripper,    W2_gripper,    W3_gripper,  Tool0,  TCP_ref]),
        'robot_final_elevado':          np.vstack([P, H_rob, C_elevado, W1_elevado, W2_elevado, W3_elevado, Tool0_elevado, TCP_elevado]),
    }
    # Espacio 3D original (des-rotado)
    pts_orig = {
        'humano_real':  np.vstack([P, H_real, W, TCP]),
        'humano_falso': np.vstack([P, H_falso, W, TCP]),
        'robot_inicial':      np.vstack([P, H_rob_d, C_rob_d,  W1_rob_d, W2_rob_d, W3_rob_d, TCP_ik_d]),
        'robot_final_sin_gripper':      np.vstack([P, H_rob_d, C_rot_d,  W1f_d,    W2f_d,    W3f_d,    Tool0_d]),
        'robot_final_con_gripper':      np.vstack([P, H_rob_d, C_final_d,  W1_gripper_d,    W2_gripper_d,    W3_gripper_d,  Tool0_d,  TCP_ref_d]),
        'robot_final_elevado':          np.vstack([P, H_rob_d, C_elevado_d, W1_elevado_d, W2_elevado_d, W3_elevado_d, Tool0_elevado_d, TCP_elevado_d]),
    }
    return pts_rot, pts_orig


def setup_ax(ax, title, azimuthal=False):
    ax.set_title('', fontsize=10)
    ax.set_xlabel('X', fontsize=8); ax.set_ylabel('Y', fontsize=8); ax.set_zlabel('Z', fontsize=8)
    ax.set_xlim([-0.8, 0.8]); ax.set_ylim([-0.8, 0.8]); ax.set_zlim([-0.2, 1.0])
    ax.tick_params(labelsize=7)
    if azimuthal:
        ax.view_init(elev=90, azim=-90)
        ax.set_zlabel('')


def make_lines(ax):
    """Plot lines representing human and robot kinematics."""
    # El orden aquí determina el orden de DIBUJO (el último se dibuja encima)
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
        
    # Cambiamos el orden EXCLUSIVAMENTE para la leyenda:
    # Mostramos 'Arm Only' (índice 4) antes que 'Arm + Gripper' (índice 3)
    order = [0, 1, 2, 4, 3, 5]
    ordered_lines = [lines[idx] for idx in order]
    ordered_labels = [labels[idx] for idx in order]
    
    ax.legend(ordered_lines, ordered_labels, fontsize=9, loc='upper right')
    return lines


def update_lines(lines, pts):
    # El orden debe coincidir con la lista 'styles' original (orden de dibujo)
    names = ['humano_real', 'humano_falso', 'robot_inicial', 'robot_final_con_gripper', 'robot_final_sin_gripper', 'robot_final_elevado']
    for line, name in zip(lines, names):
        arr = pts[name]
        line.set_data(arr[:, 0], arr[:, 1])
        line.set_3d_properties(arr[:, 2])


# ── Main ────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # fechas_grabacion = {"8-abr-2026": range(1, 16)}
    # fechas_grabacion = {"4-may-2026": range(1, 86)}
    fechas_grabacion = {"8-abr-2026": range(1, 16), "4-may-2026": range(1, 86)}
    trayectorias = ["picking", "displacing", "placing"]
    for fecha, versions in fechas_grabacion.items():
        # ruta_archivos.extend([
        #     f"data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/{fecha}/V{i}" for i in versions
        # ])

        # script_dir = "/home/drims/drims_ws/simulation_projects/IRL_Dataset/Inverse_Kinematics_Opensim/8-abr-2026/V1"
        # data = load_data(os.path.join(script_dir, 'calibrated_model_kinematics_trajectory_corrected.csv'))

        for i in versions:
            for traj in trayectorias:
                script_dir = f"data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory_csv_transformed/{fecha}/V{i}"
                archivo_csv = os.path.join(script_dir, f'{traj}.csv')
                file_name = f'{fecha}/V{i}/{traj}.csv'

                if not os.path.exists(archivo_csv):
                    print(f"⚠️ Aviso: Se salta {file_name} porque no existe en origen ({archivo_csv})")
                    continue

                data = load_data(archivo_csv)

                fig = plt.figure(figsize=(8, 8))

                # # Left: top-down view
                # ax1 = fig.add_subplot(121, projection='3d')
                # setup_ax(ax1, 'Top-Down View (XY)', azimuthal=True)

                # Right: standard 3D perspective
                ax2 = fig.add_subplot(projection='3d')
                setup_ax(ax2, '3D Workspace')

                # lines_top  = make_lines(ax1)
                lines_orig = make_lines(ax2)

                def animate(i):
                    # Ambos subplots usan pts_orig (espacio 3D original des-rotado)
                    _, pts_orig = get_points_for_frame(data[i])
                    # update_lines(lines_top,  pts_orig)
                    update_lines(lines_orig, pts_orig)
                    # fig.suptitle(f'Kinematic Retargeting Simulation\nFrame {i}  |  t = {data[i]["Time"]:.3f} s', fontsize=12)
                    return lines_orig

                fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
                print("Generando animación GIF...")
                ani = animation.FuncAnimation(fig, animate, frames=len(data), interval=50, blit=False)
                graphs_dir = f"/home/drims/data/graphs/{fecha}/V{i}"
                os.makedirs(graphs_dir, exist_ok=True)

                out = os.path.join(graphs_dir, f'silhouettes_{traj}_animation.gif')
                ani.save(out, writer='pillow', fps=20)
                print(f"Animación guardada en: {out}")
                
                plt.close(fig)

# # ── Main ────────────────────────────────────────────────────────────────────
# if __name__ == '__main__':
#     script_dir = "/home/drims/drims_ws/simulation_projects/IRL_Dataset/Inverse_Kinematics_Opensim/8-abr-2026/V1"
#     data = load_data(os.path.join(script_dir, 'calibrated_model_kinematics_trajectory_corrected.csv'))

#     fig = plt.figure(figsize=(10, 8))

#     # # Left: top-down view
#     # ax1 = fig.add_subplot(121, projection='3d')
#     # setup_ax(ax1, 'Top-Down View (XY)', azimuthal=True)

#     # Right: standard 3D perspective
#     ax2 = fig.add_subplot(projection='3d')
#     setup_ax(ax2, '3D Workspace')

#     # lines_top  = make_lines(ax1)
#     lines_orig = make_lines(ax2)

#     def animate(i):
#         # Ambos subplots usan pts_orig (espacio 3D original des-rotado)
#         _, pts_orig = get_points_for_frame(data[i])
#         # update_lines(lines_top,  pts_orig)
#         update_lines(lines_orig, pts_orig)
#         fig.suptitle(f'Kinematic Retargeting Simulation\nFrame {i}  |  t = {data[i]["Time"]:.3f} s', fontsize=12)
#         return lines_orig

#     print("Generando animación GIF...")
#     ani = animation.FuncAnimation(fig, animate, frames=len(data), interval=50, blit=False)
#     graphs_dir = "/home/drims/drims_ws/simulation_projects/IRL_Dataset/Graphs/Dataset_8-abril-2025 - V1"
#     os.makedirs(graphs_dir, exist_ok=True)

#     out = os.path.join(graphs_dir, 'silhouettes_animation.gif')
#     ani.save(out, writer='pillow', fps=20)
#     print(f"Animación guardada en: {out}")

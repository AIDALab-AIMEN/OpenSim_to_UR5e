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

    # Espacio 3D original (des-rotado)
    pts_orig = {
        'robot_final_elevado': np.vstack([P, H_rob_d, C_elevado_d, W1_elevado_d, W2_elevado_d, W3_elevado_d, Tool0_elevado_d, TCP_elevado_d]),
    }
    return pts_orig


def setup_ax(ax):
    ax.set_xlim([-0.8, 0.8]); ax.set_ylim([-0.8, 0.8]); ax.set_zlim([-0.2, 1.0])
    ax.set_axis_off() # Elimina fondo, ejes y cuadrícula


def make_lines(ax):
    """Dibuja sólo la línea de la silueta elevada."""
    # Mantenemos el color y estilo original de la silueta elevada (magenta, 'p', '-')
    l, = ax.plot([], [], [], marker='p', linestyle='-', color='magenta', linewidth=2.8)
    return [l]


def update_lines(lines, pts):
    # Actualiza sólo la silueta elevada
    arr = pts['robot_final_elevado']
    lines[0].set_data(arr[:, 0], arr[:, 1])
    lines[0].set_3d_properties(arr[:, 2])


# ── Main ────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    fechas_grabacion = {"8-abr-2026": range(1, 16), "4-may-2026": range(1, 86)}
    trayectorias = ["picking", "displacing", "placing"]
    for fecha, versions in fechas_grabacion.items():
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
                
                # Para un fondo totalmente transparente
                fig.patch.set_alpha(0.0)

                # Creamos el subplot 3D
                ax2 = fig.add_subplot(projection='3d')
                setup_ax(ax2)

                # Ajustamos los márgenes para que no haya espacio en blanco alrededor de la imagen
                fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
                
                print(f"Generando imagen de trayectoria para {file_name}...")
                
                num_frames = len(data)
                min_alpha = 0.05
                max_alpha = 1.0

                # Para evitar demasiada saturación y lograr el efecto estroboscópico, 
                # dibujamos un máximo de ~30-40 siluetas a lo largo de la trayectoria.
                step = max(1, num_frames // 35) 
                
                for idx in range(0, num_frames, step):
                    # Nos aseguramos de que el último frame siempre se dibuje
                    is_last = (idx >= num_frames - step)
                    if is_last:
                        idx = num_frames - 1

                    pts_orig = get_points_for_frame(data[idx])
                    arr = pts_orig['robot_final_elevado']
                    
                    # La opacidad (alpha) depende de lo cerca que estemos del frame final
                    alpha = min_alpha + (max_alpha - min_alpha) * (idx / max(1, num_frames - 1))
                    
                    # Hacemos la silueta final un poco más gruesa para que destaque
                    lw = 3.0 if idx == num_frames - 1 else 1.5
                    
                    ax2.plot(arr[:, 0], arr[:, 1], arr[:, 2], 
                             marker='p', linestyle='-', color='magenta', 
                             linewidth=lw, alpha=alpha, markersize=4)
                             
                    if is_last:
                        break

                # Respetamos la ruta de guardado original
                graphs_dir = f"/home/drims/data/graphs/{fecha}/V{i}"
                os.makedirs(graphs_dir, exist_ok=True)

                out = os.path.join(graphs_dir, f'single_silhouette_{traj}_motion.png')
                plt.savefig(out, transparent=True, bbox_inches='tight', pad_inches=0, dpi=300)
                print(f"Imagen guardada en: {out}")
                
                plt.close(fig)

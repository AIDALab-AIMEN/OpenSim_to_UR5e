import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def load_data(filepath):
    with open(filepath, 'r') as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

def get_points_for_frame(frame):
    """Extrae los puntos del humano virtual para un frame."""
    P = np.zeros(3)

    H_falso_rot = np.array([frame['hombro_falso_rotado_x'],  frame['hombro_falso_rotado_y'],  frame['hombro_falso_rotado_z']])
    W           = np.array([frame['muñeca_x'],               frame['muñeca_y'],               frame['muñeca_z']])
    TCP_rot     = np.array([frame['tcp_rotado_x'],           frame['tcp_rotado_y'],           frame['tcp_rotado_z']])

    return {
        'humano_virtual': np.vstack([P, H_falso_rot, W, TCP_rot])
    }

def setup_ax(ax):
    ax.set_xlim([-0.8, 0.8]); ax.set_ylim([-0.8, 0.8]); ax.set_zlim([-0.2, 1.0])
    ax.set_axis_off() # Elimina fondo, ejes y cuadrícula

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
                
                print(f"Generando imagen de trayectoria (humano virtual) para {file_name}...")
                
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

                    pts = get_points_for_frame(data[idx])
                    arr = pts['humano_virtual']
                    
                    # La opacidad (alpha) depende de lo cerca que estemos del frame final
                    alpha = min_alpha + (max_alpha - min_alpha) * (idx / max(1, num_frames - 1))
                    
                    # Hacemos la silueta final un poco más gruesa para que destaque
                    lw = 3.0 if idx == num_frames - 1 else 1.5
                    
                    ax2.plot(arr[:, 0], arr[:, 1], arr[:, 2], 
                             marker='s', linestyle='-', color='cornflowerblue', 
                             linewidth=lw, alpha=alpha, markersize=4)
                             
                    if is_last:
                        break

                # Respetamos la ruta de guardado original
                graphs_dir = f"/home/drims/data/graphs/{fecha}/V{i}"
                os.makedirs(graphs_dir, exist_ok=True)

                out = os.path.join(graphs_dir, f'single_virtual_human_{traj}_motion.png')
                plt.savefig(out, transparent=True, bbox_inches='tight', pad_inches=0, dpi=300)
                print(f"Imagen guardada en: {out}")
                
                plt.close(fig)

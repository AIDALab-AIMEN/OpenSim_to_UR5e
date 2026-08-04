import os
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter

# fechas = {"8-abr-2026": range(1, 16)}
# fechas = {"4-may-2026": range(1, 86)}
fechas = {"8-abr-2026": range(1, 16), "4-may-2026": range(1, 86)}
segments = ["picking", "displacing", "placing"]

for fecha, versions in fechas.items():
    for idx in versions:
        for part in segments:
            # Comprobar si el archivo de origen existe antes de leerlo
            archivo_csv = f'data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory_csv/{fecha}/V{idx}/{part}.csv'
            file_name = f'{fecha}/V{idx}/{part}.csv'

            if not os.path.exists(archivo_csv):
                print(f"⚠️ Aviso: Se salta {file_name} porque no existe en origen ({archivo_csv})")
                continue

            # Cargar datos
            df = pd.read_csv(archivo_csv)

            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')

            # Puntos
            puntos = {
                'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z', 'red', 'o'),
                'Hombro': ('Hombro_R_Robot_X', 'Hombro_R_Robot_Y', 'Hombro_R_Robot_Z', 'blue', 's'),
                'Codo': ('Codo_R_Robot_X', 'Codo_R_Robot_Y', 'Codo_R_Robot_Z', 'green', '^'),
                'Muñeca': ('Muneca_R_Robot_X', 'Muneca_R_Robot_Y', 'Muneca_R_Robot_Z', 'orange', 'd'),
                'TCP': ('TCP_R_Robot_X', 'TCP_R_Robot_Y', 'TCP_R_Robot_Z', 'purple', 'x')
            }

            # Inicializar trazadores
            trazadores = {}
            for nombre, (x, y, z, color, marker) in puntos.items():
                trazadores[nombre], = ax.plot([], [], [], color=color, linewidth=2, alpha=0.7, label=nombre)
                trazadores[nombre + '_punto'], = ax.plot([], [], [], marker=marker, color=color, 
                                                        markersize=8, linestyle='none')

            # Configurar límites considerando todos los puntos
            todas_x = []
            todas_y = []
            todas_z = []
            for nombre, (x, y, z, color, marker) in puntos.items():
                todas_x.extend(df[x])
                todas_y.extend(df[y])
                todas_z.extend(df[z])

            ax.set_xlim(min(todas_x), max(todas_x))
            ax.set_ylim(min(todas_y), max(todas_y))
            ax.set_zlim(min(todas_z), max(todas_z))
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
            ax.set_title('Evolución temporal de puntos corporales')
            ax.legend()
            ax.grid(True)

            time_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes, fontsize=12, 
                                bbox=dict(boxstyle='round', facecolor='white'))

            def animate(frame):
                for nombre, (x, y, z, color, marker) in puntos.items():
                    # Trayectoria hasta el momento
                    x_data = df[x].iloc[:frame+1]
                    y_data = df[y].iloc[:frame+1]
                    z_data = df[z].iloc[:frame+1]

                    trazadores[nombre].set_data(x_data, y_data)
                    trazadores[nombre].set_3d_properties(z_data)

                    # Posición actual
                    trazadores[nombre + '_punto'].set_data([x_data.iloc[-1]], [y_data.iloc[-1]])
                    trazadores[nombre + '_punto'].set_3d_properties([z_data.iloc[-1]])

                time_text.set_text(f'Tiempo: {df["Time"].iloc[frame]:.3f} s')
                return list(trazadores.values()) + [time_text]

            # Calcular el fps basado en los tiempos reales del CSV
            tiempo_total = df['Time'].iloc[-1] - df['Time'].iloc[0]
            num_frames = len(df)
            fps_calculado = num_frames / tiempo_total if tiempo_total > 0 else 20

            print(f"Duración total: {tiempo_total:.2f}s")
            print(f"Frames: {num_frames}")
            print(f"FPS calculado: {fps_calculado:.2f}")
            print("Generando GIF...")

            anim = FuncAnimation(fig, animate, frames=len(df), interval=1000/fps_calculado, blit=False, repeat=True)
            os.makedirs(f'data/graphs/{fecha}/V{idx}', exist_ok=True)
            anim.save(f'data/graphs/{fecha}/V{idx}/trayectoria_{part}.gif', writer=PillowWriter(fps=fps_calculado))
            print(f"✅ GIF guardado como 'data/graphs/{fecha}/V{idx}/trayectoria_{part}.gif'")
            plt.close()

# for fecha, versions in fechas.items():
#     for idx in versions:
#         # Cargar datos
#         df = pd.read_csv(f'data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory_csv/{fecha}/V{idx}/ik_kinematics_v3.csv')

#         fig = plt.figure(figsize=(12, 10))
#         ax = fig.add_subplot(111, projection='3d')

#         # Puntos
#         puntos = {
#             'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z', 'red', 'o'),
#             'Hombro': ('Hombro_R_Robot_X', 'Hombro_R_Robot_Y', 'Hombro_R_Robot_Z', 'blue', 's'),
#             'Codo': ('Codo_R_Robot_X', 'Codo_R_Robot_Y', 'Codo_R_Robot_Z', 'green', '^'),
#             'Muñeca': ('Muneca_R_Robot_X', 'Muneca_R_Robot_Y', 'Muneca_R_Robot_Z', 'orange', 'd'),
#             'TCP': ('TCP_R_Robot_X', 'TCP_R_Robot_Y', 'TCP_R_Robot_Z', 'purple', 'x')
#         }

#         # Inicializar trazadores
#         trazadores = {}
#         for nombre, (x, y, z, color, marker) in puntos.items():
#             trazadores[nombre], = ax.plot([], [], [], color=color, linewidth=2, alpha=0.7, label=nombre)
#             trazadores[nombre + '_punto'], = ax.plot([], [], [], marker=marker, color=color, 
#                                                     markersize=8, linestyle='none')

#         # Configurar límites considerando todos los puntos
#         todas_x = []
#         todas_y = []
#         todas_z = []
#         for nombre, (x, y, z, color, marker) in puntos.items():
#             todas_x.extend(df[x])
#             todas_y.extend(df[y])
#             todas_z.extend(df[z])

#         ax.set_xlim(min(todas_x), max(todas_x))
#         ax.set_ylim(min(todas_y), max(todas_y))
#         ax.set_zlim(min(todas_z), max(todas_z))
#         ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
#         ax.set_title('Evolución temporal de puntos corporales')
#         ax.legend()
#         ax.grid(True)

#         time_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes, fontsize=12, 
#                             bbox=dict(boxstyle='round', facecolor='white'))

#         def animate(frame):
#             for nombre, (x, y, z, color, marker) in puntos.items():
#                 # Trayectoria hasta el momento
#                 x_data = df[x].iloc[:frame+1]
#                 y_data = df[y].iloc[:frame+1]
#                 z_data = df[z].iloc[:frame+1]

#                 trazadores[nombre].set_data(x_data, y_data)
#                 trazadores[nombre].set_3d_properties(z_data)

#                 # Posición actual
#                 trazadores[nombre + '_punto'].set_data([x_data.iloc[-1]], [y_data.iloc[-1]])
#                 trazadores[nombre + '_punto'].set_3d_properties([z_data.iloc[-1]])

#             time_text.set_text(f'Tiempo: {df["Time"].iloc[frame]:.3f} s')
#             return list(trazadores.values()) + [time_text]

#         # Calcular el fps basado en los tiempos reales del CSV
#         tiempo_total = df['Time'].iloc[-1] - df['Time'].iloc[0]
#         num_frames = len(df)
#         fps_calculado = num_frames / tiempo_total if tiempo_total > 0 else 20

#         print(f"Duración total: {tiempo_total:.2f}s")
#         print(f"Frames: {num_frames}")
#         print(f"FPS calculado: {fps_calculado:.2f}")
#         print("Generando GIF...")

#         anim = FuncAnimation(fig, animate, frames=len(df), interval=1000/fps_calculado, blit=False, repeat=True)
#         os.makedirs(f'data/graphs/{fecha}/V{idx}', exist_ok=True)
#         anim.save(f'data/graphs/{fecha}/V{idx}/trayectoria_completa.gif', writer=PillowWriter(fps=fps_calculado))
#         print("✅ GIF guardado como 'trayectoria_completa.gif'")
#         plt.close()


import pandas as pd
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# fechas = {"8-abr-2026": range(1, 16)}
# fechas = {"4-may-2026": range(1, 86)}
fechas = {"8-abr-2026": range(1, 16), "4-may-2026": range(1, 86)}
segments = ["picking", "displacing", "placing"]

for fecha, versions in fechas.items():
    for idx in versions:
        # Cargar datos
        df = pd.read_csv(f'data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory_csv/{fecha}/V{idx}/ik_kinematics_v3.csv')

        # Crear figura 3D
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Puntos a visualizar
        puntos = {
            'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z'),
            'Hombro_R': ('Hombro_R_Robot_X', 'Hombro_R_Robot_Y', 'Hombro_R_Robot_Z'),
            'Codo_R': ('Codo_R_Robot_X', 'Codo_R_Robot_Y', 'Codo_R_Robot_Z'),
            'Muneca_R': ('Muneca_R_Robot_X', 'Muneca_R_Robot_Y', 'Muneca_R_Robot_Z')
        }

        colores = {'Pelvis': 'red', 'Hombro_R': 'blue', 'Codo_R': 'green', 'Muneca_R': 'orange'}

        # Graficar trayectorias
        for nombre, (x_col, y_col, z_col) in puntos.items():
            ax.plot(df[x_col], df[y_col], df[z_col], 
                    label=nombre, color=colores[nombre], linewidth=2, alpha=0.7)
                
            # Marcar punto inicial
            ax.scatter(df[x_col].iloc[0], df[y_col].iloc[0], df[z_col].iloc[0], 
                    color=colores[nombre], s=50, marker='o')
                
            # Marcar punto final
            ax.scatter(df[x_col].iloc[-1], df[y_col].iloc[-1], df[z_col].iloc[-1], 
                    color=colores[nombre], s=50, marker='s')

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('Trayectorias 3D de puntos corporales (sistema robot)')
        ax.legend()
        ax.grid(True)

        os.makedirs(f"data/graphs/{fecha}/V{idx}", exist_ok=True)

        # Guardar como imagen
        plt.savefig(f'data/graphs/{fecha}/V{idx}/trayectorias_3d.png', dpi=150, bbox_inches='tight')
        print("Imagen guardada como 'trayectorias_3d.png'")

        # También puedes guardar diferentes vistas
        for angle in [0, 90]:
            ax.view_init(elev=20, azim=angle)
            plt.savefig(f'data/graphs/{fecha}/V{idx}/trayectorias_3d_angulo_{angle}.png', dpi=150, bbox_inches='tight')
            print(f"Guardada vista desde ángulo {angle}°")

        plt.close()

# # Cargar datos
# df = pd.read_csv('drims_ws/simulation_projects/IRL_Dataset/IK_and_Movements/8-abr-2026/V1/calibrated_model_kinematics_trajectory.csv')

# # Crear figura 3D
# fig = plt.figure(figsize=(14, 10))
# ax = fig.add_subplot(111, projection='3d')

# # Puntos a visualizar
# puntos = {
#     'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z'),
#     'Hombro_R': ('Hombro_R_Robot_X', 'Hombro_R_Robot_Y', 'Hombro_R_Robot_Z'),
#     'Codo_R': ('Codo_R_Robot_X', 'Codo_R_Robot_Y', 'Codo_R_Robot_Z'),
#     'Muneca_R': ('Muneca_R_Robot_X', 'Muneca_R_Robot_Y', 'Muneca_R_Robot_Z')
# }

# colores = {'Pelvis': 'red', 'Hombro_R': 'blue', 'Codo_R': 'green', 'Muneca_R': 'orange'}

# # Graficar trayectorias
# for nombre, (x_col, y_col, z_col) in puntos.items():
#     ax.plot(df[x_col], df[y_col], df[z_col], 
#             label=nombre, color=colores[nombre], linewidth=2, alpha=0.7)
    
#     # Marcar punto inicial
#     ax.scatter(df[x_col].iloc[0], df[y_col].iloc[0], df[z_col].iloc[0], 
#                color=colores[nombre], s=50, marker='o')
    
#     # Marcar punto final
#     ax.scatter(df[x_col].iloc[-1], df[y_col].iloc[-1], df[z_col].iloc[-1], 
#                color=colores[nombre], s=50, marker='s')

# ax.set_xlabel('X (m)')
# ax.set_ylabel('Y (m)')
# ax.set_zlabel('Z (m)')
# ax.set_title('Trayectorias 3D de puntos corporales (sistema robot)')
# ax.legend()
# ax.grid(True)

# # Guardar como imagen
# plt.savefig('trayectorias_3d.png', dpi=150, bbox_inches='tight')
# print("Imagen guardada como 'trayectorias_3d.png'")

# # También puedes guardar diferentes vistas
# for angle in [0, 90, 180, 270]:
#     ax.view_init(elev=20, azim=angle)
#     plt.savefig(f'trayectorias_3d_angulo_{angle}.png', dpi=150, bbox_inches='tight')
#     print(f"Guardada vista desde ángulo {angle}°")

# plt.close()

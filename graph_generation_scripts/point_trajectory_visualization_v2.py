import os
import pandas as pd
import plotly.graph_objects as go

fechas = {"8-abr-2026": range(1, 16), "4-may-2026": range(1, 86)}
segments = ["picking", "displacing", "placing"]

for fecha, versions in fechas.items():
    for idx in versions:
        df = pd.read_csv(f'data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory_csv/{fecha}/V{idx}/ik_kinematics_v3.csv')

        # Puntos a visualizar
        puntos = {
            'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z'),
            'Hombro Derecho': ('Hombro_R_Robot_X', 'Hombro_R_Robot_Y', 'Hombro_R_Robot_Z'),
            'Codo Derecho': ('Codo_R_Robot_X', 'Codo_R_Robot_Y', 'Codo_R_Robot_Z'),
            'Muñeca Derecha': ('Muneca_R_Robot_X', 'Muneca_R_Robot_Y', 'Muneca_R_Robot_Z')
        }

        # Crear figura
        fig = go.Figure()

        for nombre, (x, y, z) in puntos.items():
            fig.add_trace(go.Scatter3d(
                x=df[x], y=df[y], z=df[z],
                mode='lines+markers',
                name=nombre,
                line=dict(width=3),
                marker=dict(size=2),
                opacity=0.8
            ))

        fig.update_layout(
            title='Trayectorias 3D de puntos corporales',
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)',
                aspectmode='data'
            ),
            width=1000,
            height=800
        )

        os.makedirs(f"data/graphs/{fecha}/V{idx}", exist_ok=True)
            
        # Guardar como HTML interactivo
        fig.write_html(f"data/graphs/{fecha}/V{idx}/trayectorias_3d_interactivo.html")
        print("Archivo HTML guardado como 'trayectorias_3d_interactivo.html'")

        # También puedes guardar como imagen estática (requiere kaleido)
        # fig.write_image("trayectorias_3d.png")


# df = pd.read_csv('drims_ws/simulation_projects/IRL_Dataset/IK_and_Movements/8-abr-2026/V1/calibrated_model_kinematics_trajectory.csv')

# # Puntos a visualizar
# puntos = {
#     'Pelvis': ('Pelvis_Robot_X', 'Pelvis_Robot_Y', 'Pelvis_Robot_Z'),
#     'Hombro Derecho': ('Hombro_R_Robot_X', 'Hombro_R_Robot_Y', 'Hombro_R_Robot_Z'),
#     'Codo Derecho': ('Codo_R_Robot_X', 'Codo_R_Robot_Y', 'Codo_R_Robot_Z'),
#     'Muñeca Derecha': ('Muneca_R_Robot_X', 'Muneca_R_Robot_Y', 'Muneca_R_Robot_Z')
# }

# # Crear figura
# fig = go.Figure()

# for nombre, (x, y, z) in puntos.items():
#     fig.add_trace(go.Scatter3d(
#         x=df[x], y=df[y], z=df[z],
#         mode='lines+markers',
#         name=nombre,
#         line=dict(width=3),
#         marker=dict(size=2),
#         opacity=0.8
#     ))

# fig.update_layout(
#     title='Trayectorias 3D de puntos corporales',
#     scene=dict(
#         xaxis_title='X (m)',
#         yaxis_title='Y (m)',
#         zaxis_title='Z (m)',
#         aspectmode='data'
#     ),
#     width=1000,
#     height=800
# )

# # Guardar como HTML interactivo
# fig.write_html("trayectorias_3d_interactivo.html")
# print("Archivo HTML guardado como 'trayectorias_3d_interactivo.html'")

# # También puedes guardar como imagen estática (requiere kaleido)
# # fig.write_image("trayectorias_3d.png")

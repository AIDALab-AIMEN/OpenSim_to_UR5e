import opensim as osim
import os
import xml.etree.ElementTree as ET
import tempfile
import csv

def actualizar_rutas_vtp(osim_file_path, nueva_ruta_vtp):
    """
    Modifica las rutas de los mesh_file (.vtp) en un archivo OSIM.
    """
    tree = ET.parse(osim_file_path)
    root = tree.getroot()

    for mesh_file in root.iter('mesh_file'):
        if mesh_file.text and mesh_file.text.endswith('.vtp'):
            filename = os.path.basename(mesh_file.text)
            nueva_ruta = os.path.join(nueva_ruta_vtp, filename)
            mesh_file.text = nueva_ruta

    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.osim', delete=False)
    tree.write(temp_file.name, encoding='utf-8', xml_declaration=True)
    temp_file.close()

    return temp_file.name

def explorar_frames(osim_file_path, nueva_ruta_vtp=None):
    """
    Explora todos los frames disponibles imprimiendo su RUTA ABSOLUTA.
    """
    if nueva_ruta_vtp:
        osim_file_path = actualizar_rutas_vtp(osim_file_path, nueva_ruta_vtp)

    model = osim.Model(osim_file_path)
    model.initSystem()

    print("\n" + "="*70)
    print("RUTAS ABSOLUTAS DE LOS FRAMES DISPONIBLES EN EL MODELO")
    print("="*70)

    try:
        for component in model.getComponentsList():
            phys_frame = osim.PhysicalFrame.safeDownCast(component)
            if phys_frame is not None:
                print(f"  {phys_frame.getAbsolutePathString()}")
    except AttributeError:
        # Fallback for older versions
        try:
            component_list = model.getComponentList()
            for i in range(component_list.getSize()):
                component = component_list.get(i)
                phys_frame = osim.PhysicalFrame.safeDownCast(component)
                if phys_frame is not None:
                    print(f"  {phys_frame.getAbsolutePathString()}")
        except:
            def recurse_component(component, depth=0):
                phys_frame = osim.PhysicalFrame.safeDownCast(component)
                if phys_frame is not None:
                    print(f"  {phys_frame.getAbsolutePathString()}")
                try:
                    if hasattr(component, 'getComponentList'):
                        for child in component.getComponentList():
                            recurse_component(child, depth+1)
                    elif hasattr(component, 'getComponentsList'):
                        for child in component.getComponentsList():
                            recurse_component(child, depth+1)
                except:
                    pass
            recurse_component(model)
    
    print("="*70 + "\n")

def obtener_posicion_tcp(model, state):
    """
    Calcula la posición global del TCP de la mano derecha.
    Se define el TCP como un offset local desde el frame de hand_r.
    En este modelo, el eje Y apunta hacia los dedos. 
    Usamos un offset de 8 cm (-0.08 m) en Y para el centro de la palma.
    """
    try:
        hand_frame = osim.PhysicalFrame.safeDownCast(model.getComponent("/bodyset/hand_r"))
        if hand_frame:
            # Offset local para el punto de agarre (TCP) al cerrar la mano.
            # En OpenSim (modelo Rajagopal y similares):
            # +X = Palmar (hacia adelante), -Y = Distal (hacia los dedos)
            # Un punto de agarre realista se sitúa ~9 cm distal y ~5.5 cm palmar.
            offset_tcp = osim.Vec3(0.055, -0.09, 0) 
            # Transformar a coordenadas globales del suelo
            pos_tcp = hand_frame.findStationLocationInGround(state, offset_tcp)
            return (pos_tcp.get(0), pos_tcp.get(1), pos_tcp.get(2))
    except Exception as e:
        print(f"  -> Error calculando TCP: {e}")
    return (0, 0, 0)

def obtener_posiciones_globales(osim_file_path, nueva_ruta_vtp=None):
    """
    Obtiene posiciones globales de articulaciones específicas.
    Compatible con OpenSim 4.5
    """
    if nueva_ruta_vtp:
        osim_file_path = actualizar_rutas_vtp(osim_file_path, nueva_ruta_vtp)
        print(f"Usando archivo OSIM modificado: {osim_file_path}")

    model = osim.Model(osim_file_path)
    state = model.initSystem()
    
    # Articulaciones a analizar
    articulaciones = {
        "Pelvis": "/jointset/ground_pelvis/pelvis_offset",
        "Torso": "/jointset/back/torso_offset",
        "Hombro_R": "/jointset/acromial_r/humerus_r_offset",
        "Codo_R": "/jointset/elbow_r/ulna_r_offset",
        "Muneca_R": "/jointset/radius_hand_r/hand_r_offset"
    }
    
    posiciones = {}
    
    for nombre, frame_path in articulaciones.items():
        frame = None
        
        # Intentar diferentes métodos de búsqueda
        try:
            frame = model.getComponent(frame_path)
        except:
            try:
                frame = model.findComponent(frame_path)
            except:
                try:
                    frame = model.getComponent(frame_path.lstrip('/'))
                except:
                    pass
        
        if frame is not None:
            phys_frame = osim.PhysicalFrame.safeDownCast(frame)
            if phys_frame is not None:
                pos_vec3 = phys_frame.getPositionInGround(state)
                posiciones[nombre] = (pos_vec3.get(0), pos_vec3.get(1), pos_vec3.get(2))
            else:
                print(f"El componente {frame_path} no es un PhysicalFrame")
                posiciones[nombre] = (0, 0, 0)
        else:
            print(f"No se encontró el frame en la ruta: {frame_path}")
            posiciones[nombre] = (0, 0, 0)
            # Intentar buscar el frame por nombre alternativo
            print(f"  Buscando frames alternativos para {nombre}...")
            
            # Búsqueda alternativa para el codo
            if nombre == "Codo_R":
                rutas_alternativas = [
                    "/jointset/elbow_r",
                    "/bodyset/radius_r",
                    "/jointset/radius_hand_r/radius_r_offset"
                ]
                for ruta_alt in rutas_alternativas:
                    try:
                        frame_alt = model.getComponent(ruta_alt)
                        if frame_alt:
                            phys_frame_alt = osim.PhysicalFrame.safeDownCast(frame_alt)
                            if phys_frame_alt:
                                pos_vec3 = phys_frame_alt.getPositionInGround(state)
                                posiciones[nombre] = (pos_vec3.get(0), pos_vec3.get(1), pos_vec3.get(2))
                                print(f"  Encontrado en ruta alternativa: {ruta_alt}")
                                break
                    except:
                        continue
                if nombre not in posiciones:
                    posiciones[nombre] = (0, 0, 0)
            else:
                posiciones[nombre] = (0, 0, 0)
            
    # Añadimos el TCP al diccionario inicial
    posiciones["TCP_R"] = obtener_posicion_tcp(model, state)
            
    return posiciones

def transformar_opensim_a_robot(pos_opensim):
    """
    Transforma coordenadas de OpenSim al sistema del robot.
    
    OpenSim:  X: adelante, Y: arriba, Z: derecha
    Robot:    X: izquierda, Y: atrás, Z: arriba
    
    Transformación:
    X_robot = -Z_opensim  (derecha → izquierda)
    Y_robot = -X_opensim  (adelante → atrás)
    Z_robot = Y_opensim   (arriba → arriba)
    """
    x_osim, y_osim, z_osim = pos_opensim
    x_robot = -z_osim
    y_robot = -x_osim
    z_robot = y_osim
    return (x_robot, y_robot, z_robot)

def procesar_cinematica_inversa_csv(osim_file_path, mot_file_path, segmented, nueva_ruta_vtp=None):
    """
    Extrae las posiciones globales a un archivo CSV iterando sobre el .mot, 
    incluyendo ahora la posición calculada del TCP.
    """
    if not os.path.exists(mot_file_path):
        print(f"  -> No se encontró el archivo de movimiento: {mot_file_path}")
        return

    ruta_base_salida = os.path.splitext(mot_file_path)[0]

    if nueva_ruta_vtp:
        osim_file_path = actualizar_rutas_vtp(osim_file_path, nueva_ruta_vtp)
        
    model = osim.Model(osim_file_path)
    state = model.initSystem()
    
    coord_set = model.updCoordinateSet()
    for i in range(coord_set.getSize()):
        coord = coord_set.get(i)
        if coord.getLocked(state):
            coord.setLocked(state, False)
    
    articulaciones = {
        "Pelvis": "/jointset/ground_pelvis/pelvis_offset",
        "Torso": "/jointset/back/torso_offset",
        "Hombro_R": "/jointset/acromial_r/humerus_r_offset",
        "Codo_R": "/jointset/elbow_r/ulna_r_offset",
        "Muneca_R": "/jointset/radius_hand_r/hand_r_offset"
    }
    
    frames_fisicos = {}
    for nombre, ruta in articulaciones.items():
        try:
            frame = model.getComponent(ruta)
            if frame:
                phys_frame = osim.PhysicalFrame.safeDownCast(frame)
                if phys_frame:
                    frames_fisicos[nombre] = phys_frame
        except Exception as e:
            print(f"  -> Error cargando frame {nombre}: {e}")

    if not frames_fisicos:
        print("  -> No se pudo iniciar la extracción de cinemática inversa, faltan los frames.")
        return

    mot_storage = osim.Storage(mot_file_path)
    model.getSimbodyEngine().convertDegreesToRadians(mot_storage)
    labels = mot_storage.getColumnLabels()
    
    if segmented:
        csv_path = f"{ruta_base_salida}.csv".replace("IK_segmented_trajectory", "IK_segmented_trajectory_csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    else:
        csv_path = f"{ruta_base_salida}.csv".replace("IK_full_trajectory", "IK_full_trajectory_csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    
    header = ['Time']
    # Cabeceras para articulaciones
    for nombre in frames_fisicos.keys():
        header.extend([f"{nombre}_Osim_X", f"{nombre}_Osim_Y", f"{nombre}_Osim_Z"])
        header.extend([f"{nombre}_Robot_X", f"{nombre}_Robot_Y", f"{nombre}_Robot_Z"])
    
    # Cabeceras para el TCP
    header.extend(["TCP_R_Osim_X", "TCP_R_Osim_Y", "TCP_R_Osim_Z"])
    header.extend(["TCP_R_Robot_X", "TCP_R_Robot_Y", "TCP_R_Robot_Z"])
        
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        
        for i in range(mot_storage.getSize()):
            state_vec = mot_storage.getStateVector(i)
            t = state_vec.getTime()
            state.setTime(t)
            
            data_array = state_vec.getData()
            
            for j in range(1, labels.getSize()):
                coord_name = labels.get(j)
                if coord_set.contains(coord_name):
                    coord_set.get(coord_name).setValue(state, data_array.get(j-1), False)
            
            model.realizePosition(state)
            
            row = [t]
            # Extraer articulaciones regulares
            for nombre, phys_frame in frames_fisicos.items():
                pos = phys_frame.getPositionInGround(state)
                pos_osim = (pos.get(0), pos.get(1), pos.get(2))
                pos_robot = transformar_opensim_a_robot(pos_osim)
                
                row.extend([pos_osim[0], pos_osim[1], pos_osim[2]])
                row.extend([pos_robot[0], pos_robot[1], pos_robot[2]])
            
            # Extraer TCP dinámicamente
            pos_tcp_osim = obtener_posicion_tcp(model, state)
            pos_tcp_robot = transformar_opensim_a_robot(pos_tcp_osim)
            row.extend([pos_tcp_osim[0], pos_tcp_osim[1], pos_tcp_osim[2]])
            row.extend([pos_tcp_robot[0], pos_tcp_robot[1], pos_tcp_robot[2]])
                
            writer.writerow(row)
            
    print(f"  -> Trayectorias de IK guardadas exitosamente en:\n     {csv_path}")

def guardar_en_txt_comparativo(osim_path, posiciones_opensim):
    """
    Guarda los resultados en un archivo de texto comparando ambos sistemas.
    """
    base_path = os.path.splitext(osim_path)[0]
    txt_path = f"{base_path}_joint_positions_comparativo.txt"
    
    with open(txt_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write(f"RESULTADOS DE POSICIONES DE ARTICULACIONES Y TCP\n")
        f.write(f"Archivo: {os.path.basename(osim_path)}\n")
        f.write("="*80 + "\n\n")
        
        # Explicación de los sistemas de coordenadas
        f.write("SISTEMAS DE COORDENADAS:\n")
        f.write("-"*40 + "\n")
        f.write("OPENSIM (original):\n")
        f.write("  • X: adelante (forward)\n")
        f.write("  • Y: arriba (up)\n")
        f.write("  • Z: derecha (right)\n\n")
        
        f.write("ROBOT (transformado):\n")
        f.write("  • X: izquierda (left)\n")
        f.write("  • Y: atrás (backward)\n")
        f.write("  • Z: arriba (up)\n")
        f.write("  • Transformación: (X,Y,Z)_opensim → (X,Y,Z)_robot = (-Z, -X, Y)\n\n")
        
        f.write("="*80 + "\n")
        f.write("POSICIONES POR ARTICULACIÓN\n")
        f.write("="*80 + "\n\n")
        
        for joint, pos_opensim in posiciones_opensim.items():
            pos_robot = transformar_opensim_a_robot(pos_opensim)
            
            f.write(f"{joint}:\n")
            f.write("-"*40 + "\n")
            
            # OpenSim
            f.write("  OPENSIM (X:adelante, Y:arriba, Z:derecha):\n")
            f.write(f"    X: {pos_opensim[0]:.6f} m\n")
            f.write(f"    Y: {pos_opensim[1]:.6f} m\n")
            f.write(f"    Z: {pos_opensim[2]:.6f} m\n\n")
            
            # Robot
            f.write("  ROBOT (X:izquierda, Y:atrás, Z:arriba):\n")
            f.write(f"    X: {pos_robot[0]:.6f} m\n")
            f.write(f"    Y: {pos_robot[1]:.6f} m\n")
            f.write(f"    Z: {pos_robot[2]:.6f} m\n\n")
            
            # Relación entre sistemas
            f.write("  RELACIÓN:\n")
            f.write(f"    • X_robot = -Z_opensim = -({pos_opensim[2]:.6f}) = {pos_robot[0]:.6f}\n")
            f.write(f"    • Y_robot = -X_opensim = -({pos_opensim[0]:.6f}) = {pos_robot[1]:.6f}\n")
            f.write(f"    • Z_robot = Y_opensim = {pos_opensim[1]:.6f}\n\n")
            
            f.write("-"*40 + "\n\n")
        
        # Resumen en formato tabla
        f.write("="*80 + "\n")
        f.write("RESUMEN EN FORMATO TABLA\n")
        f.write("="*80 + "\n\n")
        
        # Cabecera de la tabla
        f.write(f"{'Articulación':<15} {'Sistema':<10} {'X (m)':<12} {'Y (m)':<12} {'Z (m)':<12}\n")
        f.write("-"*80 + "\n")
        
        for joint, pos_opensim in posiciones_opensim.items():
            pos_robot = transformar_opensim_a_robot(pos_opensim)
            
            f.write(f"{joint:<15} {'OpenSim':<10} {pos_opensim[0]:<12.6f} {pos_opensim[1]:<12.6f} {pos_opensim[2]:<12.6f}\n")
            f.write(f"{joint:<15} {'Robot':<10} {pos_robot[0]:<12.6f} {pos_robot[1]:<12.6f} {pos_robot[2]:<12.6f}\n")
            f.write("-"*80 + "\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("DISTANCIAS ENTRE ARTICULACIONES (longitudes de segmentos)\n")
        f.write("="*80 + "\n\n")
        
        # Desigualdad Triangular (Pelvis a Hombro)
        if all(k in posiciones_opensim for k in ["Pelvis", "Torso", "Hombro_R"]):
            p1 = posiciones_opensim["Pelvis"]
            p2 = posiciones_opensim["Torso"]
            p3 = posiciones_opensim["Hombro_R"]
            
            d1 = ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2 + (p1[2]-p2[2])**2)**0.5
            d2 = ((p2[0]-p3[0])**2 + (p2[1]-p3[1])**2 + (p2[2]-p3[2])**2)**0.5
            
            f.write(f"Distancia máxima Pelvis-Hombro (Suma Pelvis->Torso->Hombro): {(d1+d2):.6f} m\n")
        
        if "Hombro_R" in posiciones_opensim and "Codo_R" in posiciones_opensim:
            hombro = posiciones_opensim["Hombro_R"]
            codo = posiciones_opensim["Codo_R"]
            distancia_brazo = ((hombro[0]-codo[0])**2 + (hombro[1]-codo[1])**2 + (hombro[2]-codo[2])**2)**0.5
            f.write(f"Longitud del brazo (Hombro → Codo): {distancia_brazo:.6f} m\n")
        
        if "Codo_R" in posiciones_opensim and "Muneca_R" in posiciones_opensim:
            codo = posiciones_opensim["Codo_R"]
            muneca = posiciones_opensim["Muneca_R"]
            distancia_antebrazo = ((codo[0]-muneca[0])**2 + (codo[1]-muneca[1])**2 + (codo[2]-muneca[2])**2)**0.5
            f.write(f"Longitud del antebrazo (Codo → Muñeca): {distancia_antebrazo:.6f} m\n")
        
        if "Hombro_R" in posiciones_opensim and "Muneca_R" in posiciones_opensim:
            hombro = posiciones_opensim["Hombro_R"]
            muneca = posiciones_opensim["Muneca_R"]
            distancia_total = ((hombro[0]-muneca[0])**2 + (hombro[1]-muneca[1])**2 + (hombro[2]-muneca[2])**2)**0.5
            f.write(f"Longitud total (Hombro → Muñeca): {distancia_total:.6f} m\n")
        
        f.write("\n")
        f.write("="*80 + "\n")
        f.write("NOTA: Las coordenadas están en metros (m)\n")
        f.write("="*80 + "\n")
    
    print(f"Resultados de posición neutra guardados exitosamente en:\n  -> {txt_path}")

def listar_todos_los_componentes(osim_file_path, nueva_ruta_vtp=None):
    """
    Función auxiliar para listar TODOS los componentes del modelo.
    """
    if nueva_ruta_vtp:
        osim_file_path = actualizar_rutas_vtp(osim_file_path, nueva_ruta_vtp)
    
    model = osim.Model(osim_file_path)
    model.initSystem()
    
    print("\n" + "="*70)
    print("LISTADO COMPLETO DE COMPONENTES")
    print("="*70)
    
    def list_components(component, prefix=""):
        if osim.PhysicalFrame.safeDownCast(component) is not None:
            print(f"[FRAME] {component.getAbsolutePathString()}")
        else:
            print(f"[{type(component).__name__}] {component.getAbsolutePathString()}")
        
        try:
            if hasattr(component, 'getComponentList'):
                for child in component.getComponentList():
                    list_components(child, prefix + "  ")
        except:
            pass
    
    try:
        list_components(model)
    except Exception as e:
        print(f"Error al listar componentes: {e}")
    
    print("="*70 + "\n")

# --- EJECUCIÓN ---

fechas_grabacion = {"8-abr-2026": range(1, 16), "4-may-2026": range(1, 86)}

ruta_vtp = "/opt/Xsens-to-OpenSim/models/Geometry"

segmented = True

ruta_archivos = []
for fecha, versions in fechas_grabacion.items():
    ruta_archivos.extend([
        f"data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/{fecha}/V{i}/calibrated_model.osim" for i in versions
    ])

print(ruta_archivos)

# ruta_archivos = [
#     f"data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V{i}/calibrated_model.osim" for i in range(1,16)    
# ]

# ruta_archivos = [
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V1/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V2/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V3/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V4/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V5/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V6/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V7/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V8/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V9/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V10/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V11/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V12/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V13/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V14/calibrated_model.osim",
#     "data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V15/calibrated_model.osim"
# ]

# for idx, ruta_archivo in enumerate(ruta_archivos, 1):
i = 0
for fecha, versions in fechas_grabacion.items():
    for idx in versions:
        i += 1
        ruta_archivo = f"data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/{fecha}/V{idx}/calibrated_model.osim"
        print(f"\n{'='*80}")
        # print(f"PROCESANDO ARCHIVO {idx}/{len(ruta_archivos)}: {ruta_archivo}")
        print(f"PROCESANDO ARCHIVO {i}/{len(ruta_archivos)}: {ruta_archivo}")
        print(f"{'='*80}")
        
        try:
            posiciones_opensim = obtener_posiciones_globales(ruta_archivo, nueva_ruta_vtp=ruta_vtp)
            
            # --- CÁLCULO INCIAL SOLICITADO: DESIGUALDAD TRIANGULAR ---
            if all(k in posiciones_opensim for k in ["Pelvis", "Torso", "Hombro_R"]):
                p_pelvis = posiciones_opensim["Pelvis"]
                p_torso = posiciones_opensim["Torso"]
                p_hombro = posiciones_opensim["Hombro_R"]
                
                d_pelvis_torso = sum((a - b)**2 for a, b in zip(p_pelvis, p_torso))**0.5
                d_torso_hombro = sum((a - b)**2 for a, b in zip(p_torso, p_hombro))**0.5
                d_maxima = d_pelvis_torso + d_torso_hombro
                
                print(f"\n--- CÁLCULO INICIAL: DESIGUALDAD TRIANGULAR ---")
                print(f"Distancia Pelvis -> Torso:  {d_pelvis_torso:.4f} m")
                print(f"Distancia Torso -> Hombro:  {d_torso_hombro:.4f} m")
                print(f"DISTANCIA MÁXIMA (Pelvis-Hombro): {d_maxima:.4f} m")
                print(f"-------------------------------------------------\n")

            # guardar_en_txt_comparativo(ruta_archivo, posiciones_opensim)
            # guardar_en_txt_separado(ruta_archivo, posiciones_opensim)
            
            # Generar ruta del .mot dinámicamente asumiendo que se llaman ik_kinematics_v3.mot (cámbialo si es necesario)
            # ruta_mot = ruta_archivo.replace("calibrated_model.osim", "ik_kinematics_v3.mot")
            # ruta_mot = [
            #     f"data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V{idx}/ik_kinematics_v3.mot"
            # ]
            if segmented:
                # ruta_mot = [
                #     f"data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory/8-abr-2026/V{idx}/displacing.mot", 
                #     f"data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory/8-abr-2026/V{idx}/picking.mot",
                #     f"data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory/8-abr-2026/V{idx}/placing.mot"
                # ]
                ruta_mot = [
                    f"data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory/{fecha}/V{idx}/displacing.mot", 
                    f"data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory/{fecha}/V{idx}/picking.mot",
                    f"data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory/{fecha}/V{idx}/placing.mot"
                ]
            else:
                ruta_mot = [
                    f"data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/{fecha}/V{idx}/ik_kinematics_v3.mot"
                ]
                # ruta_mot = [
                #     f"data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory/8-abr-2026/V{idx}/ik_kinematics_v3.mot"
                # ]
            
            guardar_en_txt_comparativo(ruta_archivo, posiciones_opensim)

            # Procesar IK si el archivo .mot existe
            for mot in ruta_mot:
                procesar_cinematica_inversa_csv(ruta_archivo, mot, segmented, nueva_ruta_vtp=ruta_vtp)
                
            print(f"✓ Archivo procesado correctamente.")
        except Exception as e:
            print(f"❌ Ocurrió un error al procesar el archivo {ruta_archivo}: {e}")

print(f"\n{'='*80}")
print("PROCESAMIENTO COMPLETADO")
print(f"{'='*80}")

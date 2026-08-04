import csv
import os
import shutil
import sys
import math

# Asegurarse de poder importar calculate_shoulder_correction
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)
import calculate_shoulder_correction as csc

def get_pt(row, name):
    return [float(row[f"{name}_x"]), float(row[f"{name}_y"]), float(row[f"{name}_z"])]

def angle_between(v1, v2):
    v1_u = csc.norm(v1)
    v2_u = csc.norm(v2)
    # Evitar errores de dominio por precisión flotante
    cos_theta = max(min(csc.dot(v1_u, v2_u), 1.0), -1.0)
    return math.acos(cos_theta)

def process_and_apply_offset():
    base_dir = os.path.abspath(os.path.join(SCRIPT_DIR, "../Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory_csv_transformed"))
    target_files = ["displacing.csv", "picking.csv", "placing.csv"]
    
    archivos_encontrados = 0
    archivos_procesados = 0
    
    print(f"Iniciando búsqueda en: {base_dir}")
    
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file in target_files:
                archivos_encontrados += 1
                csv_file = os.path.join(root, file)
                
                try:
                    # Leer el archivo completo
                    with open(csv_file, mode='r', newline='', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        fieldnames = reader.fieldnames
                        
                        if not fieldnames:
                            continue
                            
                        if 'tcp_robot_objetivo_z' not in fieldnames:
                            continue
                            
                        rows = list(reader)
                    
                    if not rows:
                        continue

                    min_tcp_z = float('inf')
                    min_row_idx = -1
                    
                    # Primera pasada: encontrar la fila con el TCP más bajo
                    for i, row in enumerate(rows):
                        try:
                            tcp_z = float(row['tcp_robot_objetivo_z'])
                            if tcp_z < min_tcp_z:
                                min_tcp_z = tcp_z
                                min_row_idx = i
                        except ValueError:
                            pass
                    
                    if min_row_idx != -1:
                        archivos_procesados += 1
                        
                        # Extraer los datos de la fila del punto más bajo
                        min_row = rows[min_row_idx]
                        
                        TCP_orig = get_pt(min_row, 'tcp_robot_objetivo')
                        P = [0.0, 0.0, 0.0]
                        H_hum = [float(min_row['hombro_x']), float(min_row['hombro_y']), float(min_row['hombro_z'])]
                        M_hum = [float(min_row['muñeca_x']), float(min_row['muñeca_y']), float(min_row['muñeca_z'])]
                        
                        P_H = H_hum
                        H_M = [M_hum[j] - H_hum[j] for j in range(3)]
                        theta_hum = angle_between(P_H, H_M)
                        
                        H_rob = get_pt(min_row, 'hombro_robot')
                        C_rot = get_pt(min_row, 'codo_robot_rotado') # codo de referencia para solver
                        W1_orig = get_pt(min_row, 'muñeca_1_gripper')
                        
                        R = csc.dist(P, TCP_orig)
                        if R == 0:
                            R = 1e-6
                            
                        phi = math.atan2(TCP_orig[1], TCP_orig[0])
                        
                        alpha_min_val = 0.2 / R
                        if alpha_min_val > 1.0:
                            alpha_min_val = 1.0
                        elif alpha_min_val < -1.0:
                            alpha_min_val = -1.0
                            
                        alpha_min = math.asin(alpha_min_val)
                        
                        # Buscar el alfa óptimo en [alpha_min, pi/2]
                        # Discretizamos en 1000 pasos
                        best_alpha = alpha_min
                        min_error = float('inf')
                        best_delta = [0.0, 0.0, 0.0]
                        
                        # alpha va desde alpha_min hasta pi/2
                        num_steps = 1000
                        for step in range(num_steps + 1):
                            alpha = alpha_min + (math.pi/2 - alpha_min) * (step / num_steps)
                            
                            TCP_cand = [R * math.cos(alpha) * math.cos(phi),
                                        R * math.cos(alpha) * math.sin(phi),
                                        R * math.sin(alpha)]
                                        
                            delta = [TCP_cand[j] - TCP_orig[j] for j in range(3)]
                            W1_cand = [W1_orig[j] + delta[j] for j in range(3)]
                            C_rot_cand = [C_rot[j] + delta[j] for j in range(3)]
                            
                            # Verificar si la muñeca es alcanzable: |H_rob - W1_cand| <= A2 + A3
                            dist_HW = csc.dist(H_rob, W1_cand)
                            if dist_HW > csc.A2 + csc.A3:
                                continue # inalcanzable
                                
                            try:
                                C_cand = csc.step7_final_elbow(H_rob, W1_cand, C_rot_cand)
                                H_C = [C_cand[j] - H_rob[j] for j in range(3)]
                                C_W = [W1_cand[j] - C_cand[j] for j in range(3)]
                                theta_rob = angle_between(H_C, C_W)
                                
                                error = abs(theta_hum - theta_rob)
                                if error < min_error:
                                    min_error = error
                                    best_alpha = alpha
                                    best_delta = delta
                            except Exception:
                                pass
                                
                        # Si no encontramos ningún punto válido (muy raro), dejamos delta=0
                        if min_error == float('inf'):
                            print(f"⚠️ No se encontró solución válida en la circunferencia para {csv_file}")
                            best_delta = [0.0, 0.0, 0.0]
                        
                        print(f"[{file}] min_z original: {min_tcp_z:.3f}m | alpha opt: {math.degrees(best_alpha):.2f}° | Z_nuevo: {TCP_orig[2]+best_delta[2]:.3f}m | Error áng min: {math.degrees(min_error):.2f}°")
                        
                        # Definir nuevas columnas
                        new_columns = [
                            'tcp_elevado_x', 'tcp_elevado_y', 'tcp_elevado_z',
                            'tool0_elevado_x', 'tool0_elevado_y', 'tool0_elevado_z',
                            'muñeca_1_elevada_x', 'muñeca_1_elevada_y', 'muñeca_1_elevada_z',
                            'muñeca_2_elevada_x', 'muñeca_2_elevada_y', 'muñeca_2_elevada_z',
                            'muñeca_3_elevada_x', 'muñeca_3_elevada_y', 'muñeca_3_elevada_z',
                            'codo_elevado_x', 'codo_elevado_y', 'codo_elevado_z'
                        ]
                        
                        # Añadir al final de los fieldnames si no existen
                        new_fieldnames = list(fieldnames)
                        for col in new_columns:
                            if col not in new_fieldnames:
                                new_fieldnames.append(col)
                        
                        # Segunda pasada: aplicar delta óptimo a TODAS las filas
                        for row in rows:
                            try:
                                # Variables base
                                H_rob = get_pt(row, 'hombro_robot')
                                C_rot = get_pt(row, 'codo_robot_rotado')
                                
                                # Aplicar desplazamiento rígido global
                                tcp_o = get_pt(row, 'tcp_robot_objetivo')
                                tool0_o = get_pt(row, 'tool0_robot')
                                w1_o = get_pt(row, 'muñeca_1_gripper')
                                w2_o = get_pt(row, 'muñeca_2_gripper')
                                w3_o = get_pt(row, 'muñeca_3_gripper')
                                
                                row['tcp_elevado_x'], row['tcp_elevado_y'], row['tcp_elevado_z'] = [tcp_o[j] + best_delta[j] for j in range(3)]
                                row['tool0_elevado_x'], row['tool0_elevado_y'], row['tool0_elevado_z'] = [tool0_o[j] + best_delta[j] for j in range(3)]
                                
                                w1_elevada = [w1_o[j] + best_delta[j] for j in range(3)]
                                row['muñeca_1_elevada_x'], row['muñeca_1_elevada_y'], row['muñeca_1_elevada_z'] = w1_elevada
                                
                                row['muñeca_2_elevada_x'], row['muñeca_2_elevada_y'], row['muñeca_2_elevada_z'] = [w2_o[j] + best_delta[j] for j in range(3)]
                                row['muñeca_3_elevada_x'], row['muñeca_3_elevada_y'], row['muñeca_3_elevada_z'] = [w3_o[j] + best_delta[j] for j in range(3)]
                                
                                # Recalcular codo para cada fila usando la nueva posición de la muñeca
                                C_rot_elevado = [C_rot[j] + best_delta[j] for j in range(3)]
                                C_def = csc.step7_final_elbow(H_rob, w1_elevada, C_rot_elevado)
                                row['codo_elevado_x'], row['codo_elevado_y'], row['codo_elevado_z'] = C_def
                                
                            except (ValueError, TypeError, KeyError) as e:
                                for c in new_columns:
                                    row[c] = ''
                        
                        # Escribir de vuelta al archivo
                        temp_file = csv_file + '.tmp'
                        with open(temp_file, mode='w', newline='', encoding='utf-8') as f:
                            writer = csv.DictWriter(f, fieldnames=new_fieldnames)
                            writer.writeheader()
                            writer.writerows(rows)
                        
                        shutil.move(temp_file, csv_file)
                        
                        # Generar archivo limpio en simulation_projects/IRL_Dataset
                        path_parts = os.path.normpath(csv_file).split(os.sep)
                        fecha = path_parts[-3]
                        version = path_parts[-2]
                        filename = path_parts[-1]
                        
                        output_base_dir = os.path.abspath(os.path.join(SCRIPT_DIR, "../../../simulation_projects/IRL_Dataset"))
                        output_dir = os.path.join(output_base_dir, fecha, version)
                        os.makedirs(output_dir, exist_ok=True)
                        output_file_path = os.path.join(output_dir, filename)
                        
                        output_fieldnames = [
                            'Time',
                            'hombro_robot_x','hombro_robot_y','hombro_robot_z',
                            'codo_robot_def_x','codo_robot_def_y','codo_robot_def_z',
                            'muñeca_1_gripper_x','muñeca_1_gripper_y','muñeca_1_gripper_z',
                            'muñeca_2_gripper_x','muñeca_2_gripper_y','muñeca_2_gripper_z',
                            'muñeca_3_gripper_x','muñeca_3_gripper_y','muñeca_3_gripper_z',
                            'tool0_robot_x','tool0_robot_y','tool0_robot_z',
                            'tcp_robot_objetivo_x','tcp_robot_objetivo_y','tcp_robot_objetivo_z'
                        ]
                        
                        output_rows = []
                        for r in rows:
                            out_row = {
                                'Time': r.get('Time', ''),
                                'hombro_robot_x': r.get('hombro_robot_x', ''),
                                'hombro_robot_y': r.get('hombro_robot_y', ''),
                                'hombro_robot_z': r.get('hombro_robot_z', ''),
                                'codo_robot_def_x': r.get('codo_elevado_x', ''),
                                'codo_robot_def_y': r.get('codo_elevado_y', ''),
                                'codo_robot_def_z': r.get('codo_elevado_z', ''),
                                'muñeca_1_gripper_x': r.get('muñeca_1_elevada_x', ''),
                                'muñeca_1_gripper_y': r.get('muñeca_1_elevada_y', ''),
                                'muñeca_1_gripper_z': r.get('muñeca_1_elevada_z', ''),
                                'muñeca_2_gripper_x': r.get('muñeca_2_elevada_x', ''),
                                'muñeca_2_gripper_y': r.get('muñeca_2_elevada_y', ''),
                                'muñeca_2_gripper_z': r.get('muñeca_2_elevada_z', ''),
                                'muñeca_3_gripper_x': r.get('muñeca_3_elevada_x', ''),
                                'muñeca_3_gripper_y': r.get('muñeca_3_elevada_y', ''),
                                'muñeca_3_gripper_z': r.get('muñeca_3_elevada_z', ''),
                                'tool0_robot_x': r.get('tool0_elevado_x', ''),
                                'tool0_robot_y': r.get('tool0_elevado_y', ''),
                                'tool0_robot_z': r.get('tool0_elevado_z', ''),
                                'tcp_robot_objetivo_x': r.get('tcp_elevado_x', ''),
                                'tcp_robot_objetivo_y': r.get('tcp_elevado_y', ''),
                                'tcp_robot_objetivo_z': r.get('tcp_elevado_z', ''),
                            }
                            output_rows.append(out_row)
                            
                        with open(output_file_path, 'w', newline='', encoding='utf-8') as f_out:
                            writer_out = csv.DictWriter(f_out, fieldnames=output_fieldnames)
                            writer_out.writeheader()
                            writer_out.writerows(output_rows)
                        
                except Exception as e:
                    import traceback
                    print(f"Error procesando {csv_file}: {e}")
                    traceback.print_exc()

    print(f"\nResumen:")
    print(f"Archivos encontrados: {archivos_encontrados}")
    print(f"Archivos procesados exitosamente: {archivos_procesados}")

if __name__ == "__main__":
    process_and_apply_offset()

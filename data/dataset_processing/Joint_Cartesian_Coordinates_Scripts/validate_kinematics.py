import os
import datetime
import numpy as np
import pandas as pd
import optuna
import roboticstoolbox as rtb
import scipy.optimize as opt
from spatialmath import SE3
import matplotlib.pyplot as plt

import threading
import multiprocessing
from scipy.signal import find_peaks
from scipy.stats import linregress

class BatchEarlyStoppingCallback:
    def __init__(self, patience_batches=5, threshold=0.0):
    # def __init__(self, patience_batches=5, threshold=0.5):
        self.patience_batches = patience_batches
        self.threshold = threshold
        
        try:
            self.batch_size = multiprocessing.cpu_count()
        except:
            self.batch_size = 8
            
        self.trials_in_current_batch = 0
        self.best_value_at_batch_start = float('inf')
        self.no_improvement_batches = 0
        
        self.lock = threading.Lock()
        self.is_stopped = False

    def __call__(self, study, trial):
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return
            
        with self.lock:
            if self.is_stopped:
                return
                
            current_value = study.best_value
            
            # Parada por óptimo global (inmediata)
            if current_value <= self.threshold:
                print(f"\n[Early Stop] ¡Óptimo global alcanzado! (Loss: {current_value:.4f} <= {self.threshold}). Deteniendo la búsqueda.")
                study.stop()
                self.is_stopped = True
                return
                
            # Lógica de agrupamiento por Lotes
            self.trials_in_current_batch += 1
            
            # Cuando termina el lote de hilos
            if self.trials_in_current_batch >= self.batch_size:
                if current_value < self.best_value_at_batch_start:
                    self.no_improvement_batches = 0
                    self.best_value_at_batch_start = current_value
                else:
                    self.no_improvement_batches += 1
                    
                    if self.no_improvement_batches >= self.patience_batches:
                        print(f"\n[Early Stop] Sin mejora durante {self.patience_batches} lotes seguidos (aprox. {self.patience_batches * self.batch_size} trials). Deteniendo la búsqueda.")
                        study.stop()
                        self.is_stopped = True
                        return
                
                # Reiniciar contador para el próximo lote
                self.trials_in_current_batch = 0

# ---------------------------------------------------------------------------
# 1. MÚTRICAS DE SUAVIDAD (SPARC y Dimensionless Jerk)
# ---------------------------------------------------------------------------
def calculate_sparc(v_profile, fs, padlevel=4, fc=10.0):
    """
    Calcula el Spectral Arc Length (SPARC) de un perfil de velocidad.
    Basado en Balasubramanian et al. (2015).
    """
    v_profile = np.array(v_profile)
    # Rellenar con ceros para mejorar la resolución en frecuencia
    nfft = int(pow(2, np.ceil(np.log2(len(v_profile))) + padlevel))
    V = np.fft.rfft(v_profile, nfft)
    f = np.fft.rfftfreq(nfft, 1.0/fs)
    
    # Espectro de magnitud normalizado
    V_mag = np.abs(V)
    if V_mag[0] == 0: return -np.inf # Evitar división por cero
    V_mag = V_mag / V_mag[0]
    
    # Filtrar frecuencias de interés
    idx = np.where(f <= fc)[0]
    f_c = f[idx]
    V_c = V_mag[idx]
    
    # Calcular longitud de arco (SPARC)
    df = f_c[1] - f_c[0]
    dV_df = np.diff(V_c) / df
    
    arc_length = np.sum(np.sqrt(1 + dV_df**2) * df)
    return -arc_length  # SPARC siempre es negativo. Más cerca de 0 = más suave.

def calculate_ldlj(positions, dt):
    """
    Calcula el Log Dimensionless Jerk (LDLJ).
    """
    pos = np.array(positions)
    vel = np.gradient(pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)
    
    jerk_sq = np.sum(jerk**2, axis=1)
    jerk_cost = np.trapz(jerk_sq, dx=dt)
    
    duration = len(pos) * dt
    path_length = np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))
    
    if path_length == 0: return 0
    
    dimensionless_jerk = (duration**5 / path_length**2) * jerk_cost
    return -np.log(dimensionless_jerk) if dimensionless_jerk > 0 else 0

def calculate_peaks(speed_profile):
    """
    Cuenta el número de picos en el perfil de velocidad.
    """
    peaks, _ = find_peaks(speed_profile, prominence=max(speed_profile)*0.1 if max(speed_profile) > 0 else 1e-5)
    return len(peaks)

def calculate_power_law(positions, dt):
    """
    Calcula la Ley de Potencias 2/3: v = k * R^(1/3). Devuelve la pendiente real (beta) y el coeficiente R^2.
    """
    pos = np.array(positions)
    vel = np.gradient(pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    
    speed = np.linalg.norm(vel, axis=1)
    speed_safe = np.where(speed < 1e-5, 1e-5, speed)
    
    cross_va = np.cross(vel, acc)
    norm_cross = np.linalg.norm(cross_va, axis=1)
    norm_cross_safe = np.where(norm_cross < 1e-5, 1e-5, norm_cross)
    
    curvature_radius = (speed_safe**3) / norm_cross_safe
    
    log_v = np.log(speed_safe)
    log_R = np.log(curvature_radius)
    
    slope, intercept, r_value, p_value, std_err = linregress(log_R, log_v)
    return slope, r_value**2


# ---------------------------------------------------------------------------
# 2. ENTORNO DEL ROBOT Y DATOS
# ---------------------------------------------------------------------------
ur5e_dh = [
    rtb.RevoluteDH(d=0.1625,  a=0,       alpha=np.pi/2),
    rtb.RevoluteDH(d=0,       a=-0.425,  alpha=0),
    rtb.RevoluteDH(d=0,       a=-0.3922, alpha=0),
    rtb.RevoluteDH(d=0.1333,  a=0,       alpha=np.pi/2),
    rtb.RevoluteDH(d=0.0997,  a=0,       alpha=-np.pi/2),
    rtb.RevoluteDH(d=0.0996,  a=0,       alpha=0)
]
robot = rtb.DHRobot(ur5e_dh, name="UR5e")

def extract_trajectory_data(csv_path):
    df = pd.read_csv(csv_path)
    dt = df['Time'].iloc[1] - df['Time'].iloc[0] if len(df)>1 else 0.01
    fs = 1.0 / dt
    
    tcp_humano = df[['tool0_robot_x', 'tool0_robot_y', 'tool0_robot_z']].values
    vel_humano = np.gradient(tcp_humano, dt, axis=0)
    speed_humano = np.linalg.norm(vel_humano, axis=1)
    
    sparc_humano = calculate_sparc(speed_humano, fs)
    ldlj_humano = calculate_ldlj(tcp_humano, dt)
    picos_humano = calculate_peaks(speed_humano)
    
    max_speed = np.max(speed_humano)
    vel_humano_norm = speed_humano / max_speed if max_speed > 0 else speed_humano
    
    return df, dt, fs, sparc_humano, ldlj_humano, picos_humano, vel_humano_norm, tcp_humano

# ---------------------------------------------------------------------------
# 3. SELECTOR DE RAMA CINEMÁTICA (Encuentra la mejor postura inicial)
# ---------------------------------------------------------------------------
def encontrar_mejor_postura_inicial(robot, row_inicial, w_codo, w_w1, w_tcp):
    C_target = np.array([row_inicial['codo_robot_def_x'], row_inicial['codo_robot_def_y'], row_inicial['codo_robot_def_z']])
    W1_target = np.array([row_inicial['muñeca_1_gripper_x'], row_inicial['muñeca_1_gripper_y'], row_inicial['muñeca_1_gripper_z']])
    W2_target = np.array([row_inicial['muñeca_2_gripper_x'], row_inicial['muñeca_2_gripper_y'], row_inicial['muñeca_2_gripper_z']])
    W3_target = np.array([row_inicial['muñeca_3_gripper_x'], row_inicial['muñeca_3_gripper_y'], row_inicial['muñeca_3_gripper_z']])
    TCP_target = np.array([row_inicial['tcp_robot_objetivo_x'], row_inicial['tcp_robot_objetivo_y'], row_inicial['tcp_robot_objetivo_z']])
    
    # Orientamos la base hacia el objetivo
    base_angle = np.arctan2(TCP_target[1], TCP_target[0])
    
    # 4 Configuraciones clásicas del UR5e
    semillas = [
        np.array([base_angle, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]),         # Normal, Codo Arriba
        np.array([base_angle, -np.pi/2, -np.pi/2, -np.pi/2, np.pi/2, 0]),         # Normal, Codo Abajo
        np.array([base_angle + np.pi, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]), # Hombro Invertido, Codo Arriba
        np.array([base_angle + np.pi, -np.pi/2, -np.pi/2, -np.pi/2, np.pi/2, 0])  # Hombro Invertido, Codo Abajo
    ]
    
    mejor_q = None
    mejor_error = float('inf')
    
    # Función de coste sin regularizador temporal (porque es el primer frame estático)
    def coste_inicial(q):
        links = robot.fkine_all(q)
        w3_pos = links[5].t
        tool0_pos = links[6].t
        dist_w3_t0 = np.linalg.norm(tool0_pos - w3_pos)
        z_vec = (tool0_pos - w3_pos) / dist_w3_t0 if dist_w3_t0 > 1e-9 else np.array([0.0, 0.0, 1.0])
        tcp_gripper = tool0_pos + 0.1386 * z_vec

        err = np.sum((links[2].t - C_target)**2) * w_codo
        err += np.sum((links[3].t - W1_target)**2) * w_w1
        err += np.sum((links[4].t - W2_target)**2) * w_w1
        err += np.sum((links[5].t - W3_target)**2) * w_w1
        err += np.sum((tcp_gripper - TCP_target)**2) * w_tcp
        return err

    # Probar las 4 semillas y quedarnos con la ganadora
    for semilla in semillas:
        res = opt.minimize(coste_inicial, semilla, method='L-BFGS-B')
        if res.fun < mejor_error:
            mejor_error = res.fun
            mejor_q = res.x
            
    return mejor_q


# ---------------------------------------------------------------------------
# 4. EL OPTIMIZADOR EXTERNO (OPTUNA)
# ---------------------------------------------------------------------------
def objective(trial, csv_path):
    df, dt, fs, sparc_humano, ldlj_humano, picos_humano, vel_humano_norm, tcp_humano = extract_trajectory_data(csv_path)
    
    # 1. Optuna propone hiperparámetros
    w_codo = trial.suggest_float('w_codo', 0.1, 5.0)
    w_w1 = trial.suggest_float('w_w1', 0.1, 5.0)
    w_tcp = trial.suggest_float('w_tcp', 1.0, 20.0) 
    w_reg = trial.suggest_float('w_reg', 0.001, 0.5) 
    
    # 2. Exploración inicial de la rama correcta
    q_prev = encontrar_mejor_postura_inicial(robot, df.iloc[0], w_codo, w_w1, w_tcp)
    
    tcp_robot = []
    q_robot = []
    error_espacial_total = 0
    error_codo_total = 0
    error_w1_total = 0
    error_w2_total = 0
    error_w3_total = 0
    
    # 3. Generar trayectoria completa con estos pesos
    for index, row in df.iterrows():
        C_target = np.array([row['codo_robot_def_x'], row['codo_robot_def_y'], row['codo_robot_def_z']])
        W1_target = np.array([row['muñeca_1_gripper_x'], row['muñeca_1_gripper_y'], row['muñeca_1_gripper_z']])
        W2_target = np.array([row['muñeca_2_gripper_x'], row['muñeca_2_gripper_y'], row['muñeca_2_gripper_z']])
        W3_target = np.array([row['muñeca_3_gripper_x'], row['muñeca_3_gripper_y'], row['muñeca_3_gripper_z']])
        TCP_target = np.array([row['tcp_robot_objetivo_x'], row['tcp_robot_objetivo_y'], row['tcp_robot_objetivo_z']])
        
        def skeleton_loss(q):
            links = robot.fkine_all(q)
            w3_pos = links[5].t
            tool0_pos = links[6].t
            dist_w3_t0 = np.linalg.norm(tool0_pos - w3_pos)
            z_vec = (tool0_pos - w3_pos) / dist_w3_t0 if dist_w3_t0 > 1e-9 else np.array([0.0, 0.0, 1.0])
            tcp_gripper = tool0_pos + 0.1386 * z_vec

            err = np.sum((links[2].t - C_target)**2) * w_codo
            err += np.sum((links[3].t - W1_target)**2) * w_w1
            err += np.sum((links[4].t - W2_target)**2) * w_w1
            err += np.sum((links[5].t - W3_target)**2) * w_w1
            err += np.sum((tcp_gripper - TCP_target)**2) * w_tcp
            err += np.sum((q - q_prev)**2) * w_reg
            return err

        res = opt.minimize(skeleton_loss, q_prev, method='L-BFGS-B', options={'maxiter': 1000})
        q_prev = res.x
        q_robot.append(q_prev)
        
        links = robot.fkine_all(q_prev)
        C_real = links[2].t
        W1_real = links[3].t
        W2_real = links[4].t
        w3_pos = links[5].t
        tool0_pos = links[6].t
        dist_w3_t0 = np.linalg.norm(tool0_pos - w3_pos)
        z_vec = (tool0_pos - w3_pos) / dist_w3_t0 if dist_w3_t0 > 1e-9 else np.array([0.0, 0.0, 1.0])
        tcp_gripper = tool0_pos + 0.1386 * z_vec
        
        tcp_robot.append(tcp_gripper)
        error_espacial_total += np.linalg.norm(tcp_gripper - TCP_target)
        error_codo_total += np.linalg.norm(C_real - C_target)
        error_w1_total += np.linalg.norm(W1_real - W1_target)
        error_w2_total += np.linalg.norm(W2_real - W2_target)
        error_w3_total += np.linalg.norm(w3_pos - W3_target)
        
    # 4. Evaluar la calidad natural de la trayectoria resultante
    tcp_robot = np.array(tcp_robot)
    vel_robot = np.gradient(tcp_robot, dt, axis=0)
    speed_robot = np.linalg.norm(vel_robot, axis=1)
    
    sparc_robot = calculate_sparc(speed_robot, fs)
    ldlj_robot = calculate_ldlj(tcp_robot, dt)
    picos_robot = calculate_peaks(speed_robot)
    
    max_speed_robot = np.max(speed_robot)
    vel_robot_norm = speed_robot / max_speed_robot if max_speed_robot > 0 else speed_robot
    
    error_perfil_velocidad = np.mean((vel_robot_norm - vel_humano_norm)**2)
    
    # Joint Space Smoothness (SPARC Articular Promedio)
    q_robot_arr = np.array(q_robot)
    vel_q = np.gradient(q_robot_arr, dt, axis=0)
    sparc_articular = 0
    for j in range(6):
        speed_j = np.abs(vel_q[:, j])
        sparc_articular += calculate_sparc(speed_j, fs)
    sparc_articular /= 6.0
    
    # 5. Calcular el Coste Global
    delta_sparc = abs(sparc_robot - sparc_humano)
    delta_ldlj = abs(ldlj_robot - ldlj_humano)
    delta_picos = abs(picos_robot - picos_humano)
    
    error_tcp_mm = (error_espacial_total / len(df)) * 1000.0 
    error_codo_mm = (error_codo_total / len(df)) * 1000.0 
    error_w1_mm = (error_w1_total / len(df)) * 1000.0 
    error_w2_mm = (error_w2_total / len(df)) * 1000.0 
    error_w3_mm = (error_w3_total / len(df)) * 1000.0 
    error_w_mm = (error_w1_mm + error_w2_mm + error_w3_mm) / 3.0
    
    error_brazo_mm = (error_tcp_mm + error_codo_mm + 3*error_w_mm) / 5.0
    
    # Pesos de la función de coste compuestos
    # loss = (delta_sparc * 10.0) + \
    #        (delta_ldlj * 5.0) + \
    #        (delta_picos * 2.0) + \
    #        (abs(sparc_articular) * 0.1) + \
    #        (error_perfil_velocidad * 50.0) + \
    #        (error_brazo_mm * 1.0) + \
    #        (error_tcp_mm * 2.0)

    loss = (delta_sparc * 10.0) + \
           (delta_ldlj * 10.0) + \
           (delta_picos * 2.0) + \
           (abs(sparc_articular) * 0.1) + \
           (error_perfil_velocidad * 50.0) + \
           (error_brazo_mm * 1.0)
    
    # Guardar atributos en los metadatos del trial para la selección final y posibles desempates
    trial.set_user_attr("delta_sparc", delta_sparc)
    trial.set_user_attr("delta_ldlj", delta_ldlj)
    trial.set_user_attr("delta_picos", delta_picos)
    trial.set_user_attr("error_perfil", error_perfil_velocidad)
    trial.set_user_attr("sparc_articular", sparc_articular)
    trial.set_user_attr("error_espacial", error_brazo_mm)
    trial.set_user_attr("error_tcp", error_tcp_mm)

    print(f"Loss: {loss:5.1f} | SPARC: {sparc_robot:6.1f} ({delta_sparc:4.1f}) | ErrEspacial(Brazo): {error_brazo_mm:4.1f}mm | ErrTCP: {error_tcp_mm:4.1f}mm | Picos: {picos_robot} | SPARC_Art: {sparc_articular:5.1f}")
    
    return loss


# ---------------------------------------------------------------------------
# 5. EVALUAR MEJORES PESOS Y GUARDAR RESULTADOS
# ---------------------------------------------------------------------------
def evaluate_best_weights(csv_path, best_params, best_loss, best_custom_trial=None):
    df, dt, fs, sparc_humano, ldlj_humano, picos_humano, vel_humano_norm, tcp_humano = extract_trajectory_data(csv_path)
    
    w_codo = best_params['w_codo']
    w_w1 = best_params['w_w1']
    w_tcp = best_params['w_tcp']
    w_reg = best_params['w_reg']
    
    # Calculamos la mejor postura inicial
    q_prev = encontrar_mejor_postura_inicial(robot, df.iloc[0], w_codo, w_w1, w_tcp)
    
    errores_hombro = []
    errores_codo = []
    errores_w1 = []
    errores_w2 = []
    errores_w3 = []
    errores_tcp = []
    trayectoria_datos = []
    
    print("\nEvaluando trayectoria con los mejores pesos encontrados...")
    
    for index, row in df.iterrows():
        C_target = np.array([row['codo_robot_def_x'], row['codo_robot_def_y'], row['codo_robot_def_z']])
        W1_target = np.array([row['muñeca_1_gripper_x'], row['muñeca_1_gripper_y'], row['muñeca_1_gripper_z']])
        W2_target = np.array([row['muñeca_2_gripper_x'], row['muñeca_2_gripper_y'], row['muñeca_2_gripper_z']])
        W3_target = np.array([row['muñeca_3_gripper_x'], row['muñeca_3_gripper_y'], row['muñeca_3_gripper_z']])
        TCP_target = np.array([row['tcp_robot_objetivo_x'], row['tcp_robot_objetivo_y'], row['tcp_robot_objetivo_z']])
        H_target = np.array([row['hombro_robot_x'], row['hombro_robot_y'], row['hombro_robot_z']])
        
        def skeleton_loss(q):
            links = robot.fkine_all(q)
            w3_pos = links[5].t
            tool0_pos = links[6].t
            dist_w3_t0 = np.linalg.norm(tool0_pos - w3_pos)
            z_vec = (tool0_pos - w3_pos) / dist_w3_t0 if dist_w3_t0 > 1e-9 else np.array([0.0, 0.0, 1.0])
            tcp_gripper = tool0_pos + 0.1386 * z_vec

            err = np.sum((links[2].t - C_target)**2) * w_codo
            err += np.sum((links[3].t - W1_target)**2) * w_w1
            err += np.sum((links[4].t - W2_target)**2) * w_w1
            err += np.sum((links[5].t - W3_target)**2) * w_w1
            err += np.sum((tcp_gripper - TCP_target)**2) * w_tcp
            err += np.sum((q - q_prev)**2) * w_reg
            return err

        res = opt.minimize(skeleton_loss, q_prev, method='L-BFGS-B', options={'maxiter': 1000})
        q_prev = res.x
        
        links = robot.fkine_all(q_prev)
        H_real = links[1].t
        C_real = links[2].t
        W1_real = links[3].t
        W2_real = links[4].t
        w3_pos = links[5].t
        tool0_pos = links[6].t
        
        dist_w3_t0 = np.linalg.norm(tool0_pos - w3_pos)
        z_vec = (tool0_pos - w3_pos) / dist_w3_t0 if dist_w3_t0 > 1e-9 else np.array([0.0, 0.0, 1.0])
        tcp_gripper = tool0_pos + 0.1386 * z_vec
        
        errores_hombro.append(np.linalg.norm(H_real - H_target))
        errores_codo.append(np.linalg.norm(C_real - C_target))
        errores_w1.append(np.linalg.norm(W1_real - W1_target))
        errores_w2.append(np.linalg.norm(W2_real - W2_target))
        errores_w3.append(np.linalg.norm(w3_pos - W3_target))
        errores_tcp.append(np.linalg.norm(tcp_gripper - TCP_target))

        # Guardar posiciones articulares y cartesianas
        frame_data = {
            'Frame': index,
            'Time': row.get('Time', index * dt),
            'q0': q_prev[0], 'q1': q_prev[1], 'q2': q_prev[2],
            'q3': q_prev[3], 'q4': q_prev[4], 'q5': q_prev[5],
            'Base_X': links[0].t[0], 'Base_Y': links[0].t[1], 'Base_Z': links[0].t[2],
            'Shoulder_X': links[1].t[0], 'Shoulder_Y': links[1].t[1], 'Shoulder_Z': links[1].t[2],
            'Elbow_X': links[2].t[0], 'Elbow_Y': links[2].t[1], 'Elbow_Z': links[2].t[2],
            'Wrist1_X': links[3].t[0], 'Wrist1_Y': links[3].t[1], 'Wrist1_Z': links[3].t[2],
            'Wrist2_X': links[4].t[0], 'Wrist2_Y': links[4].t[1], 'Wrist2_Z': links[4].t[2],
            'Wrist3_X': links[5].t[0], 'Wrist3_Y': links[5].t[1], 'Wrist3_Z': links[5].t[2],
            'Tool0_X': tool0_pos[0], 'Tool0_Y': tool0_pos[1], 'Tool0_Z': tool0_pos[2],
            'TCP_X': tcp_gripper[0], 'TCP_Y': tcp_gripper[1], 'TCP_Z': tcp_gripper[2]
        }
        trayectoria_datos.append(frame_data)

    timestamp = datetime.datetime.now().strftime('%d-%m-%Y_%H-%M-%S')

    # Guardar CSV de trayectoria
    df_trayectoria = pd.DataFrame(trayectoria_datos)
    csv_out_file = csv_path.replace('.csv', f'_trayectoria_robot_{timestamp}.csv')
    df_trayectoria.to_csv(csv_out_file, index=False)
    print(f"\nTrayectoria articular y cartesiana guardada en: {csv_out_file}")

    # Calcular la Ley de Potencias 2/3 a posteriori
    tcp_robot_final = np.array([ [t['TCP_X'], t['TCP_Y'], t['TCP_Z']] for t in trayectoria_datos ])
    slope_23, r_sq_23 = calculate_power_law(tcp_robot_final, dt)

    # Guardar en un TXT los pesos y errores
    txt_file = csv_path.replace('.csv', f'_resultados_{timestamp}.txt')
    with open(txt_file, 'w') as f:
        f.write("=== MEJORES PESOS ===\n")
        for k, v in best_params.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write(f"Mejor Loss: {best_loss:.4f}\n")
        
        if best_custom_trial:
            f.write("\n=== METRICAS BIOMECÁNICAS (Robot vs Humano) ===\n")
            f.write(f"Delta SPARC: {best_custom_trial.user_attrs.get('delta_sparc', 0):.4f}\n")
            f.write(f"Delta LDLJ:  {best_custom_trial.user_attrs.get('delta_ldlj', 0):.4f}\n")
            f.write(f"Delta Picos: {best_custom_trial.user_attrs.get('delta_picos', 0):.1f}\n")
            f.write(f"Error Perfil L2: {best_custom_trial.user_attrs.get('error_perfil', 0):.4f}\n")
            f.write(f"SPARC Articular: {best_custom_trial.user_attrs.get('sparc_articular', 0):.4f}\n")
            f.write(f"Ley de Potencias 2/3 (Pendiente observada): {slope_23:.4f} (R^2 = {r_sq_23:.4f})\n")
            f.write("  *(El objetivo biomecánico ideal es ~0.333)*\n")
            
        f.write("\n=== ERRORES MEDIOS (mm) ===\n")
        f.write(f"Hombro:   {np.mean(errores_hombro)*1000:.3f} mm\n")
        f.write(f"Codo:     {np.mean(errores_codo)*1000:.3f} mm\n")
        f.write(f"Muñeca 1: {np.mean(errores_w1)*1000:.3f} mm\n")
        f.write(f"Muñeca 2: {np.mean(errores_w2)*1000:.3f} mm\n")
        f.write(f"Muñeca 3: {np.mean(errores_w3)*1000:.3f} mm\n")
        f.write(f"TCP/Brida:{np.mean(errores_tcp)*1000:.3f} mm\n")
        
        f.write("\n=== FECHA Y HORA DE EJECUCIÓN ===\n")
        f.write(f"{datetime.datetime.now().strftime('%d-%m-%Y_%H:%M:%S')}\n")
    print(f"\nResultados guardados en {txt_file}")

    # Guardar gráfica
    plt.figure(figsize=(10, 5))
    plt.plot(np.array(errores_codo)*1000, label="Error Codo (mm)", color='coral')
    plt.plot(np.array(errores_w1)*1000, label="Error W1 (mm)", color='steelblue')
    plt.plot(np.array(errores_w2)*1000, label="Error W2 (mm)", color='cyan')
    plt.plot(np.array(errores_w3)*1000, label="Error W3 (mm)", color='deepskyblue')
    plt.plot(np.array(errores_tcp)*1000, label="Error TCP (mm)", color='green', linestyle='--')
    plt.title("Evolución del Gap Cinemático (Pesos Optimizados)")
    plt.xlabel("Frame")
    plt.ylabel("Error Euclidiano (mm)")
    plt.xlim(0, len(df))
    plt.ylim(bottom=0)
    plt.legend()
    plt.grid(alpha=0.3)
    
    plot_file = csv_path.replace('.csv', f'_plot_optimized_{timestamp}.png')
    plt.savefig(plot_file)
    plt.close()
    print(f"Gráfica guardada en: {plot_file}")


# ---------------------------------------------------------------------------
# 6. LANZAR EL ESTUDIO EN BUCLE
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sd = os.path.dirname(os.path.abspath(__file__))
    
    fechas = {"8-abr-2026": range(1, 16), "4-may-2026": range(1, 86)}
    
    for fecha, versions in fechas.items():
        base_input_path = f"simulation_projects/IRL_Dataset/{fecha}"

        for idx in versions:
            file_names = [
                f"V{idx}/displacing.csv",
                f"V{idx}/picking.csv",
                f"V{idx}/placing.csv"
            ]

            for i, file_name in enumerate(file_names):
                archivo_csv = os.path.join(base_input_path, file_name)
                
                # Comprobar si el archivo de origen existe antes de leerlo
                if not os.path.exists(archivo_csv):
                    print(f"⚠️ Aviso: Se salta {file_name} porque no existe en origen ({archivo_csv})")
                    continue

                print(f"\n{'='*80}")
                print(f"PROCESANDO: {archivo_csv}")
                print(f"{'='*80}")

                # Crear un estudio con Optuna
                study = optuna.create_study(direction='minimize')
                
                # Ejecutar hasta 500 iteraciones en paralelo con early stop por lotes
                study.optimize(lambda trial: objective(trial, archivo_csv), 
                               n_trials=500, 
                               n_jobs=-1,
                               callbacks=[BatchEarlyStoppingCallback(patience_batches=3)])
                
                completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
                best_loss = study.best_value
                
                # Quedarnos estrictamente con los intentos que tienen la MEJOR función de pérdida
                # (Usamos 1e-6 de tolerancia por posibles redondeos de coma flotante)
                tied_best_trials = [t for t in completed_trials if t.value <= best_loss + 1e-6]
                
                # De esos intentos (en caso de haber más de uno), el mejor será el que minimice la diferencia de SPARC.
                # Si sigue habiendo empate, se tomará el que minimice el error espacial.
                best_custom_trial = min(tied_best_trials, key=lambda t: (t.user_attrs.get("delta_sparc", float('inf')), t.user_attrs.get("error_espacial", float('inf'))))
                
                print("\n--- MEJORES PESOS ENCONTRADOS (Desempate por Mínimo SPARC -> Mínimo Error Espacial) ---")
                best_params = best_custom_trial.params
                for key, value in best_params.items():
                    print(f"{key}: {value:.4f}")
                    
                print(f"Loss del intento seleccionado: {best_custom_trial.value:.4f}")
                print(f"Error Espacial de este intento: {best_custom_trial.user_attrs.get('error_espacial', 0):.2f} mm")
                
                # Guardar txt, generar gráfica y obtener CSV de q_1 a q_6
                evaluate_best_weights(archivo_csv, best_params, best_custom_trial.value, best_custom_trial)

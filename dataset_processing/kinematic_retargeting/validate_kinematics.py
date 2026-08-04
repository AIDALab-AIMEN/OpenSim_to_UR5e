import os
import datetime
import numpy as np
import pandas as pd
import optuna
import torch
import scipy.optimize as opt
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
    if V_mag[0] == 0: return 0.0 # Evitar división por cero y devolver suavidad perfecta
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
# 2. ENTORNO DEL ROBOT Y DATOS (PyTorch Batched Kinematics)
# ---------------------------------------------------------------------------
def ur5e_fkine_batched(q):
    """
    Computes batched Forward Kinematics for UR5e using standard DH parameters.
    q: torch.Tensor of shape (N, 6)
    Returns: List of 7 tensors of shape (N, 4, 4)
             [T_base, T_shoulder, T_elbow, T_w1, T_w2, T_w3, T_tool0]
    """
    device = q.device
    N = q.shape[0]
    dtype = q.dtype
    
    d = torch.tensor([0.1625, 0, 0, 0.1333, 0.0997, 0.0996], device=device, dtype=dtype)
    a = torch.tensor([0, -0.425, -0.3922, 0, 0, 0], device=device, dtype=dtype)
    alpha = torch.tensor([np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0], device=device, dtype=dtype)
    
    cos_q = torch.cos(q)
    sin_q = torch.sin(q)
    cos_alpha = torch.cos(alpha)
    sin_alpha = torch.sin(alpha)
    
    T_list = []
    
    T_base = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).repeat(N, 1, 1)
    T_list.append(T_base)
    
    T_current = T_base
    for i in range(6):
        T_i = torch.zeros((N, 4, 4), device=device, dtype=dtype)
        T_i[:, 0, 0] = cos_q[:, i]
        T_i[:, 0, 1] = -sin_q[:, i] * cos_alpha[i]
        T_i[:, 0, 2] = sin_q[:, i] * sin_alpha[i]
        T_i[:, 0, 3] = a[i] * cos_q[:, i]
        
        T_i[:, 1, 0] = sin_q[:, i]
        T_i[:, 1, 1] = cos_q[:, i] * cos_alpha[i]
        T_i[:, 1, 2] = -cos_q[:, i] * sin_alpha[i]
        T_i[:, 1, 3] = a[i] * sin_q[:, i]
        
        T_i[:, 2, 1] = sin_alpha[i]
        T_i[:, 2, 2] = cos_alpha[i]
        T_i[:, 2, 3] = d[i]
        
        T_i[:, 3, 3] = 1.0
        
        T_current = torch.bmm(T_current, T_i)
        T_list.append(T_current)
        
    return T_list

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
def encontrar_mejor_postura_inicial_pt(row_inicial, w_codo, w_w1, w_tcp, device):
    C_target = torch.tensor([row_inicial['codo_robot_def_x'], row_inicial['codo_robot_def_y'], row_inicial['codo_robot_def_z']], device=device, dtype=torch.float32)
    W1_target = torch.tensor([row_inicial['muñeca_1_gripper_x'], row_inicial['muñeca_1_gripper_y'], row_inicial['muñeca_1_gripper_z']], device=device, dtype=torch.float32)
    W2_target = torch.tensor([row_inicial['muñeca_2_gripper_x'], row_inicial['muñeca_2_gripper_y'], row_inicial['muñeca_2_gripper_z']], device=device, dtype=torch.float32)
    W3_target = torch.tensor([row_inicial['muñeca_3_gripper_x'], row_inicial['muñeca_3_gripper_y'], row_inicial['muñeca_3_gripper_z']], device=device, dtype=torch.float32)
    TCP_target = torch.tensor([row_inicial['tcp_robot_objetivo_x'], row_inicial['tcp_robot_objetivo_y'], row_inicial['tcp_robot_objetivo_z']], device=device, dtype=torch.float32)
    
    base_angle = torch.atan2(TCP_target[1], TCP_target[0]).item()
    
    semillas = torch.tensor([
        [base_angle, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0],
        [base_angle, -np.pi/2, -np.pi/2, -np.pi/2, np.pi/2, 0],
        [base_angle + np.pi, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0],
        [base_angle + np.pi, -np.pi/2, -np.pi/2, -np.pi/2, np.pi/2, 0]
    ], device=device, dtype=torch.float32)
    
    q = torch.nn.Parameter(semillas.clone())
    optimizer = torch.optim.LBFGS([q], max_iter=100, line_search_fn="strong_wolfe")
    
    def closure():
        optimizer.zero_grad()
        links = ur5e_fkine_batched(q)
        C_real = links[2][:, :3, 3]
        W1_real = links[3][:, :3, 3]
        W2_real = links[4][:, :3, 3]
        W3_real = links[5][:, :3, 3]
        Tool0_real = links[6][:, :3, 3]
        
        dist_w3_t0 = torch.norm(Tool0_real - W3_real, dim=1, keepdim=True)
        z_vec = (Tool0_real - W3_real) / torch.clamp(dist_w3_t0, min=1e-9)
        tcp_gripper = Tool0_real + 0.1386 * z_vec
        
        err = torch.sum((C_real - C_target)**2, dim=1) * w_codo
        err += torch.sum((W1_real - W1_target)**2, dim=1) * w_w1
        err += torch.sum((W2_real - W2_target)**2, dim=1) * w_w1
        err += torch.sum((W3_real - W3_target)**2, dim=1) * w_w1
        err += torch.sum((tcp_gripper - TCP_target)**2, dim=1) * w_tcp
        
        loss = err.sum()
        loss.backward()
        return loss
        
    optimizer.step(closure)
    
    with torch.no_grad():
        links = ur5e_fkine_batched(q)
        C_real = links[2][:, :3, 3]
        W1_real = links[3][:, :3, 3]
        W2_real = links[4][:, :3, 3]
        W3_real = links[5][:, :3, 3]
        Tool0_real = links[6][:, :3, 3]
        
        dist_w3_t0 = torch.norm(Tool0_real - W3_real, dim=1, keepdim=True)
        z_vec = (Tool0_real - W3_real) / torch.clamp(dist_w3_t0, min=1e-9)
        tcp_gripper = Tool0_real + 0.1386 * z_vec
        
        err = torch.sum((C_real - C_target)**2, dim=1) * w_codo
        err += torch.sum((W1_real - W1_target)**2, dim=1) * w_w1
        err += torch.sum((W2_real - W2_target)**2, dim=1) * w_w1
        err += torch.sum((W3_real - W3_target)**2, dim=1) * w_w1
        err += torch.sum((tcp_gripper - TCP_target)**2, dim=1) * w_tcp
        
        best_idx = torch.argmin(err)
        mejor_q = q[best_idx].cpu().numpy()
        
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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    q_prev = encontrar_mejor_postura_inicial_pt(df.iloc[0], w_codo, w_w1, w_tcp, device)
    
    # 3. Generar trayectoria completa con estos pesos en batch (PyTorch)
    N = len(df)
    C_target = torch.tensor(df[['codo_robot_def_x', 'codo_robot_def_y', 'codo_robot_def_z']].values, device=device, dtype=torch.float32)
    W1_target = torch.tensor(df[['muñeca_1_gripper_x', 'muñeca_1_gripper_y', 'muñeca_1_gripper_z']].values, device=device, dtype=torch.float32)
    W2_target = torch.tensor(df[['muñeca_2_gripper_x', 'muñeca_2_gripper_y', 'muñeca_2_gripper_z']].values, device=device, dtype=torch.float32)
    W3_target = torch.tensor(df[['muñeca_3_gripper_x', 'muñeca_3_gripper_y', 'muñeca_3_gripper_z']].values, device=device, dtype=torch.float32)
    TCP_target = torch.tensor(df[['tcp_robot_objetivo_x', 'tcp_robot_objetivo_y', 'tcp_robot_objetivo_z']].values, device=device, dtype=torch.float32)
    
    q = torch.tensor(q_prev, device=device, dtype=torch.float32).unsqueeze(0).repeat(N, 1)
    q = torch.nn.Parameter(q)
    
    optimizer = torch.optim.LBFGS([q], max_iter=150, line_search_fn="strong_wolfe")
    
    def closure():
        optimizer.zero_grad()
        links = ur5e_fkine_batched(q)
        C_real = links[2][:, :3, 3]
        W1_real = links[3][:, :3, 3]
        W2_real = links[4][:, :3, 3]
        W3_real = links[5][:, :3, 3]
        Tool0_real = links[6][:, :3, 3]
        
        dist_w3_t0 = torch.norm(Tool0_real - W3_real, dim=1, keepdim=True)
        z_vec = (Tool0_real - W3_real) / torch.clamp(dist_w3_t0, min=1e-9)
        tcp_gripper = Tool0_real + 0.1386 * z_vec
        
        err = torch.sum((C_real - C_target)**2, dim=1) * w_codo
        err += torch.sum((W1_real - W1_target)**2, dim=1) * w_w1
        err += torch.sum((W2_real - W2_target)**2, dim=1) * w_w1
        err += torch.sum((W3_real - W3_target)**2, dim=1) * w_w1
        err += torch.sum((tcp_gripper - TCP_target)**2, dim=1) * w_tcp
        
        if N > 1:
            diff = q[1:] - q[:-1]
            reg = torch.sum(diff**2, dim=1) * w_reg
            loss = torch.sum(err) + torch.sum(reg)
            loss += torch.sum((q[0] - torch.tensor(q_prev, device=device))**2) * w_reg
        else:
            loss = torch.sum(err) + torch.sum((q[0] - torch.tensor(q_prev, device=device))**2) * w_reg
            
        loss.backward()
        return loss
        
    optimizer.step(closure)
    
    with torch.no_grad():
        links = ur5e_fkine_batched(q)
        C_real = links[2][:, :3, 3]
        W1_real = links[3][:, :3, 3]
        W2_real = links[4][:, :3, 3]
        W3_real = links[5][:, :3, 3]
        Tool0_real = links[6][:, :3, 3]
        
        dist_w3_t0 = torch.norm(Tool0_real - W3_real, dim=1, keepdim=True)
        z_vec = (Tool0_real - W3_real) / torch.clamp(dist_w3_t0, min=1e-9)
        tcp_gripper = Tool0_real + 0.1386 * z_vec
        
        error_espacial_total = torch.sum(torch.norm(tcp_gripper - TCP_target, dim=1)).item()
        error_codo_total = torch.sum(torch.norm(C_real - C_target, dim=1)).item()
        error_w1_total = torch.sum(torch.norm(W1_real - W1_target, dim=1)).item()
        error_w2_total = torch.sum(torch.norm(W2_real - W2_target, dim=1)).item()
        error_w3_total = torch.sum(torch.norm(W3_real - W3_target, dim=1)).item()
        
        tcp_robot = tcp_gripper.cpu().numpy()
        q_robot_arr = q.cpu().numpy()
        
    # 4. Evaluar la calidad natural de la trayectoria resultante
    vel_robot = np.gradient(tcp_robot, dt, axis=0)
    speed_robot = np.linalg.norm(vel_robot, axis=1)
    
    sparc_robot = calculate_sparc(speed_robot, fs)
    ldlj_robot = calculate_ldlj(tcp_robot, dt)
    picos_robot = calculate_peaks(speed_robot)
    
    max_speed_robot = np.max(speed_robot)
    vel_robot_norm = speed_robot / max_speed_robot if max_speed_robot > 0 else speed_robot
    
    error_perfil_velocidad = np.mean((vel_robot_norm - vel_humano_norm)**2)
    
    # Joint Space Smoothness (SPARC Articular Promedio)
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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    q_prev = encontrar_mejor_postura_inicial_pt(df.iloc[0], w_codo, w_w1, w_tcp, device)
    
    print("\nEvaluando trayectoria con los mejores pesos encontrados...")
    
    N = len(df)
    C_target = torch.tensor(df[['codo_robot_def_x', 'codo_robot_def_y', 'codo_robot_def_z']].values, device=device, dtype=torch.float32)
    W1_target = torch.tensor(df[['muñeca_1_gripper_x', 'muñeca_1_gripper_y', 'muñeca_1_gripper_z']].values, device=device, dtype=torch.float32)
    W2_target = torch.tensor(df[['muñeca_2_gripper_x', 'muñeca_2_gripper_y', 'muñeca_2_gripper_z']].values, device=device, dtype=torch.float32)
    W3_target = torch.tensor(df[['muñeca_3_gripper_x', 'muñeca_3_gripper_y', 'muñeca_3_gripper_z']].values, device=device, dtype=torch.float32)
    TCP_target = torch.tensor(df[['tcp_robot_objetivo_x', 'tcp_robot_objetivo_y', 'tcp_robot_objetivo_z']].values, device=device, dtype=torch.float32)
    H_target = torch.tensor(df[['hombro_robot_x', 'hombro_robot_y', 'hombro_robot_z']].values, device=device, dtype=torch.float32)
    
    q = torch.tensor(q_prev, device=device, dtype=torch.float32).unsqueeze(0).repeat(N, 1)
    q = torch.nn.Parameter(q)
    
    optimizer = torch.optim.LBFGS([q], max_iter=200, line_search_fn="strong_wolfe")
    
    def closure():
        optimizer.zero_grad()
        links = ur5e_fkine_batched(q)
        C_real = links[2][:, :3, 3]
        W1_real = links[3][:, :3, 3]
        W2_real = links[4][:, :3, 3]
        W3_real = links[5][:, :3, 3]
        Tool0_real = links[6][:, :3, 3]
        
        dist_w3_t0 = torch.norm(Tool0_real - W3_real, dim=1, keepdim=True)
        z_vec = (Tool0_real - W3_real) / torch.clamp(dist_w3_t0, min=1e-9)
        tcp_gripper = Tool0_real + 0.1386 * z_vec
        
        err = torch.sum((C_real - C_target)**2, dim=1) * w_codo
        err += torch.sum((W1_real - W1_target)**2, dim=1) * w_w1
        err += torch.sum((W2_real - W2_target)**2, dim=1) * w_w1
        err += torch.sum((W3_real - W3_target)**2, dim=1) * w_w1
        err += torch.sum((tcp_gripper - TCP_target)**2, dim=1) * w_tcp
        
        if N > 1:
            diff = q[1:] - q[:-1]
            reg = torch.sum(diff**2, dim=1) * w_reg
            loss = torch.sum(err) + torch.sum(reg)
            loss += torch.sum((q[0] - torch.tensor(q_prev, device=device))**2) * w_reg
        else:
            loss = torch.sum(err) + torch.sum((q[0] - torch.tensor(q_prev, device=device))**2) * w_reg
            
        loss.backward()
        return loss
        
    optimizer.step(closure)
    
    with torch.no_grad():
        links = ur5e_fkine_batched(q)
        Base_real = links[0][:, :3, 3]
        H_real = links[1][:, :3, 3]
        C_real = links[2][:, :3, 3]
        W1_real = links[3][:, :3, 3]
        W2_real = links[4][:, :3, 3]
        W3_real = links[5][:, :3, 3]
        Tool0_real = links[6][:, :3, 3]
        
        dist_w3_t0 = torch.norm(Tool0_real - W3_real, dim=1, keepdim=True)
        z_vec = (Tool0_real - W3_real) / torch.clamp(dist_w3_t0, min=1e-9)
        tcp_gripper = Tool0_real + 0.1386 * z_vec
        
        errores_hombro = torch.norm(H_real - H_target, dim=1).cpu().numpy().tolist()
        errores_codo = torch.norm(C_real - C_target, dim=1).cpu().numpy().tolist()
        errores_w1 = torch.norm(W1_real - W1_target, dim=1).cpu().numpy().tolist()
        errores_w2 = torch.norm(W2_real - W2_target, dim=1).cpu().numpy().tolist()
        errores_w3 = torch.norm(W3_real - W3_target, dim=1).cpu().numpy().tolist()
        errores_tcp = torch.norm(tcp_gripper - TCP_target, dim=1).cpu().numpy().tolist()
        
        q_np = q.cpu().numpy()
        Base_np = Base_real.cpu().numpy()
        H_np = H_real.cpu().numpy()
        C_np = C_real.cpu().numpy()
        W1_np = W1_real.cpu().numpy()
        W2_np = W2_real.cpu().numpy()
        W3_np = W3_real.cpu().numpy()
        Tool0_np = Tool0_real.cpu().numpy()
        TCP_np = tcp_gripper.cpu().numpy()

    trayectoria_datos = []
    for index in range(N):
        row = df.iloc[index]
        frame_data = {
            'Frame': index,
            'Time': row.get('Time', index * dt),
            'q0': q_np[index][0], 'q1': q_np[index][1], 'q2': q_np[index][2],
            'q3': q_np[index][3], 'q4': q_np[index][4], 'q5': q_np[index][5],
            'Base_X': Base_np[index][0], 'Base_Y': Base_np[index][1], 'Base_Z': Base_np[index][2],
            'Shoulder_X': H_np[index][0], 'Shoulder_Y': H_np[index][1], 'Shoulder_Z': H_np[index][2],
            'Elbow_X': C_np[index][0], 'Elbow_Y': C_np[index][1], 'Elbow_Z': C_np[index][2],
            'Wrist1_X': W1_np[index][0], 'Wrist1_Y': W1_np[index][1], 'Wrist1_Z': W1_np[index][2],
            'Wrist2_X': W2_np[index][0], 'Wrist2_Y': W2_np[index][1], 'Wrist2_Z': W2_np[index][2],
            'Wrist3_X': W3_np[index][0], 'Wrist3_Y': W3_np[index][1], 'Wrist3_Z': W3_np[index][2],
            'Tool0_X': Tool0_np[index][0], 'Tool0_Y': Tool0_np[index][1], 'Tool0_Z': Tool0_np[index][2],
            'TCP_X': TCP_np[index][0], 'TCP_Y': TCP_np[index][1], 'TCP_Z': TCP_np[index][2]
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
    
    fechas = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    
    for fecha, versions in fechas.items():
        base_input_path = f"data/intermediate_retargeted_dataset/optuna_runs/{fecha}"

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

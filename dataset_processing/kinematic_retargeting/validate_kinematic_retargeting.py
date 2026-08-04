import datetime
import multiprocessing
import os
import threading
import numpy as np
import optuna
import pandas as pd
import scipy.optimize as opt
from scipy.signal import find_peaks
from scipy.stats import linregress
import torch
import matplotlib.pyplot as plt

class BatchEarlyStoppingCallback:
    """Callback for early stopping Optuna hyperparameter optimization based on batch evaluation progress."""
    def __init__(self, patience_batches=5, threshold=0.0):
        self.patience_batches = patience_batches
        self.threshold = threshold
        try:
            self.batch_size = multiprocessing.cpu_count()
        except Exception:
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
            if current_value <= self.threshold:
                print(f"\n[Early Stop] Global optimum reached! (Loss: {current_value:.4f} <= {self.threshold}). Terminating search.")
                study.stop()
                self.is_stopped = True
                return
                
            self.trials_in_current_batch += 1
            if self.trials_in_current_batch >= self.batch_size:
                if current_value < self.best_value_at_batch_start:
                    self.no_improvement_batches = 0
                    self.best_value_at_batch_start = current_value
                else:
                    self.no_improvement_batches += 1
                    if self.no_improvement_batches >= self.patience_batches:
                        print(f"\n[Early Stop] No improvement for {self.patience_batches} consecutive batches. Terminating search.")
                        study.stop()
                        self.is_stopped = True
                        return
                self.trials_in_current_batch = 0

# ---------------------------------------------------------------------------
# 1. SMOOTHNESS METRICS (SPARC & Log Dimensionless Jerk)
# ---------------------------------------------------------------------------
def calculate_sparc(v_profile, fs, padlevel=4, fc=10.0):
    """Calculates Spectral Arc Length (SPARC) of a velocity profile (Balasubramanian et al. 2015)."""
    v_profile = np.array(v_profile)
    nfft = int(pow(2, np.ceil(np.log2(len(v_profile))) + padlevel))
    V = np.fft.rfft(v_profile, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    
    V_mag = np.abs(V)
    if V_mag[0] == 0:
        return 0.0
    V_mag = V_mag / V_mag[0]
    
    idx = np.where(f <= fc)[0]
    f_c = f[idx]
    V_c = V_mag[idx]
    
    df = f_c[1] - f_c[0]
    dV_df = np.diff(V_c) / df
    arc_length = np.sum(np.sqrt(1 + dV_df**2) * df)
    return -arc_length

def calculate_ldlj(positions, dt):
    """Calculates Log Dimensionless Jerk (LDLJ)."""
    pos = np.array(positions)
    vel = np.gradient(pos, dt, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    jerk = np.gradient(acc, dt, axis=0)
    
    jerk_sq = np.sum(jerk**2, axis=1)
    jerk_cost = np.trapz(jerk_sq, dx=dt)
    
    duration = len(pos) * dt
    path_length = np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))
    if path_length == 0:
        return 0
    
    dimensionless_jerk = (duration**5 / path_length**2) * jerk_cost
    return -np.log(dimensionless_jerk) if dimensionless_jerk > 0 else 0

def calculate_peaks(speed_profile):
    """Counts velocity sub-movement peaks."""
    peaks, _ = find_peaks(speed_profile, prominence=max(speed_profile) * 0.1 if max(speed_profile) > 0 else 1e-5)
    return len(peaks)

def calculate_power_law(positions, dt):
    """Evaluates 2/3 Power Law: v = k * R^(1/3). Returns power law exponent slope and R^2 correlation."""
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
# 2. ROBOT ENVIRONMENT & BATCHED FORWARD KINEMATICS
# ---------------------------------------------------------------------------
def ur5e_fkine_batched(q):
    """Computes PyTorch batched Forward Kinematics for UR5e standard DH parameters."""
    device = q.device
    N = q.shape[0]
    dtype = q.dtype
    
    d = torch.tensor([0.1625, 0, 0, 0.1333, 0.0997, 0.0996], device=device, dtype=dtype)
    a = torch.tensor([0, -0.425, -0.3922, 0, 0, 0], device=device, dtype=dtype)
    alpha = torch.tensor([np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0], device=device, dtype=dtype)
    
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
    dt = df['Time'].iloc[1] - df['Time'].iloc[0] if len(df) > 1 else 0.01
    fs = 1.0 / dt
    
    tcp_human = df[['tool0_robot_x', 'tool0_robot_y', 'tool0_robot_z']].values
    vel_human = np.gradient(tcp_human, dt, axis=0)
    speed_human = np.linalg.norm(vel_human, axis=1)
    
    sparc_human = calculate_sparc(speed_human, fs)
    ldlj_human = calculate_ldlj(tcp_human, dt)
    peaks_human = calculate_peaks(speed_human)
    
    max_speed = np.max(speed_human)
    vel_human_norm = speed_human / max_speed if max_speed > 0 else speed_human
    
    return df, dt, fs, sparc_human, ldlj_human, peaks_human, vel_human_norm, tcp_human

def find_best_initial_posture(row_initial, w_elbow, w_w1, w_tcp, device):
    C_target = torch.tensor([row_initial['codo_robot_def_x'], row_initial['codo_robot_def_y'], row_initial['codo_robot_def_z']], device=device, dtype=torch.float32)
    W1_target = torch.tensor([row_initial['muñeca_1_gripper_x'], row_initial['muñeca_1_gripper_y'], row_initial['muñeca_1_gripper_z']], device=device, dtype=torch.float32)
    W2_target = torch.tensor([row_initial['muñeca_2_gripper_x'], row_initial['muñeca_2_gripper_y'], row_initial['muñeca_2_gripper_z']], device=device, dtype=torch.float32)
    W3_target = torch.tensor([row_initial['muñeca_3_gripper_x'], row_initial['muñeca_3_gripper_y'], row_initial['muñeca_3_gripper_z']], device=device, dtype=torch.float32)
    TCP_target = torch.tensor([row_initial['tcp_robot_objetivo_x'], row_initial['tcp_robot_objetivo_y'], row_initial['tcp_robot_objetivo_z']], device=device, dtype=torch.float32)
    
    base_angle = torch.atan2(TCP_target[1], TCP_target[0]).item()
    seeds = torch.tensor([
        [base_angle, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0],
        [base_angle, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0],
        [base_angle + np.pi, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0],
        [base_angle + np.pi, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0]
    ], device=device, dtype=torch.float32)
    
    q = torch.nn.Parameter(seeds.clone())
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
        
        err = torch.sum((C_real - C_target)**2, dim=1) * w_elbow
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
        
        err = torch.sum((C_real - C_target)**2, dim=1) * w_elbow
        err += torch.sum((W1_real - W1_target)**2, dim=1) * w_w1
        err += torch.sum((W2_real - W2_target)**2, dim=1) * w_w1
        err += torch.sum((W3_real - W3_target)**2, dim=1) * w_w1
        err += torch.sum((tcp_gripper - TCP_target)**2, dim=1) * w_tcp
        
        best_idx = torch.argmin(err)
        best_q = q[best_idx].cpu().numpy()
        
    return best_q

# ---------------------------------------------------------------------------
# 3. OPTUNA OBJECTIVE FUNCTION
# ---------------------------------------------------------------------------
def objective(trial, csv_path):
    df, dt, fs, sparc_human, ldlj_human, peaks_human, vel_human_norm, tcp_human = extract_trajectory_data(csv_path)
    
    w_elbow = trial.suggest_float('w_codo', 0.1, 5.0)
    w_w1 = trial.suggest_float('w_w1', 0.1, 5.0)
    w_tcp = trial.suggest_float('w_tcp', 1.0, 20.0) 
    w_reg = trial.suggest_float('w_reg', 0.001, 0.5) 
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    q_prev = find_best_initial_posture(df.iloc[0], w_elbow, w_w1, w_tcp, device)
    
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
        
        err = torch.sum((C_real - C_target)**2, dim=1) * w_elbow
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
        
        total_spatial_error = torch.sum(torch.norm(tcp_gripper - TCP_target, dim=1)).item()
        total_elbow_error = torch.sum(torch.norm(C_real - C_target, dim=1)).item()
        total_w1_error = torch.sum(torch.norm(W1_real - W1_target, dim=1)).item()
        total_w2_error = torch.sum(torch.norm(W2_real - W2_target, dim=1)).item()
        total_w3_error = torch.sum(torch.norm(W3_real - W3_target, dim=1)).item()
        
        tcp_robot = tcp_gripper.cpu().numpy()
        q_robot_arr = q.cpu().numpy()
        
    vel_robot = np.gradient(tcp_robot, dt, axis=0)
    speed_robot = np.linalg.norm(vel_robot, axis=1)
    
    sparc_robot = calculate_sparc(speed_robot, fs)
    ldlj_robot = calculate_ldlj(tcp_robot, dt)
    peaks_robot = calculate_peaks(speed_robot)
    
    max_speed_robot = np.max(speed_robot)
    vel_robot_norm = speed_robot / max_speed_robot if max_speed_robot > 0 else speed_robot
    velocity_profile_error = np.mean((vel_robot_norm - vel_human_norm)**2)
    
    vel_q = np.gradient(q_robot_arr, dt, axis=0)
    joint_sparc = sum(calculate_sparc(np.abs(vel_q[:, j]), fs) for j in range(6)) / 6.0
    
    delta_sparc = abs(sparc_robot - sparc_human)
    delta_ldlj = abs(ldlj_robot - ldlj_human)
    delta_peaks = abs(peaks_robot - peaks_human)
    
    tcp_error_mm = (total_spatial_error / len(df)) * 1000.0
    elbow_error_mm = (total_elbow_error / len(df)) * 1000.0
    w1_error_mm = (total_w1_error / len(df)) * 1000.0
    w2_error_mm = (total_w2_error / len(df)) * 1000.0
    w3_error_mm = (total_w3_error / len(df)) * 1000.0
    wrist_error_mm = (w1_error_mm + w2_error_mm + w3_error_mm) / 3.0
    arm_spatial_error_mm = (tcp_error_mm + elbow_error_mm + 3 * wrist_error_mm) / 5.0
    
    loss = (delta_sparc * 10.0) + (delta_ldlj * 10.0) + (delta_peaks * 2.0) + (abs(joint_sparc) * 0.1) + (velocity_profile_error * 50.0) + (arm_spatial_error_mm * 1.0)
    
    trial.set_user_attr("delta_sparc", delta_sparc)
    trial.set_user_attr("delta_ldlj", delta_ldlj)
    trial.set_user_attr("delta_picos", delta_peaks)
    trial.set_user_attr("error_perfil", velocity_profile_error)
    trial.set_user_attr("sparc_articular", joint_sparc)
    trial.set_user_attr("error_espacial", arm_spatial_error_mm)
    trial.set_user_attr("error_tcp", tcp_error_mm)

    print(f"Loss: {loss:5.1f} | SPARC: {sparc_robot:6.1f} ({delta_sparc:4.1f}) | Arm Error: {arm_spatial_error_mm:4.1f}mm | TCP Error: {tcp_error_mm:4.1f}mm | Peaks: {peaks_robot} | Joint SPARC: {joint_sparc:5.1f}")
    return loss

if __name__ == "__main__":
    sd = os.path.dirname(os.path.abspath(__file__))
    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    
    for session, trial_versions in recording_sessions.items():
        base_input_path = f"data/intermediate_retargeted_dataset/optuna_runs/{session}"

        for idx in trial_versions:
            v_dir = f"v{idx:02d}"
            file_names = [f"{v_dir}/displacing.csv", f"{v_dir}/picking.csv", f"{v_dir}/placing.csv"]

            for file_name in file_names:
                archivo_csv = os.path.join(base_input_path, file_name)
                if not os.path.exists(archivo_csv):
                    continue

                print(f"\n{'='*80}\nOPTIMIZING RETARGETED TRAJECTORY: {archivo_csv}\n{'='*80}")
                study = optuna.create_study(direction='minimize')
                study.optimize(lambda trial: objective(trial, archivo_csv), n_trials=500, n_jobs=-1, callbacks=[BatchEarlyStoppingCallback(patience_batches=3)])

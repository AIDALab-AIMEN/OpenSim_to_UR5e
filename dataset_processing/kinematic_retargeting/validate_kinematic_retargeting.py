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
# 1. SMOOTHNESS METRICS (SPARC, Log Dimensionless Jerk & 2/3 Power Law)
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
    
    if 'robot_tool0_x' in df.columns:
        tcp_human = df[['robot_tool0_x', 'robot_tool0_y', 'robot_tool0_z']].values
    elif 'tool0_elevated_x' in df.columns:
        tcp_human = df[['tool0_elevated_x', 'tool0_elevated_y', 'tool0_elevated_z']].values
    else:
        tcp_human = df[['robot_tcp_target_x', 'robot_tcp_target_y', 'robot_tcp_target_z']].values

    vel_human = np.gradient(tcp_human, dt, axis=0)
    speed_human = np.linalg.norm(vel_human, axis=1)
    
    sparc_human = calculate_sparc(speed_human, fs)
    ldlj_human = calculate_ldlj(tcp_human, dt)
    peaks_human = calculate_peaks(speed_human)
    
    max_speed = np.max(speed_human)
    vel_human_norm = speed_human / max_speed if max_speed > 0 else speed_human
    
    return df, dt, fs, sparc_human, ldlj_human, peaks_human, vel_human_norm, tcp_human

# ---------------------------------------------------------------------------
# 3. KINEMATIC BRANCH SELECTOR (Finds optimal initial posture)
# ---------------------------------------------------------------------------
def find_best_initial_posture(row_initial, w_elbow, w_w1, w_tcp, device):
    C_target = torch.tensor([row_initial['robot_elbow_def_x'], row_initial['robot_elbow_def_y'], row_initial['robot_elbow_def_z']], device=device, dtype=torch.float32)
    W1_target = torch.tensor([row_initial['gripper_wrist_1_x'], row_initial['gripper_wrist_1_y'], row_initial['gripper_wrist_1_z']], device=device, dtype=torch.float32)
    W2_target = torch.tensor([row_initial['gripper_wrist_2_x'], row_initial['gripper_wrist_2_y'], row_initial['gripper_wrist_2_z']], device=device, dtype=torch.float32)
    W3_target = torch.tensor([row_initial['gripper_wrist_3_x'], row_initial['gripper_wrist_3_y'], row_initial['gripper_wrist_3_z']], device=device, dtype=torch.float32)
    TCP_target = torch.tensor([row_initial['robot_tcp_target_x'], row_initial['robot_tcp_target_y'], row_initial['robot_tcp_target_z']], device=device, dtype=torch.float32)
    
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
# 4. OPTUNA OBJECTIVE FUNCTION
# ---------------------------------------------------------------------------
def objective(trial, csv_path):
    df, dt, fs, sparc_human, ldlj_human, peaks_human, vel_human_norm, tcp_human = extract_trajectory_data(csv_path)
    
    w_elbow = trial.suggest_float('w_elbow', 0.1, 5.0)
    w_w1 = trial.suggest_float('w_w1', 0.1, 5.0)
    w_tcp = trial.suggest_float('w_tcp', 1.0, 20.0) 
    w_reg = trial.suggest_float('w_reg', 0.001, 0.5) 
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    q_prev = find_best_initial_posture(df.iloc[0], w_elbow, w_w1, w_tcp, device)
    
    N = len(df)
    C_target = torch.tensor(df[['robot_elbow_def_x', 'robot_elbow_def_y', 'robot_elbow_def_z']].values, device=device, dtype=torch.float32)
    W1_target = torch.tensor(df[['gripper_wrist_1_x', 'gripper_wrist_1_y', 'gripper_wrist_1_z']].values, device=device, dtype=torch.float32)
    W2_target = torch.tensor(df[['gripper_wrist_2_x', 'gripper_wrist_2_y', 'gripper_wrist_2_z']].values, device=device, dtype=torch.float32)
    W3_target = torch.tensor(df[['gripper_wrist_3_x', 'gripper_wrist_3_y', 'gripper_wrist_3_z']].values, device=device, dtype=torch.float32)
    TCP_target = torch.tensor(df[['robot_tcp_target_x', 'robot_tcp_target_y', 'robot_tcp_target_z']].values, device=device, dtype=torch.float32)
    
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
    trial.set_user_attr("delta_peaks", delta_peaks)
    trial.set_user_attr("profile_error", velocity_profile_error)
    trial.set_user_attr("joint_sparc", joint_sparc)
    trial.set_user_attr("spatial_error", arm_spatial_error_mm)
    trial.set_user_attr("tcp_error", tcp_error_mm)

    print(f"Loss: {loss:5.1f} | SPARC: {sparc_robot:6.1f} ({delta_sparc:4.1f}) | Arm Error: {arm_spatial_error_mm:4.1f}mm | TCP Error: {tcp_error_mm:4.1f}mm | Peaks: {peaks_robot} | Joint SPARC: {joint_sparc:5.1f}")
    return loss

# ---------------------------------------------------------------------------
# 5. EVALUATE BEST WEIGHTS AND EXPORT RESULTS
# ---------------------------------------------------------------------------
def evaluate_best_weights(csv_path, best_params, best_loss, best_custom_trial, optuna_output_dir, expert_output_dir, traj_name):
    df, dt, fs, sparc_human, ldlj_human, peaks_human, vel_human_norm, tcp_human = extract_trajectory_data(csv_path)
    
    w_elbow = best_params['w_elbow']
    w_w1 = best_params['w_w1']
    w_tcp = best_params['w_tcp']
    w_reg = best_params['w_reg']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    q_prev = find_best_initial_posture(df.iloc[0], w_elbow, w_w1, w_tcp, device)
    
    print("\nEvaluating trajectory with best parameters found...")
    
    N = len(df)
    C_target = torch.tensor(df[['robot_elbow_def_x', 'robot_elbow_def_y', 'robot_elbow_def_z']].values, device=device, dtype=torch.float32)
    W1_target = torch.tensor(df[['gripper_wrist_1_x', 'gripper_wrist_1_y', 'gripper_wrist_1_z']].values, device=device, dtype=torch.float32)
    W2_target = torch.tensor(df[['gripper_wrist_2_x', 'gripper_wrist_2_y', 'gripper_wrist_2_z']].values, device=device, dtype=torch.float32)
    W3_target = torch.tensor(df[['gripper_wrist_3_x', 'gripper_wrist_3_y', 'gripper_wrist_3_z']].values, device=device, dtype=torch.float32)
    TCP_target = torch.tensor(df[['robot_tcp_target_x', 'robot_tcp_target_y', 'robot_tcp_target_z']].values, device=device, dtype=torch.float32)
    H_target = torch.tensor(df[['robot_shoulder_x', 'robot_shoulder_y', 'robot_shoulder_z']].values, device=device, dtype=torch.float32)
    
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
        
        errors_shoulder = torch.norm(H_real - H_target, dim=1).cpu().numpy().tolist()
        errors_elbow = torch.norm(C_real - C_target, dim=1).cpu().numpy().tolist()
        errors_w1 = torch.norm(W1_real - W1_target, dim=1).cpu().numpy().tolist()
        errors_w2 = torch.norm(W2_real - W2_target, dim=1).cpu().numpy().tolist()
        errors_w3 = torch.norm(W3_real - W3_target, dim=1).cpu().numpy().tolist()
        errors_tcp = torch.norm(tcp_gripper - TCP_target, dim=1).cpu().numpy().tolist()
        
        q_np = q.cpu().numpy()
        Base_np = Base_real.cpu().numpy()
        H_np = H_real.cpu().numpy()
        C_np = C_real.cpu().numpy()
        W1_np = W1_real.cpu().numpy()
        W2_np = W2_real.cpu().numpy()
        W3_np = W3_real.cpu().numpy()
        Tool0_np = Tool0_real.cpu().numpy()
        TCP_np = tcp_gripper.cpu().numpy()

    os.makedirs(optuna_output_dir, exist_ok=True)
    os.makedirs(expert_output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    trajectory_data = []
    compact_trajectory_data = []
    for index in range(N):
        row = df.iloc[index]
        t_val = row.get('Time', index * dt)
        frame_data = {
            'Frame': index,
            'Time': t_val,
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
        trajectory_data.append(frame_data)

        compact_frame_data = {
            'Time': t_val,
            'q0': q_np[index][0], 'q1': q_np[index][1], 'q2': q_np[index][2],
            'q3': q_np[index][3], 'q4': q_np[index][4], 'q5': q_np[index][5]
        }
        compact_trajectory_data.append(compact_frame_data)

    # 1. Export full 32-column trajectory CSV to optuna_runs
    df_trajectory = pd.DataFrame(trajectory_data)
    csv_optuna_file = os.path.join(optuna_output_dir, f"{traj_name}_robot_trajectory_{timestamp}.csv")
    df_trajectory.to_csv(csv_optuna_file, index=False)
    print(f"\n✓ Full Joint and Cartesian trajectory (32 cols) saved to: {csv_optuna_file}")

    # 2. Export compact 7-column trajectory CSV to expert_trajectories_dataset
    df_compact = pd.DataFrame(compact_trajectory_data)
    csv_expert_file = os.path.join(expert_output_dir, f"{traj_name}_robot_trajectory_{timestamp}.csv")
    df_compact.to_csv(csv_expert_file, index=False)
    print(f"✓ Compact expert joint trajectory (7 cols) saved to: {csv_expert_file}")

    # Compute a posteriori 2/3 Power Law
    tcp_robot_final = np.array([[t['TCP_X'], t['TCP_Y'], t['TCP_Z']] for t in trajectory_data])
    slope_23, r_sq_23 = calculate_power_law(tcp_robot_final, dt)

    # Export TXT endpoint files for RL dataset loader to expert_trajectories_dataset
    tcp_init = TCP_np[0]
    tcp_target = TCP_np[-1]
    txt_init_path = os.path.join(expert_output_dir, f"tcp_initial_cartesian_{traj_name}.txt")
    txt_target_path = os.path.join(expert_output_dir, f"tcp_objective_cartesian_{traj_name}.txt")
    with open(txt_init_path, 'w') as f:
        f.write(f"{tcp_init[0]:.6f},{tcp_init[1]:.6f},{tcp_init[2]:.6f}")
    with open(txt_target_path, 'w') as f:
        f.write(f"{tcp_target[0]:.6f},{tcp_target[1]:.6f},{tcp_target[2]:.6f}")
    print(f"✓ Cartesian TCP endpoint files saved to: {expert_output_dir}")

    # Export summary TXT report to optuna_runs
    txt_file = os.path.join(optuna_output_dir, f"{traj_name}_results_{timestamp}.txt")
    with open(txt_file, 'w') as f:
        f.write("=== BEST OPTUNA WEIGHTS ===\n")
        for k, v in best_params.items():
            f.write(f"{k}: {v:.4f}\n")
        f.write(f"Best Loss: {best_loss:.4f}\n")
        
        if best_custom_trial:
            f.write("\n=== BIOMECHANICAL METRICS (Robot vs Human) ===\n")
            f.write(f"Delta SPARC: {best_custom_trial.user_attrs.get('delta_sparc', 0):.4f}\n")
            f.write(f"Delta LDLJ:  {best_custom_trial.user_attrs.get('delta_ldlj', 0):.4f}\n")
            f.write(f"Delta Peaks: {best_custom_trial.user_attrs.get('delta_peaks', 0):.1f}\n")
            f.write(f"Profile Error L2: {best_custom_trial.user_attrs.get('profile_error', 0):.4f}\n")
            f.write(f"Joint SPARC: {best_custom_trial.user_attrs.get('joint_sparc', 0):.4f}\n")
            f.write(f"2/3 Power Law (Observed Slope): {slope_23:.4f} (R^2 = {r_sq_23:.4f})\n")
            f.write("  *(Ideal biomechanical baseline target is ~0.333)*\n")
            
        f.write("\n=== AVERAGE SPATIAL ERRORS (mm) ===\n")
        f.write(f"Shoulder: {np.mean(errors_shoulder)*1000:.3f} mm\n")
        f.write(f"Elbow:    {np.mean(errors_elbow)*1000:.3f} mm\n")
        f.write(f"Wrist 1:  {np.mean(errors_w1)*1000:.3f} mm\n")
        f.write(f"Wrist 2:  {np.mean(errors_w2)*1000:.3f} mm\n")
        f.write(f"Wrist 3:  {np.mean(errors_w3)*1000:.3f} mm\n")
        f.write(f"TCP/Tool: {np.mean(errors_tcp)*1000:.3f} mm\n")
        
        f.write("\n=== TIMESTAMP ===\n")
        f.write(f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    print(f"✓ Summary report saved to: {txt_file}")

    # Export diagnostic plot figure to optuna_runs
    plt.figure(figsize=(10, 4.8))
    plt.plot(np.array(errors_elbow) * 1000, label="Elbow Error (mm)", color='coral', linewidth=2)
    plt.plot(np.array(errors_w1) * 1000, label="W1 Error (mm)", color='steelblue', linewidth=2)
    plt.plot(np.array(errors_w2) * 1000, label="W2 Error (mm)", color='cyan', linewidth=2)
    plt.plot(np.array(errors_w3) * 1000, label="W3 Error (mm)", color='deepskyblue', linewidth=2)
    plt.plot(np.array(errors_tcp) * 1000, label="TCP Error (mm)", color='green', linestyle='--', linewidth=2)
    plt.title("Kinematic Gap Evolution (Optimized Weights)", fontsize=13, pad=31)
    plt.xlabel("Frame", fontsize=11)
    plt.ylabel("Euclidean Error (mm)", fontsize=11)
    plt.xticks(fontsize=9.5)
    plt.yticks(fontsize=9.5)
    plt.xlim(0, len(df) - 1 if len(df) > 1 else 1)
    plt.ylim(bottom=0)
    plt.legend(loc='lower center', bbox_to_anchor=(0.5, 1.018), ncol=5, frameon=True, fontsize=9.5)
    plt.grid(alpha=0.3)
    plt.subplots_adjust(left=0.064, right=0.966, top=0.848, bottom=0.125)
    
    plot_file = os.path.join(optuna_output_dir, f"{traj_name}_optimized_plot_{timestamp}.png")
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"✓ Optimized error plot saved to: {plot_file}")

# ---------------------------------------------------------------------------
# 6. MAIN MULTI-SESSION OPTIMIZATION LOOP
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sd = os.path.dirname(os.path.abspath(__file__))
    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    
    for session, trial_versions in recording_sessions.items():
        base_input_path = f"data/intermediate_retargeted_dataset/optuna_runs/{session}"
        base_optuna_output_path = f"data/intermediate_retargeted_dataset/optuna_runs/{session}"
        base_expert_output_path = f"data/expert_trajectories_dataset/{session}"

        for idx in trial_versions:
            v_dir = f"v{idx:02d}"
            trajectories = ["displacing", "picking", "placing"]

            for traj in trajectories:
                csv_file = os.path.join(base_input_path, v_dir, traj, f"{traj}.csv")
                if not os.path.exists(csv_file):
                    csv_file = os.path.join(base_input_path, v_dir, f"{traj}.csv")
                if not os.path.exists(csv_file):
                    continue

                optuna_output_dir = os.path.join(base_optuna_output_path, v_dir, traj)
                expert_output_dir = os.path.join(base_expert_output_path, v_dir, traj)

                print(f"\n{'='*80}")
                print(f"PROCESSING & OPTIMIZING TRAJECTORY: {csv_file}")
                print(f"{'='*80}")

                study = optuna.create_study(direction='minimize')
                study.optimize(
                    lambda trial: objective(trial, csv_file), 
                    n_trials=500, 
                    n_jobs=-1,
                    callbacks=[BatchEarlyStoppingCallback(patience_batches=3)]
                )

                completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
                if not completed_trials:
                    print(f"Warning: No completed trials for {csv_file}")
                    continue

                best_loss = study.best_value
                tied_best_trials = [t for t in completed_trials if t.value <= best_loss + 1e-6]
                best_custom_trial = min(
                    tied_best_trials, 
                    key=lambda t: (t.user_attrs.get("delta_sparc", float('inf')), t.user_attrs.get("spatial_error", float('inf')))
                )

                print("\n--- BEST WEIGHTS FOUND (Tie-breaking: Min SPARC -> Min Spatial Error) ---")
                best_params = best_custom_trial.params
                for key, value in best_params.items():
                    print(f"  {key}: {value:.4f}")

                print(f"Selected Trial Loss: {best_custom_trial.value:.4f}")
                print(f"Arm Spatial Error: {best_custom_trial.user_attrs.get('spatial_error', 0):.2f} mm")

                evaluate_best_weights(csv_file, best_params, best_custom_trial.value, best_custom_trial, optuna_output_dir, expert_output_dir, traj)

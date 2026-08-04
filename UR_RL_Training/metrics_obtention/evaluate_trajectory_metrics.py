#!/usr/bin/env python3
"""
evaluate_trajectory_metrics.py

Este script calcula las métricas de calidad, naturalidad y suavidad de trayectoria:
  1. SPARC (Spectral Arc Length - Longitud de Arco Espectral)
  2. LDLJ (Log Dimensionless Jerk - Jerk Adimensional Logarítmico)
  3. Two-Thirds Power Law (Ley de las dos terceras potencias: Exponente Beta y R^2 en TCP)
  4. Cross-Track Error (CTE: Desviación respecto a la trayectoria rectilínea ideal)

Se aplica un Filtro Pasa-Bajo Butterworth (4º orden, fc = 5.0 Hz) para eliminar el ruido
de cuantización y muestreo numérico de sensores (>5 Hz) fuera del ancho de banda motor humano.

Se evalúa sobre todas las grabaciones para:
  - Caso 1: Trayectorias presentes en expert_trajectories_dataset (especificando la posición instante a instante
            del robot a partir de los ángulos articulares grabados q0..q5).
  - Caso 2: Trayectorias obtenidas si el robot simulado sigue con su propia cinemática inversa (IK)
            de forma "libre" los puntos en cartesianas del TCP descritos en las tres últimas columnas
            (tcp_robot_objetivo_x, y, z) de los archivos displacing.csv en intermediate_retargeted_dataset/clean_retargeted.

Output:
  - Resumen estadístico (Media ± Desviación Típica) en consola.
  - Generación de tabla en formato LaTeX (Springer LNCS) lista para el paper (.tex).
  - Archivo CSV con desglose detallado opcional.
"""

import os
import glob
import csv
import sys
import argparse
import numpy as np
import mujoco
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.fft import fft, fftfreq
from scipy.stats import linregress
try:
    from tabulate import tabulate
except ImportError:
    tabulate = None

# -----------------------------------------------------------------------------
# 0. FILTRADO PASA-BAJO (ANCHO DE BANDA MOTOR HUMANO)
# -----------------------------------------------------------------------------

def apply_lowpass_filter(data: np.ndarray, dt: float = 0.01, cutoff: float = 5.0, order: int = 4) -> np.ndarray:
    """
    Aplica un filtro pasa-bajo Butterworth de fase cero (filtfilt) a la señal
    para eliminar el ruido de cuantización de encoders y muestreo de sensores (> cutoff Hz).
    """
    if len(data) <= 12:  # Longitud mínima requerida para filtfilt
        return data
    nyq = 0.5 * (1.0 / dt)
    normal_cutoff = cutoff / nyq
    if normal_cutoff >= 1.0:
        return data
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    if data.ndim == 1:
        return filtfilt(b, a, data)
    else:
        return filtfilt(b, a, data, axis=0)


# -----------------------------------------------------------------------------
# 1. CÁLCULO DE MÉTRICAS 1D (PARA CADA ARTICULACIÓN q0..q5)
# -----------------------------------------------------------------------------

def compute_sparc_1d(signal_1d: np.ndarray, dt: float = 0.01, fc_max: float = 10.0, amp_th: float = 0.05) -> float:
    """Calcula la Longitud del Arco Espectral (SPARC) sobre la derivada de una señal 1D."""
    if len(signal_1d) < 5:
        return 0.0
        
    vel = np.abs(np.gradient(signal_1d, dt))
    v_max = np.max(vel)
    if v_max < 1e-8:
        return 0.0
        
    v_norm = vel / v_max
    N = len(v_norm)
    
    N_fft = max(4096, N * 4)
    freqs = fftfreq(N_fft, d=dt)
    V_fft = np.abs(fft(v_norm, n=N_fft))
    
    pos_mask = (freqs >= 0) & (freqs <= 1.0 / (2.0 * dt))
    freqs = freqs[pos_mask]
    V_fft = V_fft[pos_mask]
    
    if V_fft[0] < 1e-8:
        return 0.0
        
    V_hat = V_fft / V_fft[0]
    valid_cutoff = np.where((freqs <= fc_max) & (V_hat >= amp_th))[0]
    if len(valid_cutoff) == 0:
        fc = min(fc_max, freqs[-1])
    else:
        fc = freqs[valid_cutoff[-1]]
        
    fc = max(fc, 1.0)
    cutoff_mask = freqs <= fc
    freqs_c = freqs[cutoff_mask]
    V_hat_c = V_hat[cutoff_mask]
    
    if len(freqs_c) < 2:
        return 0.0
        
    omega_c = 2.0 * np.pi * fc
    omega = 2.0 * np.pi * freqs_c
    dV_domega = np.gradient(V_hat_c, omega)
    integrand = np.sqrt((1.0 / omega_c)**2 + dV_domega**2)
    
    sparc = -np.trapezoid(integrand, omega) if hasattr(np, 'trapezoid') else -np.trapz(integrand, omega)
    return float(sparc)


def compute_ldlj_1d(signal_1d: np.ndarray, dt: float = 0.01) -> float:
    """Calcula el Log Dimensionless Jerk (LDLJ) para una señal 1D."""
    if len(signal_1d) < 5:
        return 0.0
        
    T = (len(signal_1d) - 1) * dt
    if T <= 0:
        return 0.0
        
    vel = np.abs(np.gradient(signal_1d, dt))
    v_peak = np.max(vel)
    if v_peak < 1e-8:
        return 0.0
        
    window = min(15, len(signal_1d) if len(signal_1d) % 2 != 0 else len(signal_1d) - 1)
    if window >= 5:
        jerk_1d = savgol_filter(signal_1d, window_length=window, polyorder=3, deriv=3, delta=dt)
    else:
        acc_1d = np.gradient(np.gradient(signal_1d, dt), dt)
        jerk_1d = np.gradient(acc_1d, dt)
        
    jerk_sq = jerk_1d**2
    integrated_jerk = np.trapezoid(jerk_sq, dx=dt) if hasattr(np, 'trapezoid') else np.trapz(jerk_sq, dx=dt)
    
    dim_jerk = (T**3 / (v_peak**2)) * integrated_jerk
    if dim_jerk <= 0 or np.isnan(dim_jerk):
        return 0.0
        
    return float(-np.log(dim_jerk))


def compute_cte_1d(signal_1d: np.ndarray) -> float:
    """Calcula el Cross-Track Error articular en radianes."""
    if len(signal_1d) < 2:
        return 0.0
    N = len(signal_1d)
    q_ideal = np.linspace(signal_1d[0], signal_1d[-1], N)
    return float(np.mean(np.abs(signal_1d - q_ideal)))


# -----------------------------------------------------------------------------
# 2. CÁLCULO DE MÉTRICAS 3D (PARA EL TCP EN CARTESIANAS)
# -----------------------------------------------------------------------------

def compute_sparc_3d(pos: np.ndarray, dt: float = 0.01, fc_max: float = 10.0, amp_th: float = 0.05) -> float:
    """SPARC en espacio 3D para la trayectoria cartesiana del TCP."""
    if len(pos) < 5: return 0.0
    vel = np.linalg.norm(np.gradient(pos, dt, axis=0), axis=1)
    v_max = np.max(vel)
    if v_max < 1e-8: return 0.0
    v_norm = vel / v_max
    N = len(v_norm)
    N_fft = max(4096, N * 4)
    freqs = fftfreq(N_fft, d=dt)
    V_fft = np.abs(fft(v_norm, n=N_fft))
    pos_mask = (freqs >= 0) & (freqs <= 1.0 / (2.0 * dt))
    freqs = freqs[pos_mask]
    V_fft = V_fft[pos_mask]
    if V_fft[0] < 1e-8: return 0.0
    V_hat = V_fft / V_fft[0]
    valid_cutoff = np.where((freqs <= fc_max) & (V_hat >= amp_th))[0]
    fc = freqs[valid_cutoff[-1]] if len(valid_cutoff) > 0 else min(fc_max, freqs[-1])
    fc = max(fc, 1.0)
    cutoff_mask = freqs <= fc
    freqs_c = freqs[cutoff_mask]
    V_hat_c = V_hat[cutoff_mask]
    if len(freqs_c) < 2: return 0.0
    omega_c = 2.0 * np.pi * fc
    omega = 2.0 * np.pi * freqs_c
    dV_domega = np.gradient(V_hat_c, omega)
    integrand = np.sqrt((1.0 / omega_c)**2 + dV_domega**2)
    sparc = -np.trapezoid(integrand, omega) if hasattr(np, 'trapezoid') else -np.trapz(integrand, omega)
    return float(sparc)


def compute_ldlj_3d(pos: np.ndarray, dt: float = 0.01) -> float:
    """LDLJ en espacio 3D para la trayectoria cartesiana del TCP."""
    if len(pos) < 5: return 0.0
    T = (len(pos) - 1) * dt
    if T <= 0: return 0.0
    vel = np.linalg.norm(np.gradient(pos, dt, axis=0), axis=1)
    v_peak = np.max(vel)
    if v_peak < 1e-8: return 0.0
    window = min(15, len(pos) if len(pos) % 2 != 0 else len(pos) - 1)
    if window >= 5:
        jerk_3d = np.zeros_like(pos)
        for dim in range(3):
            jerk_3d[:, dim] = savgol_filter(pos[:, dim], window_length=window, polyorder=3, deriv=3, delta=dt)
    else:
        acc_3d = np.gradient(np.gradient(pos, dt, axis=0), dt, axis=0)
        jerk_3d = np.gradient(acc_3d, dt, axis=0)
    jerk_sq = np.sum(jerk_3d**2, axis=1)
    integrated_jerk = np.trapezoid(jerk_sq, dx=dt) if hasattr(np, 'trapezoid') else np.trapz(jerk_sq, dx=dt)
    dim_jerk = (T**3 / (v_peak**2)) * integrated_jerk
    if dim_jerk <= 0 or np.isnan(dim_jerk): return 0.0
    return float(-np.log(dim_jerk))


def compute_power_law_3d(pos: np.ndarray, dt: float = 0.01):
    """Two-Thirds Power Law (Beta y R^2) en espacio cartesiano 3D."""
    if len(pos) < 10: return 0.0, 0.0
    vel_3d = np.gradient(pos, dt, axis=0)
    acc_3d = np.gradient(vel_3d, dt, axis=0)
    speed = np.linalg.norm(vel_3d, axis=1)
    cross_va = np.cross(vel_3d, acc_3d)
    cross_norm = np.linalg.norm(cross_va, axis=1)
    speed_th = 0.01 * np.max(speed)
    valid_mask = (speed > speed_th) & (cross_norm > 1e-6)
    if np.sum(valid_mask) < 5: return 0.0, 0.0
    v_val = speed[valid_mask]
    cross_val = cross_norm[valid_mask]
    kappa = cross_val / (v_val**3 + 1e-12)
    R = 1.0 / (kappa + 1e-12)
    log_mask = (R > 1e-4) & (R < 1e3) & (v_val > 1e-4)
    if np.sum(log_mask) < 5: return 0.0, 0.0
    log_R = np.log(R[log_mask])
    log_v = np.log(v_val[log_mask])
    res = linregress(log_R, log_v)
    return float(res.slope), float(res.rvalue**2)


def compute_cte_3d(pos: np.ndarray):
    """CTE medio y máximo en espacio cartesiano 3D (en metros)."""
    if len(pos) < 2: return 0.0, 0.0
    A = pos[0]
    B = pos[-1]
    d = B - A
    L = np.linalg.norm(d)
    if L < 1e-6: return 0.0, 0.0
    cte_vec = np.linalg.norm(np.cross(pos - A, d), axis=1) / L
    return float(np.mean(cte_vec)), float(np.max(cte_vec))


# -----------------------------------------------------------------------------
# 3. MOTOR DE CINEMÁTICA EN MUJOCO
# -----------------------------------------------------------------------------

class RobotKinematicsEngine:
    def __init__(self, xml_path: str):
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"No se encontró el modelo XML de MuJoCo en: {xml_path}")
            
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'tcp_site')
        if self.site_id == -1:
            self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'wrist_3_link')
        else:
            self.ee_id = -1
            
        self.joint_names = [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
        ]
        
        self.q_adrs = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in self.joint_names]
        self.dof_adrs = [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in self.joint_names]

    def set_joints(self, q: list):
        for adr, val in zip(self.q_adrs, q):
            self.data.qpos[adr] = val
        mujoco.mj_forward(self.model, self.data)

    def get_tcp_pos(self) -> np.ndarray:
        if self.site_id != -1:
            return self.data.site_xpos[self.site_id].copy()
        else:
            return self.data.xpos[self.ee_id].copy()

    def solve_ik_step(self, target_pos: np.ndarray, q_init: np.ndarray, tol: float = 1e-5, max_steps: int = 50) -> tuple:
        q = q_init.copy()
        for _ in range(max_steps):
            self.set_joints(q)
            p_curr = self.get_tcp_pos()
            err = target_pos - p_curr
            if np.linalg.norm(err) < tol:
                break
                
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            
            if self.site_id != -1:
                mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            else:
                mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.ee_id)
                
            J = jacp[:, self.dof_adrs]
            lambda_sq = 1e-4
            
            dq = J.T @ np.linalg.inv(J @ J.T + lambda_sq * np.eye(3)) @ err
            q += dq
            
        self.set_joints(q)
        return q, self.get_tcp_pos()


# -----------------------------------------------------------------------------
# 4. PROCESAMIENTO Y GENERACIÓN DE SALIDAS PARA EL PAPER (LATEX & CONSOLA)
# -----------------------------------------------------------------------------

def generate_latex_table(tcp_metrics_c1, tcp_metrics_c2, joint_metrics_c1, joint_metrics_c2, tex_output_path: str):
    """Genera una tabla LaTeX formateada según el estándar Springer LNCS."""
    m1_tcp = np.array(tcp_metrics_c1)
    m2_tcp = np.array(tcp_metrics_c2)
    
    tcp_res = {}
    tcp_keys = ['sparc', 'ldlj', 'beta', 'r2', 'mean_cte', 'max_cte']
    for i, key in enumerate(tcp_keys):
        tcp_res[f"{key}_c1_mean"], tcp_res[f"{key}_c1_std"] = np.mean(m1_tcp[:, i]), np.std(m1_tcp[:, i])
        tcp_res[f"{key}_c2_mean"], tcp_res[f"{key}_c2_std"] = np.mean(m2_tcp[:, i]), np.std(m2_tcp[:, i])

    j_res = {}
    for j in range(6):
        m1_j = np.array(joint_metrics_c1[j])
        m2_j = np.array(joint_metrics_c2[j])
        j_res[f"q{j}_sp_c1_m"], j_res[f"q{j}_sp_c1_s"] = np.mean(m1_j[:, 0]), np.std(m1_j[:, 0])
        j_res[f"q{j}_sp_c2_m"], j_res[f"q{j}_sp_c2_s"] = np.mean(m2_j[:, 0]), np.std(m2_j[:, 0])
        j_res[f"q{j}_cte_c1_m"], j_res[f"q{j}_cte_c1_s"] = np.mean(m1_j[:, 2]), np.std(m1_j[:, 2])
        j_res[f"q{j}_cte_c2_m"], j_res[f"q{j}_cte_c2_s"] = np.mean(m2_j[:, 2]), np.std(m2_j[:, 2])

    latex_code = f"""% Springer LNCS Format Table: Comparative Trajectory Quality and Naturalness Metrics
\\begin{{table}}[t]
\\centering
\\caption{{Comparative evaluation of trajectory naturalness, smoothness, and path fidelity ($\\mu \\pm \\sigma$) across all episodes: Ground Truth FK (Case 1) vs. Free Inverse Kinematics (Case 2). Signals low-pass filtered at $f_c = 5.0\\text{{ Hz}}$ (human voluntary movement bandwidth).}}
\\label{{tab:trajectory_metrics}}
\\begin{{tabular}}{{l cc}}
\\hline
\\textbf{{Evaluation Metric}} & \\textbf{{Ground Truth FK (Case 1)}} & \\textbf{{Free IK (Case 2)}} \\\\
\\hline
\\multicolumn{{3}}{{l}}{{\\textit{{End-Effector (TCP) Space Metrics}}}} \\\\
SPARC (Spectral Arc Length) $\\uparrow$         & ${tcp_res['sparc_c1_mean']:.4f} \\pm {tcp_res['sparc_c1_std']:.4f}$ & ${tcp_res['sparc_c2_mean']:.4f} \\pm {tcp_res['sparc_c2_std']:.4f}$ \\\\
LDLJ (Log Dimensionless Jerk) $\\uparrow$        & ${tcp_res['ldlj_c1_mean']:.4f} \\pm {tcp_res['ldlj_c1_std']:.4f}$ & ${tcp_res['ldlj_c2_mean']:.4f} \\pm {tcp_res['ldlj_c2_std']:.4f}$ \\\\
Power Law Exponent ($\\beta \\approx 0.333$)    & ${tcp_res['beta_c1_mean']:.4f} \\pm {tcp_res['beta_c1_std']:.4f}$ & ${tcp_res['beta_c2_mean']:.4f} \\pm {tcp_res['beta_c2_std']:.4f}$ \\\\
Power Law Fit ($R^2$) $\\uparrow$               & \\textbf{{${tcp_res['r2_c1_mean']:.4f} \\pm {tcp_res['r2_c1_std']:.4f}$}} & ${tcp_res['r2_c2_mean']:.4f} \\pm {tcp_res['r2_c2_std']:.4f}$ \\\\
Mean Cross-Track Error (cm) $\\downarrow$        & \\textbf{{${tcp_res['mean_cte_c1_mean']:.4f} \\pm {tcp_res['mean_cte_c1_std']:.4f}$}} & ${tcp_res['mean_cte_c2_mean']:.4f} \\pm {tcp_res['mean_cte_c2_std']:.4f}$ \\\\
Max Cross-Track Error (cm) $\\downarrow$         & \\textbf{{${tcp_res['max_cte_c1_mean']:.4f} \\pm {tcp_res['max_cte_c1_std']:.4f}$}} & ${tcp_res['max_cte_c2_mean']:.4f} \\pm {tcp_res['max_cte_c2_std']:.4f}$ \\\\
\\hline
\\multicolumn{{3}}{{l}}{{\\textit{{Joint-Space Metrics ($q_0 \\dots q_4$)}}}} \\\\
Joint $q_0$ (Shoulder Pan) SPARC                & ${j_res['q0_sp_c1_m']:.4f} \\pm {j_res['q0_sp_c1_s']:.4f}$ & ${j_res['q0_sp_c2_m']:.4f} \\pm {j_res['q0_sp_c2_s']:.4f}$ \\\\
Joint $q_1$ (Shoulder Lift) SPARC               & ${j_res['q1_sp_c1_m']:.4f} \\pm {j_res['q1_sp_c1_s']:.4f}$ & ${j_res['q1_sp_c2_m']:.4f} \\pm {j_res['q1_sp_c2_s']:.4f}$ \\\\
Joint $q_2$ (Elbow) SPARC                       & ${j_res['q2_sp_c1_m']:.4f} \\pm {j_res['q2_sp_c1_s']:.4f}$ & ${j_res['q2_sp_c2_m']:.4f} \\pm {j_res['q2_sp_c2_s']:.4f}$ \\\\
Joint $q_3$ (Wrist 1) SPARC                     & ${j_res['q3_sp_c1_m']:.4f} \\pm {j_res['q3_sp_c1_s']:.4f}$ & ${j_res['q3_sp_c2_m']:.4f} \\pm {j_res['q3_sp_c2_s']:.4f}$ \\\\
Joint $q_4$ (Wrist 2) SPARC                     & ${j_res['q4_sp_c1_m']:.4f} \\pm {j_res['q4_sp_c1_s']:.4f}$ & ${j_res['q4_sp_c2_m']:.4f} \\pm {j_res['q4_sp_c2_s']:.4f}$ \\\\
Joint $q_0$ CTE (rad) $\\downarrow$              & \\textbf{{${j_res['q0_cte_c1_m']:.4f} \\pm {j_res['q0_cte_c1_s']:.4f}$}} & ${j_res['q0_cte_c2_m']:.4f} \\pm {j_res['q0_cte_c2_s']:.4f}$ \\\\
Joint $q_1$ CTE (rad) $\\downarrow$              & \\textbf{{${j_res['q1_cte_c1_m']:.4f} \\pm {j_res['q1_cte_c1_s']:.4f}$}} & ${j_res['q1_cte_c2_m']:.4f} \\pm {j_res['q1_cte_c2_s']:.4f}$ \\\\
Joint $q_2$ CTE (rad) $\\downarrow$              & \\textbf{{${j_res['q2_cte_c1_m']:.4f} \\pm {j_res['q2_cte_c1_s']:.4f}$}} & ${j_res['q2_cte_c2_m']:.4f} \\pm {j_res['q2_cte_c2_s']:.4f}$ \\\\
Joint $q_3$ CTE (rad) $\\downarrow$              & \\textbf{{${j_res['q3_cte_c1_m']:.4f} \\pm {j_res['q3_cte_c1_s']:.4f}$}} & ${j_res['q3_cte_c2_m']:.4f} \\pm {j_res['q3_cte_c2_s']:.4f}$ \\\\
Joint $q_4$ CTE (rad) $\\downarrow$              & \\textbf{{${j_res['q4_cte_c1_m']:.4f} \\pm {j_res['q4_cte_c1_s']:.4f}$}} & ${j_res['q4_cte_c2_m']:.4f} \\pm {j_res['q4_cte_c2_s']:.4f}$ \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
    os.makedirs(os.path.dirname(os.path.abspath(tex_output_path)), exist_ok=True)
    with open(tex_output_path, 'w') as f_tex:
        f_tex.write(latex_code)
    return latex_code


def evaluate_all(dir_final: str, dir_definitivo: str, xml_path: str, save_csv: str = None, save_tex: str = None, filter_cutoff: float = 5.0):
    engine = RobotKinematicsEngine(xml_path)
    
    definitivo_pattern = os.path.join(dir_definitivo, "**", "displacing.csv")
    definitivo_files = sorted(glob.glob(definitivo_pattern, recursive=True))
    
    if not definitivo_files:
        print(f"Error: No se encontraron archivos 'displacing.csv' en {dir_definitivo}")
        return
        
    joint_metrics_c1 = [[] for _ in range(6)]
    joint_metrics_c2 = [[] for _ in range(6)]
    tcp_metrics_c1 = []
    tcp_metrics_c2 = []
    detailed_rows = []

    for idx, def_f in enumerate(definitivo_files):
        rel_path = os.path.relpath(def_f, dir_definitivo)
        folder = os.path.dirname(rel_path)
        
        final_pattern = os.path.join(dir_final, folder, "displacing_*.csv")
        final_matches = glob.glob(final_pattern)
        if not final_matches: continue
        final_f = final_matches[0]
        
        # --- CASO 1: Especificado q0..q5 FK ---
        with open(final_f, 'r') as f_c1:
            reader1 = list(csv.DictReader(f_c1))
            t1 = [float(row['Time']) for row in reader1]
            dt1 = t1[1] - t1[0] if len(t1) > 1 else 0.01
            q_c1_raw = np.array([[float(row[f'q{i}']) for i in range(6)] for row in reader1])
            
        # Filtrar señales de articulaciones para eliminar ruido de cuantización de encoders (> cutoff Hz)
        q_c1 = apply_lowpass_filter(q_c1_raw, dt=dt1, cutoff=filter_cutoff)
            
        pos_c1 = []
        for q in q_c1:
            engine.set_joints(q)
            pos_c1.append(engine.get_tcp_pos())
        pos_c1 = np.array(pos_c1)
        
        # --- CASO 2: Seguimiento libre por cinemática inversa (IK) ---
        with open(def_f, 'r') as f_c2:
            reader2 = list(csv.DictReader(f_c2))
            t2 = [float(row['Time']) for row in reader2]
            dt2 = t2[1] - t2[0] if len(t2) > 1 else 0.01
            tgt_pts = np.array([[float(row['tcp_robot_objetivo_x']), 
                                 float(row['tcp_robot_objetivo_y']), 
                                 float(row['tcp_robot_objetivo_z'])] for row in reader2])
                                 
        q_curr = q_c1[0].copy()
        q_c2_raw = [q_curr.copy()]
        pos_c2_raw = [engine.get_tcp_pos()]
        for pt in tgt_pts:
            q_curr, p_reach = engine.solve_ik_step(pt, q_curr)
            q_c2_raw.append(q_curr.copy())
            pos_c2_raw.append(p_reach)
            
        q_c2 = apply_lowpass_filter(np.array(q_c2_raw), dt=dt2, cutoff=filter_cutoff)
        pos_c2 = apply_lowpass_filter(np.array(pos_c2_raw), dt=dt2, cutoff=filter_cutoff)
        
        row_dict = {"Folder": folder}
        
        # --- EVALUACIÓN ARTICULAR q0..q5 ---
        for j in range(6):
            sp1_j = compute_sparc_1d(q_c1[:, j], dt1)
            ldlj1_j = compute_ldlj_1d(q_c1[:, j], dt1)
            cte1_j = compute_cte_1d(q_c1[:, j])
            joint_metrics_c1[j].append([sp1_j, ldlj1_j, cte1_j])
            
            sp2_j = compute_sparc_1d(q_c2[:, j], dt2)
            ldlj2_j = compute_ldlj_1d(q_c2[:, j], dt2)
            cte2_j = compute_cte_1d(q_c2[:, j])
            joint_metrics_c2[j].append([sp2_j, ldlj2_j, cte2_j])
            
            row_dict[f"q{j}_SPARC_C1"] = sp1_j
            row_dict[f"q{j}_SPARC_C2"] = sp2_j
            row_dict[f"q{j}_LDLJ_C1"] = ldlj1_j
            row_dict[f"q{j}_LDLJ_C2"] = ldlj2_j
            row_dict[f"q{j}_CTE_rad_C1"] = cte1_j
            row_dict[f"q{j}_CTE_rad_C2"] = cte2_j
            
        # --- EVALUACIÓN CARTESIANA (TCP) ---
        sp1_tcp = compute_sparc_3d(pos_c1, dt1)
        ldlj1_tcp = compute_ldlj_3d(pos_c1, dt1)
        b1_tcp, r2_1_tcp = compute_power_law_3d(pos_c1, dt1)
        m_cte1_tcp, mx_cte1_tcp = compute_cte_3d(pos_c1)
        tcp_metrics_c1.append([sp1_tcp, ldlj1_tcp, b1_tcp, r2_1_tcp, m_cte1_tcp * 100.0, mx_cte1_tcp * 100.0])
        
        sp2_tcp = compute_sparc_3d(pos_c2, dt2)
        ldlj2_tcp = compute_ldlj_3d(pos_c2, dt2)
        b2_tcp, r2_2_tcp = compute_power_law_3d(pos_c2, dt2)
        m_cte2_tcp, mx_cte2_tcp = compute_cte_3d(pos_c2)
        tcp_metrics_c2.append([sp2_tcp, ldlj2_tcp, b2_tcp, r2_2_tcp, m_cte2_tcp * 100.0, mx_cte2_tcp * 100.0])
        
        row_dict["TCP_SPARC_C1"] = sp1_tcp
        row_dict["TCP_SPARC_C2"] = sp2_tcp
        row_dict["TCP_LDLJ_C1"] = ldlj1_tcp
        row_dict["TCP_LDLJ_C2"] = ldlj2_tcp
        row_dict["TCP_PowerLaw_Beta_C1"] = b1_tcp
        row_dict["TCP_PowerLaw_Beta_C2"] = b2_tcp
        row_dict["TCP_PowerLaw_R2_C1"] = r2_1_tcp
        row_dict["TCP_PowerLaw_R2_C2"] = r2_2_tcp
        row_dict["TCP_Mean_CTE_cm_C1"] = m_cte1_tcp * 100.0
        row_dict["TCP_Mean_CTE_cm_C2"] = m_cte2_tcp * 100.0
        
        detailed_rows.append(row_dict)

    # -------------------------------------------------------------------------
    # SALIDA RESUMIDA EN CONSOLA (SOLO TOTALES: MEDIA ± DESVIACIÓN TÍPICA)
    # -------------------------------------------------------------------------
    m1_tcp = np.array(tcp_metrics_c1)
    m2_tcp = np.array(tcp_metrics_c2)
    
    summary_table_data = []
    
    # TCP Metrics
    tcp_labels = [
        "TCP SPARC (Spectral Arc Length) ↑",
        "TCP LDLJ (Log Dimensionless Jerk) ↑",
        "TCP Power Law Exponent (Beta)",
        "TCP Power Law Fit (R²) ↑",
        "TCP Mean Cross-Track Error (cm) ↓",
        "TCP Max Cross-Track Error (cm) ↓"
    ]
    for i, label in enumerate(tcp_labels):
        c1_m, c1_s = np.mean(m1_tcp[:, i]), np.std(m1_tcp[:, i])
        c2_m, c2_s = np.mean(m2_tcp[:, i]), np.std(m2_tcp[:, i])
        summary_table_data.append([label, f"{c1_m:.4f} ± {c1_s:.4f}", f"{c2_m:.4f} ± {c2_s:.4f}"])
        
    # Joint Metrics Summary
    joint_labels = ["q0 (Shoulder Pan)", "q1 (Shoulder Lift)", "q2 (Elbow)", "q3 (Wrist 1)", "q4 (Wrist 2)", "q5 (Wrist 3)"]
    for j in range(5):
        m1_j = np.array(joint_metrics_c1[j])
        m2_j = np.array(joint_metrics_c2[j])
        j_name = joint_labels[j]
        
        c1_sp_m, c1_sp_s = np.mean(m1_j[:, 0]), np.std(m1_j[:, 0])
        c2_sp_m, c2_sp_s = np.mean(m2_j[:, 0]), np.std(m2_j[:, 0])
        summary_table_data.append([f"Joint {j_name} SPARC ↑", f"{c1_sp_m:.4f} ± {c1_sp_s:.4f}", f"{c2_sp_m:.4f} ± {c2_sp_s:.4f}"])
        
        c1_cte_m, c1_cte_s = np.mean(m1_j[:, 2]), np.std(m1_j[:, 2])
        c2_cte_m, c2_cte_s = np.mean(m2_j[:, 2]), np.std(m2_j[:, 2])
        summary_table_data.append([f"Joint {j_name} CTE (rad) ↓", f"{c1_cte_m:.4f} ± {c1_cte_s:.4f}", f"{c2_cte_m:.4f} ± {c2_cte_s:.4f}"])

    print("=" * 95)
    print(f" RESUMEN GLOBAL PARA EL ARTÍCULO DE INVESTIGACIÓN ({len(definitivo_files)} EPISODIOS EVALUADOS)")
    print(f" Filtro Pasa-Bajo Butterworth Aplicado: fc = {filter_cutoff} Hz (Ancho de Banda Motor Humano)")
    print("=" * 95)
    headers = ["Métrica de Evaluación", "Caso 1: Ground Truth FK (Humano/Retargeted)", "Caso 2: Cinemática Inversa Libre (IK)"]
    if tabulate:
        print(tabulate(summary_table_data, headers=headers, tablefmt="fancy_grid"))
    else:
        row_format = "{:<45} | {:<35} | {:<35}"
        print(row_format.format(*headers))
        print("-" * 120)
        for row in summary_table_data:
            print(row_format.format(*row))
    print("=" * 95)
    
    # -------------------------------------------------------------------------
    # GENERAR ARCHIVO LATEX (.TEX) PARA EL PAPER
    # -------------------------------------------------------------------------
    if save_tex:
        latex_str = generate_latex_table(tcp_metrics_c1, tcp_metrics_c2, joint_metrics_c1, joint_metrics_c2, save_tex)
        print(f"\n✓ Código LaTeX para el paper guardado con éxito en: {save_tex}")

    # -------------------------------------------------------------------------
    # SAVING DETAILED CSV
    # -------------------------------------------------------------------------
    if save_csv and detailed_rows:
        out_dir = os.path.dirname(save_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(save_csv, 'w', newline='') as f_out:
            writer = csv.DictWriter(f_out, fieldnames=list(detailed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(detailed_rows)
        print(f"✓ Resultados individuales exportados a CSV: {save_csv}")


# -----------------------------------------------------------------------------
# 5. PUNTO DE ENTRADA CLI
# -----------------------------------------------------------------------------

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))
    
    default_dir_final = os.path.join(repo_root, "data", "expert_trajectories_dataset")
    default_dir_definitivo = os.path.join(repo_root, "data", "intermediate_retargeted_dataset/clean_retargeted")
    default_xml = os.path.join(script_dir, "../src/environment_definition/right_ur5e_gripper_2fg7.xml")
    default_out_csv = os.path.join(script_dir, "evaluate_trajectory_metrics_results.csv")
    default_out_tex = os.path.join(script_dir, "trajectory_metrics_table.tex")
    
    parser = argparse.ArgumentParser(description="Genera el resumen de métricas de trayectoria y la tabla LaTeX para el paper.")
    parser.add_argument("--dir_final", type=str, default=default_dir_final, help="Ruta al directorio expert_trajectories_dataset")
    parser.add_argument("--dir_definitivo", type=str, default=default_dir_definitivo, help="Ruta al directorio intermediate_retargeted_dataset/clean_retargeted")
    parser.add_argument("--xml_path", type=str, default=default_xml, help="Ruta al archivo XML del modelo MuJoCo")
    parser.add_argument("--save_csv", type=str, default=default_out_csv, help="Ruta para guardar los resultados detallados en CSV")
    parser.add_argument("--save_tex", type=str, default=default_out_tex, help="Ruta para guardar la tabla LaTeX (.tex) del paper")
    parser.add_argument("--cutoff", type=float, default=5.0, help="Frecuencia de corte para el filtro pasa-bajo Butterworth (en Hz)")
    
    args = parser.parse_args()
    
    evaluate_all(
        dir_final=args.dir_final,
        dir_definitivo=args.dir_definitivo,
        xml_path=args.xml_path,
        save_csv=args.save_csv,
        save_tex=args.save_tex,
        filter_cutoff=args.cutoff
    )

if __name__ == "__main__":
    main()

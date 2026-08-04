import numpy as np
import os
import argparse
import torch
import json

from trajectory_dataset import load_expert_trajectories
from ur5e_rl_env import Ur5eRLEnv
import mujoco

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environment_definition", "right_ur5e_gripper_2fg7.xml")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.environ.get("UR_RL_RESULTS_DIR", os.path.join(BASE_DIR, "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)

# Bonus de proximidad: R_prox = exp(-d² / (2σ²)) si d < d_max, sino 0
PROX_SIGMA = 0.02   # 2 cm: bonificación notable hasta esta distancia
PROX_D_MAX = 0.10   # 10 cm: más allá de aquí, r_prox = 0 exactamente

# Peso garantizado para la tarea principal (objetivo).
# El 50% de la recompensa DEBE venir de completar la tarea para evitar
# que el robot explote las métricas de estilo quedándose quieto.
W_OBJ_FIXED = 0.50

# =============================================================================
# Calibración del rango IRL
# =============================================================================
def calibrate_irl_stats(demonstrations, reward_net, dt=0.01):
    """Obtiene el rango real de salida de la red IRL: [irl_min, irl_max]."""
    if reward_net is None:
        return {'irl_min': -1.0, 'irl_max': 0.0}

    all_irl = []
    device  = next(reward_net.parameters()).device

    for demo in demonstrations:
        try:
            obs_seq = list(demo.obs)
        except AttributeError:
            obs_seq = list(demo['obs'])
        if len(obs_seq) < 2: continue
        
        for t in range(1, len(obs_seq)):
            obs      = np.array(obs_seq[t],     dtype=np.float32)
            prev_obs = np.array(obs_seq[t - 1], dtype=np.float32)
            with torch.no_grad():
                obs_th      = torch.from_numpy(obs).unsqueeze(0).to(device)
                prev_obs_th = torch.from_numpy(prev_obs).unsqueeze(0).to(device)
                act_th      = torch.zeros((1, 6), dtype=torch.float32, device=device)
                done_th     = torch.zeros(1, dtype=torch.bool, device=device)
                r_raw = reward_net(prev_obs_th, act_th, obs_th, done_th).item()
            all_irl.append(r_raw)

    if not all_irl:
        return {'irl_min': -1.0, 'irl_max': 0.0}

    irl_min, irl_max = float(np.min(all_irl)), float(np.max(all_irl))
    print(f"  [IRL calibration] min={irl_min:.4f}  max={irl_max:.4f}  (n={len(all_irl)})")
    return {'irl_min': irl_min, 'irl_max': irl_max}


# =============================================================================
# Métricas
# =============================================================================
def compute_jerk_sequence(tcp_positions: np.ndarray, dt: float) -> np.ndarray:
    N = len(tcp_positions)
    jerk = np.zeros_like(tcp_positions)
    if N < 5: return jerk
    for t in range(2, N - 2):
        jerk[t] = (tcp_positions[t + 2] - 2 * tcp_positions[t + 1]
                   + 2 * tcp_positions[t - 1] - tcp_positions[t - 2]) / (2.0 * dt ** 3)
    return jerk

def compute_avg_components(obs_seq, reward_net, env, irl_stats=None, dt=0.01):
    n_steps = len(obs_seq)
    final_tcp   = np.array(obs_seq[-1][9:12], dtype=float)
    initial_tcp = np.array(obs_seq[0][6:9],  dtype=float)
    char_dist   = float(np.linalg.norm(final_tcp - initial_tcp)) + 1e-6

    joint_seq  = np.array([obs[:6] for obs in obs_seq], dtype=float)
    jerk_seq = compute_jerk_sequence(joint_seq, dt)

    irl_min   = irl_stats['irl_min'] if irl_stats else -1.0
    irl_max   = irl_stats['irl_max'] if irl_stats else  0.0
    irl_range = (irl_max - irl_min) + 1e-8

    totals = {'obj': 0.0, 'smooth': 0.0, 'pred': 0.0, 'irl': 0.0}
    count  = 0
    prev_dist = float(np.linalg.norm(initial_tcp - final_tcp))

    for t in range(1, n_steps):
        obs, prev_obs = obs_seq[t], obs_seq[t - 1]
        
        # Calcular current_tcp usando MuJoCo y Forward Kinematics
        for i, (jid, qadr) in enumerate(env.joint_info):
            env.data.qpos[qadr] = obs[i]
        mujoco.mj_kinematics(env.model, env.data)
        current_tcp = env._get_tcp_pos()

        # 1. Objetivo
        current_dist = float(np.linalg.norm(current_tcp - final_tcp))
        r_progress   = (prev_dist - current_dist) / char_dist
        r_prox       = float(np.exp(-current_dist ** 2 / (2 * PROX_SIGMA ** 2))) if current_dist < PROX_D_MAX else 0.0
        r_obj        = r_progress + r_prox
        prev_dist    = current_dist

        # 2. Suavidad
        c_smooth = float(np.linalg.norm(jerk_seq[t]))
        r_smooth = float(np.exp(-c_smooth / 1000.0))

        # 3. Predictibilidad (CTE normalizado en metros)
        c_pred = 0.0
        line_vec = final_tcp - initial_tcp
        line_len = np.linalg.norm(line_vec)
        if line_len > 1e-5:
            cross_prod = np.cross(current_tcp - initial_tcp, line_vec)
            c_pred = np.linalg.norm(cross_prod) / line_len
        r_pred = float(np.exp(-(c_pred / char_dist) * 5.0))

        # 4. Naturalidad (IRL)
        c_irl = 0.0
        if reward_net is not None:
            with torch.no_grad():
                device = next(reward_net.parameters()).device
                obs_th      = torch.as_tensor(np.array(obs, dtype=np.float32), device=device).unsqueeze(0)
                prev_obs_th = torch.as_tensor(np.array(prev_obs, dtype=np.float32), device=device).unsqueeze(0)
                act_th      = torch.zeros((1, 6), dtype=torch.float32, device=device)
                done_th     = torch.zeros(1, dtype=torch.bool, device=device)
                r_raw       = reward_net(prev_obs_th, act_th, obs_th, done_th).item()
            c_irl = max(0.0, float(irl_max - r_raw))
        r_irl = float(np.exp(-c_irl / irl_range * 5.0)) if reward_net is not None else 0.0

        totals['obj']    += r_obj
        totals['smooth'] += r_smooth
        totals['pred']   += r_pred
        totals['irl']    += r_irl
        count += 1

    if count == 0: return None
    return {k: v / count for k, v in totals.items()}


# =============================================================================
# Trayectorias sintéticas malas
# =============================================================================
def make_bad_trajectory(obs_seq, env):
    bad_seq = []
    n = len(obs_seq)
    final_tcp   = np.array(obs_seq[-1][9:12], dtype=float)
    initial_tcp = np.array(obs_seq[0][6:9],  dtype=float)

    for t, obs in enumerate(obs_seq):
        obs_bad = np.array(obs, dtype=float)
        # Apply noise to the joints instead of Cartesian TCP
        noise_scale = 0.05 + 0.1 * np.random.rand()
        joint_noise = np.array([noise_scale * np.sin(t * 0.5), noise_scale * 0.3, 0.0, noise_scale * 0.1, 0.0, 0.0])
        obs_bad[:6] += joint_noise
        bad_seq.append(obs_bad)
    return bad_seq


# =============================================================================
# Calibración Analítica (Proporcional al Discriminative Gap)
# =============================================================================
def calibrate_weights_analytically(demos, reward_net, irl_stats):
    """
    Solución analítica al problema del reward shaping:
    1. Calcula el margen (gap) promedio entre las trayectorias expertas y las malas para cada métrica.
    2. Asigna un peso FIJO a la tarea principal (w_obj = 0.50) para garantizar que el RL no la ignore.
    3. Distribuye el 0.50 restante entre las métricas de estilo proporcionalmente a su margen.
    """
    sum_expert = {'obj': 0.0, 'smooth': 0.0, 'pred': 0.0, 'irl': 0.0}
    sum_bad    = {'obj': 0.0, 'smooth': 0.0, 'pred': 0.0, 'irl': 0.0}
    n_valid    = 0

    # Inicializar entorno para cinemática
    env = Ur5eRLEnv(model_path=MODEL_PATH)

    print("\nEvaluando trayectorias expertas vs sintéticas degradadas...")
    for demo in demos:
        try: obs_seq = list(demo.obs)
        except AttributeError: obs_seq = list(demo['obs'])
        if len(obs_seq) < 3: continue

        # Experto
        expert_comps = compute_avg_components(obs_seq, reward_net, env, irl_stats)
        if not expert_comps: continue

        # Malo (promedio de 2 perturbaciones)
        bad_comps_list = []
        for _ in range(2):
            bad_seq = make_bad_trajectory(obs_seq, env)
            bc = compute_avg_components(bad_seq, reward_net, env, irl_stats)
            if bc: bad_comps_list.append(bc)
        if not bad_comps_list: continue
        
        avg_bad = {k: np.mean([b[k] for b in bad_comps_list]) for k in expert_comps}

        for k in sum_expert:
            sum_expert[k] += expert_comps[k]
            sum_bad[k]    += avg_bad[k]
        n_valid += 1

    if n_valid == 0:
        raise ValueError("No valid trajectories processed.")

    avg_expert = {k: v / n_valid for k, v in sum_expert.items()}
    avg_bad    = {k: v / n_valid for k, v in sum_bad.items()}

    print("\n--- Desempeño promedio (Experto vs Malo) ---")
    for k in avg_expert:
        print(f"  {k:6s}: Experto={avg_expert[k]:.4f} | Malo={avg_bad[k]:.4f} | Gap={avg_expert[k]-avg_bad[k]:.4f}")

    # Calculamos los márgenes discriminativos (sólo positivos)
    gaps = {
        'smooth': max(0.0, avg_expert['smooth'] - avg_bad['smooth']),
        'pred':   max(0.0, avg_expert['pred'] - avg_bad['pred']),
        'irl':    max(0.0, avg_expert['irl'] - avg_bad['irl']) if reward_net is not None else 0.0
    }

    total_style_gap = sum(gaps.values())
    w_obj = W_OBJ_FIXED
    w_style_total = 1.0 - w_obj

    if total_style_gap > 1e-6:
        w_smooth = w_style_total * (gaps['smooth'] / total_style_gap)
        w_pred   = w_style_total * (gaps['pred'] / total_style_gap)
        w_irl    = w_style_total * (gaps['irl'] / total_style_gap)
    else:
        # Fallback si no hay gap distinguible
        print("  [Warning] No hay margen discriminativo en estilo. Repartiendo equitativamente.")
        n_style  = 3 if reward_net is not None else 2
        w_smooth = w_style_total / n_style
        w_pred   = w_style_total / n_style
        w_irl    = w_style_total / n_style if reward_net is not None else 0.0

    print("\n======== PESOS ANALÍTICOS DE RECOMPENSA =========")
    print(f"w_obj    (Objetivo)   = {w_obj:.4f}  [Fijo para evitar fracaso RL]")
    print(f"w_smooth (Suavidad)   = {w_smooth:.4f}  [Proporcional al gap discriminativo]")
    print(f"w_pred   (Predecible) = {w_pred:.4f}  [Proporcional al gap discriminativo]")
    print(f"w_irl    (Naturalidad)= {w_irl:.4f}  [Proporcional al gap discriminativo]")

    return [w_obj, w_smooth, w_pred, w_irl]


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Calibración Analítica de Recompensas Híbridas")
    parser.add_argument("--phase", type=str, required=True, choices=['picking', 'displacing', 'placing'])
    args = parser.parse_args()
    phase = args.phase

    print(f"--- Calibración Analítica (Phase 2) para: {phase.upper()} ---")

    base_dir    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/expert_trajectories_dataset/")
    csv_pattern = os.path.join(base_dir, "**", f"{phase}_*.csv")
    demos       = load_expert_trajectories(csv_pattern)

    if not demos:
        print(f"No se encontraron demostraciones para la fase {phase}.")
        return

    # 1. Cargar red IRL
    reward_net_path = os.path.join(RESULTS_DIR, f"AIRL_{phase}_reward_net.pt")
    reward_net      = None
    if os.path.exists(reward_net_path):
        try:
            reward_net = torch.load(reward_net_path, weights_only=False, map_location=torch.device('cpu'))
            print(f"Red de recompensa IRL cargada: {reward_net_path}")
        except Exception as e:
            print(f"Error cargando red IRL: {e}")

    # 2. Calibrar stats de la red
    irl_stats = calibrate_irl_stats(demos, reward_net)
    irl_stats_path = os.path.join(RESULTS_DIR, f"irl_stats_{phase}.json")
    with open(irl_stats_path, 'w') as f:
        json.dump(irl_stats, f, indent=2)

    # 3. Calcular pesos analíticamente
    best_weights = calibrate_weights_analytically(demos, reward_net, irl_stats)

    # 4. Guardar resultados
    out_file = os.path.join(RESULTS_DIR, f"best_reward_weights_ga_{phase}.txt")
    np.savetxt(out_file, best_weights, header="w_obj, w_smooth, w_pred, w_irl")
    print(f"\nPesos guardados en {out_file}")

if __name__ == "__main__":
    main()

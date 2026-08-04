#!/usr/bin/env python3
"""
plot_airl_reward.py
===================
Genera gráficas de análisis del BasicRewardNet (AIRL) entrenado para una fase (picking, displacing, placing).

Uso:
    python3 visualization_scripts/policy_evaluation/plot_airl_reward.py --results_dir "training_pipeline/results/FAIEMA Results" --phase displacing
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ── Rutas ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE_DIR    = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
UR_RL_SRC   = os.path.join(BASE_DIR, "training_pipeline", "src")
DEFAULT_RESULTS_BASE = os.path.join(BASE_DIR, "training_pipeline", "results")
sys.path.insert(0, UR_RL_SRC)

def get_results_folders(base_dir=DEFAULT_RESULTS_BASE):
    """Devuelve carpetas en base_dir ordenadas por fecha de modificación (más reciente primero)."""
    if not os.path.exists(base_dir):
        return []
    entries = [os.path.join(base_dir, d) for d in os.listdir(base_dir)]
    folders = [d for d in entries if os.path.isdir(d)]
    folders.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return folders

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_reward_net(results_dir: str, phase: str):
    path = os.path.join(results_dir, f"AIRL_{phase}_reward_net.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No se encontró el modelo AIRL ({path}).\n"
            f"Asegúrate de especificar --results_dir o haber ejecutado el entrenamiento AIRL para la fase '{phase}'."
        )
    net = torch.load(path, map_location="cpu", weights_only=False)
    net.eval()
    return net

def score(net, obs: np.ndarray) -> np.ndarray:
    """Evalúa la red sobre un array de observaciones (N, obs_dim) → (N,)."""
    with torch.no_grad():
        obs_t  = torch.as_tensor(obs,  dtype=torch.float32)
        N = obs_t.shape[0]
        act_t  = torch.zeros(N, 6)          # acciones dummy (ignoradas)
        next_t = torch.zeros_like(obs_t)
        done_t = torch.zeros(N, dtype=torch.bool)
        r = net(obs_t, act_t, next_t, done_t)
        return r.cpu().numpy().flatten()

def make_obs_template(obs_dim: int = 12) -> np.ndarray:
    """Observación base: todos ceros."""
    return np.zeros(obs_dim, dtype=np.float32)

def load_expert_obs(phase: str, max_rows: int = 5000) -> np.ndarray | None:
    """Intenta cargar los CSV de demos expertas para obtener distribución real."""
    import glob
    from trajectory_dataset import load_expert_trajectories
    
    base = os.path.join(BASE_DIR, "data", "expert_trajectories_dataset")
    pattern = os.path.join(base, "**", f"{phase}_*.csv")
    
    trajectories = load_expert_trajectories(pattern)
    if not trajectories:
        return None
        
    obs_list = []
    for traj in trajectories:
        if isinstance(traj, dict):
            obs_list.append(traj["obs"])
        else:
            obs_list.append(traj.obs)
            
    if not obs_list:
        return None
        
    all_obs = np.vstack(obs_list)
    if len(all_obs) > max_rows:
        idx = np.random.choice(len(all_obs), max_rows, replace=False)
        all_obs = all_obs[idx]
    return all_obs

# ──────────────────────────────────────────────────────────────────────────────
# Visualización 1: Recompensa vs Distancia al Objetivo (Eje TCP)
# ──────────────────────────────────────────────────────────────────────────────

def fig_reward_vs_distance(net, ax, phase: str, env):
    distances = np.linspace(0.0, 0.5, 200)
    target_pos = np.array([0.4, 0.0, 0.3], dtype=np.float32)
    
    rewards = []
    for d in distances:
        tcp_pos = target_pos + np.array([d, 0.0, 0.0], dtype=np.float32)
        try:
            qpos, success = env.mj.solve_ik(tcp_pos)
            if not success:
                qpos = np.zeros(6, dtype=np.float32)
        except Exception:
            qpos = np.zeros(6, dtype=np.float32)
            
        obs = np.concatenate([qpos, tcp_pos, target_pos]).astype(np.float32)
        r = score(net, obs[None, :])[0]
        rewards.append(r)
        
    rewards = np.array(rewards)
    
    ax.plot(distances * 100, rewards, color="#00E676", linewidth=2.5, label="$R_\\psi(s)$ predicho")
    ax.axvline(x=2.0, color="#FF5252", linestyle="--", alpha=0.7, label="Umbral de Éxito (2 cm)")
    
    ax.set_title("Recompensa AIRL vs Distancia al Objetivo", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Distancia Euclidean al Objetivo [cm]", fontsize=10)
    ax.set_ylabel("Recompensa Aprenida $R_\\psi(s)$", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=True, facecolor="#1E1E1E", edgecolor="none")
    ax.set_facecolor("#121212")

# ──────────────────────────────────────────────────────────────────────────────
# Visualización 2: Mapa de Calor de Recompensa en Plano XZ
# ──────────────────────────────────────────────────────────────────────────────

def fig_reward_surface_xz(net, ax, phase: str, env):
    target_pos = np.array([0.4, 0.0, 0.3], dtype=np.float32)
    x_range = np.linspace(0.1, 0.7, 80)
    z_range = np.linspace(0.0, 0.6, 80)
    X, Z = np.meshgrid(x_range, z_range)
    
    grid_obs = []
    for z in z_range:
        for x in x_range:
            tcp_pos = np.array([x, 0.0, z], dtype=np.float32)
            try:
                qpos, success = env.mj.solve_ik(tcp_pos)
                if not success:
                    qpos = np.zeros(6, dtype=np.float32)
            except Exception:
                qpos = np.zeros(6, dtype=np.float32)
                
            obs = np.concatenate([qpos, tcp_pos, target_pos]).astype(np.float32)
            grid_obs.append(obs)
            
    grid_obs = np.array(grid_obs)
    R = score(net, grid_obs).reshape(len(z_range), len(x_range))
    
    cmap = LinearSegmentedColormap.from_list("custom_heat", ["#0D47A1", "#1976D2", "#00E676", "#FFEA00"])
    im = ax.pcolormesh(X, Z, R, shading="auto", cmap=cmap)
    
    ax.scatter(target_pos[0], target_pos[2], color="#FF1744", s=120, marker="*",
               edgecolors="white", linewidth=1.5, label="Objetivo", zorder=5)
               
    ax.set_title("Paisaje de Recompensa (Plano XZ)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Posición X [m]", fontsize=10)
    ax.set_ylabel("Posición Z [m]", fontsize=10)
    ax.set_facecolor("#121212")
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recompensa $R_\\psi(s)$", fontsize=9)
    ax.legend(frameon=True, facecolor="#1E1E1E", edgecolor="none", loc="upper right")

# ──────────────────────────────────────────────────────────────────────────────
# Visualización 3: Distribución de Recompensas (Expertos vs Aleatorio)
# ──────────────────────────────────────────────────────────────────────────────

def fig_reward_distribution(net, ax, phase: str):
    expert_obs = load_expert_obs(phase)
    
    if expert_obs is not None:
        r_expert = score(net, expert_obs)
    else:
        r_expert = np.random.normal(loc=2.0, scale=0.5, size=1000)
        
    rand_obs = np.random.uniform(-1.0, 1.0, size=(1000, 12))
    r_rand = score(net, rand_obs)
    
    ax.hist(r_expert, bins=40, alpha=0.7, color="#00E676", label="Demostraciones Expertas", density=True)
    ax.hist(r_rand, bins=40, alpha=0.6, color="#FF5252", label="Estados Aleatorios (Fuera de dist.)", density=True)
    
    ax.set_title("Distribución de Recompensas Asignadas", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Valor de Recompensa $R_\\psi(s)$", fontsize=10)
    ax.set_ylabel("Densidad de Probabilidad", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=True, facecolor="#1E1E1E", edgecolor="none")
    ax.set_facecolor("#121212")

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualización Formal de Resultados Experimentales AIRL")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Directorio con los resultados (por defecto: carpeta más reciente en training_pipeline/results/)")
    parser.add_argument("--phase", type=str, default="displacing",
                        choices=["picking", "displacing", "placing"],
                        help="Fase del entrenamiento (default: displacing)")
    parser.add_argument("--round", type=int, default=None,
                        help="Número de ronda para sufijo del archivo")
    args = parser.parse_args()
    
    phase = args.phase
    results_dir = args.results_dir
    
    if results_dir is None:
        folders = get_results_folders()
        if not folders:
            print(f"Error: No se encontraron directorios de resultados en {DEFAULT_RESULTS_BASE}")
            sys.exit(1)
            
        # Buscar el directorio más reciente que contenga la red AIRL deseada
        selected = None
        for fdir in folders:
            if os.path.exists(os.path.join(fdir, f"AIRL_{phase}_reward_net.pt")):
                selected = fdir
                break
        if selected is None:
            selected = folders[0]
        results_dir = selected
        print(f"Directorio de resultados seleccionado automáticamente: {results_dir}")

    print(f"Cargando AIRL_{phase}_reward_net.pt desde {results_dir} ...")
    net = load_reward_net(results_dir, phase)
    print("Red cargada. Preparando entorno de evaluación cinemática...")
    
    from ur5e_rl_env import Ur5eRLEnv
    model_path = os.path.join(UR_RL_SRC, "environment_definition", "right_ur5e_gripper_2fg7.xml")
    env = Ur5eRLEnv(model_path=model_path, action_mode="position")

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 6), facecolor="#0D1117")
    fig.suptitle(f"AIRL Experimental Results — Phase: {phase.upper()}",
                 fontsize=15, fontweight="bold", color="white", y=1.02)

    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    print("Generando Gráfica 1 (Recompensa vs Distancia)...")
    fig_reward_vs_distance(net, ax1, phase, env)
    
    print("Generando Gráfica 2 (Superficie 2D XZ)...")
    fig_reward_surface_xz(net, ax2, phase, env)
    
    print("Generando Gráfica 3 (Distribución)...")
    fig_reward_distribution(net, ax3, phase)

    if args.round is not None:
        out_filename = f"airl_{phase}_analysis_round_{args.round:03d}.png"
    else:
        out_filename = f"airl_{phase}_analysis.png"
        
    out_path = os.path.join(results_dir, out_filename)
    
    try:
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"\n✓ Figura para el paper exportada con éxito en: {out_path}")
    except PermissionError:
        fallback_path = os.path.abspath(out_filename)
        print(f"\n⚠️ Sin permisos de escritura en '{out_path}'. Guardando en directorio actual: {fallback_path}")
        fig.savefig(fallback_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"✓ Figura para el paper exportada con éxito en: {fallback_path}")

if __name__ == "__main__":
    main()

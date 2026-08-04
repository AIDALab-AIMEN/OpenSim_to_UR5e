#!/usr/bin/env python3
"""
plot_airl_reward.py
===================
Genera gráficas de análisis del BasicRewardNet (AIRL) entrenado para picking.

Uso:
    python3 src/plot_airl_reward.py --phase picking

Salida (en results/):
    airl_picking_analysis.png   (figura compuesta, 5 subplots)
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
SRC_DIR     = os.path.dirname(os.path.abspath(__file__))
BASE_DIR    = os.path.join(SRC_DIR, "..")
RESULTS_DIR = os.environ.get("UR_RL_RESULTS_DIR", os.path.join(BASE_DIR, "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)
sys.path.insert(0, SRC_DIR)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_reward_net(phase: str):
    path = os.path.join(RESULTS_DIR, f"AIRL_{phase}_reward_net.pt")
    # En PyTorch 2.6+, weights_only por defecto es True y bloquea la carga de clases enteras.
    net = torch.load(path, map_location="cpu", weights_only=False)
    net.eval()
    return net


def score(net, obs: np.ndarray) -> np.ndarray:
    """Evalúa la red sobre un array de observaciones (N, obs_dim) → (N,)."""
    with torch.no_grad():
        obs_t  = torch.as_tensor(obs,  dtype=torch.float32)
        # BasicRewardNet (state-only): forward(state, action, next_state, done)
        N = obs_t.shape[0]
        obs_dim = obs_t.shape[1]
        act_t  = torch.zeros(N, 6)          # acciones dummy (ignoradas: use_action=False)
        next_t = torch.zeros_like(obs_t)
        done_t = torch.zeros(N, dtype=torch.bool)
        r = net(obs_t, act_t, next_t, done_t)
        return r.cpu().numpy().flatten()


def make_obs_template(obs_dim: int = 12) -> np.ndarray:
    """Observación base: todos ceros (robot en posición neutra, target en origen)."""
    return np.zeros(obs_dim, dtype=np.float32)


def load_expert_obs(phase: str, max_rows: int = 5000) -> np.ndarray | None:
    """Intenta cargar los CSV de demos expertas para obtener distribución real."""
    import glob
    from trajectory_dataset import load_expert_trajectories
    
    base = os.path.join(SRC_DIR, "..", "..", "data", "IRL_Final_Dataset")
    pattern = os.path.join(base, "**", f"{phase}_*.csv")
    
    trajectories = load_expert_trajectories(pattern)
    if not trajectories:
        return None
        
    rows = []
    for traj in trajectories:
        if isinstance(traj, dict):
            obs = traj["obs"]
        else:
            obs = traj.obs
        rows.append(obs)
        
    if not rows:
        return None
        
    return np.vstack(rows)[:max_rows]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers Cinemática
# ──────────────────────────────────────────────────────────────────────────────

def compute_tcp_positions(obs_batch, env):
    """Calcula la posición cartesiana real del TCP usando FK de MuJoCo."""
    import mujoco
    tcp_positions = []
    target_positions = []
    for obs in obs_batch:
        qpos = obs[:6]
        target = obs[9:12]
        
        # Mapear articulaciones al entorno
        for i, (jid, qadr) in enumerate(env.joint_info):
            env.data.qpos[qadr] = qpos[i]
        mujoco.mj_kinematics(env.model, env.data)
        
        tcp_pos = env._get_tcp_pos()
        tcp_positions.append(tcp_pos)
        target_positions.append(target)
    return np.array(tcp_positions), np.array(target_positions)


# ──────────────────────────────────────────────────────────────────────────────
# Figuras Formales para Paper
# ──────────────────────────────────────────────────────────────────────────────

def fig_reward_vs_distance(net, ax, phase, env, obs_dim=12):
    """
    Gráfica 1: Perfil de Recompensa Espacial.
    Recompensa a lo largo de la trayectoria real vs Distancia al objetivo.
    """
    expert_obs = load_expert_obs(phase)
    if expert_obs is None or len(expert_obs) == 0:
        ax.set_title("No expert demonstrations found", color="red")
        ax.set_facecolor("#0D1117")
        return
        
    # Evaluamos la recompensa de las posturas reales
    traj = expert_obs[:1000, :obs_dim].astype(np.float32)
    rewards = score(net, traj)
    
    # Calculamos la distancia física al target
    tcp_pos, target_pos = compute_tcp_positions(traj, env)
    distances = np.linalg.norm(tcp_pos - target_pos, axis=1)
    
    # Ordenamos por distancia para que la gráfica de línea se vea fluida
    sort_idx = np.argsort(distances)
    distances = distances[sort_idx]
    rewards = rewards[sort_idx]
    
    ax.plot(distances, rewards, color="#4FC3F7", linewidth=2.5, alpha=0.9)
    ax.axvline(0.08, color="#EF9A9A", linestyle="--", linewidth=1.5, label="Success Threshold (8 cm)")
    ax.set_xlabel("Distance TCP → Target (m)", fontsize=11)
    ax.set_ylabel("AIRL Reward (raw)", fontsize=11)
    ax.set_title("IRL Reward vs Distance to Target", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.invert_xaxis() # La distancia disminuye al avanzar
    ax.grid(alpha=0.3)
    ax.set_facecolor("#0D1117")


def fig_reward_surface_xz(net, ax, phase, env, obs_dim=12):
    """
    Gráfica 2: Landscape de Recompensa (Plano XZ).
    Superficie topológica generada proyectando los estados visitados y ruido.
    """
    import scipy.interpolate
    expert_obs = load_expert_obs(phase)
    if expert_obs is None or len(expert_obs) == 0:
        return
        
    # Expandir el espacio con ruido para tener área en el plano XZ
    obs_batch = expert_obs.copy()
    np.random.seed(42)
    noise = np.random.normal(0, 0.4, size=obs_batch[:, :6].shape)
    obs_batch[:, :6] += noise
    
    # Añadir los originales también
    obs_batch = np.vstack([obs_batch, expert_obs])
    
    rewards = score(net, obs_batch)
    tcp_pos, target_pos = compute_tcp_positions(obs_batch, env)
    
    X = tcp_pos[:, 0]
    Z = tcp_pos[:, 2]
    target_x = target_pos[0, 0]
    target_z = target_pos[0, 2]
    
    xi = np.linspace(X.min(), X.max(), 100)
    zi = np.linspace(Z.min(), Z.max(), 100)
    xi, zi = np.meshgrid(xi, zi)
    
    try:
        # Interpolación cúbica para suavizar
        ri = scipy.interpolate.griddata((X, Z), rewards, (xi, zi), method='cubic')
        cmap = LinearSegmentedColormap.from_list("airl", ["#1a1a2e", "#4FC3F7", "#E1F5FE"])
        im = ax.contourf(xi, zi, ri, levels=30, cmap=cmap)
        plt.colorbar(im, ax=ax, label="AIRL Reward")
    except Exception:
        im = ax.scatter(X, Z, c=rewards, cmap="viridis", s=10)
        plt.colorbar(im, ax=ax)
        
    ax.scatter([target_x], [target_z], color="#EF9A9A", s=120, zorder=5, label="Target", marker="*")
    
    ax.set_xlabel("TCP X Position (m)", fontsize=11)
    ax.set_ylabel("TCP Z Position (m)", fontsize=11)
    ax.set_title("AIRL Reward Landscape (XZ plane)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_facecolor("#0D1117")


def fig_reward_distribution(net, ax, phase, obs_dim=12):
    """
    Gráfica 3: Capacidad Discriminativa (Histogramas de Densidad).
    """
    expert_obs = load_expert_obs(phase)
    if expert_obs is not None and expert_obs.shape[1] >= obs_dim:
        expert_obs = expert_obs[:, :obs_dim].astype(np.float32)
        r_expert = score(net, expert_obs)
        ax.hist(r_expert, bins=50, color="#4FC3F7", alpha=0.75,
                label=f"Expert Demos", density=True)
        has_expert = True
        
        # Trayectorias sintéticas degradadas (Ruido articular)
        N_bad = len(expert_obs)
        obs_bad = expert_obs.copy()
        np.random.seed(99)
        obs_bad[:, :6] += np.random.normal(0, 0.25, size=(N_bad, 6))
        
        r_bad = score(net, obs_bad)
        ax.hist(r_bad, bins=50, color="#EF5350", alpha=0.75,
                label=f"Degraded Trajectories", density=True)
    else:
        has_expert = False
        ax.set_title("No expert data", color="red")

    ax.set_xlabel("AIRL Reward (raw)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Reward Distribution: Expert vs Degraded", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_facecolor("#0D1117")

    if has_expert:
        gap = float(np.mean(r_expert) - np.mean(r_bad))
        ax.text(0.97, 0.95, f"Discriminative Gap: {gap:+.3f}",
                transform=ax.transAxes, ha="right", va="top",
                color="white", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="#263238", ec="#4FC3F7"))


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualización Formal de Resultados Experimentales AIRL")
    parser.add_argument("--phase", type=str, default="picking",
                        choices=["picking", "displacing", "placing"])
    parser.add_argument("--round", type=int, default=None,
                        help="Número de ronda para sufijo del archivo")
    args = parser.parse_args()
    phase = args.phase

    print(f"Cargando AIRL_{phase}_reward_net.pt ...")
    net = load_reward_net(phase)
    print("Red cargada. Preparando entorno de evaluación cinemática...")
    
    # Inicializar el entorno para extraer FK y coordenadas reales del TCP
    from ur5e_rl_env import Ur5eRLEnv
    model_path = os.path.join(SRC_DIR, "right_ur5e_gripper_2fg7.xml")
    env = Ur5eRLEnv(model_path=model_path, action_mode="position")

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 6), facecolor="#0D1117")
    fig.suptitle(f"AIRL Experimental Results — Phase: {phase.upper()}",
                 fontsize=15, fontweight="bold", color="white", y=1.02)

    import matplotlib.gridspec as gridspec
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
        out_path = os.path.join(RESULTS_DIR, f"airl_{phase}_analysis_round_{args.round:03d}.png")
    else:
        out_path = os.path.join(RESULTS_DIR, f"airl_{phase}_analysis.png")
        
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n✓ Figura lista para el paper exportada en: {out_path}")

if __name__ == "__main__":
    main()

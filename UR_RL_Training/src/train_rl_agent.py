import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import scipy.fft as fft
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, StopTrainingOnNoModelImprovement
import torch

from ur5e_rl_env import Ur5eRLEnv
from hybrid_reward_wrapper import HybridRewardWrapper

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environment_definition", "right_ur5e_gripper_2fg7.xml")
ACTION_MODE = "velocity"
ALGORITHM = "PPO"
TRAIN_STEPS = 2_000_000

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.environ.get("UR_RL_RESULTS_DIR", os.path.join(BASE_DIR, "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Early Stopping config ─────────────────────────────────────────────────────
EVAL_FREQ          = 5_000
N_EVAL_EPISODES    = 10
PATIENCE           = 20
MIN_DELTA          = 0.5


# =============================================================================
# Funciones auxiliares de métricas
# =============================================================================
def jerk_sequence(tcp_pos: np.ndarray, dt: float) -> np.ndarray:
    """
    Jerk = 3ª derivada numérica usando diferencias centrales finitas:
        j[t] = (p[t+2] - 2*p[t+1] + 2*p[t-1] - p[t-2]) / (2 * dt^3)
    Válido para t en [2, N-3]. Fuera de ese rango devuelve 0.
    """
    N = len(tcp_pos)
    jerk = np.zeros_like(tcp_pos)
    if N < 5:
        return jerk
    for t in range(2, N - 2):
        jerk[t] = (tcp_pos[t+2] - 2*tcp_pos[t+1]
                   + 2*tcp_pos[t-1] - tcp_pos[t-2]) / (2.0 * dt**3)
    return jerk


# =============================================================================
# SPARC (Spectral Arc Length) — smoothness metric in frequency domain
# Reference: Balasubramanian et al. 2012
# =============================================================================
def compute_sparc(tcp_positions: np.ndarray, dt: float = 0.01,
                  fc: float = 10.0, amp_th: float = 0.05) -> float:
    """
    Computes SPARC smoothness metric on the TCP velocity profile.
    Returns a value in (-inf, 0]: closer to 0 = smoother.
    """
    if len(tcp_positions) < 4:
        return 0.0
    velocity = np.diff(tcp_positions, axis=0) / dt          # (N-1, 3)
    speed    = np.linalg.norm(velocity, axis=1)              # scalar speed profile

    N  = len(speed)
    Fs = 1.0 / dt
    spectrum = np.abs(fft.rfft(speed)) / N
    freqs    = fft.rfftfreq(N, d=dt)

    # Normalise by peak amplitude
    max_amp = np.max(spectrum)
    if max_amp < 1e-8:
        return 0.0
    spectrum_norm = spectrum / max_amp

    # Truncate at fc and amplitude threshold
    mask = (freqs <= fc) & (spectrum_norm >= amp_th)
    if not np.any(mask):
        return 0.0

    spec_filtered = spectrum_norm[mask]
    freq_filtered = freqs[mask]

    # Spectral arc length
    d_freq = np.diff(freq_filtered)
    d_amp  = np.diff(spec_filtered)
    arc_len = -np.sum(np.sqrt(d_freq**2 + d_amp**2))
    return float(arc_len)


# =============================================================================
# Metrics Callback — records per-episode quality metrics
# =============================================================================
class MetricsCallback(BaseCallback):
    """
    At the end of each episode, computes and logs:
      - Distance to target (final)
      - SPARC smoothness of the TCP trajectory
      - Jerk (Raw magnitude)
      - Cross-track error (predictability)
    Also triggers an early-stop check via EarlyStopping helper.
    """

    def __init__(self, dt: float = 0.01, verbose: int = 0):
        super().__init__(verbose)
        self.dt = dt
        # Per-episode buffers
        self._tcp_positions: list = []
        self._joint_positions: list = []
        self._initial_tcp: np.ndarray | None = None
        self._target_tcp: np.ndarray | None  = None
        # Metric histories (one value per episode)
        self.ep_distances:    list = []
        self.ep_sparc:        list = []
        self.ep_jerk:         list = []
        self.ep_cross_track:  list = []
        self.ep_rewards:      list = []  # Added to track total episode reward
        self._current_ep_reward: float = 0.0

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]

        current_tcp = np.array(info["current_tcp"], dtype=np.float32)
        current_joints = np.array(info["current_joints"], dtype=np.float32)

        # Inicializar en el primer step de cada episodio
        if self._initial_tcp is None:
            self._initial_tcp    = current_tcp.copy()
            self._target_tcp     = current_tcp.copy()   # se actualizará cuando llegue el done
            self._tcp_positions  = [current_tcp.copy()]
            self._joint_positions = [current_joints.copy()]
            self._current_ep_reward = 0.0
        else:
            self._tcp_positions.append(current_tcp.copy())
            self._joint_positions.append(current_joints.copy())

        self._current_ep_reward += float(self.locals["rewards"][0])

        done = self.locals["dones"][0]
        if done:
            positions = np.array(self._tcp_positions)   # (T, 3)
            T = len(positions)

            # El objetivo es el TCP del Último instante grabado en la demo experta.
            # En el entorno RL, target_tcp se pasa externamente antes del episodio;
            # aqui lo recuperamos del info dict si está disponible, si no usamos
            # la posición final del episodio como proxy.
            target = info.get("target_tcp", positions[-1])

            # 1. Distancia final al objetivo
            final_dist = float(np.linalg.norm(positions[-1] - target))

            # 2. SPARC (en espacio articular)
            joint_positions = np.array(self._joint_positions)
            sparc = compute_sparc(joint_positions, dt=self.dt)

            # 3. Jerk medio (en espacio articular)
            jerk_arr = jerk_sequence(joint_positions, self.dt)  # (T, 6)
            jerk_mags = np.linalg.norm(jerk_arr, axis=1)  # (T,)
            # Solo promediar los instantes donde el jerk fue calculable (t in [2, T-3])
            if T >= 5:
                valid_jerk = jerk_mags[2:T-2]
                mean_jerk = float(np.mean(valid_jerk))
            else:
                mean_jerk = 0.0

            # 4. Cross-track error medio (predictibilidad)
            line_vec = target - self._initial_tcp
            line_len = np.linalg.norm(line_vec)
            if line_len > 1e-5:
                cross_errors = [
                    np.linalg.norm(np.cross(P - self._initial_tcp, line_vec)) / line_len
                    for P in positions
                ]
                mean_cross_track = float(np.mean(cross_errors))
            else:
                mean_cross_track = 0.0

            self.ep_distances.append(final_dist)
            self.ep_sparc.append(sparc)
            self.ep_jerk.append(mean_jerk)
            self.ep_cross_track.append(mean_cross_track)
            self.ep_rewards.append(self._current_ep_reward)

            if self.verbose > 0:
                ep = len(self.ep_distances)
                print(f"  [Ep {ep:4d}] R={self._current_ep_reward:.1f} | dist={final_dist:.4f}m | SPARC={sparc:.3f} | "
                      f"jerk_mean={mean_jerk:.3f} | CTE={mean_cross_track:.4f}m")

            # Reset
            self._tcp_positions = []
            self._joint_positions = []
            self._initial_tcp   = None
            self._target_tcp    = None

        return True

    # ------------------------------------------------------------------
    def save_plots(self, phase: str):
        """Generate and save all metric plots after training."""
        if not self.ep_distances:
            return

        fig, axes = plt.subplots(3, 2, figsize=(14, 15))
        fig.suptitle(f"RL Training Metrics — Phase: {phase.upper()}", fontsize=14, fontweight="bold")

        episodes = np.arange(1, len(self.ep_distances) + 1)

        def smooth(y, w=20):
            if len(y) < w:
                return y
            return np.convolve(y, np.ones(w) / w, mode="valid")

        # ── Distance to target ─────────────────────────────────────────
        ax = axes[0, 0]
        ax.plot(episodes, self.ep_distances, alpha=0.3, color="steelblue", linewidth=0.8)
        sm = smooth(self.ep_distances)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="steelblue", linewidth=2, label="Moving avg (20 ep)")
        ax.axhline(0.02, color="green", linestyle="--", linewidth=1, label="Success threshold (2cm)")
        ax.set_title("Distance to Target (final)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Distance [m]")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── SPARC smoothness ──────────────────────────────────────────
        ax = axes[0, 1]
        ax.plot(episodes, self.ep_sparc, alpha=0.3, color="darkorange", linewidth=0.8)
        sm = smooth(self.ep_sparc)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="darkorange", linewidth=2, label="Moving avg (20 ep)")
        ax.set_title("SPARC Smoothness\n(closer to 0 = smoother)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("SPARC")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── Jerk (raw form) ─────────────────────────────────────────
        ax = axes[1, 0]
        ax.plot(episodes, self.ep_jerk, alpha=0.3, color="crimson", linewidth=0.8)
        sm = smooth(self.ep_jerk)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="crimson", linewidth=2, label="Moving avg (20 ep)")
        ax.set_title("Mean Jerk — Raw Magnitude\n(lower = smoother)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Jerk magnitude")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── Cross-Track Error ─────────────────────────────────────────
        ax = axes[1, 1]
        ax.plot(episodes, self.ep_cross_track, alpha=0.3, color="mediumpurple", linewidth=0.8)
        sm = smooth(self.ep_cross_track)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="mediumpurple", linewidth=2, label="Moving avg (20 ep)")
        ax.set_title("Mean Cross-Track Error\n(predictability, lower = more linear path)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("CTE [m]")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── Episode Reward ────────────────────────────────────────────
        ax = axes[2, 0]
        ax.plot(episodes, self.ep_rewards, alpha=0.3, color="forestgreen", linewidth=0.8)
        sm = smooth(self.ep_rewards)
        ax.plot(np.arange(1, len(sm) + 1) + (len(episodes) - len(sm)),
                sm, color="forestgreen", linewidth=2, label="Moving avg (20 ep)")
        ax.set_title("Total Episode Reward")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Ocultar el subplot vacío si hay impar
        axes[2, 1].axis("off")

        plt.tight_layout()
        plot_path = os.path.join(RESULTS_DIR, f"rl_metrics_{phase}.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"  Gráficas de métricas guardadas en: {plot_path}")


# =============================================================================
# Helpers
# =============================================================================
def load_ga_weights(filepath):
    if os.path.exists(filepath):
        try:
            weights = np.loadtxt(filepath, skiprows=1)
            return weights
        except Exception as e:
            print(f"Error cargando pesos GA desde {filepath}: {e}")
    return None


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Train RL agent with Hybrid Reward")
    parser.add_argument("--phase", type=str, required=True,
                        choices=["picking", "displacing", "placing"])
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS,
                        help=f"Número de pasos de entrenamiento (default: {TRAIN_STEPS})")
    args = parser.parse_args()

    phase = args.phase
    total_steps = args.steps
    print(f"--- Entrenando agente RL ({ALGORITHM}) para fase: {phase.upper()} ---")

    weights_path  = os.path.join(RESULTS_DIR, f"best_reward_weights_ga_{phase}.txt")
    reward_weights = load_ga_weights(weights_path)

    if reward_weights is not None:
        print(f"Pesos GA cargados: w_obj={reward_weights[0]:.4f}  w_smooth={reward_weights[1]:.4f}  "
              f"w_pred={reward_weights[2]:.4f}  w_irl={reward_weights[3]:.4f}")
    else:
        print("No se encontraron pesos GA. Usando función de recompensa por defecto.")

    # ── Entorno de entrenamiento ──────────────────────────────────────────────
    def make_env():
        env = Ur5eRLEnv(model_path=MODEL_PATH, action_mode=ACTION_MODE,
                        dt=0.01, reward_weights=reward_weights)
        if reward_weights is not None and len(reward_weights) >= 4 and reward_weights[3] > 0:
            w_irl = reward_weights[3]
            reward_net_path  = os.path.join(RESULTS_DIR, f"AIRL_{phase}_reward_net.pt")
            irl_stats_path   = os.path.join(RESULTS_DIR, f"irl_stats_{phase}.json")
            if os.path.exists(reward_net_path):
                try:
                    reward_net = torch.load(
                        reward_net_path,
                        weights_only=False,
                        map_location=torch.device('cpu')   # Fix: compatibilidad GPU→CPU
                    )
                    env = HybridRewardWrapper(env, reward_net, w_irl=w_irl,
                                             irl_stats_path=irl_stats_path)
                    print(f"  Wrapper IRL activado (w_irl={w_irl:.4f})")
                except Exception as e:
                    print(f"  No se pudo cargar red IRL: {e}")
        return env

    venv      = DummyVecEnv([make_env])
    eval_env  = DummyVecEnv([make_env])   # env separado para evaluación

    # ── Callbacks ─────────────────────────────────────────────────────────────
    metrics_cb = MetricsCallback(dt=0.01, verbose=0)

    # EvalCallback + StopTrainingOnNoModelImprovement (early stopping nativo SB3)
    stop_cb = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=PATIENCE,
        min_evals=5,                   # evaluar al menos 5 veces antes de poder parar
        verbose=1
    )
    # Subdirectorio por fase: evita que fases posteriores sobreescriban best_model.zip
    best_model_dir = os.path.join(RESULTS_DIR, f"best_{phase}")
    os.makedirs(best_model_dir, exist_ok=True)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=os.path.join(RESULTS_DIR, f"tb_logs_RL_{phase}"),
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
        render=False,
        callback_after_eval=stop_cb,
        verbose=1
    )

    # ── Modelo ────────────────────────────────────────────────────────────────
    tb_log = os.path.join(RESULTS_DIR, f"tb_logs_RL_{phase}")
    if ALGORITHM == "PPO":
        model = PPO("MlpPolicy", venv, verbose=0,
                    tensorboard_log=tb_log,
                    n_steps=2048, batch_size=64, n_epochs=10)
    elif ALGORITHM == "SAC":
        model = SAC("MlpPolicy", venv, verbose=0,
                    tensorboard_log=tb_log)
    else:
        raise ValueError("Unknown algorithm")

    # ── Entrenamiento ─────────────────────────────────────────────────────────
    print(f"Entrenando {ALGORITHM} por hasta {total_steps} steps "
          f"(early stop si no mejora en {PATIENCE} evaluaciones)...")
    model.learn(
        total_timesteps=total_steps,
        callback=[metrics_cb, eval_cb],
        tb_log_name=f"{ALGORITHM}_{phase}"
    )

    # ── Guardar política final ────────────────────────────────────────────────
    policy_path = os.path.join(RESULTS_DIR, f"{ALGORITHM}_{phase}_{ACTION_MODE}_agent")
    model.save(policy_path)
    print(f"Modelo final guardado en: {policy_path}.zip")
    print(f"Mejor modelo guardado en: {best_model_dir}/best_model.zip")

    # ── Gráficas de métricas ──────────────────────────────────────────────────
    metrics_cb.save_plots(phase)

    print("\n=== Entrenamiento finalizado ===")


if __name__ == "__main__":
    main()

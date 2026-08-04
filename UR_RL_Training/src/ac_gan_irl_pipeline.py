import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
from stable_baselines3 import DDPG, PPO
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv

try:
    from imitation.algorithms.adversarial.gail import GAIL
    from imitation.algorithms.adversarial.airl import AIRL
    from imitation.rewards.reward_nets import BasicRewardNet
    from imitation.util.networks import RunningNorm
    from imitation.data import rollout
except ImportError:
    print("Error: la librería 'imitation' es obligatoria. Ejecuta `pip install imitation`")
    exit(1)

from ur5e_rl_env import Ur5eRLEnv
from trajectory_dataset import load_expert_trajectories

# ── Configuración de Directorios ──────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environment_definition", "right_ur5e_gripper_2fg7.xml")
ACTION_MODE = "velocity"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Callbacks y Gráficas ──────────────────────────────────────────────────────
class ImitationCallback:
    """Callback compatible con imitation para registrar recompensas medias por ronda."""
    def __init__(self, learner):
        self.learner = learner
        self.rewards = []

    def __call__(self, round_num: int):
        if hasattr(self.learner, 'ep_info_buffer') and len(self.learner.ep_info_buffer) > 0:
            mean_reward = np.mean([ep_info["r"] for ep_info in self.learner.ep_info_buffer])
            self.rewards.append(mean_reward)
        else:
            self.rewards.append(self.rewards[-1] if self.rewards else 0.0)

def plot_pipeline_results(phase, acgan_rewards, irl_rewards):
    """Genera una imagen con la evolución de la recompensa."""
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(f"Progreso del Pipeline AC-GAN-IRL — Fase: {phase.upper()}", fontsize=14, fontweight='bold')

    def smooth(y, w=20):
        return np.convolve(y, np.ones(w)/w, mode='valid') if len(y) > w else y

    # Subplot 1: Fase AC-GAN
    axes[0].plot(acgan_rewards, color='#4FC3F7', alpha=0.4)
    if len(acgan_rewards) > 20:
        axes[0].plot(np.arange(len(smooth(acgan_rewards))) + 20, smooth(acgan_rewards), color='#4FC3F7', linewidth=2)
    axes[0].set_title("Fase 1: Generador AC-GAN (DDPG) - Recompensa")
    axes[0].set_xlabel("Rondas de entrenamiento")
    axes[0].set_ylabel("Recompensa media del episodio")
    axes[0].grid(alpha=0.2)

    # Subplot 2: Fase AIRL
    axes[1].plot(irl_rewards, color='#FFD54F', alpha=0.4)
    if len(irl_rewards) > 20:
        axes[1].plot(np.arange(len(smooth(irl_rewards))) + 20, smooth(irl_rewards), color='#FFD54F', linewidth=2)
    axes[1].set_title("Fase 3: Refinamiento AIRL - Recompensa")
    axes[1].set_xlabel("Rondas de entrenamiento")
    axes[1].set_ylabel("Recompensa media del episodio")
    axes[1].grid(alpha=0.2)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f"training_pipeline_{phase}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ Gráfica del pipeline guardada en: {path}")

# ── Main ──────────────────────────────────────────────────────────────────────
def make_env():
    return Ur5eRLEnv(model_path=MODEL_PATH, action_mode=ACTION_MODE, dt=0.01)

def main():
    parser = argparse.ArgumentParser(description="Train AC-GAN-IRL Pipeline")
    parser.add_argument("--phase", type=str, required=True, choices=['picking', 'displacing', 'placing'])
    args = parser.parse_args()
    
    phase = args.phase
    print(f"--- Ejecutando pipeline AC-GAN-IRL para fase: {phase.upper()} ---")
    
    # Instanciar el Generador de números aleatorios para imitation
    rng = np.random.default_rng(42)

    # 0. Cargar trayectorias reales
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/expert_trajectories_dataset/")
    csv_pattern = os.path.join(base_dir, "**", f"{phase}_*.csv")
    real_trajectories = load_expert_trajectories(csv_pattern)
    
    if not real_trajectories:
        print(f"No se encontraron trayectorias expertas en {csv_pattern}")
        return
    print(f"[{phase.upper()}] Cargadas {len(real_trajectories)} trayectorias expertas reales.")

    venv = DummyVecEnv([make_env])

    # 1. FASE 1: AC-GAN (Entrenamiento del Generador DDPG)
    print("\n=== FASE 1: Entrenando Generador DDPG (AC-GAN) ===")
    n_actions = venv.action_space.shape[-1]
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
    
    learner_ddpg = DDPG("MlpPolicy", venv, action_noise=action_noise, batch_size=64, learning_rate=3e-4)
    ac_gan_reward_net = BasicRewardNet(venv.observation_space, venv.action_space, normalize_input_layer=RunningNorm, use_state=True, use_action=False)

    ac_gan_trainer = GAIL(
        demonstrations=real_trajectories,
        demo_batch_size=1024,
        gen_replay_buffer_capacity=2048,
        n_disc_updates_per_round=4,
        venv=venv,
        gen_algo=learner_ddpg,
        reward_net=ac_gan_reward_net,
        allow_variable_horizon=True
    )
    
    acgan_cb = ImitationCallback(learner_ddpg)
    
    AC_GAN_TRAIN_STEPS = 50 # Cambia este valor a lo que uses para pruebas (ej. 1500)
    ac_gan_trainer.train(AC_GAN_TRAIN_STEPS, callback=acgan_cb)

    # 2. FASE 2: Dataset Mixto
    print("\n=== FASE 2: Extrayendo Muestras Expertas Virtuales ===")
    
    # ¡AQUÍ ESTÁ LA CORRECCIÓN! Pasamos el parámetro rng explícitamente
    virtual_trajectories = rollout.generate_trajectories(
        policy=learner_ddpg,
        venv=venv,
        sample_until=rollout.make_sample_until(min_timesteps=10000, min_episodes=len(real_trajectories)),
        rng=rng
    )
    
    print(f"Generadas {len(virtual_trajectories)} trayectorias virtuales.")
    mixed_trajectories = real_trajectories + virtual_trajectories
    print(f"Dataset Mixto listo. Total de muestras: {len(mixed_trajectories)}")

    # 3. FASE 3: IRL Probabilístico (AIRL) sobre Dataset Mixto
    print("\n=== FASE 3: Modelando la Función de Recompensa (IRL) ===")
    learner_irl = PPO("MlpPolicy", venv, batch_size=64, learning_rate=3e-4, n_epochs=10)
    final_reward_net = BasicRewardNet(venv.observation_space, venv.action_space, normalize_input_layer=RunningNorm, use_state=True, use_action=False)

    irl_trainer = AIRL(
        demonstrations=mixed_trajectories,
        demo_batch_size=1024,
        gen_replay_buffer_capacity=2048,
        n_disc_updates_per_round=4,
        venv=venv,
        gen_algo=learner_irl,
        reward_net=final_reward_net,
        allow_variable_horizon=True
    )

    irl_cb = ImitationCallback(learner_irl)

    IRL_TRAIN_STEPS = 500_000 # Cambia esto para tus pruebas cortas
    irl_trainer.train(IRL_TRAIN_STEPS, callback=irl_cb)

    # 4. Guardar resultados
    plot_pipeline_results(phase, acgan_cb.rewards, irl_cb.rewards)
    reward_net_path = os.path.join(RESULTS_DIR, f"AIRL_{phase}_reward_net.pt")
    torch.save(final_reward_net, reward_net_path)
    print(f"\n[ÉXITO] Red de recompensa AC-GAN-IRL guardada en: {reward_net_path}")

if __name__ == "__main__":
    main()

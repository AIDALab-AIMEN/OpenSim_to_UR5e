import os
import sys
import glob
import numpy as np
import argparse
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.ppo import MlpPolicy
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

try:
    from imitation.algorithms.adversarial.airl import AIRL
    from imitation.rewards.reward_nets import BasicRewardNet
    from imitation.util.networks import RunningNorm
    from imitation.algorithms import bc
    import imitation.util.logger as im_logger
except ImportError:
    print("Error: imitation library is required for this script. Run `pip install imitation`")
    exit(1)

import json
from ur5e_rl_env import Ur5eRLEnv
from trajectory_dataset import load_expert_trajectories, split_trajectories

# Configuraciones
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environment_definition", "right_ur5e_gripper_2fg7.xml")
ACTION_MODE = "velocity" # or "position"
METHOD = "AIRL" # Only AIRL is supported now
TRAIN_STEPS = 1000000

# Directorio de resultados
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.environ.get("UR_RL_RESULTS_DIR", os.path.join(BASE_DIR, "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)

class RandomTargetWrapper(gym.Wrapper):
    def __init__(self, env, expert_initials):
        super().__init__(env)
        self.expert_initials = expert_initials

    def reset(self, *, seed=None, options=None):
        if options is None:
            options = {}
        # Seleccionamos una demostración experta aleatoria para el inicio y el fin
        idx = np.random.randint(len(self.expert_initials))
        options.update(self.expert_initials[idx])
        return super().reset(seed=seed, options=options)

def make_env(expert_initials):
    def _init():
        # Para AIRL, desactivamos la terminación por colisión para que el agente
        # no aprenda a suicidarse para evitar penalizaciones continuas de la red IRL.
        env = Ur5eRLEnv(model_path=MODEL_PATH, action_mode=ACTION_MODE, dt=0.01, terminate_on_collision=False)
        return RandomTargetWrapper(env, expert_initials)
    return _init

def extract_initials(trajectories):
    expert_initials = []
    for traj in trajectories:
        obs_0 = traj["obs"][0] if isinstance(traj, dict) else traj.obs[0]
        expert_initials.append({
            "initial_qpos": obs_0[:6],
            "initial_tcp": obs_0[6:9],
            "target_tcp": obs_0[9:12]
        })
    return expert_initials

def main():
    parser = argparse.ArgumentParser(description="Train AIRL reward net using State-Only imitation with Train/Val Split")
    parser.add_argument("--phase", type=str, required=True, choices=['picking', 'displacing', 'placing'], help="Fase a entrenar")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Proporción de demostraciones para entrenamiento (default: 0.8)")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para la división reproducible del dataset (default: 42)")
    args = parser.parse_args()
    
    phase = args.phase
    print(f"--- Entrenando {METHOD} para fase: {phase.upper()} (Action Mode = {ACTION_MODE}) ---")
    print(f"--- Dataset Split Config: Train Ratio = {args.train_ratio}, Seed = {args.seed} ---")
    
    # 1. Cargar trayectorias expertas
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/expert_trajectories_dataset/")
    csv_pattern = os.path.join(base_dir, "**", f"{phase}_*.csv")
    
    trajectories = load_expert_trajectories(csv_pattern)
    if not trajectories:
        print(f"No se encontraron trayectorias expertas para la fase {phase}.")
        return
        
    # 1.5 Dividir trayectorias en Train y Validation
    train_trajs, val_trajs, train_idx, val_idx = split_trajectories(trajectories, train_ratio=args.train_ratio, seed=args.seed)
    
    print(f"Total Demostraciones: {len(trajectories)} -> Train: {len(train_trajs)} (Indices: {train_idx}), Val: {len(val_trajs)} (Indices: {val_idx})")
    
    # Guardar info de la división de datos
    split_info = {
        "phase": phase,
        "total_trajectories": len(trajectories),
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "train_indices": train_idx,
        "val_indices": val_idx
    }
    split_file = os.path.join(RESULTS_DIR, f"dataset_split_info_{phase}.json")
    with open(split_file, "w") as f:
        json.dump(split_info, f, indent=4)
    print(f"Información del split guardada en {split_file}")
    
    train_initials = extract_initials(train_trajs)
    val_initials = extract_initials(val_trajs) if val_trajs else train_initials

    # 2. Crear entorno vectorizado para entrenamiento (usando solo train_initials)
    venv = DummyVecEnv([make_env(train_initials)])
    val_venv = DummyVecEnv([make_env(val_initials)])

    # 3. Inicializar el agente RL base (Generador)
    learner = PPO(
        env=venv,
        policy=MlpPolicy,
        batch_size=64,
        ent_coef=0.01,
        learning_rate=3e-4,
        n_epochs=10,
        tensorboard_log=os.path.join(RESULTS_DIR, f"tb_logs_IRL_{phase}")
    )

    # 3.5 Pre-entrenamiento con Behavioral Cloning (BC) usando solo train_trajs
    print("--- Iniciando pre-entrenamiento con Behavioral Cloning (BC) sobre TRAIN dataset ---")
    rng = np.random.default_rng(args.seed)
    bc_trainer = bc.BC(
        observation_space=venv.observation_space,
        action_space=venv.action_space,
        demonstrations=train_trajs,
        rng=rng,
        policy=learner.policy,
    )
    bc_trainer.train(n_epochs=20)
    bc_policy_path = os.path.join(RESULTS_DIR, f"BC_{phase}_{ACTION_MODE}_policy")
    learner.save(bc_policy_path)
    print(f"--- Pre-entrenamiento completado y guardado en {bc_policy_path}.zip ---")

    # RESTAURAR LA EXPLORACIÓN (CRÍTICO)
    with torch.no_grad():
        if hasattr(learner.policy, 'log_std'):
            learner.policy.log_std.fill_(-1.0)
            print("--- Exploración (std) restaurada a ~0.36 para AIRL ---")

    # 4. Inicializar la red de recompensa (STATE-ONLY) y AIRL con train_trajs
    reward_net = BasicRewardNet(
        venv.observation_space, 
        venv.action_space, 
        normalize_input_layer=RunningNorm,
        use_state=True,
        use_action=False,
        use_next_state=False,
        use_done=False
    )

    log_dir = os.path.join(RESULTS_DIR, f"tb_logs_IRL_{phase}")
    custom_logger = im_logger.configure(
        folder=log_dir, 
        format_strs=["stdout", "tensorboard", "csv"]
    )

    if METHOD == "AIRL":
        irl_trainer = AIRL(
            demonstrations=train_trajs,
            demo_batch_size=min(1024, sum(len(t.obs) for t in train_trajs)),
            gen_replay_buffer_capacity=2048,
            n_disc_updates_per_round=1,
            venv=venv,
            gen_algo=learner,
            reward_net=reward_net,
            allow_variable_horizon=True,
            custom_logger=custom_logger
        )
    else:
        raise ValueError("METHOD must be AIRL")

    # 5. Evaluar antes de entrenar (Train vs Val)
    print("Evaluando agente pre-entrenamiento (reward base del entorno):")
    train_reward_pre, train_std_pre = evaluate_policy(learner, venv, n_eval_episodes=min(5, len(train_initials)))
    val_reward_pre, val_std_pre = evaluate_policy(learner, val_venv, n_eval_episodes=min(5, len(val_initials)))
    print(f"  -> Train (In-Sample): {train_reward_pre:.2f} +/- {train_std_pre:.2f}")
    print(f"  -> Val (Out-Of-Sample): {val_reward_pre:.2f} +/- {val_std_pre:.2f}")

    # 6. Entrenar
    print(f"Entrenando {METHOD} por {TRAIN_STEPS} steps...")
    
    # Callback para evaluar y graficar durante el entrenamiento
    def irl_callback(round_num: int):
        plot_now = False
        if round_num > 0:
            if round_num <= 50 and round_num % 5 == 0:
                plot_now = True
            elif round_num > 50 and round_num % 20 == 0:
                plot_now = True

        if plot_now:
            # Guardamos la red de recompensa
            temp_reward_path = os.path.join(RESULTS_DIR, f"AIRL_{phase}_reward_net.pt")
            torch.save(reward_net, temp_reward_path)
            
            # Guardamos el modelo RL (política) de la ronda para poder simularlo
            temp_policy_path = os.path.join(RESULTS_DIR, f"AIRL_{phase}_policy_round_{round_num:03d}")
            learner.save(temp_policy_path)
            
            plot_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_airl_reward.py")
            try:
                import subprocess
                # Ejecutamos el plot de forma no bloqueante
                subprocess.Popen([sys.executable, plot_script, "--phase", phase, "--round", str(round_num)])
            except Exception as e:
                print(f"  -> [Callback] Error al ejecutar gráficas: {e}")
                
            # Lanzamos la simulación para generar el GIF en segundo plano
            sim_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simulate_policy.py")
            gif_path = os.path.join(RESULTS_DIR, f"airl_{phase}_sim_round_{round_num:03d}.gif")
            try:
                subprocess.Popen([sys.executable, sim_script, "--policy", temp_policy_path, "--phase", phase, "--episodes", "1", "--save_gif", gif_path])
                print(f"  -> [Callback] Ronda {round_num}: Red de recompensa guardada. Gráficas y simulación GIF en proceso.")
            except Exception as e:
                print(f"  -> [Callback] Error al ejecutar simulación para GIF: {e}")

    irl_trainer.train(TRAIN_STEPS, callback=irl_callback)

    # 7. Evaluar después de entrenar (Train vs Val)
    print("Evaluando agente post-entrenamiento:")
    mean_reward_train, std_reward_train = evaluate_policy(learner, venv, n_eval_episodes=min(5, len(train_initials)))
    mean_reward_val, std_reward_val = evaluate_policy(learner, val_venv, n_eval_episodes=min(5, len(val_initials)))
    print(f"  -> Train (In-Sample): {mean_reward_train:.2f} +/- {std_reward_train:.2f}")
    print(f"  -> Val (Out-Of-Sample): {mean_reward_val:.2f} +/- {std_reward_val:.2f}")

    # 8. Guardar modelo y recompensa
    os.makedirs(RESULTS_DIR, exist_ok=True)
    policy_path = os.path.join(RESULTS_DIR, f"{METHOD}_{phase}_{ACTION_MODE}_policy")
    reward_net_path = os.path.join(RESULTS_DIR, f"AIRL_{phase}_reward_net.pt")
    
    learner.save(policy_path)
    # Save the reward net for the HybridRewardWrapper
    torch.save(reward_net, reward_net_path)
    print(f"Modelo RL guardado en {policy_path}.zip")
    print(f"Red de recompensa guardada en {reward_net_path}")

    # 9. Generar gráficas automáticamente
    print("\nGenerando gráficas de análisis AIRL automáticamente...")
    import subprocess
    plot_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_airl_reward.py")
    try:
        subprocess.run([sys.executable, plot_script, "--phase", phase], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error al generar gráficas de AIRL: {e}")
    except FileNotFoundError:
        print(f"No se encontró el script de gráficas en {plot_script}")

    # 10. Generar GIF de la evolución
    print("\nGenerando GIF de la evolución del entrenamiento...")
    gif_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "create_airl_gif.py")
    try:
        subprocess.run([sys.executable, gif_script, "--results_dir", RESULTS_DIR, "--phase", phase, "--fps", "3.0"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error al generar GIF de AIRL: {e}")
    except FileNotFoundError:
        print(f"No se encontró el script del GIF en {gif_script}")

    # 11. Extraer métricas finales a TXT
    print("\nExtrayendo métricas finales...")
    csv_path = os.path.join(log_dir, "progress.csv")
    metrics_path = os.path.join(RESULTS_DIR, "training_metrics.txt")
    
    if os.path.exists(csv_path):
        import pandas as pd
        try:
            df = pd.read_csv(csv_path)
            last_row = df.iloc[-1]
            
            with open(metrics_path, "w") as f:
                f.write(f"=== Métricas Finales del Entrenamiento AIRL ({phase.upper()}) ===\n")
                f.write(f"Reward medio post-entrenamiento Train (In-Sample): {mean_reward_train:.2f} +/- {std_reward_train:.2f}\n")
                f.write(f"Reward medio post-entrenamiento Val (Out-Of-Sample): {mean_reward_val:.2f} +/- {std_reward_val:.2f}\n")
                f.write("\n--- Métricas del Discriminador (Nash Equilibrium ideal = 0.5) ---\n")
                if "disc/disc_acc" in last_row: f.write(f"Precisión Global (disc_acc): {last_row['disc/disc_acc']:.3f}\n")
                if "disc/disc_acc_expert" in last_row: f.write(f"Precisión Experto (disc_acc_expert): {last_row['disc/disc_acc_expert']:.3f}\n")
                if "disc/disc_acc_gen" in last_row: f.write(f"Precisión Generador (disc_acc_gen): {last_row['disc/disc_acc_gen']:.3f}\n")
                if "disc/disc_loss" in last_row: f.write(f"Loss Discriminador (disc_loss): {last_row['disc/disc_loss']:.3f}\n")
                
                f.write("\n--- Métricas del Generador (PPO) ---\n")
                if "gen/train/explained_variance" in last_row: f.write(f"Varianza Explicada (explained_variance): {last_row['gen/train/explained_variance']:.3f}\n")
                if "gen/train/approx_kl" in last_row: f.write(f"Approx KL Divergence: {last_row['gen/train/approx_kl']:.5f}\n")
                if "gen/train/entropy_loss" in last_row: f.write(f"Entropy Loss: {last_row['gen/train/entropy_loss']:.3f}\n")
                
            print(f"✓ Métricas extraídas y guardadas en {metrics_path}")
        except Exception as e:
            print(f"No se pudieron extraer las métricas a TXT: {e}")
    else:
        print(f"No se encontró el archivo de logs {csv_path}")

if __name__ == "__main__":
    main()

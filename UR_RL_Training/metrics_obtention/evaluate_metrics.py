import os
import sys
import argparse
import numpy as np
import torch
import scipy.stats
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym

# Asegurarnos de que puede importar el entorno desde src
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../src"))
sys.path.insert(0, SRC_DIR)
from ur5e_rl_env import Ur5eRLEnv
from train_irl_imitation import make_env
from trajectory_dataset import load_expert_trajectories

def compute_wasserstein(expert_states, agent_states):
    """Calcula la distancia Wasserstein en el espacio de estados."""
    # Reducimos dimensiones o promediamos si son arrays muy grandes
    # Tomamos la norma L2 promedio entre las distribuciones como aproximación heurística,
    # o calculamos Wasserstein 1D sobre la norma de los estados.
    exp_norms = np.linalg.norm(expert_states, axis=1)
    ag_norms = np.linalg.norm(agent_states, axis=1)
    return scipy.stats.wasserstein_distance(exp_norms, ag_norms)

def compute_kl_divergence(expert_states, agent_states):
    """Calcula Divergencia KL discreta mediante histogramas de densidades."""
    exp_norms = np.linalg.norm(expert_states, axis=1)
    ag_norms = np.linalg.norm(agent_states, axis=1)
    
    # Construir histogramas
    hist_range = (min(np.min(exp_norms), np.min(ag_norms)), max(np.max(exp_norms), np.max(ag_norms)))
    P, _ = np.histogram(exp_norms, bins=50, range=hist_range, density=True)
    Q, _ = np.histogram(ag_norms, bins=50, range=hist_range, density=True)
    
    # Evitar log(0)
    P = P + 1e-10
    Q = Q + 1e-10
    P /= np.sum(P)
    Q /= np.sum(Q)
    
    return scipy.stats.entropy(P, Q)

MODEL_PATH = os.path.join(SRC_DIR, "environment_definition", "right_ur5e_gripper_2fg7.xml")

class StateLoggingWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.visited_states = []
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.visited_states.append(obs.copy())
        return obs, reward, terminated, truncated, info
        
    def reset(self, **kwargs):
        self.visited_states = []
        return self.env.reset(**kwargs)

def evaluate_agent(model, env, initials_list):
    """Evalúa un modelo sobre cada condición inicial dada en initials_list."""
    episode_rewards = []
    episode_successes = []
    final_distances = []
    all_states = []
    
    for initials in initials_list:
        obs, _ = env.reset(options=initials)
        done = False
        ep_reward = 0.0
        info = {}
        while not done:
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)
                
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
            
        episode_rewards.append(ep_reward)
        dist = info.get('distance', np.nan)
        final_distances.append(dist)
        is_succ = info.get('is_success', dist < 0.08 if not np.isnan(dist) else False)
        episode_successes.append(1.0 if is_succ else 0.0)
        all_states.extend(env.visited_states)
        
    return {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_dist_cm': np.mean(final_distances) * 100.0,
        'std_dist_cm': np.std(final_distances) * 100.0,
        'success_rate': np.mean(episode_successes) * 100.0,
        'states': np.array(all_states)
    }

import json
from trajectory_dataset import load_expert_trajectories, split_trajectories

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True, help="Directorio con los modelos guardados")
    parser.add_argument("--phase", type=str, default="displacing", help="Fase a evaluar")
    args = parser.parse_args()
    
    # 1. Cargar Expertos
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/expert_trajectories_dataset/")
    csv_pattern = os.path.join(base_dir, "**", f"{args.phase}_*.csv")
    trajectories = load_expert_trajectories(csv_pattern)
    
    if not trajectories:
        print(f"Error: No se encontraron trayectorias para {args.phase}")
        return

    # 2. Intentar cargar dataset_split_info.json
    split_file = os.path.join(args.results_dir, f"dataset_split_info_{args.phase}.json")
    if os.path.exists(split_file):
        with open(split_file, "r") as f:
            split_info = json.load(f)
        train_idx = split_info.get("train_indices", [])
        val_idx = split_info.get("val_indices", [])
        train_trajs = [trajectories[i] for i in train_idx if i < len(trajectories)]
        val_trajs = [trajectories[i] for i in val_idx if i < len(trajectories)]
        print(f"Loaded dataset split from {split_file}: {len(train_trajs)} Train, {len(val_trajs)} Val")
    else:
        print(f"Split info no encontrado en {split_file}. Usando split por defecto (0.8, seed=42)...")
        train_trajs, val_trajs, train_idx, val_idx = split_trajectories(trajectories, train_ratio=0.8, seed=42)

    def extract_states_and_initials(traj_list):
        initials = []
        states = []
        for traj in traj_list:
            if isinstance(traj, dict):
                obs_0 = traj["obs"][0]
                states.extend(traj["obs"])
            else:
                obs_0 = traj.obs[0]
                states.extend(traj.obs)
            initials.append({
                "initial_qpos": obs_0[:6],
                "initial_tcp": obs_0[6:9],
                "target_tcp": obs_0[9:12]
            })
        return initials, np.array(states)

    train_initials, train_expert_states = extract_states_and_initials(train_trajs)
    val_initials, val_expert_states = extract_states_and_initials(val_trajs if val_trajs else train_trajs)
    
    # Crear entorno de evaluación con logging de estados
    def make_eval_env():
        env_base = Ur5eRLEnv(model_path=MODEL_PATH, action_mode="velocity", dt=0.01, terminate_on_collision=False)
        return StateLoggingWrapper(env_base)
        
    eval_env = make_eval_env()
    
    # Cargar Políticas
    airl_path = os.path.join(args.results_dir, f"AIRL_{args.phase}_velocity_policy.zip")
    bc_path = os.path.join(args.results_dir, f"BC_{args.phase}_velocity_policy.zip")
    ppo_path = os.path.join(args.results_dir, f"PPO_{args.phase}_velocity_agent.zip")
    best_ppo_path = os.path.join(args.results_dir, f"best_{args.phase}", "best_model.zip")
    
    policies = {
        "Random": None
    }
    if os.path.exists(airl_path):
        policies["AIRL (Paso 1)"] = PPO.load(airl_path)
    if os.path.exists(bc_path):
        policies["BC"] = PPO.load(bc_path)
    if os.path.exists(ppo_path):
        policies["PPO Agent"] = PPO.load(ppo_path)
    elif os.path.exists(best_ppo_path):
        policies["PPO (Best Model)"] = PPO.load(best_ppo_path)
        
    results = []
    
    for name, model in policies.items():
        print(f"Evaluando {name} (Train / In-Sample)...")
        metrics_train = evaluate_agent(model, eval_env, train_initials)
        kl_train = compute_kl_divergence(train_expert_states, metrics_train['states'])
        wass_train = compute_wasserstein(train_expert_states, metrics_train['states'])
        
        results.append({
            "Policy": f"{name} (Train)",
            "Return Mean": metrics_train["mean_reward"],
            "Final Dist (cm)": f"{metrics_train['mean_dist_cm']:.2f} ± {metrics_train['std_dist_cm']:.2f}",
            "Success Rate (%)": metrics_train["success_rate"],
            "KL Divergence": kl_train,
            "Wasserstein": wass_train
        })

        if val_trajs:
            print(f"Evaluando {name} (Val / Out-Of-Sample)...")
            metrics_val = evaluate_agent(model, eval_env, val_initials)
            kl_val = compute_kl_divergence(val_expert_states, metrics_val['states'])
            wass_val = compute_wasserstein(val_expert_states, metrics_val['states'])
            
            results.append({
                "Policy": f"{name} (Val)",
                "Return Mean": metrics_val["mean_reward"],
                "Final Dist (cm)": f"{metrics_val['mean_dist_cm']:.2f} ± {metrics_val['std_dist_cm']:.2f}",
                "Success Rate (%)": metrics_val["success_rate"],
                "KL Divergence": kl_val,
                "Wasserstein": wass_val
            })
        
    # Imprimir Tabla Formateada
    print("\n" + "="*95)
    print("EXPERIMENTAL RESULTS TABLE (TRAIN vs VALIDATION / OUT-OF-SAMPLE)")
    print("="*95)
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    print("="*95)
    
    # Save to CSV
    out_csv = os.path.join(args.results_dir, "policy_performance_table_split.csv")
    df.to_csv(out_csv, index=False)
    print(f"Guardado en {out_csv}")

if __name__ == "__main__":
    main()

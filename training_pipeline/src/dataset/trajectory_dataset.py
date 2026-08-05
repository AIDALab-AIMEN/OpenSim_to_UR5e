#!/usr/bin/env python3
"""
trajectory_dataset.py
=====================
Loads joint and Cartesian expert trajectory datasets from CSV/TXT files
and constructs imitation-compatible Trajectory objects.
"""

import csv
import numpy as np
import glob
import os

try:
    from imitation.data.types import Trajectory
except ImportError:
    print("Warning: 'imitation' package not installed. Trajectory objects won't be created.")
    Trajectory = None

def load_expert_trajectories(csv_pattern: str):
    """
    Loads expert trajectories from joint space CSV files and Cartesian endpoint TXT files.
    Returns a list of Trajectory objects for state-only/velocity-control imitation learning.
    """
    csv_files = sorted(glob.glob(csv_pattern, recursive=True))
    
    if len(csv_files) == 0:
        print(f"Warning: No CSV files found matching pattern: {csv_pattern}")
        return []
        
    trajectories = []
    
    for orig_file in csv_files:
        file_path = os.path.abspath(orig_file)
        file_dir = os.path.dirname(file_path)
        file_name = os.path.basename(file_path)
        
        task_type = None
        if file_name.startswith("displacing"):
            task_type = "displacing"
        elif file_name.startswith("placing"):
            task_type = "placing"
        elif file_name.startswith("picking"):
            task_type = "picking"
        
        if not task_type:
            continue
            
        txt_init = os.path.join(file_dir, f"tcp_initial_cartesian_{task_type}.txt")
        txt_final = os.path.join(file_dir, f"tcp_objective_cartesian_{task_type}.txt")
        
        if not os.path.exists(txt_init) or not os.path.exists(txt_final):
            print(f"Warning: Missing endpoint TXT files for {file_name}")
            continue
            
        try:
            with open(txt_init, 'r') as f:
                parts = f.read().strip().split(',')
                init_tcp = [float(p) for p in parts]
            with open(txt_final, 'r') as f:
                parts = f.read().strip().split(',')
                final_tcp = [float(p) for p in parts]
        except Exception as e:
            print(f"Error reading TXT files for {file_name}: {e}")
            continue
            
        with open(file_path, 'r') as f_csv:
            reader = csv.DictReader(f_csv)
            rows = list(reader)
            
            n_steps = len(rows)
            if n_steps < 2:
                continue
                
            obs_list = []
            acts_list = []
            
            for i in range(n_steps):
                row = rows[i]
                obs = np.array([
                    float(row['q0']), float(row['q1']), float(row['q2']),
                    float(row['q3']), float(row['q4']), float(row['q5']),
                    init_tcp[0], init_tcp[1], init_tcp[2],
                    final_tcp[0], final_tcp[1], final_tcp[2]
                ], dtype=np.float32)
                
                obs_list.append(obs)
                
            for i in range(n_steps - 1):
                act = (obs_list[i+1][:6] - obs_list[i][:6]) / 0.01
                acts_list.append(act)
                    
            if Trajectory is not None:
                traj = Trajectory(
                    obs=np.array(obs_list, dtype=np.float32),
                    acts=np.array(acts_list, dtype=np.float32),
                    infos=None,
                    terminal=True
                )
                trajectories.append(traj)
            else:
                trajectories.append({
                    "obs": np.array(obs_list, dtype=np.float32),
                    "acts": np.array(acts_list, dtype=np.float32)
                })
                
    return trajectories

def split_trajectories(trajectories, train_ratio: float = 0.8, seed: int = 42):
    """
    Splits trajectories into train and validation subsets reproducibly.
    Returns (train_trajectories, val_trajectories, train_indices, val_indices).
    """
    n_trajs = len(trajectories)
    if n_trajs == 0:
        return [], [], [], []
        
    rng = np.random.default_rng(seed)
    shuffled_indices = np.arange(n_trajs)
    rng.shuffle(shuffled_indices)
    
    n_train = int(np.round(n_trajs * train_ratio))
    n_train = max(1, min(n_train, n_trajs - 1)) if n_trajs > 1 else n_trajs
    
    train_indices = shuffled_indices[:n_train].tolist()
    val_indices = shuffled_indices[n_train:].tolist()
    
    train_trajectories = [trajectories[i] for i in train_indices]
    val_trajectories = [trajectories[i] for i in val_indices]
    
    return train_trajectories, val_trajectories, train_indices, val_indices

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../data/expert_trajectories_dataset"))
    csv_pattern = os.path.join(base_dir, "**", "*.csv")
    
    trajs = load_expert_trajectories(csv_pattern)
    print(f"Loaded {len(trajs)} trajectories from pattern: {csv_pattern}")
    if len(trajs) > 0:
        if Trajectory is not None:
            print(f"Obs shape: {trajs[0].obs.shape}")
            print(f"Acts shape: {trajs[0].acts.shape}")
        else:
            print(f"Obs shape: {trajs[0]['obs'].shape}")
            print(f"Acts shape: {trajs[0]['acts'].shape}")


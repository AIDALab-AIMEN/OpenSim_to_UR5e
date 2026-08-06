#!/usr/bin/env python3
"""
hybrid_reward_wrapper.py
========================
Gymnasium wrapper that combines hand-crafted environment reward components
with an AIRL/GAIL pre-trained inverse reinforcement learning reward network.
"""

import json
import os
import numpy as np
import gymnasium as gym
import torch

class HybridRewardWrapper(gym.Wrapper):
    """
    Combines analytical task reward with pre-trained AIRL reward network predictions.
    
    IRL Normalization:
        r_irl_norm = exp(-c_irl / irl_range * 5.0)
    """
    def __init__(self, env, reward_net, w_irl=1.0, irl_stats_path=None):
        super().__init__(env)
        self.reward_net = reward_net
        self.w_irl = w_irl

        if irl_stats_path and os.path.exists(irl_stats_path):
            with open(irl_stats_path, 'r') as f:
                stats = json.load(f)
            self.irl_min = float(stats['irl_min'])
            self.irl_max = float(stats['irl_max'])
            self.irl_range = (self.irl_max - self.irl_min) + 1e-8
            print(f"  [HybridRewardWrapper] Loaded IRL normalization stats: "
                  f"min={self.irl_min:.4f}  max={self.irl_max:.4f}")
        else:
            self.irl_min = -1.0
            self.irl_max = 0.0
            self.irl_range = 1.0
            if irl_stats_path:
                print(f"  [HybridRewardWrapper] WARNING: {irl_stats_path} not found. "
                      f"Using default normalization parameters.")

        self._prev_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_obs = obs.copy()
        return obs, info

    def step(self, action):
        obs, base_reward, terminated, truncated, info = self.env.step(action)

        prev_obs = self._prev_obs if self._prev_obs is not None else obs
        self._prev_obs = obs.copy()

        with torch.no_grad():
            device = next(self.reward_net.parameters()).device
            obs_th = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            prev_obs_th = torch.as_tensor(prev_obs, dtype=torch.float32, device=device).unsqueeze(0)
            act_th = torch.zeros((1, action.shape[0] if hasattr(action, 'shape') else 6),
                                  dtype=torch.float32, device=device)
            done_th = torch.zeros(1, dtype=torch.bool, device=device)

            r_raw = self.reward_net(prev_obs_th, act_th, obs_th, done_th).item()

        c_irl = max(0.0, float(self.irl_max - r_raw))
        r_irl_norm = float(np.exp(-c_irl / self.irl_range * 5.0))

        total_reward = base_reward + (self.w_irl * r_irl_norm)

        info["r_base"] = base_reward
        info["c_irl"] = c_irl
        info["r_irl_raw"] = r_raw
        info["r_irl_norm"] = r_irl_norm
        info["r_total"] = total_reward

        return obs, total_reward, terminated, truncated, info

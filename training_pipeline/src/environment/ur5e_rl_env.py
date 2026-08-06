#!/usr/bin/env python3
"""
ur5e_rl_env.py
==============
Gymnasium environment for UR5e robot arm RL/IRL policy training.
Supports absolute position and joint-delta velocity control modes.
"""

import math
import sys
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import List, Optional, Sequence
import mujoco

# Proximity reward hyperparameters
PROX_SIGMA = 0.02   # 2 cm standard deviation
PROX_D_MAX = 0.10   # 10 cm maximum distance threshold

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from mujoco_environment_handler import MujocoEnvironmentHandler

class Ur5eRLEnv(gym.Env):
    """
    Gymnasium environment for UR5e robot to train RL/IRL agents.
    Action space can be 'position' (absolute joint angles) or 'velocity' (joint deltas).
    """
    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(self,
                 model_path: str,
                 action_mode: str = "velocity", # "position" or "velocity"
                 dt: float = 0.01,
                 max_episode_steps: int = 500,
                 render: bool = False,
                 reward_weights: Optional[Sequence[float]] = None,
                 terminate_on_collision: bool = True):
        super().__init__()
        
        self.action_mode = action_mode
        self.dt = dt
        self.max_episode_steps = max_episode_steps
        self.terminate_on_collision = terminate_on_collision
        self.current_step = 0
        self.reward_weights = reward_weights # [w_tcp, w_smooth, w_joints] (optional)
        
        # Initialize MuJoCo wrapper class
        self.mj = MujocoEnvironmentHandler(model_path, dt=self.dt)
        self.model = self.mj.get_model()
        self.data = self.mj.get_data()
        
        if render:
            self.mj.viewer = None
            try:
                from mujoco import viewer
                self.mj.viewer = viewer.launch_passive(self.model, self.data)
            except Exception as e:
                print(f"Could not launch viewer: {e}")
                
        self._render = render

        self.control_joints = self.mj.joint_names_real
        
        # Map joints to qpos and ctrl indices
        self.joint_info = []
        for cname in self.control_joints:
            jid = self.mj.model.joint(cname).id
            qadr = self.mj.model.jnt_qposadr[jid]
            self.joint_info.append((jid, qadr))

        self.num_joints = len(self.control_joints)
        
        if self.action_mode == "position":
            low = np.full(self.num_joints, -2*math.pi, dtype=np.float32)
            high = np.full(self.num_joints, 2*math.pi, dtype=np.float32)
            self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        elif self.action_mode == "velocity":
            max_vel = 20.0 
            low = np.full(self.num_joints, -max_vel, dtype=np.float32)
            high = np.full(self.num_joints, max_vel, dtype=np.float32)
            self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        else:
            raise ValueError("action_mode must be 'position' or 'velocity'")

        self.body_names = [
            'shoulder_link', 'forearm_link', 'wrist_1_link', 
            'wrist_2_link', 'wrist_3_link', 'gripper_base_link'
        ]
        
        self.body_ids = []
        for b in self.body_names:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b)
            self.body_ids.append(bid)
            
        self.tcp_offset_z = 0.1386
        
        obs_dim = 6 + 3 + 3
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        self.target_tcp = np.zeros(3, dtype=np.float32)
        self.prev_tcp_pos = None
        self.initial_tcp_pos = np.zeros(3, dtype=np.float32)
        
        self._joint_history: list = []
        self.prev_tcp_dist: float = 0.0
        
        self.COLLISION_PENALTY = -50.0
        self.SUCCESS_THRESHOLD = 0.08

    def _get_obs(self):
        obs = []
        obs.extend(self.mj.get_arm_joint_positions())
        obs.extend(self.initial_tcp_pos)
        obs.extend(self.target_tcp)
        return np.array(obs, dtype=np.float32)
        
    def _get_tcp_pos(self):
        tool0_id = self.body_ids[-1]
        tool0_pos = self.data.xpos[tool0_id]
        tool0_xmat = self.data.xmat[tool0_id].reshape(3, 3)
        local_y = tool0_xmat[:, 1]
        
        tcp_pos = tool0_pos + local_y * self.tcp_offset_z
        return tcp_pos.astype(np.float32)

    def set_target_tcp(self, target_tcp: np.ndarray):
        """Sets the target TCP goal position for the environment."""
        self.target_tcp = np.array(target_tcp, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        
        if options and "initial_qpos" in options:
            initial_qpos = options["initial_qpos"]
            for i, (jid, qadr) in enumerate(self.joint_info):
                self.data.qpos[qadr] = initial_qpos[i]
                
        if options and "target_tcp" in options:
            self.set_target_tcp(options["target_tcp"])
            
        mujoco.mj_forward(self.model, self.data)
        
        self.current_step = 0
        self.mj.sim_time = 0.0
        self.prev_tcp_pos = self._get_tcp_pos()
        
        if options and "initial_tcp" in options:
            self.initial_tcp_pos = np.array(options["initial_tcp"], dtype=np.float32)
        else:
            self.initial_tcp_pos = self.prev_tcp_pos.copy()
        
        self.prev_tcp_dist = float(np.linalg.norm(self.prev_tcp_pos - self.target_tcp))
        self._joint_history = [self.mj.get_arm_joint_positions().copy()]
        
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        ctrl_dict = {}
        actuator_names = ['shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3']
        
        if self.action_mode == "position":
            for i, aname in enumerate(actuator_names):
                ctrl_dict[aname] = action[i]
        elif self.action_mode == "velocity":
            current_qpos = self.mj.get_arm_joint_positions()
            new_qpos = current_qpos + action * self.dt
            for i, aname in enumerate(actuator_names):
                ctrl_dict[aname] = new_qpos[i]
                
        self.mj.set_ctrl_dict(ctrl_dict)
        self.mj.step_for(self.dt)
        self.current_step += 1
        
        obs = self._get_obs()
        current_tcp = self._get_tcp_pos()
        target_tcp = self.target_tcp
        
        current_dist = float(np.linalg.norm(current_tcp - target_tcp))
        distance = current_dist
        
        initial_dist = float(np.linalg.norm(self.initial_tcp_pos - target_tcp)) + 1e-6
        r_progress = (self.prev_tcp_dist - current_dist) / initial_dist
        if current_dist < PROX_D_MAX:
            r_prox = float(np.exp(-current_dist**2 / (2 * PROX_SIGMA**2)))
        else:
            r_prox = 0.0
        r_obj = r_progress + r_prox
        self.prev_tcp_dist = current_dist
        
        current_qpos = self.mj.get_arm_joint_positions()
        self._joint_history.append(current_qpos.copy())
        if len(self._joint_history) > 5:
            self._joint_history.pop(0)
        
        c_smooth = 0.0
        if len(self._joint_history) >= 5:
            h = self._joint_history
            jerk_vec = (h[4] - 2*h[3] + 2*h[1] - h[0]) / (2.0 * self.dt**3)
            c_smooth = float(np.linalg.norm(jerk_vec))
        
        c_pred = 0.0
        if self.initial_tcp_pos is not None:
            line_vec = target_tcp - self.initial_tcp_pos
            line_len = np.linalg.norm(line_vec)
            if line_len > 1e-5:
                cross_prod = np.cross(current_tcp - self.initial_tcp_pos, line_vec)
                c_pred = np.linalg.norm(cross_prod) / line_len
        
        self.prev_tcp_pos = current_tcp.copy()
        
        r_smooth = float(np.exp(-c_smooth / 1000.0))
        r_pred = float(np.exp(-(c_pred / initial_dist) * 5.0))
        
        r_collision = 0.0
        collision_detected = False
        if self.data.ncon > 0:
            r_collision = self.COLLISION_PENALTY
            collision_detected = True

        is_success = distance < self.SUCCESS_THRESHOLD

        if self.reward_weights is not None and len(self.reward_weights) >= 3:
            w_obj, w_smooth, w_pred = self.reward_weights[0], self.reward_weights[1], self.reward_weights[2]
            reward = (w_obj * r_obj) + (w_smooth * r_smooth) + (w_pred * r_pred) + r_collision
        else:
            reward = r_obj + (0.1 * r_smooth) + (0.05 * r_pred) + r_collision

        if self.terminate_on_collision:
            terminated = is_success or collision_detected
        else:
            terminated = is_success
            
        truncated = self.current_step >= self.max_episode_steps

        info = {
            "distance": distance,
            "is_success": is_success,
            "collision": collision_detected,
            "c_smooth": c_smooth,
            "c_pred": c_pred,
            "r_obj": r_obj,
            "r_smooth": r_smooth,
            "r_pred": r_pred,
            "r_collision": r_collision,
            "target_tcp": target_tcp.tolist(),
            "current_tcp": current_tcp.tolist(),
            "current_joints": current_qpos.tolist()
        }

        return obs, reward, terminated, truncated, info

    def close(self):
        if self.mj.viewer is not None:
            self.mj.viewer.close()
            self.mj.viewer = None

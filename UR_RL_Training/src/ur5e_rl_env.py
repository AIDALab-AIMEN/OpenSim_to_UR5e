import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import List, Optional, Sequence
import sys
import os
import mujoco

# Bonus de proximidad (misma configuración que train_ga_reward.py)
PROX_SIGMA = 0.02   # 2 cm
PROX_D_MAX = 0.10   # 10 cm

# Aseguramos que puede importar ClassMujoco
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from Class_Mujoco import ClassMujoco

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
        
        # Initialize Mujoco wrapped class
        self.mj = ClassMujoco(model_path, dt=self.dt)
        self.model = self.mj.get_model()
        self.data = self.mj.get_data()
        
        if render:
            self.mj.viewer = None # Let's not auto-launch passive unless requested
            try:
                from mujoco import viewer
                self.mj.viewer = viewer.launch_passive(self.model, self.data)
            except Exception as e:
                print(f"Could not launch viewer: {e}")
                
        self._render = render

        self.control_joints = self.mj.joint_names_real # ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
        
        # Map joints to qpos and ctrl indices
        self.joint_info = []
        for cname in self.control_joints:
            jid = self.mj.model.joint(cname).id
            qadr = self.mj.model.jnt_qposadr[jid]
            self.joint_info.append((jid, qadr))

        # Setup action space
        self.num_joints = len(self.control_joints)
        
        if self.action_mode == "position":
            # Action space bounds for UR5e joints (approximate standard bounds)
            # Typically [-2pi, 2pi], let's use [-pi, pi] for simplicity or check model
            low = np.full(self.num_joints, -2*math.pi, dtype=np.float32)
            high = np.full(self.num_joints, 2*math.pi, dtype=np.float32)
            self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        elif self.action_mode == "velocity":
            # Action space bounds for joint deltas (velocities)
            # Aumentado a 20.0 porque el dataset experto (enseñanza cinestésica)
            # tiene picos de hasta 12.0 rad/s. Si limitamos a 1.0, las articulaciones
            # se desincronizan y el robot choca consigo mismo.
            max_vel = 20.0 
            low = np.full(self.num_joints, -max_vel, dtype=np.float32)
            high = np.full(self.num_joints, max_vel, dtype=np.float32)
            self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        else:
            raise ValueError("action_mode must be 'position' or 'velocity'")

        # Observation space: 6 links (x,y,z) + tool0 (x,y,z) + target (x,y,z) = 24 dims
        # To strictly match the CSV: hombro, codo, muñeca1, muñeca2, muñeca3, tool0, target
        # That's 7 points * 3 = 21 dims.
        self.body_names = [
            'shoulder_link', 'forearm_link', 'wrist_1_link', 
            'wrist_2_link', 'wrist_3_link', 'gripper_base_link' # gripper_base_link represents tool0
        ]
        
        self.body_ids = []
        for b in self.body_names:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b)
            self.body_ids.append(bid)
            
        self.tcp_offset_z = 0.1386 # 138.6mm offset for the gripper TCP
        
        obs_dim = 6 + 3 + 3 # 6 joints + 3 init_tcp + 3 target_tcp = 12
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        self.target_tcp = np.zeros(3, dtype=np.float32)
        self.prev_tcp_pos = None
        self.initial_tcp_pos = np.zeros(3, dtype=np.float32)
        
        # Historial para Jerk (3ª derivada exacta, diferencias centrales) en ESPACIO ARTICULAR
        self._joint_history: list = []   # lista de hasta 4 arrays (6,)
        self.prev_tcp_dist: float = 0.0  # distancia al objetivo en el paso previo
        
        # Penalización por CUALQUIER COLISIÓN.
        self.COLLISION_PENALTY = -50.0

        # Umbral de éxito: 8 cm  (el robot llegaba al 87% antes de rozar la mesa en v5)
        self.SUCCESS_THRESHOLD = 0.08

    # =====================================================================
    # [FUTURO] MÉTRICA DE LEGIBILIDAD DE DRAGAN (COMENTADA PARA SU USO LUEGO)
    # =====================================================================
    # def calculate_legibility(self, current_tcp, target_A, target_B):
    #     \"\"\"
    #     Calcula la probabilidad (legibilidad) de que la trayectoria actual
    #     se dirija al objetivo A en lugar del objetivo B.
    #     Basado en Dragan et al. 2013: Legibility and Predictability of Robot Motion.
    #     \"\"\"
    #     # 1. Costo real invertido hasta ahora (ej. longitud de la trayectoria recorrida)
    #     # cost_so_far = self.path_length
    #     
    #     # 2. Costo óptimo restante hacia A y B (línea recta)
    #     # cost_to_A = np.linalg.norm(current_tcp - target_A)
    #     # cost_to_B = np.linalg.norm(current_tcp - target_B)
    #     
    #     # 3. Costo óptimo total (Start -> A y Start -> B)
    #     # opt_cost_A = np.linalg.norm(self.initial_tcp_pos - target_A)
    #     # opt_cost_B = np.linalg.norm(self.initial_tcp_pos - target_B)
    #     
    #     # La fórmula de probabilidad requiere un factor de temperatura/escala lambda
    #     # lambda_factor = 1.0
    #     # score_A = np.exp(-lambda_factor * (cost_so_far + cost_to_A - opt_cost_A))
    #     # score_B = np.exp(-lambda_factor * (cost_so_far + cost_to_B - opt_cost_B))
    #     
    #     # legibility_A = score_A / (score_A + score_B + 1e-8)
    #     # return legibility_A

    def _get_obs(self):
        obs = []
        # Joints: 6 dimensions
        obs.extend(self.mj.get_arm_joint_positions())
        # Initial TCP: 3 dimensions
        obs.extend(self.initial_tcp_pos)
        # Target TCP: 3 dimensions
        obs.extend(self.target_tcp)
        return np.array(obs, dtype=np.float32)
        
    def _get_tcp_pos(self):
        # We assume tool0 is the last body in self.body_ids (gripper_base_link)
        tool0_id = self.body_ids[-1]
        tool0_pos = self.data.xpos[tool0_id]
        
        # We need the rotation matrix of tool0 to apply the offset locally
        tool0_xmat = self.data.xmat[tool0_id].reshape(3, 3)
        
        # In ROS URDF, the TCP offset (138.6mm) is along the Z-axis of tool0.
        # However, in this MuJoCo XML configuration, the gripper is mounted 
        # such that the outward normal of the flange is the local Y-axis.
        # Therefore, we use the second column (index 1) of the rotation matrix.
        local_y = tool0_xmat[:, 1]
        
        tcp_pos = tool0_pos + local_y * self.tcp_offset_z
        return tcp_pos.astype(np.float32)

    def set_target_tcp(self, target_tcp: np.ndarray):
        """Sets the current goal for the agent."""
        self.target_tcp = np.array(target_tcp, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        import mujoco
        mujoco.mj_resetData(self.model, self.data)
        
        # Optional: set initial state from options if provided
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
        
        # El objetivo es el TCP calculado por el entorno (pasado externamente)
        # La distancia inicial es la referencia para normalizar R_obj
        self.prev_tcp_dist = float(np.linalg.norm(self.prev_tcp_pos - self.target_tcp))
        
        # Reiniciar historial de jerk articular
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
            # New position = current_position + velocity * dt
            new_qpos = current_qpos + action * self.dt
            for i, aname in enumerate(actuator_names):
                ctrl_dict[aname] = new_qpos[i]
                
        # Send commands to Mujoco
        self.mj.set_ctrl_dict(ctrl_dict)
        
        # Advance simulation
        self.mj.step_for(self.dt)
        self.current_step += 1
        
        obs = self._get_obs()
        
        current_tcp = self._get_tcp_pos()
        target_tcp  = self.target_tcp
        
        # Distancia actual al objetivo
        current_dist = float(np.linalg.norm(current_tcp - target_tcp))
        distance = current_dist  # para info/logging
        
        # 1. R_objetivo: progreso + bonus de proximidad gaussiana
        initial_dist = float(np.linalg.norm(self.initial_tcp_pos - target_tcp)) + 1e-6
        r_progress = (self.prev_tcp_dist - current_dist) / initial_dist
        if current_dist < PROX_D_MAX:
            r_prox = float(np.exp(-current_dist**2 / (2 * PROX_SIGMA**2)))
        else:
            r_prox = 0.0
        r_obj = r_progress + r_prox
        self.prev_tcp_dist = current_dist
        
        # 2. Coste de Suavidad (C_smooth): Magnitud del Jerk en ESPACIO ARTICULAR
        #    j[t] = (q[t+2] - 2q[t+1] + 2q[t-1] - q[t-2]) / (2 * dt^3)
        current_qpos = self.mj.get_arm_joint_positions()
        self._joint_history.append(current_qpos.copy())
        if len(self._joint_history) > 5:
            self._joint_history.pop(0)
        
        c_smooth = 0.0
        if len(self._joint_history) >= 5:
            h = self._joint_history  # [t-4, t-3, t-2, t-1, t]
            jerk_vec = (h[4] - 2*h[3] + 2*h[1] - h[0]) / (2.0 * self.dt**3)
            c_smooth = float(np.linalg.norm(jerk_vec))
        
        # 3. Coste de Predictibilidad (C_pred): Cross-Track Error normalizado [m]
        #    CTE = ||( P - A ) × ( B - A )|| / ||B - A||
        #    División por line_len da la distancia perpendicular real en metros,
        #    independiente de la longitud total del movimiento.
        c_pred = 0.0
        if self.initial_tcp_pos is not None:
            line_vec = target_tcp - self.initial_tcp_pos
            line_len = np.linalg.norm(line_vec)
            if line_len > 1e-5:
                cross_prod = np.cross(current_tcp - self.initial_tcp_pos, line_vec)
                c_pred = np.linalg.norm(cross_prod) / line_len  # CTE verdadero [m]
        
        self.prev_tcp_pos = current_tcp.copy()
        
        # 4. Homogeneización de recompensas a bonificaciones exponenciales en (0, 1]
        r_smooth = float(np.exp(-c_smooth / 1000.0))
        r_pred   = float(np.exp(-(c_pred / initial_dist) * 5.0))
        
        # 5. Penalización por CUALQUIER COLISIÓN (brazo o gripper contra cualquier objeto/mesa).
        r_collision = 0.0
        collision_detected = False
        if self.data.ncon > 0:
            r_collision = self.COLLISION_PENALTY
            collision_detected = True

        # =====================================================================
        # CÁLCULO DE LA RECOMPENSA FINAL
        # =====================================================================
        is_success = distance < self.SUCCESS_THRESHOLD

        if self.reward_weights is not None and len(self.reward_weights) >= 3:
            w_obj, w_smooth, w_pred = self.reward_weights[0], self.reward_weights[1], self.reward_weights[2]

            reward = (w_obj * r_obj) + (w_smooth * r_smooth) + (w_pred * r_pred) + r_collision
        else:
            reward = r_obj + (0.1 * r_smooth) + (0.05 * r_pred) + r_collision

        # El episodio termina si el robot llega al objetivo (SUCCESS)        # Termination conditions
        if self.terminate_on_collision:
            terminated = is_success or collision_detected
        else:
            terminated = is_success
            
        truncated  = self.current_step >= self.max_episode_steps

        info = {
            "distance":    distance,
            "is_success":  is_success,
            "collision":   collision_detected,
            "c_smooth":    c_smooth,
            "c_pred":      c_pred,
            "r_obj":       r_obj,
            "r_smooth":    r_smooth,
            "r_pred":      r_pred,
            "r_collision": r_collision,
            "target_tcp":  target_tcp.tolist(),
            "current_tcp": current_tcp.tolist(),
            "current_joints": current_qpos.tolist()
        }

        return obs, reward, terminated, truncated, info


    def close(self):
        if self.mj.viewer is not None:
            self.mj.viewer.close()
            self.mj.viewer = None

#!/usr/bin/env python3
"""
mujoco_environment_handler.py
=============================
Provides the MujocoEnvironmentHandler class for managing MuJoCo simulation states,
actuator control, force accumulation, and spline trajectory execution.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import mujoco

class MujocoEnvironmentHandler:
    """
    Handles MuJoCo model creation, physics stepping, collision checks,
    actuator control, and contact force estimation.
    """

    def __init__(self, xml_path, dt):
        self.OBJECT_GEOMS = [
            "ball_6"
        ]
        self.GRIPPER_GEOMS = [
            "left_tip_col",
            "right_tip_col",
            "middle_tip_col"
        ]
        self.FILTER_BY_GRIPPER = True

        self.create_mujoco_model(xml_path)
        self.do_mujoco_checks()

        self.sim_time = 0.0
        self.dt = dt
        self.freq = 1.0 / self.dt
        self.max_vel = 0.2

        self.recording_started = False
        self.mujoco_traj = []
        self.mujoco_traj_changed = []
        self.changed_goal = False

        self.joint_names_real = [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
        ]

    def do_mujoco_checks(self):
        """Initializes viewer options and checks actuator mapping."""
        self.viewer = None
        self.do_mujoco_actuator_checks()

        # Buffers for contact force logging and simulation time tracking
        self.sim_time = 0.0
        self.force_times = []
        self.force_normal = []
        self.force_resultant = []

    def do_mujoco_actuator_checks(self):
        """Maps geometry IDs and actuator control indices."""
        self.object_geom_ids = self._names_to_geom_ids(self.OBJECT_GEOMS, label="OBJECT")
        self.gripper_geom_ids = self._names_to_geom_ids(self.GRIPPER_GEOMS, label="GRIPPER") if self.FILTER_BY_GRIPPER else set()
        if not self.object_geom_ids:
            print("[ForceLog] No OBJECT geometries found; contact forces will not be logged.")

        self.actuator_ids = []
        self.gripper_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_motor")
        self.actuator_ids.append(int(self.gripper_aid))

        if not self.actuator_ids:
            raise RuntimeError("[MuJoCo] No valid actuators (gripper) mapped. Check names in XML definition.")

        print(f"[CHECK] nu={self.model.nu}, len(ctrl)={len(self.data.ctrl)}, actuator_ids(gripper)={self.actuator_ids}")

    def create_mujoco_model(self, xml_path):
        """Creates MuJoCo model, data buffers, and end-effector ID."""
        print(f"Loading MuJoCo XML from: {xml_path}")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wrist_3_link")

        return self.model, self.data, self.ee_id

    def get_model(self):
        return self.model

    def get_data(self):
        return self.data

    def get_ee_id(self):
        return self.ee_id

    def set_mujoco_gripper(self, value):
        """Controls gripper actuator position/force value."""
        val = float(value)
        self.data.ctrl[self.gripper_aid] = val
        print(f"[MuJoCo GRIPPER] → ctrl = {val:.3f}")

    def get_mujoco_traj(self):
        return self.mujoco_traj

    def get_mujoco_traj_changed(self):
        return self.mujoco_traj_changed

    def set_ctrl_dict(self, actuators_ctrl: dict):
        """Applies control values for specified joint actuators."""
        if not actuators_ctrl:
            return
        for aname, val in actuators_ctrl.items():
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(aname))
            if aid == -1:
                print(f"[MuJoCo] Actuator '{aname}' not found.")
                continue
            self.data.ctrl[int(aid)] = float(val)

    def zero_all_ctrl(self):
        """Zeros control buffer to stabilize robot arm."""
        if self.model.nu > 0:
            self.data.ctrl[:] = 0.0

    def get_arm_joint_positions(self):
        """Returns joint positions of arm joints in order."""
        q = self.data.qpos
        vals = []
        for jname in self.joint_names_real:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid == -1:
                print(f"[MuJoCo] Joint '{jname}' not found.")
                vals.append(np.nan)
                continue
            adr = self.model.jnt_qposadr[jid]
            vals.append(float(q[adr]))
        return np.array(vals, dtype=float)

    def _names_to_geom_ids(self, names, label=""):
        """Helper to map string geom names to internal integer IDs."""
        ids = set()
        if not names:
            return ids
        for n in names:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, str(n))
            if gid == -1:
                print(f"[ForceLog] Geom '{n}' ({label}) not found.")
                continue
            ids.add(int(gid))
        if ids:
            print(f"[ForceLog] {label}: mapped IDs = {sorted(list(ids))}")
        return ids

    def _accumulate_contact_forces(self):
        """Accumulates normal and resultant forces exerted on the OBJECT during step."""
        if not self.object_geom_ids:
            return
        Fn_sum = 0.0
        Fres_sum = 0.0
        cf = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            if not ((con.geom1 in self.object_geom_ids) or (con.geom2 in self.object_geom_ids)):
                continue
            if self.FILTER_BY_GRIPPER and self.gripper_geom_ids:
                other = con.geom2 if (con.geom1 in self.object_geom_ids) else con.geom1
                if other not in self.gripper_geom_ids:
                    continue
            mujoco.mj_contactForce(self.model, self.data, i, cf)
            Fn = max(cf[0], 0.0)
            Ft1, Ft2 = cf[1], cf[2]
            Fres = float(np.sqrt(Fn*Fn + Ft1*Ft1 + Ft2*Ft2))
            Fn_sum += Fn
            Fres_sum += Fres

        self.force_times.append(self.sim_time)
        self.force_normal.append(Fn_sum)
        self.force_resultant.append(Fres_sum)

    def step_for(self, seconds: float):
        """Advances simulation deterministically for specified duration in seconds."""
        n_steps = max(1, int(round(float(seconds) / self.model.opt.timestep)))
        
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            self._accumulate_contact_forces()
            
        self.sim_time += float(seconds)

        if self.viewer is not None:
            self.viewer.sync()

    def step_for_slow(self, seconds: float):
        """Advances simulation for specified duration with sleep delay for smooth visualization."""
        n_steps = max(1, int(round(float(seconds) / self.model.opt.timestep)))
        
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            self._accumulate_contact_forces()
            
        self.sim_time += float(seconds)

        if self.viewer is not None:
            self.viewer.sync()

        time.sleep(0.01)

    def wait_indef(self):
        """Indefinite loop advancing simulation step-by-step."""
        while time.time() < np.inf:
            mujoco.mj_step(self.model, self.data)
            self.sim_time += self.dt

            if self.viewer is not None:
                self.viewer.sync()

            time.sleep(0.01)

    def publish_spline_to_mujoco(self, points, joint_actuators, traj):
        """Executes waypoint spline trajectory in simulation and records TCP trajectory."""
        if not points:
            return

        points = sorted(points, key=lambda pt: self._to_seconds(getattr(pt, 'time_from_start', None)))

        n_j = len(joint_actuators)
        wall_start = time.time()

        for pt in points:
            t_sec = self._to_seconds(pt.time_from_start)
            target = list(pt.positions[:n_j])

            ctrl_dict = {an: float(val) for an, val in zip(joint_actuators, target)}
            self.set_ctrl_dict(ctrl_dict)
            self.last_cmd_positions = np.array(target, dtype=float)

            elapsed = time.time() - wall_start
            remaining = max(0.0, t_sec - elapsed)
            if remaining > 0:
                self.step_for(remaining)

            tcp_pos = self.data.xpos[self.ee_id].copy()
            
            if not self.recording_started:
                dist_to_start = np.linalg.norm(tcp_pos - traj[0])
                if dist_to_start < 0.02:
                    self.recording_started = True

            if self.recording_started:
                if not self.changed_goal:
                    self.mujoco_traj.append(tcp_pos)
                else:
                    self.mujoco_traj_changed.append(tcp_pos)

        return self.recording_started

    def set_changed_goal(self, value):
        self.changed_goal = value

    def set_recording_started(self, value):
        self.recording_started = value

    def saveplot_contact_force_plot(self, path_png="contact_forces.png", path_csv="contact_forces.csv"):
        """Saves CSV and PNG plot of recorded contact forces."""
        if not self.force_times:
            print("[ForceLog] No data available to plot.")
            return

        try:
            arr = np.column_stack([self.force_times, self.force_normal])
            np.savetxt(path_csv, arr, delimiter=",", header="time_s,Fn_N", comments="")
            print(f"[ForceLog] CSV saved: {path_csv}")
        except Exception as e:
            print(f"[ForceLog] CSV could not be saved: {e}")

        try:
            plt.figure(figsize=(9, 5))
            plt.plot(self.force_times, self.force_normal, label="Total Normal Force (N)")
            plt.xlabel("Time (s)")
            plt.ylabel("Force (N)")
            plt.title("Object Contact Force Profile")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(path_png, dpi=150)
            plt.close()
            print(f"[ForceLog] Plot saved: {path_png}")
        except Exception as e:
            print(f"[ForceLog] PNG could not be saved: {e}")

    @staticmethod
    def _to_seconds(t):
        sec = getattr(t, 'sec', 0) if hasattr(t, 'sec') else (t.get('sec', 0) if isinstance(t, dict) else 0)
        nsec = getattr(t, 'nanosec', 0) if hasattr(t, 'nanosec') else (t.get('nanosec', 0) if isinstance(t, dict) else 0)
        return float(sec) + float(nsec) * 1e-9

# Backwards compatibility alias
ClassMujoco = MujocoEnvironmentHandler

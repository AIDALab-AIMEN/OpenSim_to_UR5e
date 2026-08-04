"""

This class contains all the necessary methods to work with mujoco

"""

import mujoco
import time
import numpy as np
import matplotlib.pyplot as plt
class ClassMujoco(): 

    

    def __init__(self,xml_path,dt):
      
        
        self.OBJECT_GEOMS = [
            "ball_6"            
            # , "obj_sideA"       
        ]
        self.GRIPPER_GEOMS = [
            "left_tip_col",       
            "right_tip_col",
            "middle_tip_col"      
        ]
        self.FILTER_BY_GRIPPER = True   

        self.create_mujoco_model(xml_path) #I put this as is an obvious step
        self.do_mujoco_checks() #I put this as is an obvious step
 
        self.sim_time = 0.0
        self.dt =dt
        self.freq = 1/self.dt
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

        try:
            from mujoco import viewer
            HAS_VIEWER = True
        except Exception:
            HAS_VIEWER = False


        # (opcional) visor pasivo
        self.viewer = None
        # if HAS_VIEWER:
        #     try:
        #         self.viewer = viewer.launch_passive(self.model, self.data)
                # Activa flags de visualización de contactos
                # - Puntos de contacto
                #self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
                # - Normales de contacto (flechas verdes)
                #self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTNORMAL] = True
                # - Fuerzas de contacto (flechas con magnitud)
        #         #self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        #     except Exception as e:
        #         print(f"No se pudo lanzar viewer: {e}")

    
        #This check is important for force estimation based on digital twin so I put this here.

        self.do_mujoco_actuator_checks()


        # === [NEW] buffers for forces and simulated time tracking ===
        self.sim_time = 0.0
        self.force_times = []
        self.force_normal = []
        self.force_resultant = []



    def do_mujoco_actuator_checks(self):
    
        # === [NUEVO] map ids de geoms of interes ===
        self.object_geom_ids  = self._names_to_geom_ids(self.OBJECT_GEOMS, label="OBJETO")
        self.gripper_geom_ids = self._names_to_geom_ids(self.GRIPPER_GEOMS, label="GRIPPER") if self.FILTER_BY_GRIPPER else set()
        if not self.object_geom_ids:
            print("[ForceLog] No se han encontrado geoms del OBJETO; no se registrarán fuerzas.")

        # Map actuator -> index
        self.actuator_ids = []
        self.gripper_aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper_motor")
        self.actuator_ids.append(int(self.gripper_aid))

     
        if not self.actuator_ids:
            raise RuntimeError("[MuJoCo] No se mapeó ningún actuador (gripper). Revisa nombres en ACTUATORS.")

        print(f"[CHECK] nu={self.model.nu}, len(ctrl)={len(self.data.ctrl)}, actuator_ids(gripper)={self.actuator_ids}")

    def create_mujoco_model(self,xml_path):
        """ Creates model, and data  """
        print(xml_path)
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data  = mujoco.MjData(self.model)
        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wrist_3_link")

        return self.model, self.data, self.ee_id
    
    def get_model(self):
        return self.model
    def get_data(self):
        return self.data
    def get_ee_id(self):
        return self.ee_id

    def set_mujoco_gripper(self, value):
        """Control bases on actuator, like the real one"""

        val = float(value)
        
        self.data.ctrl[self.gripper_aid] = val
        print(f"[MuJoCo GRIPPER] → ctrl = {val:.3f}")

    def get_mujoco_traj(self):
        return self.mujoco_traj

    def get_mujoco_traj_changed(self):
        return self.mujoco_traj_changed


    def set_ctrl_dict(self, actuators_ctrl: dict):
        """This moves the robot by control"""
       
        if not actuators_ctrl:
            return
        for aname, val in actuators_ctrl.items():
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, str(aname))
            if aid == -1:
                print(f"[MuJoCo] Actuator '{aname}' no encontrado.")
                continue
            self.data.ctrl[int(aid)] = float(val)

        names = ", ".join([f"{k}={float(v):.3f}" for k, v in actuators_ctrl.items()])
        #print(f"[MuJoCo CTRL] {names}")

    def zero_all_ctrl(self):
        """This sends a zero, useful to stabilize"""
        if self.model.nu > 0:
            self.data.ctrl[:] = 0.0
            #print("[MuJoCo] ctrl[:] = 0.0")


    def get_arm_joint_positions(self):
        """gets positions of the robot, not the gripper in order"""
        q = self.data.qpos  # estado vivo
        vals = []
        for jname in self.joint_names_real:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid == -1:
                print(f"[MuJoCo] Joint '{jname}' no encontrado.")
                vals.append(np.nan)
                continue
            adr = self.model.jnt_qposadr[jid]
    
            vals.append(float(q[adr]))
        return np.array(vals, dtype=float)


    #For contact forces.
    def _names_to_geom_ids(self, names, label=""):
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
            print(f"[ForceLog] {label}: ids mapeados = {sorted(list(ids))}")
        return ids

    def _accumulate_contact_forces(self):
        """Accumulates the normal and resultant force received by the OBJECT in this step."""
        if not self.object_geom_ids:
            return
        Fn_sum = 0.0
        Fres_sum = 0.0
        cf = np.zeros(6, dtype=np.float64)  # [Fn, Ft1, Ft2, Tn, Tt1, Tt2]
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            # object is involved? 
            if not ((con.geom1 in self.object_geom_ids) or (con.geom2 in self.object_geom_ids)):
                continue
            # filter by gripper?
            if self.FILTER_BY_GRIPPER and self.gripper_geom_ids:
                # the "other" geom must be the gripper
                other = con.geom2 if (con.geom1 in self.object_geom_ids) else con.geom1
                if other not in self.gripper_geom_ids:
                    continue
            # forces in frame of contacts
            mujoco.mj_contactForce(self.model, self.data, i, cf)
            Fn = max(cf[0], 0.0)            # compressive normal force
            Ft1, Ft2 = cf[1], cf[2]
            Fres = float(np.sqrt(Fn*Fn + Ft1*Ft1 + Ft2*Ft2))
            Fn_sum   += Fn
            Fres_sum += Fres
        # save it
        self.force_times.append(self.sim_time)
        self.force_normal.append(Fn_sum)
        self.force_resultant.append(Fres_sum)


    # controled stepping
    def step_for(self, seconds: float):

        """
            # Advances the simulation for 'seconds'.
            # qpos is not modified: all dynamics depend on what's in ctrl and the model.
        """
        # Calcular exactamente cuántos pasos de MuJoCo dar (determinista)
        n_steps = max(1, int(round(float(seconds) / self.model.opt.timestep)))
        
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            self._accumulate_contact_forces()
            
        # Avanzar el tiempo simulado el equivalente real
        self.sim_time += float(seconds)

        #synchronize viewer if it exists
        if self.viewer is not None:
            self.viewer.sync()

    def step_for_slow(self, seconds: float):

        """
            # Advances the simulation for 'seconds'.
            # qpos is not modified: all dynamics depend on what's in ctrl and the model.
        """
        n_steps = max(1, int(round(float(seconds) / self.model.opt.timestep)))
        
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            self._accumulate_contact_forces()
            
        self.sim_time += float(seconds)

        #synchronize viewer if it exists
        if self.viewer is not None:
            self.viewer.sync()

        time.sleep(0.01)#just add, this sleep so it's not laggy

    def wait_indef(self):

        """
            # Advances the simulation for 'seconds'.
            # qpos is not modified: all dynamics depend on what's in ctrl and the model.
        """

        while time.time() < np.inf:
       
            mujoco.mj_step(self.model, self.data)
   
            #self._accumulate_contact_forces()
            self.sim_time += self.dt

            #CORRECT. check if this needs to be uncommented, it seems that it works without it
            #rclpy.spin_once(self, timeout_sec=0.0)

            #synchronize viewer if it exists
            if self.viewer is not None:
                self.viewer.sync()

            time.sleep(0.01) #just add, this sleep so it's not laggy

    def publish_spline_to_mujoco(self, points, joint_actuators,traj):
        if not points:
            return

        #temporal order
        points = sorted(points, key=lambda pt: self._to_seconds(getattr(pt, 'time_from_start', None)))

        n_j = len(joint_actuators)

        wall_start = time.time()
        traj_start_t = self._to_seconds(points[0].time_from_start)

        # first bucle
        for pt in points:
            t_sec = self._to_seconds(pt.time_from_start)
            target = list(pt.positions[:n_j])

            # send ctrl to this segment
            ctrl_dict = {an: float(val) for an, val in zip(joint_actuators, target)}
            self.set_ctrl_dict(ctrl_dict)
            self.last_cmd_positions = np.array(target, dtype=float)

            # step simulation until point instant
            elapsed = time.time() - wall_start
            remaining = max(0.0, t_sec - elapsed)
            if remaining > 0:
                self.step_for(remaining)

            # TCP actual after step
            tcp_pos = self.data.xpos[self.ee_id].copy() #wrist3_link
            
            if not self.recording_started:
                dist_to_start = np.linalg.norm(tcp_pos - traj[0])
            
                if dist_to_start < 0.02:
                    self.recording_started = True

            if self.recording_started:
                if self.changed_goal == False:
                    self.mujoco_traj.append(tcp_pos)
                elif self.changed_goal == True:
                    self.mujoco_traj_changed.append(tcp_pos)


        return self.recording_started

    def set_changed_goal(self,value):

        self.changed_goal = value

    def set_recording_started(self,value):
        self.recording_started=value

    #CORRECT. make this work
    def saveplot_contact_force_plot(self, path_png="contact_forces.png", path_csv="contact_forces.csv"):
        if not self.force_times:
            print("[ForceLog] there's not data to plot.")
            return
        # CSV   
        try:
            #arr = np.column_stack([self.force_times, self.force_normal, self.force_resultant])
            #np.savetxt(path_csv, arr, delimiter=",", header="time_s,Fn_N,Fres_N", comments="")
            arr = np.column_stack([self.force_times, self.force_normal])
            np.savetxt(path_csv, arr, delimiter=",", header="time_s,Fn_N", comments="")
            print(f"[ForceLog] CSV saved: {path_csv}")
        except Exception as e:
            print(f"[ForceLog]  CSV could no be saved: {e}")

    
        # PNG
        try:
            plt.figure(figsize=(9,5))
            plt.plot(self.force_times, self.force_normal, label="Fuerza normal total (N)")
            #plt.plot(self.force_times, self.force_resultant, label="Fuerza resultante total (N)", alpha=0.85)
            plt.xlabel("Tiempo (s)")
            plt.ylabel("Fuerza (N)")
            plt.title("Fuerza de contacto aplicada sobre el objeto")
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(path_png, dpi=150)
            plt.close()
            print(f"[ForceLog] Plot saved: {path_png}")
        except Exception as e:
            print(f"[ForceLog] PNG could not be saved: {e}")
    
       # ---------- Helper tiempo ----------
    @staticmethod
    def _to_seconds(t):
        sec = getattr(t, 'sec', 0) if hasattr(t, 'sec') else (t.get('sec', 0) if isinstance(t, dict) else 0)
        nsec = getattr(t, 'nanosec', 0) if hasattr(t, 'nanosec') else (t.get('nanosec', 0) if isinstance(t, dict) else 0)
        return float(sec) + float(nsec) * 1e-9


import os
import sys
import glob
import argparse
import numpy as np
import mujoco
from stable_baselines3 import PPO
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
UR_RL_SRC  = os.path.join(REPO_ROOT, "training_pipeline", "src")
DEFAULT_RESULTS_BASE = os.path.join(REPO_ROOT, "training_pipeline", "results")
sys.path.insert(0, UR_RL_SRC)

from ur5e_rl_env import Ur5eRLEnv
from train_irl_imitation import RandomTargetWrapper
from trajectory_dataset import load_expert_trajectories

def get_results_folders(base_dir=DEFAULT_RESULTS_BASE):
    if not os.path.exists(base_dir):
        return []
    entries = [os.path.join(base_dir, d) for d in os.listdir(base_dir)]
    folders = [d for d in entries if os.path.isdir(d)]
    folders.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    return folders

def auto_find_policy(phase="displacing"):
    """Busca automáticamente el modelo .zip más reciente en training_pipeline/results/."""
    folders = get_results_folders()
    for fdir in folders:
        pattern = os.path.join(fdir, f"*{phase}*.zip")
        zips = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
        if zips:
            return zips[0]
        zips_all = sorted(glob.glob(os.path.join(fdir, "*.zip")), key=os.path.getmtime, reverse=True)
        if zips_all:
            return zips_all[0]
            
    zips_base = sorted(glob.glob(os.path.join(DEFAULT_RESULTS_BASE, "*.zip")), key=os.path.getmtime, reverse=True)
    if zips_base:
        return zips_base[0]
    return None

def composite_frame(final_rgba, img, bg_img, alpha):
    """Mezcla el nuevo frame con la imagen final usando alpha blending sobre las partes que no son fondo."""
    diff = np.abs(img.astype(int) - bg_img.astype(int))
    mask = np.any(diff > 5, axis=-1)
    
    src_rgb = img[mask].astype(np.float32)
    src_a = alpha
    
    dst_rgb = final_rgba[mask, :3]
    dst_a = final_rgba[mask, 3] / 255.0
    
    out_a = src_a + dst_a * (1 - src_a)
    valid = out_a > 0
    
    out_rgb = np.zeros_like(src_rgb)
    out_rgb[valid] = (src_rgb[valid] * src_a + dst_rgb[valid] * dst_a[valid, np.newaxis] * (1 - src_a)) / out_a[valid, np.newaxis]
    
    final_rgba[mask, :3] = out_rgb
    final_rgba[mask, 3] = out_a * 255.0
    return final_rgba

def generate_stroboscopic_image(model, data, renderer, qpos_history, out_path, min_alpha=0.1, max_alpha=1.0):
    """
    Toma un historial de qpos (estados de articulaciones) y genera la imagen estroboscópica
    utilizando el motor nativo de MuJoCo, ocultando la mesa vacía y el suelo.
    """
    print(f"Generando imagen estroboscópica a partir de {len(qpos_history)} pasos...")
    
    # ---------------------------------------------------------
    # 0. CONFIGURACIÓN INICIAL DEL ENTORNO
    # ---------------------------------------------------------
    mujoco.mj_forward(model, data)

    # Ocultar el suelo y la mesa vacía permanentemente
    for i in range(model.ngeom):
        # 1. Ocultar suelo
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        if name and "floor" in name.lower():
            model.geom_rgba[i][3] = 0.0
            
        # 2. Ocultar mesa vacía (usando la malla 'table' y posición X global)
        mesh_id = model.geom_dataid[i]
        if mesh_id != -1:
            mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
            if mesh_name and "table" in mesh_name.lower():
                pos_x = data.geom_xpos[i][0]
                # La mesa del robot está en -0.24, la vacía en -1.88
                if pos_x < -1.0:
                    model.geom_rgba[i][3] = 0.0

    # Desactivar skybox y sombras
    options = mujoco.MjvOption()
    options.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
    options.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0

    num_steps = len(qpos_history)
    step_size = max(1, num_steps // 35)

    # Guardar opacidades originales para restaurarlas luego
    original_alphas = [model.geom_rgba[i][3] for i in range(model.ngeom)]

    # ---------------------------------------------------------
    # 1. CAPTURAR FONDOS (Vacío absoluto y Entorno Base)
    # ---------------------------------------------------------
    # 1A. Vacío absoluto
    for i in range(model.ngeom): model.geom_rgba[i][3] = 0.0
    renderer.update_scene(data, scene_option=options)
    bg_img_empty = renderer.render()

    # 1B. Entorno base (mesa del robot y cinta transportadora, sin robot)
    for i in range(model.ngeom):
        body_id = model.geom_bodyid[i]
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        
        is_robot = False
        if body_name:
            name_low = body_name.lower()
            if any(x in name_low for x in ["base", "shoulder", "arm", "wrist", "gripper", "finger", "dado"]):
                is_robot = True
                
        if not is_robot:
            model.geom_rgba[i][3] = original_alphas[i]
            
    renderer.update_scene(data, scene_option=options)
    bg_img_env = renderer.render()

    # Máscara de lo que es entorno (mesa + cinta) vs el fondo vacío
    diff_env = np.abs(bg_img_env.astype(int) - bg_img_empty.astype(int))
    mask_env = np.any(diff_env > 5, axis=-1)

    # ---------------------------------------------------------
    # 2. GENERAR IMAGEN DEL ROBOT (MOTION TRAIL)
    # ---------------------------------------------------------
    for i in range(model.ngeom):
        model.geom_rgba[i][3] = original_alphas[i]
    
    final_rgba_robot = np.zeros((1080, 1920, 4), dtype=np.float32)
    final_rgba_robot[mask_env, :3] = bg_img_env[mask_env]
    final_rgba_robot[mask_env, 3] = 255.0

    for i in range(0, num_steps, step_size):
        is_last = (i >= num_steps - step_size)
        idx = num_steps - 1 if is_last else i
            
        data.qpos[:] = qpos_history[idx]
        mujoco.mj_forward(model, data)
        
        renderer.update_scene(data, scene_option=options)
        
        img = renderer.render()
        alpha = min_alpha + (max_alpha - min_alpha) * (idx / max(1, num_steps - 1))
        
        final_rgba_robot = composite_frame(final_rgba_robot, img, bg_img_env, alpha)
        
        if is_last: break

    final_rgba_robot_uint8 = np.clip(final_rgba_robot, 0, 255).astype(np.uint8)
    img_out = Image.fromarray(final_rgba_robot_uint8)
    
    try:
        img_out.save(out_path)
        print(f"✓ Imagen estroboscópica guardada en: {out_path}")
    except PermissionError:
        fallback_path = os.path.abspath(os.path.basename(out_path))
        print(f"⚠️ Sin permisos de escritura en '{out_path}'. Guardando en directorio local: {fallback_path}")
        img_out.save(fallback_path)
        print(f"✓ Imagen estroboscópica guardada en: {fallback_path}")

def main():
    parser = argparse.ArgumentParser(description="Simula una política y genera una imagen estroboscópica nativa en MuJoCo.")
    parser.add_argument("--policy", type=str, default=None, help="Ruta al modelo .zip. Si no se especifica, busca la política más reciente automáticamente.")
    parser.add_argument("--phase", type=str, default="displacing", choices=['picking', 'displacing', 'placing'])
    parser.add_argument("--output", type=str, default=None, help="Ruta para guardar la imagen PNG resultante")
    parser.add_argument("--demo_csv", type=str, default=None, help="Ruta a un CSV específico para replicar exactamente su inicio y fin")
    parser.add_argument("--base_offset", type=float, default=0.0, help="Offset a añadir a la base (q0) en grados (ej. 90 o -90)")
    args = parser.parse_args()

    policy_path = args.policy
    if policy_path is None:
        policy_path = auto_find_policy(args.phase)
        if policy_path is None:
            print("Error: No se especificó --policy y no se encontró ningún modelo .zip en training_pipeline/results/")
            sys.exit(1)
        print(f"Política seleccionada automáticamente: {policy_path}")

    print(f"Cargando modelo: {policy_path}")
    
    # 1. Cargar datos expertos para inicio
    if args.demo_csv:
        csv_pattern = args.demo_csv
        print(f"Forzando configuración inicial y objetivo para replicar: {args.demo_csv}")
    else:
        base_dir = os.path.join(REPO_ROOT, "data", "expert_trajectories_dataset")
        csv_pattern = os.path.join(base_dir, "**", f"{args.phase}_*.csv")
    
    trajectories = load_expert_trajectories(csv_pattern)
    expert_initials = []
    
    offset_rad = np.radians(args.base_offset)
    
    if trajectories:
        for traj in trajectories:
            if isinstance(traj, dict):
                obs_0 = traj["obs"][0]
            else:
                obs_0 = traj.obs[0]
                
            init_qpos = obs_0[:6].copy()
            init_qpos[0] += offset_rad
            
            expert_initials.append({
                "initial_qpos": init_qpos,
                "initial_tcp": obs_0[6:9],
                "target_tcp": obs_0[9:12]
            })
    
    # 2. Configurar el entorno
    model_path = os.path.join(UR_RL_SRC, "environment_definition", "right_ur5e_gripper_2fg7.xml")
    env = Ur5eRLEnv(model_path=model_path, action_mode="velocity", dt=0.01, render=False, terminate_on_collision=False)
    if expert_initials:
        env = RandomTargetWrapper(env, expert_initials)

    # 3. Cargar el agente
    try:
        model = PPO.load(policy_path)
    except Exception as e:
        print(f"Error al cargar el modelo {policy_path}: {e}")
        return

    # Inicializar el renderizador offline en alta resolución
    try:
        renderer = mujoco.Renderer(env.unwrapped.model, height=1080, width=1920)
    except Exception as e:
        print(f"Error: No se pudo iniciar el renderizador de MuJoCo: {e}")
        return

    # 4. Bucle de simulación para 1 episodio
    print("\n--- Simulando 1 episodio para capturar la trayectoria ---")
    obs, _ = env.reset()
    done = False
    truncated = False
    
    qpos_history = []
    
    while not (done or truncated):
        qpos_history.append(env.unwrapped.data.qpos.copy())
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)

    qpos_history.append(env.unwrapped.data.qpos.copy())
    
    print(f"Episodio finalizado. {len(qpos_history)} estados articulares capturados.")

    # 5. Generar imagen estroboscópica
    out_path = args.output
    if out_path is None:
        base_name = os.path.basename(policy_path).replace('.zip', '')
        output_dir = os.path.dirname(policy_path)
        out_path = os.path.join(output_dir, f"{base_name}_stroboscopic.png")
        
    generate_stroboscopic_image(env.unwrapped.model, env.unwrapped.data, renderer, qpos_history, out_path)

    env.close()
    try:
        renderer.close()
    except Exception:
        pass

if __name__ == "__main__":
    main()

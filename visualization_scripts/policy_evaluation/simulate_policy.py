import os
import sys
import argparse
import time
import glob
from stable_baselines3 import PPO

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
        # Intentar coincidencia por fase primero
        pattern = os.path.join(fdir, f"*{phase}*.zip")
        zips = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
        if zips:
            return zips[0]
        # Buscar cualquier .zip
        zips_all = sorted(glob.glob(os.path.join(fdir, "*.zip")), key=os.path.getmtime, reverse=True)
        if zips_all:
            return zips_all[0]
            
    # Buscar en la carpeta base de resultados
    zips_base = sorted(glob.glob(os.path.join(DEFAULT_RESULTS_BASE, "*.zip")), key=os.path.getmtime, reverse=True)
    if zips_base:
        return zips_base[0]
    return None

def main():
    parser = argparse.ArgumentParser(description="Simular una política de RL/IRL en MuJoCo")
    parser.add_argument("--policy", type=str, default=None, help="Ruta al modelo .zip. Si no se especifica, busca la política más reciente automáticamente.")
    parser.add_argument("--phase", type=str, default="displacing", choices=['picking', 'displacing', 'placing'])
    parser.add_argument("--episodes", type=int, default=5, help="Número de episodios a simular (default: 5)")
    parser.add_argument("--save_gif", type=str, default=None, help="Ruta para guardar un GIF de la simulación (ej: output.gif)")
    args = parser.parse_args()

    policy_path = args.policy
    if policy_path is None:
        policy_path = auto_find_policy(args.phase)
        if policy_path is None:
            print("Error: No se especificó --policy y no se encontró ningún modelo .zip en training_pipeline/results/")
            sys.exit(1)
        print(f"Política seleccionada automáticamente: {policy_path}")

    print(f"Cargando modelo: {policy_path}")
    
    # 1. Cargar datos expertos
    base_dir = os.path.join(REPO_ROOT, "data", "expert_trajectories_dataset")
    csv_pattern = os.path.join(base_dir, "**", f"{args.phase}_*.csv")
    
    trajectories = load_expert_trajectories(csv_pattern)
    
    expert_initials = []
    if trajectories:
        for traj in trajectories:
            if isinstance(traj, dict):
                obs_0 = traj["obs"][0]
            else:
                obs_0 = traj.obs[0]
            expert_initials.append({
                "initial_qpos": obs_0[:6],
                "initial_tcp": obs_0[6:9],
                "target_tcp": obs_0[9:12]
            })
    
    # 2. Configurar el entorno
    model_path = os.path.join(UR_RL_SRC, "environment_definition", "right_ur5e_gripper_2fg7.xml")
    
    use_viewer = not bool(args.save_gif)
    env = Ur5eRLEnv(model_path=model_path, action_mode="velocity", dt=0.01, render=use_viewer, terminate_on_collision=False)
    if expert_initials:
        env = RandomTargetWrapper(env, expert_initials)

    # 3. Cargar el agente
    try:
        model = PPO.load(policy_path)
    except Exception as e:
        print(f"Error al cargar el modelo {policy_path}: {e}")
        return

    # Inicializar el renderizador offline si se guarda GIF
    renderer = None
    if args.save_gif:
        import mujoco
        try:
            renderer = mujoco.Renderer(env.unwrapped.model, height=480, width=640)
            print("Renderizador offline inicializado.")
        except Exception as e:
            print(f"Aviso: No se pudo iniciar el renderizador offline: {e}")

    # 4. Bucle de simulación
    print("\n--- Simulación iniciada ---")
    if use_viewer:
        print("Cierra la ventana de MuJoCo (o pulsa Ctrl+C en la terminal) para terminar.")
    
    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        step = 0
        total_reward = 0
        frames = []
        
        if args.save_gif and renderer is not None:
            renderer.update_scene(env.unwrapped.data)
            frame = renderer.render()
            from PIL import Image
            frames.append(Image.fromarray(frame))
        elif use_viewer and env.unwrapped.mj.viewer is not None:
            env.unwrapped.mj.viewer.sync()
        
        while not (done or truncated):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            
            if args.save_gif and renderer is not None:
                if step % 4 == 0 or (done or truncated):
                    renderer.update_scene(env.unwrapped.data)
                    frame = renderer.render()
                    frames.append(Image.fromarray(frame))
            elif use_viewer:
                if env.unwrapped.mj.viewer is not None:
                    env.unwrapped.mj.viewer.sync()
                time.sleep(0.01)

        print(f"Episodio {ep+1} finalizado -> Pasos: {step}, Recompensa total (raw): {total_reward:.2f}")

        if args.save_gif and frames:
            print(f"Guardando GIF con {len(frames)} frames en {args.save_gif}...")
            try:
                frames[0].save(args.save_gif, save_all=True, append_images=frames[1:], duration=40, loop=0)
                print(f"✓ GIF guardado con éxito en {args.save_gif}")
            except PermissionError:
                fallback_gif = os.path.abspath(os.path.basename(args.save_gif))
                print(f"⚠️ Sin permisos en '{args.save_gif}'. Guardando en directorio local: {fallback_gif}")
                frames[0].save(fallback_gif, save_all=True, append_images=frames[1:], duration=40, loop=0)
                print(f"✓ GIF guardado con éxito en {fallback_gif}")
            break

    env.close()
    if renderer is not None:
        renderer.close()

if __name__ == "__main__":
    main()

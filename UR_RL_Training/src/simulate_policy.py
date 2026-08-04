import os
import argparse
import time
import glob
from stable_baselines3 import PPO
from ur5e_rl_env import Ur5eRLEnv
from train_irl_imitation import RandomTargetWrapper
from trajectory_dataset import load_expert_trajectories

def main():
    parser = argparse.ArgumentParser(description="Simulate an RL policy in the MuJoCo viewer")
    parser.add_argument("--policy", type=str, required=True, help="Ruta al modelo .zip (o nombre del archivo, omitiendo .zip si se desea)")
    parser.add_argument("--phase", type=str, default="picking", choices=['picking', 'displacing', 'placing'])
    parser.add_argument("--episodes", type=int, default=5, help="Número de episodios a simular")
    parser.add_argument("--save_gif", type=str, default=None, help="Ruta para guardar un GIF de la simulación (ej: output.gif)")
    args = parser.parse_args()

    print(f"Cargando modelo: {args.policy}")
    
    # 1. Cargar datos expertos (para sincronizar los inicios como en el entrenamiento)
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data/IRL_Final_Dataset/")
    csv_pattern = os.path.join(base_dir, "**", f"{args.phase}_*.csv")
    
    # Usar glob directamente si el path contiene asteriscos, de lo contrario trajectory_dataset ya lo gestiona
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
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "right_ur5e_gripper_2fg7.xml")
    
    # IMPORTANTE: Ur5eRLEnv espera el parámetro 'render' como booleano
    use_viewer = not bool(args.save_gif)
    env = Ur5eRLEnv(model_path=model_path, action_mode="velocity", dt=0.01, render=use_viewer, terminate_on_collision=False)
    if expert_initials:
        env = RandomTargetWrapper(env, expert_initials)

    # 3. Cargar el agente
    try:
        model = PPO.load(args.policy)
    except Exception as e:
        print(f"Error al cargar el modelo {args.policy}: {e}")
        return

    # Inicializar el renderizador offline si se guarda GIF
    renderer = None
    if args.save_gif:
        import mujoco
        try:
            # env.unwrapped te da el Ur5eRLEnv base saltándose el Wrapper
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
        
        # Capturar el frame inicial (antes del primer step)
        if args.save_gif and renderer is not None:
            renderer.update_scene(env.unwrapped.data)
            frame = renderer.render()
            from PIL import Image
            frames.append(Image.fromarray(frame))
        elif use_viewer and env.unwrapped.mj.viewer is not None:
            env.unwrapped.mj.viewer.sync()
        
        while not (done or truncated):
            # El agente decide qué movimiento hacer
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            
            # Refrescar la pantalla o capturar frame
            if args.save_gif and renderer is not None:
                # Capturar 1 frame cada 4 steps o el frame final si termina el episodio
                if step % 4 == 0 or (done or truncated):
                    renderer.update_scene(env.unwrapped.data)
                    frame = renderer.render()
                    frames.append(Image.fromarray(frame))
            elif use_viewer:
                if env.unwrapped.mj.viewer is not None:
                    env.unwrapped.mj.viewer.sync()
                # Dormir un poco para verlo a velocidad humana (100 fps = 0.01s)
                time.sleep(0.01)

        print(f"Episodio {ep+1} finalizado -> Pasos: {step}, Recompensa total (raw): {total_reward:.2f}")

        # Guardar el GIF si se solicitó (y solo del primer episodio simulado para no hacer un GIF eterno)
        if args.save_gif and frames:
            print(f"Guardando GIF con {len(frames)} frames en {args.save_gif}...")
            # Grabamos 1 frame cada 4 steps (25fps) -> 40ms por frame
            frames[0].save(args.save_gif, save_all=True, append_images=frames[1:], duration=40, loop=0)
            break

    env.close()
    if renderer is not None:
        renderer.close()

if __name__ == "__main__":
    main()

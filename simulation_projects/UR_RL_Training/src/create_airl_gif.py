import os
import glob
import argparse
from PIL import Image

def cleanup_short_gifs(results_dir, phase, min_frames=4):
    pattern = os.path.join(results_dir, f"airl_{phase}_sim_round_*.gif")
    gif_paths = sorted(glob.glob(pattern))
    
    if not gif_paths:
        return
        
    short_gifs = []
    for path in gif_paths:
        try:
            img = Image.open(path)
            if getattr(img, "n_frames", 1) < min_frames:
                short_gifs.append(path)
        except Exception:
            pass
            
    # Dejar el último como muestra
    if len(short_gifs) > 1:
        to_delete = short_gifs[:-1]
        for path in to_delete:
            try:
                os.remove(path)
            except OSError:
                pass
        print(f"Limpieza: Eliminados {len(to_delete)} GIFs de simulación cortos (<{min_frames} frames).")

def create_gif(results_dir, phase, fps=2.0):
    # Encontrar todas las imágenes de rondas
    pattern = os.path.join(results_dir, f"airl_{phase}_analysis_round_*.png")
    image_paths = sorted(glob.glob(pattern))
    
    if not image_paths:
        print(f"No se encontraron imágenes para la fase {phase} en {results_dir}")
        return

    print(f"Creando GIF a partir de {len(image_paths)} imágenes...")
    
    # Cargar imágenes
    images = []
    for path in image_paths:
        try:
            img = Image.open(path)
            # Asegurar que esté en RGB (para evitar problemas de paleta y artefactos)
            img = img.convert("RGB")
            images.append(img)
        except Exception as e:
            print(f"Error al cargar {path}: {e}")
            
    if not images:
        return
        
    out_path = os.path.join(results_dir, f"airl_{phase}_training_evolution.gif")
    
    # Calcular duración en ms (ej: 2 fps = 500ms)
    duration = int(1000 / fps) 
    
    # Guardar como GIF animado
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0 # 0 significa bucle infinito
    )
    
    print(f"✓ GIF animado guardado exitosamente en: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crear GIF a partir de imágenes AIRL")
    parser.add_argument("--results_dir", type=str, required=True, help="Directorio con los resultados")
    parser.add_argument("--phase", type=str, required=True, help="Fase del entrenamiento (ej: picking)")
    parser.add_argument("--fps", type=float, default=3.0, help="Fotogramas por segundo del GIF")
    args = parser.parse_args()
    
    create_gif(args.results_dir, args.phase, args.fps)
    cleanup_short_gifs(args.results_dir, args.phase)

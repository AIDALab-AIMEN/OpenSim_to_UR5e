import os
import argparse
import numpy as np
import cv2
from PIL import Image

def process_gif(gif_path, bg_color=(255, 255, 255)):
    """
    Convierte un GIF en una imagen estroboscópica.
    Extrae los fotogramas, identifica el movimiento mediante sustracción de fondo,
    y combina los fotogramas del robot en movimiento sobre un fondo limpio.
    """
    print(f"Procesando: {gif_path}")
    
    # 1. Cargar fotogramas del GIF
    gif = Image.open(gif_path)
    frames = []
    try:
        while True:
            # Convertir a RGB y almacenar como numpy array
            frames.append(np.array(gif.convert('RGB')))
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass
    
    if not frames:
        print(f"Error: No se pudieron cargar fotogramas de {gif_path}")
        return
        
    num_frames = len(frames)
    print(f"  Fotogramas cargados: {num_frames}")
    
    # 2. Calcular el fondo estático (mediana de todos los fotogramas)
    background = np.median(frames, axis=0).astype(np.uint8)
    
    # 3. Inicializar la imagen final
    h, w, c = background.shape
    
    # Hacemos una copia del fondo real para conservar la mesa del robot
    bg_clean = background.copy()
    
    # --- ZONA DE RECORTES (Ajusta estos valores si la mesa vacía está en otro lado) ---
    # Ocultar el suelo (típicamente los 100 píxeles inferiores) pintándolo del color de fondo elegido
    bg_clean[h-100:h, :] = bg_color
    
    # Ocultar la mesa vacía (típicamente los 150 píxeles izquierdos)
    bg_clean[:, :150] = bg_color
    # ---------------------------------------------------------------------------------
    
    final_img = np.full((h, w, 4), 255, dtype=np.float32)
    final_img[:, :, :3] = bg_clean
    
    # Decidir cuántos fotogramas usar para el efecto estroboscópico
    num_ghosts = 15
    step = max(1, num_frames // num_ghosts)
    
    # 4. Procesar y superponer los fotogramas
    for i in range(0, num_frames, step):
        is_last = (i >= num_frames - step)
        idx = num_frames - 1 if is_last else i
        
        frame = frames[idx]
        
        # Calcular diferencia máxima por canal para encontrar el robot de forma más robusta
        diff = cv2.absdiff(frame, background)
        max_diff = np.max(diff, axis=2)
        
        # Umbral más sensible (4 en lugar de 15) para no perder partes del robot
        _, mask = cv2.threshold(max_diff, 4, 255, cv2.THRESH_BINARY)
        
        # Dilatar la máscara para asegurar que el robot sea sólido y visible
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        # 5. Calcular la transparencia (alpha)
        # Subimos el alpha mínimo para que el robot sea mucho más visible
        min_alpha = 0.35
        max_alpha = 0.95
        alpha_val = min_alpha + (max_alpha - min_alpha) * (idx / max(1, num_frames - 1))
        
        if is_last:
            alpha_val = 1.0 # Posición final completamente opaca
            
        fg_a = (mask.astype(np.float32) / 255.0) * alpha_val
        
        # Mezclar el fotograma del robot sobre la imagen final
        for c in range(3):
            final_img[:, :, c] = frame[:, :, c] * fg_a + final_img[:, :, c] * (1 - fg_a)
            
        if is_last:
            break
            
    # 6. Guardar la imagen final
    final_img_uint8 = np.clip(final_img, 0, 255).astype(np.uint8)
    
    # Convertir a formato PIL para guardarlo (asumiendo que era RGBA)
    # Pero final_img es RGB con A=255 estático. Lo guardamos como RGB normal
    final_img_pil = Image.fromarray(final_img_uint8[:, :, :3], 'RGB')
    
    out_dir = os.path.dirname(gif_path)
    base_name = os.path.basename(gif_path).replace('.gif', '')
    out_path = os.path.join(out_dir, f"{base_name}_stroboscopic.png")
    
    final_img_pil.save(out_path)
    print(f"✓ Imagen guardada en: {out_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convertir GIFs en imágenes estroboscópicas sin fondo de simulación.")
    parser.add_argument("--gifs", nargs='+', help="Rutas a los GIFs a procesar", required=False)
    args = parser.parse_args()
    
    # Si no se pasan argumentos, procesar los dos mencionados en la conversación
    gifs_to_process = args.gifs
    if not gifs_to_process:
        gifs_to_process = [
            "/home/gabri/APERTA/APERTA-Repos/main-ros2-workspace/simulation_projects/UR_RL_Training/results/11_de_junio-prueba_1/airl_displacing_sim_round_420.gif",
            "/home/gabri/APERTA/APERTA-Repos/main-ros2-workspace/simulation_projects/UR_RL_Training/results/11_de_junio-prueba_1/airl_displacing_sim_round_440.gif"
        ]
        
    for gif in gifs_to_process:
        if os.path.exists(gif):
            process_gif(gif)
        else:
            print(f"Advertencia: Archivo no encontrado: {gif}")

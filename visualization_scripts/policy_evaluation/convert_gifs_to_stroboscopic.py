import os
import sys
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
    bg_clean = background.copy()
    
    # --- ZONA DE RECORTES ---
    bg_clean[h-100:h, :] = bg_color
    bg_clean[:, :150] = bg_color
    # ------------------------
    
    final_img = np.full((h, w, 4), 255, dtype=np.float32)
    final_img[:, :, :3] = bg_clean
    
    num_ghosts = 15
    step = max(1, num_frames // num_ghosts)
    
    # 4. Procesar y superponer los fotogramas
    for i in range(0, num_frames, step):
        is_last = (i >= num_frames - step)
        idx = num_frames - 1 if is_last else i
        
        frame = frames[idx]
        
        diff = cv2.absdiff(frame, background)
        max_diff = np.max(diff, axis=2)
        
        _, mask = cv2.threshold(max_diff, 4, 255, cv2.THRESH_BINARY)
        
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        min_alpha = 0.35
        max_alpha = 0.95
        alpha_val = min_alpha + (max_alpha - min_alpha) * (idx / max(1, num_frames - 1))
        
        if is_last:
            alpha_val = 1.0
            
        fg_a = (mask.astype(np.float32) / 255.0) * alpha_val
        
        for c in range(3):
            final_img[:, :, c] = frame[:, :, c] * fg_a + final_img[:, :, c] * (1 - fg_a)
            
        if is_last:
            break
            
    # 6. Guardar la imagen final
    final_img_uint8 = np.clip(final_img, 0, 255).astype(np.uint8)
    final_img_pil = Image.fromarray(final_img_uint8[:, :, :3], 'RGB')
    
    out_dir = os.path.dirname(gif_path)
    base_name = os.path.basename(gif_path).replace('.gif', '')
    out_path = os.path.join(out_dir, f"{base_name}_stroboscopic.png")
    
    final_img_pil.save(out_path)
    print(f"✓ Imagen guardada en: {out_path}\n")

def find_gifs_in_folder(folder_path):
    """Busca recursivamente todos los archivos .gif dentro de una carpeta."""
    gif_files = []
    for root, _, files in os.walk(folder_path):
        for f in sorted(files):
            if f.lower().endswith(".gif"):
                gif_files.append(os.path.join(root, f))
    return gif_files

def get_results_folders(results_dir):
    """Obtiene subdirectorios dentro de results_dir ordenados por fecha de modificación (más reciente primero)."""
    if not os.path.exists(results_dir):
        return []
    
    folders = [
        os.path.join(results_dir, d) for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ]
    folders.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return folders

def select_folders_interactively(folders):
    """Muestra el menú numerado de carpetas y retorna las seleccionadas."""
    if not folders:
        print("No se encontraron carpetas dentro de la ruta de resultados.")
        return []

    print("\n" + "="*60)
    print("Carpetas de resultados disponibles en training_pipeline/results:")
    print("="*60)
    for idx, folder_path in enumerate(folders, 1):
        name = os.path.basename(folder_path)
        tag = " (más reciente - por defecto)" if idx == 1 else ""
        print(f"  [{idx}] {name}{tag}")
    print("------------------------------------------------------------")
    print("Opciones:")
    print("  - Presiona Enter para procesar la más reciente [1]")
    print("  - Escribe 'A' o 'all' para procesar TODAS las carpetas")
    print("  - Escribe números separados por coma (ej. 1, 2) para seleccionar varias")
    print("------------------------------------------------------------")

    try:
        user_input = input("Selección: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nSelección cancelada. Usando opción por defecto [1].")
        user_input = ""

    if not user_input or user_input == "1":
        return [folders[0]]

    if user_input.lower() in ["a", "all", "todas", "todos"]:
        return folders

    selected = []
    parts = user_input.replace(";", ",").split(",")
    for p in parts:
        p = p.strip()
        if p.isdigit():
            idx = int(p)
            if 1 <= idx <= len(folders):
                selected.append(folders[idx - 1])
            else:
                print(f"⚠️  Índice {idx} fuera de rango (1-{len(folders)}). Ignorado.")
    
    if not selected:
        print("No se seleccionó ninguna carpeta válida. Usando la más reciente [1].")
        return [folders[0]]
        
    return selected

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, ".."))
    default_results_dir = os.path.join(repo_root, "training_pipeline", "results")

    parser = argparse.ArgumentParser(description="Convertir GIFs en imágenes estroboscópicas sin fondo de simulación.")
    parser.add_argument("--gifs", nargs='+', help="Rutas a los GIFs a procesar directamente", required=False)
    parser.add_argument("--results-dir", default=default_results_dir, help="Ruta al directorio de resultados (default: training_pipeline/results)")
    parser.add_argument("--recent", action="store_true", help="Procesar automáticamente solo la carpeta más reciente")
    parser.add_argument("--all", action="store_true", help="Procesar automáticamente TODAS las carpetas de resultados")
    parser.add_argument("--select", type=str, help="Seleccionar índices de carpetas separados por coma (ej. 1,3)")
    args = parser.parse_args()

    gifs_to_process = []

    if args.gifs:
        gifs_to_process = args.gifs
    else:
        folders = get_results_folders(args.results_dir)
        if not folders:
            print(f"No se encontraron carpetas de resultados en: {args.results_dir}")
            return

        selected_folders = []

        if args.recent:
            selected_folders = [folders[0]]
        elif args.all:
            selected_folders = folders
        elif args.select:
            parts = args.select.replace(";", ",").split(",")
            for p in parts:
                p = p.strip()
                if p.isdigit():
                    idx = int(p)
                    if 1 <= idx <= len(folders):
                        selected_folders.append(folders[idx - 1])
        else:
            if sys.stdin.isatty():
                selected_folders = select_folders_interactively(folders)
            else:
                print("Modo no interactivo detectado. Seleccionando la carpeta más reciente por defecto.")
                selected_folders = [folders[0]]

        for fdir in selected_folders:
            gifs_in_folder = find_gifs_in_folder(fdir)
            if gifs_in_folder:
                gifs_to_process.extend(gifs_in_folder)
            else:
                print(f"No se encontraron archivos .gif en: {os.path.basename(fdir)}")

    if not gifs_to_process:
        print("No hay archivos GIF para procesar.")
        return

    print(f"\nSe procesarán {len(gifs_to_process)} archivo(s) GIF:")
    for g in gifs_to_process:
        print(f" - {g}")
    print()

    for gif in gifs_to_process:
        if os.path.exists(gif):
            process_gif(gif)
        else:
            print(f"Advertencia: Archivo no encontrado: {gif}")

if __name__ == "__main__":
    main()

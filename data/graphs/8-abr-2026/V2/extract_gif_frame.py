from PIL import Image

def extraer_frame_gif(ruta_gif, numero_frame, ruta_salida):
    """
    Extrae un frame específico de un archivo GIF y lo guarda como imagen.
    
    :param ruta_gif: Ruta del archivo GIF original.
    :param numero_frame: El índice del frame que quieres extraer (empieza en 0).
    :param ruta_salida: Ruta y nombre del archivo donde se guardará el frame (ej. 'frame.png').
    """
    try:
        # Abrir el archivo GIF
        with Image.open(ruta_gif) as img:
            # Mover el "cursor" al frame que nos interesa
            img.seek(numero_frame)
            
            # Convertir a RGBA para asegurar que mantenga la transparencia si la hay
            frame_convertido = img.convert("RGBA")
            
            # Guardar el frame
            frame_convertido.save(ruta_salida)
            print(f"¡Éxito! El frame {numero_frame} ha sido guardado en: {ruta_salida}")
            
    except EOFError:
        print(f"Error: El GIF no tiene tantos frames. El índice {numero_frame} está fuera de rango.")
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo GIF en la ruta: {ruta_gif}")
    except Exception as e:
        print(f"Ocurrió un error inesperado: {e}")

# --- EJEMPLO DE USO ---
if __name__ == "__main__":
    archivo_gif = "data/graphs/8-abr-2026/V2/silhouettes_displacing_animation.gif"  # Cambia esto por la ruta de tu GIF
    frame_a_sacar = 5                 # El sexto frame (recuerda que el primero es el 0)
    archivo_resultado = "data/graphs/8-abr-2026/V2/frame_extraido.png"
    
    extraer_frame_gif(archivo_gif, frame_a_sacar, archivo_resultado)
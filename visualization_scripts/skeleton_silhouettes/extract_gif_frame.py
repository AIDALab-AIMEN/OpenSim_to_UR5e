from PIL import Image

def extract_gif_frame(gif_path, frame_number, output_path):
    """
    Extracts a specific frame from a GIF file and saves it as an image.
    
    :param gif_path: Path to the original GIF file.
    :param frame_number: 0-indexed frame index to extract.
    :param output_path: Output file path for the extracted frame (e.g., 'frame.png').
    """
    try:
        with Image.open(gif_path) as img:
            img.seek(frame_number)
            converted_frame = img.convert("RGBA")
            converted_frame.save(output_path)
            print(f"Success! Frame {frame_number} saved to: {output_path}")
            
    except EOFError:
        print(f"Error: The GIF does not have that many frames. Index {frame_number} is out of range.")
    except FileNotFoundError:
        print(f"Error: GIF file not found at path: {gif_path}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    gif_file = "generated_figures/sessions/session_20260408/v02/silhouettes_displacing_animation.gif"
    target_frame = 5
    result_file = "generated_figures/sessions/session_20260408/v02/extracted_frame.png"
    
    extract_gif_frame(gif_file, target_frame, result_file)
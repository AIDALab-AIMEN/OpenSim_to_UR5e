#!/usr/bin/env python3
"""
extract_gif_frame.py
===================
Extracts a specific frame from a GIF animation file and saves it as a PNG image.
Supports flexible CLI arguments and automatic resolution within generated_figures/ structure.
"""

import argparse
import os
from PIL import Image

def resolve_gif_path(repo_root: str, path: str) -> str:
    if os.path.exists(path):
        return path
    
    abs_path = os.path.join(repo_root, path)
    if os.path.exists(abs_path):
        return abs_path

    # Try inserting skeleton_silhouettes/<traj>/ if omitted in legacy path
    parts = path.split("/")
    if "sessions" in parts:
        sess_idx = parts.index("sessions")
        if len(parts) > sess_idx + 2:
            session = parts[sess_idx + 1]
            v_dir = parts[sess_idx + 2]
            filename = parts[-1]
            traj = "displacing"
            for t in ["picking", "displacing", "placing"]:
                if t in filename:
                    traj = t
                    break
            candidate = os.path.join(repo_root, "generated_figures", "sessions", session, v_dir, "skeleton_silhouettes", traj, filename)
            if os.path.exists(candidate):
                return candidate
    return path

def extract_gif_frame(gif_path, frame_number, output_path):
    """
    Extracts a specific frame from a GIF file and saves it as an image.
    
    :param gif_path: Path to the original GIF file.
    :param frame_number: 0-indexed frame index to extract.
    :param output_path: Output file path for the extracted frame (e.g., 'frame.png').
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))
    resolved_gif_path = resolve_gif_path(repo_root, gif_path)

    try:
        with Image.open(resolved_gif_path) as img:
            img.seek(frame_number)
            converted_frame = img.convert("RGBA")
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            converted_frame.save(output_path)
            print(f"Success! Frame {frame_number} saved to: {output_path}")
            
    except EOFError:
        print(f"Error: The GIF does not have that many frames. Index {frame_number} is out of range.")
    except FileNotFoundError:
        print(f"Error: GIF file not found at path: {gif_path} (Resolved: {resolved_gif_path})")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))

    default_gif = os.path.join(repo_root, "generated_figures/sessions/session_20260408/v02/skeleton_silhouettes/displacing/silhouettes_displacing_animation.gif")
    default_out = os.path.join(repo_root, "generated_figures/sessions/session_20260408/v02/skeleton_silhouettes/displacing/extracted_frame.png")

    parser = argparse.ArgumentParser(description="Extract a frame from a GIF animation")
    parser.add_argument("--gif_path", type=str, default=default_gif, help="Path to input GIF file")
    parser.add_argument("--frame_number", type=int, default=5, help="0-indexed frame number to extract")
    parser.add_argument("--output_path", type=str, default=default_out, help="Path to save extracted PNG image")
    args = parser.parse_args()

    extract_gif_frame(args.gif_path, args.frame_number, args.output_path)
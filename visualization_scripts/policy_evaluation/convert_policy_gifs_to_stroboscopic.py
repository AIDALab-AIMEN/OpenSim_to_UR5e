#!/usr/bin/env python3
"""
convert_policy_gifs_to_stroboscopic.py
======================================
Converts recorded simulation policy GIFs into multi-exposure stroboscopic motion composition images.
"""

import argparse
import os
import sys
import cv2
import numpy as np
from PIL import Image

def process_gif(gif_path, bg_color=(255, 255, 255)):
    """
    Converts a GIF file into a stroboscopic motion image.
    Extracts frames, performs background subtraction, and overlays moving robot silhouettes.
    """
    print(f"Processing: {gif_path}")
    
    gif = Image.open(gif_path)
    frames = []
    try:
        while True:
            frames.append(np.array(gif.convert('RGB')))
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass
    
    if not frames:
        print(f"Error: Could not load frames from {gif_path}")
        return
        
    num_frames = len(frames)
    print(f"  Frames loaded: {num_frames}")
    
    background = np.median(frames, axis=0).astype(np.uint8)
    
    h, w, c = background.shape
    bg_clean = background.copy()
    
    bg_clean[h-100:h, :] = bg_color
    bg_clean[:, :150] = bg_color
    
    final_img = np.full((h, w, 4), 255, dtype=np.float32)
    final_img[:, :, :3] = bg_clean
    
    num_ghosts = 15
    step = max(1, num_frames // num_ghosts)
    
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
        
        for c_idx in range(3):
            final_img[:, :, c_idx] = frame[:, :, c_idx] * fg_a + final_img[:, :, c_idx] * (1 - fg_a)
            
        if is_last:
            break
            
    final_img_uint8 = np.clip(final_img, 0, 255).astype(np.uint8)
    final_img_pil = Image.fromarray(final_img_uint8[:, :, :3], 'RGB')
    
    out_dir = os.path.dirname(gif_path)
    base_name = os.path.basename(gif_path).replace('.gif', '')
    out_path = os.path.join(out_dir, f"{base_name}_stroboscopic.png")
    
    final_img_pil.save(out_path)
    print(f"✓ Image saved to: {out_path}")

    parent_dir = os.path.dirname(out_dir)
    plots_dir = os.path.join(parent_dir, "analysis_plots")
    if os.path.exists(plots_dir):
        alt_path = os.path.join(plots_dir, f"{base_name}_stroboscopic.png")
        final_img_pil.save(alt_path)
        print(f"✓ Also saved to analysis_plots: {alt_path}")
    print()

def find_gifs_in_folder(folder_path):
    """Recursively finds all .gif files in a folder."""
    gif_files = []
    for root, _, files in os.walk(folder_path):
        for f in sorted(files):
            if f.lower().endswith(".gif"):
                gif_files.append(os.path.join(root, f))
    return gif_files

def get_results_folders(results_dir):
    """Returns subdirectories within results_dir sorted by modification time."""
    if not os.path.exists(results_dir):
        return []
    
    folders = [
        os.path.join(results_dir, d) for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ]
    folders.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return folders

def select_folders_interactively(folders):
    """Interactive CLI menu for folder selection."""
    if not folders:
        print("No folders found in results directory.")
        return []

    print("\n" + "="*60)
    print("Available results folders in training_pipeline/results:")
    print("="*60)
    for idx, folder_path in enumerate(folders, 1):
        name = os.path.basename(folder_path)
        tag = " (most recent - default)" if idx == 1 else ""
        print(f"  [{idx}] {name}{tag}")
    print("------------------------------------------------------------")
    print("Options:")
    print("  - Press Enter to process most recent [1]")
    print("  - Type 'A' or 'all' to process ALL folders")
    print("  - Type comma-separated numbers (e.g. 1, 2) to select specific folders")
    print("------------------------------------------------------------")

    try:
        user_input = input("Selection: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nSelection cancelled. Using default option [1].")
        user_input = ""

    if not user_input or user_input == "1":
        return [folders[0]]

    if user_input.lower() in ["a", "all"]:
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
                print(f"⚠️ Index {idx} out of range (1-{len(folders)}). Ignored.")
    
    if not selected:
        print("No valid folder selected. Using most recent [1].")
        return [folders[0]]
        
    return selected

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))
    default_results_dir = os.path.join(repo_root, "training_pipeline", "results")

    parser = argparse.ArgumentParser(description="Convert policy GIFs into stroboscopic multi-exposure images.")
    parser.add_argument("--gifs", nargs='+', help="Direct paths to GIF files to process", required=False)
    parser.add_argument("--results-dir", default=default_results_dir, help="Path to results directory (default: training_pipeline/results)")
    parser.add_argument("--recent", action="store_true", help="Automatically process only the most recent folder")
    parser.add_argument("--all", action="store_true", help="Automatically process ALL results folders")
    parser.add_argument("--select", type=str, help="Comma-separated folder indices (e.g. 1,3)")
    args = parser.parse_args()

    gifs_to_process = []

    if args.gifs:
        gifs_to_process = args.gifs
    else:
        folders = get_results_folders(args.results_dir)
        if not folders:
            print(f"No results folders found in: {args.results_dir}")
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
                print("Non-interactive terminal detected. Selecting most recent folder by default.")
                selected_folders = [folders[0]]

        for fdir in selected_folders:
            gifs_in_folder = find_gifs_in_folder(fdir)
            if gifs_in_folder:
                gifs_to_process.extend(gifs_in_folder)
            else:
                print(f"No .gif files found in: {os.path.basename(fdir)}")

    if not gifs_to_process:
        print("No GIF files found to process.")
        return

    print(f"\nProcessing {len(gifs_to_process)} GIF file(s):")
    for g in gifs_to_process:
        print(f" - {g}")
    print()

    for gif in gifs_to_process:
        if os.path.exists(gif):
            process_gif(gif)
        else:
            print(f"Warning: File not found: {gif}")

if __name__ == "__main__":
    main()

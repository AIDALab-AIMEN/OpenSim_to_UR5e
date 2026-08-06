#!/usr/bin/env python3
"""
convert_policy_gifs_to_stroboscopic.py
======================================
Converts policy simulation GIFs into multi-exposure stroboscopic motion visualization images.
Saves all generated stroboscopic images exclusively to the analysis_plots directory.
"""

import argparse
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    from scipy.ndimage import binary_dilation
import os
import sys
import numpy as np
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
DEFAULT_RESULTS_BASE = os.path.join(REPO_ROOT, "training_pipeline", "results")

def process_gif(gif_path, out_path=None, num_ghosts=12, min_alpha=0.45, max_alpha=1.0):
    """
    Converts a simulation rollout GIF into a stroboscopic motion image.
    Preserves real rendered background, applies distinct shadow overlays,
    and saves to analysis_plots directory.
    """
    if not os.path.exists(gif_path):
        print(f"Error: File not found {gif_path}")
        return None

    # Load GIF frames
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
        return None

    num_frames = len(frames)
    background = np.median(frames, axis=0).astype(np.float32)
    h, w, c = background.shape
    final_img = background.copy()

    indices = np.linspace(0, num_frames - 1, num_ghosts, dtype=int)

    for g_idx, idx in enumerate(indices):
        frame = frames[idx].astype(np.float32)
        is_last = (g_idx == num_ghosts - 1)

        diff = np.abs(frame - background)
        max_diff = np.max(diff, axis=2)

        if HAS_CV2:
            _, mask = cv2.threshold(max_diff.astype(np.uint8), 5, 255, cv2.THRESH_BINARY)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
        else:
            mask = (max_diff > 5)
            mask = binary_dilation(mask, structure=np.ones((3, 3))).astype(np.uint8) * 255

        alpha_val = min_alpha + (max_alpha - min_alpha) * (g_idx / max(1, num_ghosts - 1))
        if is_last:
            alpha_val = 1.0

        fg_a = np.expand_dims((mask.astype(np.float32) / 255.0) * alpha_val, axis=2)
        final_img = frame * fg_a + final_img * (1.0 - fg_a)

    final_img_uint8 = np.clip(final_img, 0, 255).astype(np.uint8)

    # Fixed 16:9 crop centered on conveyor belt area (cx=320, cy=245, crop_w=560, crop_h=315)
    cx, cy = 320, 245
    crop_w, crop_h = 560, 315
    xmin = max(0, cx - crop_w // 2)
    xmax = min(w, cx + crop_w // 2)
    ymin = max(0, cy - crop_h // 2)
    ymax = min(h, cy + crop_h // 2)

    cropped_scene = final_img_uint8[ymin:ymax, xmin:xmax]
    final_pil = Image.fromarray(cropped_scene)

    if not out_path:
        gif_dir = os.path.dirname(gif_path)
        parent_dir = os.path.dirname(gif_dir)
        plots_dir = os.path.join(parent_dir, "analysis_plots")
        if not os.path.exists(plots_dir):
            plots_dir = os.path.join(gif_dir, "analysis_plots")

        base_name = os.path.basename(gif_path).replace('.gif', '').replace('.zip', '').lower()
        if "policy_round_" in base_name:
            base_name = base_name.replace("policy_round_", "sim_round_")

        out_path = os.path.join(plots_dir, f"{base_name}_stroboscopic.png")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    final_pil.save(out_path)
    print(f"  ✓ Stroboscopic image saved from GIF to: {out_path}")
    return out_path

def find_gifs_in_folder(folder_path, phase=None):
    gif_files = []
    for root, _, files in os.walk(folder_path):
        for f in sorted(files):
            fname = f.lower()
            if not fname.endswith(".gif") or "evolution" in fname or "montage" in fname or "grid" in fname:
                continue
            if phase and phase.lower() not in fname:
                continue
            gif_files.append(os.path.join(root, f))
    return gif_files

def get_results_folders(results_dir=DEFAULT_RESULTS_BASE):
    if not os.path.exists(results_dir):
        return []
    folders = [
        os.path.join(results_dir, d) for d in os.listdir(results_dir)
        if os.path.isdir(os.path.join(results_dir, d))
    ]
    folders.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return folders

def main():
    parser = argparse.ArgumentParser(description="Convert policy simulation GIFs into stroboscopic multi-exposure images.")
    parser.add_argument("--gifs", nargs='+', help="Direct paths to GIF files to process")
    parser.add_argument("--results-dir", "--results_dir", dest="results_dir", default=DEFAULT_RESULTS_BASE, help="Path to results directory")
    parser.add_argument("--phase", type=str, default=None, help="Filter GIFs by specific task phase")
    parser.add_argument("--all", action="store_true", help="Process ALL training results folders")
    args = parser.parse_args()

    gifs_to_process = []
    if args.gifs:
        gifs_to_process = args.gifs
    else:
        # If args.results_dir is directly a run folder containing GIFs or standard subfolders
        if len(find_gifs_in_folder(args.results_dir, phase=args.phase)) > 0 or \
           any(os.path.exists(os.path.join(args.results_dir, sub)) for sub in ["simulation_animations", "trained_models"]):
            selected_folders = [args.results_dir]
        else:
            folders = get_results_folders(args.results_dir)
            if not folders:
                print(f"No results folders found in: {args.results_dir}")
                return
            selected_folders = folders if args.all else [folders[0]]

        for fdir in selected_folders:
            gifs_in_folder = find_gifs_in_folder(fdir, phase=args.phase)
            if gifs_in_folder:
                gifs_to_process.extend(gifs_in_folder)

    if not gifs_to_process:
        print("No GIF files found to process.")
        return

    print(f"\nProcessing {len(gifs_to_process)} GIF file(s):")
    for g in gifs_to_process:
        process_gif(g)

if __name__ == "__main__":
    main()

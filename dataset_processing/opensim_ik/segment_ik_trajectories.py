#!/usr/bin/env python3
"""
segment_ik_trajectories.py
---------------------------
Detects and partitions the three functional motion segments of a pick-and-place task
(picking, displacing, placing) from IK Cartesian trajectory CSV datasets.

Segmentation Strategy:
1. Detect main motion burst (excluding initial calibration rest period where speed < 5% max).
2. Calculate planar distance to origin in XY plane (`dist_xy`).
3. Compute and smooth derivative of `dist_xy` (`d_dist`).
   - Movement away from pelvis corresponds to MAXIMUM peak of `d_dist`.
   - Movement towards pelvis corresponds to MINIMUM peak of `d_dist`.
4. Calculate spatial variance over 0.4s sliding window to locate fumbling/grasping zones (< 4cm variance).
5. Picking phase end: end of first fumbling zone AFTER 'away' peak.
6. Displacing phase end: end of next fumbling zone.
7. Placing phase end: end of main motion burst.
"""

import argparse
import json
import os
import sys
import numpy as np
from scipy.ndimage import gaussian_filter1d

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))

IK_BASE = os.path.join(
    WORKSPACE,
    "dataset_processing/opensim_ik/full_trajectories/ik_full_trajectory_csv"
)
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config_real.json")
CSV_FILENAME = "ik_kinematics_v3.csv"

SEGMENT_NAMES = ["picking", "displacing", "placing"]

REST_FRACTION = 0.05
MIN_MOTION_DURATION_S = 1.0
VAR_WINDOW_S = 0.4
THRESH_VAR_M = 0.04
MIN_FUMBLE_S = 0.1

def parse_csv(filepath: str) -> tuple[np.ndarray, list[str]]:
    with open(filepath, "r") as fh:
        lines = fh.readlines()
    if not lines:
        raise ValueError("Trajectory CSV file is empty.")
    col_names = lines[0].strip().split(",")
    rows = [[float(x) for x in line.strip().split(",")] for line in lines[1:] if line.strip()]
    return np.array(rows), col_names

def load_config(path: str) -> dict:
    with open(path, "r") as fh:
        return json.load(fh)

def save_config(path: str, cfg: dict) -> None:
    with open(path, "w") as fh:
        json.dump(cfg, fh, indent=4, ensure_ascii=False)
    print(f"  Configuration saved -> {path}")

def build_entry(csv_path: str, root: str, segments: list[tuple[float, float]]) -> dict:
    mot_path = csv_path.replace("ik_full_trajectory_csv", "ik_full_trajectory").replace(".csv", ".mot")
    rel_name = os.path.relpath(mot_path, root)
    return {
        "path": rel_name,
        "name": rel_name,
        "segments": [
            {"start": s, "end": e, "name": name}
            for (s, e), name in zip(segments, SEGMENT_NAMES)
        ],
    }

def process_csv(csv_path: str, verbose: bool = True) -> list[tuple[float, float]] | None:
    if verbose:
        print(f"\n{'='*60}\nProcessing trajectory: {csv_path}")

    if not os.path.exists(csv_path):
        print("  [SKIP] Trajectory file not found.")
        return None

    try:
        data, col_names = parse_csv(csv_path)
    except Exception as exc:
        print(f"  [ERROR] Failed to parse trajectory CSV: {exc}")
        return None

    t = data[:, col_names.index("Time")]
    x = data[:, col_names.index("TCP_R_Robot_X")]
    y = data[:, col_names.index("TCP_R_Robot_Y")]
    z = data[:, col_names.index("TCP_R_Robot_Z")]

    dt_med = float(np.median(np.diff(t)))
    dt = np.diff(t)
    dt[dt == 0] = 1e-9
    dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
    speed = np.zeros(len(t))
    speed[:-1] = np.sqrt((dx / dt)**2 + (dy / dt)**2 + (dz / dt)**2)
    speed[-1] = speed[-2]

    thresh = REST_FRACTION * speed.max()
    is_moving = speed > thresh
    intervals = []
    start = None
    for i, mv in enumerate(is_moving):
        if mv and start is None:
            start = i
        elif not mv and start is not None:
            intervals.append((start, i - 1, t[i - 1] - t[start]))
            start = None
    if start is not None:
        intervals.append((start, len(t) - 1, t[-1] - t[start]))

    merged_intervals = []
    for it in intervals:
        if not merged_intervals:
            merged_intervals.append(it)
        else:
            last = merged_intervals[-1]
            if t[it[0]] - t[last[1]] < 0.5:
                merged_intervals[-1] = (last[0], it[1], t[it[1]] - t[last[0]])
            else:
                merged_intervals.append(it)

    valid_intervals = [mi for mi in merged_intervals if mi[2] >= MIN_MOTION_DURATION_S]
    if not valid_intervals:
        print("  [ERROR] No valid motion burst detected.")
        return None
    best = max(valid_intervals, key=lambda i: i[2])
    i_start, i_end = best[0], best[1]

    if verbose:
        print(f"  Detected motion burst: {t[i_start]:.3f}s - {t[i_end]:.3f}s")

    window_samples = max(1, int(VAR_WINDOW_S / dt_med))
    spatial_var = np.zeros(len(t))
    for i in range(len(t)):
        s_idx = max(0, i - window_samples // 2)
        e_idx = min(len(t), i + window_samples // 2)
        wx, wy, wz = x[s_idx:e_idx], y[s_idx:e_idx], z[s_idx:e_idx]
        spatial_var[i] = np.sqrt(np.std(wx)**2 + np.std(wy)**2 + np.std(wz)**2)

    dist_xy = np.sqrt(x**2 + y**2)
    d_dist = np.zeros(len(t))
    d_dist[:-1] = np.diff(dist_xy) / dt
    d_dist[-1] = d_dist[-2]
    sm_d_dist = gaussian_filter1d(d_dist, sigma=0.2 / dt_med)

    seg_d = sm_d_dist[i_start:i_end + 1]
    peak_away_idx = i_start + np.argmax(seg_d)

    in_zone = False
    zones = []
    zone_start = None

    for i in range(i_start, i_end + 1):
        if spatial_var[i] < THRESH_VAR_M and not in_zone:
            in_zone = True
            zone_start = i
        elif spatial_var[i] >= THRESH_VAR_M and in_zone:
            in_zone = False
            zones.append((zone_start, i))
            zone_start = None

    if in_zone:
        zones.append((zone_start, i_end))

    zone_after_away = None
    for z_idx in zones:
        if t[z_idx[1]] > t[peak_away_idx] and t[z_idx[1]] - t[z_idx[0]] > MIN_FUMBLE_S:
            zone_after_away = z_idx
            break

    zone_before_towards = None
    if zone_after_away:
        for z_idx in zones:
            if z_idx[0] > zone_after_away[1] and t[z_idx[1]] - t[z_idx[0]] > MIN_FUMBLE_S:
                zone_before_towards = z_idx
                break

    if not zone_after_away or not zone_before_towards:
        print("  [ERROR] Could not find robust fumbling zones matching motion constraints.")
        return None

    b1 = zone_after_away[1]
    b2 = zone_before_towards[1]

    segments = [
        (round(t[i_start], 4), round(t[b1], 4)),
        (round(t[b1], 4), round(t[b2], 4)),
        (round(t[b2], 4), round(t[i_end], 4))
    ]

    if verbose:
        print(f"  Directionality peak AWAY: {t[peak_away_idx]:.3f}s")
        print(f"  Fumbling Zone 1 (End Picking): {t[zone_after_away[0]]:.3f}s - {t[zone_after_away[1]]:.3f}s")
        print(f"  Fumbling Zone 2 (End Displace): {t[zone_before_towards[0]]:.3f}s - {t[zone_before_towards[1]]:.3f}s")
        print("  -> Segments:")
        for (s, e), name in zip(segments, SEGMENT_NAMES):
            print(f"       {name:12s}: {s:.4f}s - {e:.4f}s  (duration={e-s:.4f}s)")

    return segments

def main():
    parser = argparse.ArgumentParser(description="Segment IK trajectories based on spatial variance and directionality.")
    parser.add_argument("--date", default=None)
    parser.add_argument("--version", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sessions = []
    if args.date and args.version:
        csv_path = os.path.join(IK_BASE, args.date, args.version, CSV_FILENAME)
        sessions = [(args.date, args.version, csv_path)]
    elif args.date:
        date_dir = os.path.join(IK_BASE, args.date)
        for v in sorted(os.listdir(date_dir)):
            csv_path = os.path.join(date_dir, v, CSV_FILENAME)
            if os.path.isfile(csv_path):
                sessions.append((args.date, v, csv_path))
    else:
        for date_name in sorted(os.listdir(IK_BASE)):
            date_dir = os.path.join(IK_BASE, date_name)
            if not os.path.isdir(date_dir):
                continue
            for v in sorted(os.listdir(date_dir)):
                csv_path = os.path.join(date_dir, v, CSV_FILENAME)
                if os.path.isfile(csv_path):
                    sessions.append((date_name, v, csv_path))

    if not sessions:
        print("[ERROR] No trajectory CSV files found.")
        sys.exit(1)

    results = []
    skipped = []

    for _, _, csv_path in sessions:
        segs = process_csv(csv_path, verbose=True)
        if segs is None:
            skipped.append(csv_path)
        else:
            results.append(build_entry(csv_path, SCRIPT_DIR, segs))

    print(f"\n{'='*60}")
    print(f"Successfully processed : {len(results)}")
    print(f"Skipped / errors       : {len(skipped)}")

    if args.dry_run:
        print("\n[DRY-RUN] Config file was NOT modified.")
        return

    if not results:
        return

    cfg = load_config(CONFIG_PATH) if os.path.exists(CONFIG_PATH) else {"archivos": []}
    existing = {e.get("path", e.get("ruta", "")): e for e in cfg.get("archivos", [])}
    for entry in results:
        existing[entry["path"]] = entry
    cfg["archivos"] = list(existing.values())
    save_config(CONFIG_PATH, cfg)
    print("\nDone ✓")

if __name__ == "__main__":
    main()

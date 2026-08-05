import csv
import math
import os
import shutil
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)
import solve_human_robot_retargeting as csc

def get_pt(row, name):
    return [float(row[f"{name}_x"]), float(row[f"{name}_y"]), float(row[f"{name}_z"])]

def angle_between(v1, v2):
    v1_u = csc.norm(v1)
    v2_u = csc.norm(v2)
    cos_theta = max(min(csc.dot(v1_u, v2_u), 1.0), -1.0)
    return math.acos(cos_theta)

def process_and_apply_offset():
    base_dir = os.path.abspath(os.path.join(SCRIPT_DIR, "../opensim_ik/segmented_trajectories/joint_csv_transformed"))
    target_files = ["displacing.csv", "picking.csv", "placing.csv"]

    discovered_files = 0
    processed_files = 0

    print(f"Scanning directory: {base_dir}")

    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file in target_files:
                discovered_files += 1
                csv_file = os.path.join(root, file)

                try:
                    with open(csv_file, mode='r', newline='', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        fieldnames = reader.fieldnames
                        if not fieldnames or 'robot_tcp_target_z' not in fieldnames:
                            continue
                        rows = list(reader)

                    if not rows:
                        continue

                    min_tcp_z = float('inf')
                    min_row_idx = -1

                    for i, row in enumerate(rows):
                        try:
                            tcp_z = float(row['robot_tcp_target_z'])
                            if tcp_z < min_tcp_z:
                                min_tcp_z = tcp_z
                                min_row_idx = i
                        except ValueError:
                            pass

                    if min_row_idx != -1:
                        processed_files += 1
                        min_row = rows[min_row_idx]

                        TCP_orig = get_pt(min_row, 'robot_tcp_target')
                        P = [0.0, 0.0, 0.0]
                        H_hum = [float(min_row['shoulder_x']), float(min_row['shoulder_y']), float(min_row['shoulder_z'])]
                        M_hum = [float(min_row['wrist_x']), float(min_row['wrist_y']), float(min_row['wrist_z'])]

                        P_H = H_hum
                        H_M = [M_hum[j] - H_hum[j] for j in range(3)]
                        theta_hum = angle_between(P_H, H_M)

                        H_rob = get_pt(min_row, 'robot_shoulder')
                        C_rot = get_pt(min_row, 'robot_elbow_rotated')
                        W1_orig = get_pt(min_row, 'gripper_wrist_1')

                        R = csc.dist(P, TCP_orig)
                        if R == 0:
                            R = 1e-6

                        phi = math.atan2(TCP_orig[1], TCP_orig[0])

                        alpha_min_val = 0.2 / R
                        alpha_min_val = max(min(alpha_min_val, 1.0), -1.0)
                        alpha_min = math.asin(alpha_min_val)

                        best_alpha = alpha_min
                        min_error = float('inf')
                        best_delta = [0.0, 0.0, 0.0]

                        num_steps = 1000
                        for step in range(num_steps + 1):
                            alpha = alpha_min + (math.pi / 2 - alpha_min) * (step / num_steps)
                            TCP_cand = [
                                R * math.cos(alpha) * math.cos(phi),
                                R * math.cos(alpha) * math.sin(phi),
                                R * math.sin(alpha)
                            ]

                            delta = [TCP_cand[j] - TCP_orig[j] for j in range(3)]
                            W1_cand = [W1_orig[j] + delta[j] for j in range(3)]
                            C_rot_cand = [C_rot[j] + delta[j] for j in range(3)]

                            dist_HW = csc.dist(H_rob, W1_cand)
                            if dist_HW > csc.A2 + csc.A3:
                                continue

                            try:
                                C_cand = csc.step7_final_elbow(H_rob, W1_cand, C_rot_cand)
                                H_C = [C_cand[j] - H_rob[j] for j in range(3)]
                                C_W = [W1_cand[j] - C_cand[j] for j in range(3)]
                                theta_rob = angle_between(H_C, C_W)

                                error = abs(theta_hum - theta_rob)
                                if error < min_error:
                                    min_error = error
                                    best_alpha = alpha
                                    best_delta = delta
                            except Exception:
                                pass

                        if min_error == float('inf'):
                            print(f"⚠️ No valid trajectory solution found for {csv_file}")
                            best_delta = [0.0, 0.0, 0.0]

                        print(f"[{file}] min_z: {min_tcp_z:.3f}m | alpha_opt: {math.degrees(best_alpha):.2f}° | Z_new: {TCP_orig[2]+best_delta[2]:.3f}m | Min angle error: {math.degrees(min_error):.2f}°")

                        new_columns = [
                            'tcp_elevated_x', 'tcp_elevated_y', 'tcp_elevated_z',
                            'tool0_elevated_x', 'tool0_elevated_y', 'tool0_elevated_z',
                            'wrist_1_elevated_x', 'wrist_1_elevated_y', 'wrist_1_elevated_z',
                            'wrist_2_elevated_x', 'wrist_2_elevated_y', 'wrist_2_elevated_z',
                            'wrist_3_elevated_x', 'wrist_3_elevated_y', 'wrist_3_elevated_z',
                            'elbow_elevated_x', 'elbow_elevated_y', 'elbow_elevated_z'
                        ]

                        new_fieldnames = list(fieldnames)
                        for col in new_columns:
                            if col not in new_fieldnames:
                                new_fieldnames.append(col)

                        for row in rows:
                            try:
                                H_rob = get_pt(row, 'robot_shoulder')
                                C_rot = get_pt(row, 'robot_elbow_rotated')

                                tcp_o = get_pt(row, 'robot_tcp_target')
                                tool0_o = get_pt(row, 'robot_tool0')
                                w1_o = get_pt(row, 'gripper_wrist_1')
                                w2_o = get_pt(row, 'gripper_wrist_2')
                                w3_o = get_pt(row, 'gripper_wrist_3')

                                row['tcp_elevated_x'], row['tcp_elevated_y'], row['tcp_elevated_z'] = [tcp_o[j] + best_delta[j] for j in range(3)]
                                row['tool0_elevated_x'], row['tool0_elevated_y'], row['tool0_elevated_z'] = [tool0_o[j] + best_delta[j] for j in range(3)]

                                w1_elevada = [w1_o[j] + best_delta[j] for j in range(3)]
                                row['wrist_1_elevated_x'], row['wrist_1_elevated_y'], row['wrist_1_elevated_z'] = w1_elevada

                                row['wrist_2_elevated_x'], row['wrist_2_elevated_y'], row['wrist_2_elevated_z'] = [w2_o[j] + best_delta[j] for j in range(3)]
                                row['wrist_3_elevated_x'], row['wrist_3_elevated_y'], row['wrist_3_elevated_z'] = [w3_o[j] + best_delta[j] for j in range(3)]

                                C_rot_elevado = [C_rot[j] + best_delta[j] for j in range(3)]
                                C_def = csc.step7_final_elbow(H_rob, w1_elevada, C_rot_elevado)
                                row['elbow_elevated_x'], row['elbow_elevated_y'], row['elbow_elevated_z'] = C_def

                            except (ValueError, TypeError, KeyError):
                                for c in new_columns:
                                    row[c] = ''

                        temp_file = csv_file + '.tmp'
                        with open(temp_file, mode='w', newline='', encoding='utf-8') as f:
                            writer = csv.DictWriter(f, fieldnames=new_fieldnames)
                            writer.writeheader()
                            writer.writerows(rows)

                        shutil.move(temp_file, csv_file)

                        path_parts = os.path.normpath(csv_file).split(os.sep)
                        session = path_parts[-3]
                        version = path_parts[-2]
                        filename = path_parts[-1]

                        traj_name = filename.replace('.csv', '')
                        output_base_dir = os.path.abspath(os.path.join(SCRIPT_DIR, "../../data/intermediate_retargeted_dataset/optuna_runs"))
                        output_dir = os.path.join(output_base_dir, session, version, traj_name)
                        os.makedirs(output_dir, exist_ok=True)
                        output_file_path = os.path.join(output_dir, filename)

                        output_fieldnames = [
                            'Time',
                            'robot_shoulder_x', 'robot_shoulder_y', 'robot_shoulder_z',
                            'robot_elbow_def_x', 'robot_elbow_def_y', 'robot_elbow_def_z',
                            'gripper_wrist_1_x', 'gripper_wrist_1_y', 'gripper_wrist_1_z',
                            'gripper_wrist_2_x', 'gripper_wrist_2_y', 'gripper_wrist_2_z',
                            'gripper_wrist_3_x', 'gripper_wrist_3_y', 'gripper_wrist_3_z',
                            'robot_tool0_x', 'robot_tool0_y', 'robot_tool0_z',
                            'robot_tcp_target_x', 'robot_tcp_target_y', 'robot_tcp_target_z'
                        ]

                        output_rows = []
                        for r in rows:
                            out_row = {
                                'Time': r.get('Time', ''),
                                'robot_shoulder_x': r.get('robot_shoulder_x', ''),
                                'robot_shoulder_y': r.get('robot_shoulder_y', ''),
                                'robot_shoulder_z': r.get('robot_shoulder_z', ''),
                                'robot_elbow_def_x': r.get('elbow_elevated_x', ''),
                                'robot_elbow_def_y': r.get('elbow_elevated_y', ''),
                                'robot_elbow_def_z': r.get('elbow_elevated_z', ''),
                                'gripper_wrist_1_x': r.get('wrist_1_elevated_x', ''),
                                'gripper_wrist_1_y': r.get('wrist_1_elevated_y', ''),
                                'gripper_wrist_1_z': r.get('wrist_1_elevated_z', ''),
                                'gripper_wrist_2_x': r.get('wrist_2_elevated_x', ''),
                                'gripper_wrist_2_y': r.get('wrist_2_elevated_y', ''),
                                'gripper_wrist_2_z': r.get('wrist_2_elevated_z', ''),
                                'gripper_wrist_3_x': r.get('wrist_3_elevated_x', ''),
                                'gripper_wrist_3_y': r.get('wrist_3_elevated_y', ''),
                                'gripper_wrist_3_z': r.get('wrist_3_elevated_z', ''),
                                'robot_tool0_x': r.get('tool0_elevated_x', ''),
                                'robot_tool0_y': r.get('tool0_elevated_y', ''),
                                'robot_tool0_z': r.get('tool0_elevated_z', ''),
                                'robot_tcp_target_x': r.get('tcp_elevated_x', ''),
                                'robot_tcp_target_y': r.get('tcp_elevated_y', ''),
                                'robot_tcp_target_z': r.get('tcp_elevated_z', ''),
                            }
                            output_rows.append(out_row)

                        with open(output_file_path, 'w', newline='', encoding='utf-8') as f_out:
                            writer_out = csv.DictWriter(f_out, fieldnames=output_fieldnames)
                            writer_out.writeheader()
                            writer_out.writerows(output_rows)

                except Exception as e:
                    import traceback
                    print(f"Error processing {csv_file}: {e}")
                    traceback.print_exc()

    print(f"\nProcessing Summary:")
    print(f"Files discovered: {discovered_files}")
    print(f"Files processed successfully: {processed_files}")

if __name__ == "__main__":
    process_and_apply_offset()

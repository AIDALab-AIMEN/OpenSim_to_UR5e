import csv
import math
import os
import random
import shutil

from core.project_point_onto_plane import find_point_on_plane

# ── Math Utilities ────────────────────────────────────────────────────────────
def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

def norm(v):
    n = dist((0, 0, 0), v)
    return [0.0, 0.0, 0.0] if n < 1e-9 else [x / n for x in v]

# ── UR5e DH Parameters (Kinematic Constants) ─────────────────────────────────
D1, A2, A3 = 0.1625, 0.425, 0.3922
D4, D5, D6 = 0.1333, 0.0997, 0.0996

# =============================================================================
# STEP 0 – Proportion Scale Factor k
# =============================================================================
def step0_scale_factor(rows):
    """Calculates l1_max, l2_max, and proportional scaling factor k across dataset rows."""
    l1_max = l2_max = 0.0
    for row in rows:
        P = (float(row['Pelvis_Robot_X']), float(row['Pelvis_Robot_Y']), float(row['Pelvis_Robot_Z']))
        T = (float(row['Torso_Robot_X']), float(row['Torso_Robot_Y']), float(row['Torso_Robot_Z']))
        S = (float(row['Hombro_R_Robot_X']), float(row['Hombro_R_Robot_Y']), float(row['Hombro_R_Robot_Z']))
        C = (float(row['Codo_R_Robot_X']), float(row['Codo_R_Robot_Y']), float(row['Codo_R_Robot_Z']))
        W = (float(row['Muneca_R_Robot_X']), float(row['Muneca_R_Robot_Y']), float(row['Muneca_R_Robot_Z']))
        l1 = dist(P, T) + dist(T, S)
        l2 = dist(S, C) + dist(C, W)
        l1_max = max(l1_max, l1)
        l2_max = max(l2_max, l2)
    L_robot = D1 + A2 + A3
    k = L_robot / (l1_max + l2_max)
    print(f"L1_max={l1_max:.6f}  L2_max={l2_max:.6f}  k={k:.6f}")
    return l1_max, l2_max, k

# =============================================================================
# STEP 1 – Virtual Shoulder Intersection (Circle Intersection on P-W-S Plane)
# =============================================================================
def step1_auxiliar_shoulder(P, W, S, l1_max, l2_max):
    """
    Returns S_new: point on P-W-S plane maximizing reach while maintaining
    |P->S_new| = l1_max and |S_new->W| = l2_max.
    Also returns plane basis: u, v, d (distance P->W).
    """
    PW = [w - p for p, w in zip(P, W)]
    d = dist(P, W)
    if d == 0:
        PS = [s - p for p, s in zip(P, S)]
        ds = dist(P, S)
        if ds > 0:
            S_new = [P[i] + (PS[i] / ds) * l1_max for i in range(3)]
        else:
            S_new = [P[0], P[1], P[2] + l1_max]
        return S_new, None, None, 0.0
    u = [pw / d for pw in PW]
    PS = [s - p for p, s in zip(P, S)]
    sx = dot(PS, u)
    v_dir = [ps - sx * ui for ps, ui in zip(PS, u)]
    vn = dist((0, 0, 0), v_dir)
    if vn < 1e-6:
        perp = [1, 0, 0] if abs(u[0]) < 0.9 else [0, 1, 0]
        dv = dot(u, perp)
        v_dir = [p - dv * ui for p, ui in zip(perp, u)]
        vn = dist((0, 0, 0), v_dir)
    v = [vd / vn for vd in v_dir]
    x = (l1_max**2 - l2_max**2 + d**2) / (2 * d)
    y = math.sqrt(max(0.0, l1_max**2 - x**2))
    S_new = [P[i] + x * u[i] + y * v[i] for i in range(3)]
    return S_new, u, v, d

# =============================================================================
# STEP 2 – Rotation to Vertical Motion Plane + Wrist->TCP Vector Alignment
# =============================================================================
def step2_rotate_to_vertical(P, W, S, TCP, S_new, u, v, d):
    """Rotates P-S_new-W plane to align vertically with horizontal normal vector."""
    if d == 0:
        V_tcp = [TCP[i] - W[i] for i in range(3)]
        return S_new[:], list(TCP), V_tcp, V_tcp[:], 0.0, 0.0, 0.0, [0, 0, 1]

    n = cross(u, v)
    n_vert_raw = cross(u, [0, 0, 1])
    if dist((0, 0, 0), n_vert_raw) < 1e-6:
        v_vert = v
        n_vert_actual = n
    else:
        n_vert = norm(n_vert_raw)
        v_vert = norm(cross(n_vert, u))
        if dot(v_vert, v) < 0:
            v_vert = [-a for a in v_vert]
        n_vert_actual = cross(u, v_vert)

    S_new_rot = find_point_on_plane(P, W, dist(S, P), dist(W, S), n_vert_actual, S_new)

    if not S_new_rot[0] / u[0] == S_new_rot[1] / u[1] and abs(S_new_rot[0] / u[0] - S_new_rot[1] / u[1]) < 1e-6:
        S_new_rot[1] = S_new_rot[0] * (u[1] / u[0])
    else:
        print(f"Warning: S_new_rot is not exactly aligned with u (error: {abs(S_new_rot[0]/u[0] - S_new_rot[1]/u[1])}).")

    V_tcp = [TCP[i] - W[i] for i in range(3)]
    c_u = dot(V_tcp, u)
    c_v = dot(V_tcp, v)
    c_n = dot(V_tcp, n)
    V_tcp_rot = [c_u * u[i] + c_v * v_vert[i] + c_n * n_vert_actual[i] for i in range(3)]
    TCP_rot = [W[i] + V_tcp_rot[i] for i in range(3)]

    return S_new_rot, TCP_rot, V_tcp, V_tcp_rot, c_u, c_v, c_n, n_vert_actual

# =============================================================================
# STEP 3 – Wrist->TCP Vector Angles in Rotated Plane
# =============================================================================
def step3_tcp_angles(c_u, c_v, c_n):
    """Calculates projection angles of Wrist->TCP vector in local basis."""
    mag_uv = math.sqrt(c_u**2 + c_v**2)
    ruv = math.atan2(c_v, c_u)
    rudeg = math.degrees(ruv)
    rperp = math.atan2(c_n, mag_uv)
    rpdeg = math.degrees(rperp)
    rufv = math.atan2(c_u, c_v)
    rvdeg = math.degrees(rufv)
    return ruv, rudeg, rperp, rpdeg, rufv, rvdeg

# =============================================================================
# STEP 4 – Proximal Robot Chain Placement (Base->Shoulder->Elbow->Wrist 1)
# =============================================================================
def step4_robot_arm(P, S_new_rot, W):
    """Positions H_rob, C_rob, W1_rob along rotated plane according to DH lengths."""
    H_rob = [P[0], P[1], P[2] + D1]
    u_up = norm([S_new_rot[i] - P[i] for i in range(3)])
    C_rob = [H_rob[i] + A2 * u_up[i] for i in range(3)]
    u_fore = norm([W[i] - S_new_rot[i] for i in range(3)])
    W1_rob = [C_rob[i] + A3 * u_fore[i] for i in range(3)]
    return H_rob, C_rob, W1_rob, u_fore

# =============================================================================
# STEP 5 – Wrist Orientation Chain (W1->W2->W3->TCP_ik) using DH Offsets
# =============================================================================
def step5_robot_wrists(W1_rob, V_tcp_rot, u_forearm, H_rob, C_rob):
    """Positions W2, W3, and TCP_ik relative to W1_rob."""
    vmag = dist((0, 0, 0), V_tcp_rot)
    z_tcp = ([x / vmag for x in V_tcp_rot] if vmag > 1e-9 else u_forearm)

    vec_c_w1 = norm([W1_rob[i] - C_rob[i] for i in range(3)])
    vec_c_h = norm([H_rob[i] - C_rob[i] for i in range(3)])
    n_w2_raw = cross(vec_c_w1, vec_c_h)

    if dist((0, 0, 0), n_w2_raw) < 1e-6:
        n_w2 = [0.0, 0.0, 1.0]
    else:
        n_w2 = norm(n_w2_raw)

    W2_rob = [W1_rob[i] + D4 * n_w2[i] for i in range(3)]
    xw_raw = cross(z_tcp, n_w2)
    xm = dist((0, 0, 0), xw_raw)
    if xm < 1e-9:
        xw_raw = cross(z_tcp, u_forearm)
        xm = dist((0, 0, 0), xw_raw)
        if xm < 1e-9:
            xw_raw = cross(z_tcp, [0, 1, 0])
            xm = dist((0, 0, 0), xw_raw)
    x_w = [x / xm for x in xw_raw]
    W3_rob = [W2_rob[i] + D5 * x_w[i] for i in range(3)]
    TCP_ik = [W3_rob[i] + D6 * z_tcp[i] for i in range(3)]
    return W2_rob, W3_rob, TCP_ik, z_tcp

# =============================================================================
# STEP 6 – Rigid Wrist Anchoring to Reference TCP
# =============================================================================
def step6_anchor_wrists(W1_rob, W2_rob, W3_rob, TCP_ik, TCP_ref):
    """Translates W1/W2/W3 so that TCP_ik aligns with TCP_ref."""
    delta = [TCP_ref[i] - TCP_ik[i] for i in range(3)]
    W1f = [W1_rob[i] + delta[i] for i in range(3)]
    W2f = [W2_rob[i] + delta[i] for i in range(3)]
    W3f = [W3_rob[i] + delta[i] for i in range(3)]
    return W1f, W2f, W3f, delta

# =============================================================================
# STEP 7 – Final Elbow Solution (Vertical Circle Intersection)
# =============================================================================
def step7_final_elbow(H_rob, W1_final, C_rob):
    """Solves final elbow position C_rot on vertical plane containing H_rob and W1_final."""
    u = [W1_final[i] - H_rob[i] for i in range(2)]
    u = [u[0], u[1], 0.0]
    u = norm(u)
    perp_ground = [0.0, 0.0, 1.0]
    v = norm(cross(perp_ground, u))

    C_rot = find_point_on_plane(H_rob, W1_final, A2, A3, v, C_rob)

    if abs(C_rot[0] / u[0] - C_rot[1] / u[1]) < 1e-6:
        C_rot[1] = C_rot[0] / u[0] * u[1]
    else:
        print("Error: C_rot is not aligned with u direction.")
        print(C_rot)

    return C_rot

FIELDNAMES = [
    'Time', 'pelvis_x', 'pelvis_y', 'pelvis_z',
    'shoulder_x', 'shoulder_y', 'shoulder_z',
    'auxiliar_shoulder_x', 'auxiliar_shoulder_y', 'auxiliar_shoulder_z',
    'auxiliar_vertical_shoulder_x', 'auxiliar_vertical_shoulder_y', 'auxiliar_vertical_shoulder_z',
    'wrist_x', 'wrist_y', 'wrist_z', 'tcp_x', 'tcp_y', 'tcp_z',
    'tcp_vertical_x', 'tcp_vertical_y', 'tcp_vertical_z',
    'vector_wrist_tcp_x', 'vector_wrist_tcp_y', 'vector_wrist_tcp_z',
    'vector_wrist_tcp_vertical_x', 'vector_wrist_tcp_vertical_y', 'vector_wrist_tcp_vertical_z',
    'comp_tcp_u', 'comp_tcp_v', 'comp_tcp_n',
    'theta_uv_rad', 'theta_uv_deg', 'theta_perp_rad', 'theta_perp_deg',
    'theta_u_from_v_rad', 'theta_u_from_v_deg',
    'robot_shoulder_x', 'robot_shoulder_y', 'robot_shoulder_z',
    'robot_elbow_x', 'robot_elbow_y', 'robot_elbow_z',
    'robot_wrist_1_x', 'robot_wrist_1_y', 'robot_wrist_1_z',
    'robot_wrist_2_x', 'robot_wrist_2_y', 'robot_wrist_2_z',
    'robot_wrist_3_x', 'robot_wrist_3_y', 'robot_wrist_3_z',
    'robot_tcp_ik_x', 'robot_tcp_ik_y', 'robot_tcp_ik_z',
    'robot_tcp_target_x', 'robot_tcp_target_y', 'robot_tcp_target_z',
    'wrist_translation_x', 'wrist_translation_y', 'wrist_translation_z',
    'robot_wrist_1_final_x', 'robot_wrist_1_final_y', 'robot_wrist_1_final_z',
    'robot_wrist_2_final_x', 'robot_wrist_2_final_y', 'robot_wrist_2_final_z',
    'robot_wrist_3_final_x', 'robot_wrist_3_final_y', 'robot_wrist_3_final_z',
    'robot_elbow_rotated_x', 'robot_elbow_rotated_y', 'robot_elbow_rotated_z',
    'robot_tool0_x', 'robot_tool0_y', 'robot_tool0_z',
    'gripper_wrist_1_x', 'gripper_wrist_1_y', 'gripper_wrist_1_z',
    'gripper_wrist_2_x', 'gripper_wrist_2_y', 'gripper_wrist_2_z',
    'gripper_wrist_3_x', 'gripper_wrist_3_y', 'gripper_wrist_3_z',
    'robot_elbow_def_x', 'robot_elbow_def_y', 'robot_elbow_def_z',
    'wrist_translation_def_x', 'wrist_translation_def_y', 'wrist_translation_def_z',
]

def calculate_correction(input_file, output_file):
    with open(input_file, 'r') as f:
        rows = list(csv.DictReader(f))

    l1_max, l2_max, k_prop = step0_scale_factor(rows)

    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()

        for row in rows:
            P = (float(row['Pelvis_Robot_X']), float(row['Pelvis_Robot_Y']), float(row['Pelvis_Robot_Z']))
            W = (float(row['Muneca_R_Robot_X']), float(row['Muneca_R_Robot_Y']), float(row['Muneca_R_Robot_Z']))
            S = (float(row['Hombro_R_Robot_X']), float(row['Hombro_R_Robot_Y']), float(row['Hombro_R_Robot_Z']))
            TCP = (float(row['TCP_R_Robot_X']), float(row['TCP_R_Robot_Y']), float(row['TCP_R_Robot_Z']))

            S_new, u, v, d = step1_auxiliar_shoulder(P, W, S, l1_max, l2_max)
            S_new_rot, TCP_rot, V_tcp, V_tcp_rot, c_u, c_v, c_n, n_vert = \
                step2_rotate_to_vertical(P, W, S, TCP, S_new, u, v, d)
            tuv, tudeg, tp, tpdeg, tfv, tfdeg = step3_tcp_angles(c_u, c_v, c_n)
            H_rob, C_rob, W1_rob, u_fore = step4_robot_arm(P, S_new_rot, W)
            W2_rob, W3_rob, TCP_ik, z_tcp = step5_robot_wrists(W1_rob, V_tcp_rot, u_fore, H_rob, C_rob)
            TCP_ref = [P[i] + k_prop * (TCP_rot[i] - P[i]) for i in range(3)]
            W1f, W2f, W3f, delta = step6_anchor_wrists(W1_rob, W2_rob, W3_rob, TCP_ik, TCP_ref)
            C_rot = step7_final_elbow(H_rob, W1f, C_rob)

            tool0_target = [TCP_ref[i] for i in range(3)]
            TCP_ref = [TCP_ref[i] + 0.1386 * z_tcp[i] for i in range(3)]

            W1_def = W1f
            W2_def = W2f
            W3_def = W3f
            C_def = C_rot
            delta_def = [0 for _ in range(3)]

            def r(pt, i):
                return pt[i] - P[i]

            row_dict = {
                'Time': row['Time'],
                'pelvis_x': 0.0, 'pelvis_y': 0.0, 'pelvis_z': 0.0,
                'shoulder_x': r(S, 0), 'shoulder_y': r(S, 1), 'shoulder_z': r(S, 2),
                'auxiliar_shoulder_x': r(S_new, 0), 'auxiliar_shoulder_y': r(S_new, 1), 'auxiliar_shoulder_z': r(S_new, 2),
                'auxiliar_vertical_shoulder_x': r(S_new_rot, 0), 'auxiliar_vertical_shoulder_y': r(S_new_rot, 1), 'auxiliar_vertical_shoulder_z': r(S_new_rot, 2),
                'wrist_x': r(W, 0), 'wrist_y': r(W, 1), 'wrist_z': r(W, 2),
                'tcp_x': r(TCP, 0), 'tcp_y': r(TCP, 1), 'tcp_z': r(TCP, 2),
                'tcp_vertical_x': r(TCP_rot, 0), 'tcp_vertical_y': r(TCP_rot, 1), 'tcp_vertical_z': r(TCP_rot, 2),
                'vector_wrist_tcp_x': V_tcp[0], 'vector_wrist_tcp_y': V_tcp[1], 'vector_wrist_tcp_z': V_tcp[2],
                'vector_wrist_tcp_vertical_x': V_tcp_rot[0], 'vector_wrist_tcp_vertical_y': V_tcp_rot[1], 'vector_wrist_tcp_vertical_z': V_tcp_rot[2],
                'comp_tcp_u': c_u, 'comp_tcp_v': c_v, 'comp_tcp_n': c_n,
                'theta_uv_rad': tuv, 'theta_uv_deg': tudeg,
                'theta_perp_rad': tp, 'theta_perp_deg': tpdeg,
                'theta_u_from_v_rad': tfv, 'theta_u_from_v_deg': tfdeg,
                'robot_shoulder_x': r(H_rob, 0), 'robot_shoulder_y': r(H_rob, 1), 'robot_shoulder_z': r(H_rob, 2),
                'robot_elbow_x': r(C_rob, 0), 'robot_elbow_y': r(C_rob, 1), 'robot_elbow_z': r(C_rob, 2),
                'robot_wrist_1_x': r(W1_rob, 0), 'robot_wrist_1_y': r(W1_rob, 1), 'robot_wrist_1_z': r(W1_rob, 2),
                'robot_wrist_2_x': r(W2_rob, 0), 'robot_wrist_2_y': r(W2_rob, 1), 'robot_wrist_2_z': r(W2_rob, 2),
                'robot_wrist_3_x': r(W3_rob, 0), 'robot_wrist_3_y': r(W3_rob, 1), 'robot_wrist_3_z': r(W3_rob, 2),
                'robot_tcp_ik_x': r(TCP_ik, 0), 'robot_tcp_ik_y': r(TCP_ik, 1), 'robot_tcp_ik_z': r(TCP_ik, 2),
                'robot_tcp_target_x': r(TCP_ref, 0), 'robot_tcp_target_y': r(TCP_ref, 1), 'robot_tcp_target_z': r(TCP_ref, 2),
                'wrist_translation_x': delta[0], 'wrist_translation_y': delta[1], 'wrist_translation_z': delta[2],
                'robot_wrist_1_final_x': r(W1f, 0), 'robot_wrist_1_final_y': r(W1f, 1), 'robot_wrist_1_final_z': r(W1f, 2),
                'robot_wrist_2_final_x': r(W2f, 0), 'robot_wrist_2_final_y': r(W2f, 1), 'robot_wrist_2_final_z': r(W2f, 2),
                'robot_wrist_3_final_x': r(W3f, 0), 'robot_wrist_3_final_y': r(W3f, 1), 'robot_wrist_3_final_z': r(W3f, 2),
                'robot_elbow_rotated_x': r(C_rot, 0), 'robot_elbow_rotated_y': r(C_rot, 1), 'robot_elbow_rotated_z': r(C_rot, 2),
                'robot_tool0_x': r(tool0_target, 0), 'robot_tool0_y': r(tool0_target, 1), 'robot_tool0_z': r(tool0_target, 2),
                'gripper_wrist_1_x': r(W1_def, 0), 'gripper_wrist_1_y': r(W1_def, 1), 'gripper_wrist_1_z': r(W1_def, 2),
                'gripper_wrist_2_x': r(W2_def, 0), 'gripper_wrist_2_y': r(W2_def, 1), 'gripper_wrist_2_z': r(W2_def, 2),
                'gripper_wrist_3_x': r(W3_def, 0), 'gripper_wrist_3_y': r(W3_def, 1), 'gripper_wrist_3_z': r(W3_def, 2),
                'robot_elbow_def_x': r(C_def, 0), 'robot_elbow_def_y': r(C_def, 1), 'robot_elbow_def_z': r(C_def, 2),
                'wrist_translation_def_x': delta_def[0], 'wrist_translation_def_y': delta_def[1], 'wrist_translation_def_z': delta_def[2],
            }
            writer.writerow(row_dict)

    print(f"Saved primary retargeted CSV: {output_file}")

if __name__ == '__main__':
    sd = os.path.dirname(os.path.abspath(__file__))
    segmented = True
    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}

    for session, trial_versions in recording_sessions.items():
        if segmented:
            base_input_path = f"dataset_processing/opensim_ik/segmented_trajectories/joint_csv/{session}"
            auxiliary_path = f"dataset_processing/opensim_ik/segmented_trajectories/joint_csv_transformed/{session}"
            os.makedirs(auxiliary_path, exist_ok=True)
            output_path = f"data/intermediate_retargeted_dataset/optuna_runs/{session}"
            os.makedirs(output_path, exist_ok=True)
        else:
            base_input_path = f"dataset_processing/opensim_ik/full_trajectories/joint_csv/{session}"
            auxiliary_path = f"dataset_processing/opensim_ik/full_trajectories/joint_csv_transformed/{session}"
            os.makedirs(auxiliary_path, exist_ok=True)

        for idx in trial_versions:
            v_dir = f"v{idx:02d}"
            mkdir_path = os.path.join(auxiliary_path, v_dir)
            os.makedirs(mkdir_path, exist_ok=True)

            if segmented:
                mkdir_path = os.path.join(output_path, v_dir)
                os.makedirs(mkdir_path, exist_ok=True)
                file_names = [f"{v_dir}/displacing.csv", f"{v_dir}/picking.csv", f"{v_dir}/placing.csv"]
            else:
                file_names = [f"{v_dir}/ik_kinematics_v3.csv"]

            for file_name in file_names:
                input_file_path = os.path.join(base_input_path, file_name)
                auxiliary_file_path = os.path.join(auxiliary_path, file_name)

                if not os.path.exists(input_file_path):
                    continue

                calculate_correction(input_file_path, auxiliary_file_path)

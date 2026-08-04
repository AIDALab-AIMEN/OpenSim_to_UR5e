import sys
import os
import csv
import math
import numpy as np
import matplotlib.pyplot as plt

# Añadir el path para poder importar core
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../dataset_processing/kinematic_retargeting")))
from core.calculating_projection import encontrar_punto_en_plano

# ── Utilidades ────────────────────────────────────────────────────────────────
def dist(a,b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))
def dot(a,b):  return sum(x*y for x,y in zip(a,b))
def cross(a,b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def norm(v):
    n=dist((0,0,0),v); return [0.0,0.0,0.0] if n<1e-9 else [x/n for x in v]

# ── DH del UR5e (constantes) ──────────────────────────────────────────────────
D1,A2,A3 = 0.1625, 0.425, 0.3922
D4,D5,D6 = 0.1333, 0.0997, 0.0996

# =============================================================================
# FUNCIONES DE CALCULO COMUNES
# =============================================================================
def step0_scale_factor(rows):
    l1_max=l2_max=0.0
    for row in rows:
        P=(float(row['Pelvis_Robot_X']),float(row['Pelvis_Robot_Y']),float(row['Pelvis_Robot_Z']))
        T=(float(row['Torso_Robot_X']),float(row['Torso_Robot_Y']),float(row['Torso_Robot_Z']))
        S=(float(row['Hombro_R_Robot_X']),float(row['Hombro_R_Robot_Y']),float(row['Hombro_R_Robot_Z']))
        C=(float(row['Codo_R_Robot_X']),float(row['Codo_R_Robot_Y']),float(row['Codo_R_Robot_Z']))
        W=(float(row['Muneca_R_Robot_X']),float(row['Muneca_R_Robot_Y']),float(row['Muneca_R_Robot_Z']))
        l1=dist(P,T)+dist(T,S); l2=dist(S,C)+dist(C,W)
        l1_max=max(l1_max,l1); l2_max=max(l2_max,l2)
    L_robot=D1+A2+A3
    k=L_robot/(l1_max+l2_max)
    return l1_max, l2_max, k

def step1_false_shoulder(P, W, S, l1_max, l2_max):
    PW=[w-p for p,w in zip(P,W)]
    d=dist(P,W)
    if d==0:
        PS=[s-p for p,s in zip(P,S)]; ds=dist(P,S)
        if ds>0: S_new=[P[i]+(PS[i]/ds)*l1_max for i in range(3)]
        else:    S_new=[P[0],P[1],P[2]+l1_max]
        return S_new, None, None, 0.0
    u=[pw/d for pw in PW]
    PS=[s-p for p,s in zip(P,S)]
    sx=dot(PS,u)
    v_dir=[ps-sx*ui for ps,ui in zip(PS,u)]
    vn=dist((0,0,0),v_dir)
    if vn<1e-6:
        perp=[1,0,0] if abs(u[0])<0.9 else [0,1,0]
        dv=dot(u,perp)
        v_dir=[p-dv*ui for p,ui in zip(perp,u)]; vn=dist((0,0,0),v_dir)
    v=[vd/vn for vd in v_dir]
    x=(l1_max**2-l2_max**2+d**2)/(2*d)
    y=math.sqrt(max(0.0, l1_max**2-x**2))
    S_new=[P[i]+x*u[i]+y*v[i] for i in range(3)]
    return S_new, u, v, d

def step2_rotate_to_vertical(P, W, S, TCP, S_new, u, v, d):
    if d==0:
        V_tcp=[TCP[i]-W[i] for i in range(3)]
        return S_new[:],list(TCP),V_tcp,V_tcp[:],0.0,0.0,0.0,[0,0,1]
    n=cross(u,v)
    n_vert_raw=cross(u,[0,0,1])
    if dist((0,0,0),n_vert_raw)<1e-6:
        v_vert=v; n_vert_actual=n
    else:
        n_vert=norm(n_vert_raw)
        v_vert=norm(cross(n_vert,u))
        if dot(v_vert,v)<0: v_vert=[-a for a in v_vert]
        n_vert_actual=cross(u,v_vert)
    
    S_new_rot = encontrar_punto_en_plano(P, W, dist(S,P), dist(W,S), n_vert_actual, S_new)
    
    if not (abs(u[0]) > 1e-6 and abs(S_new_rot[0]/u[0] - S_new_rot[1]/(u[1] if u[1]!=0 else 1e-9)) < 1e-6):
        if abs(u[0]) > 1e-6:
            S_new_rot[1] = S_new_rot[0] * (u[1]/u[0])
            
    V_tcp=[TCP[i]-W[i] for i in range(3)]
    c_u=dot(V_tcp,u); c_v=dot(V_tcp,v); c_n=dot(V_tcp,n)
    V_tcp_rot=[c_u*u[i]+c_v*v_vert[i]+c_n*n_vert_actual[i] for i in range(3)]
    TCP_rot=[W[i]+V_tcp_rot[i] for i in range(3)]
    return S_new_rot, TCP_rot, V_tcp, V_tcp_rot, c_u, c_v, c_n, n_vert_actual

def step4_robot_arm(P, S_new_rot, W):
    H_rob=[P[0],P[1],P[2]+D1]
    u_up=norm([S_new_rot[i]-P[i] for i in range(3)])
    C_rob=[H_rob[i]+A2*u_up[i] for i in range(3)]
    u_fore=norm([W[i]-S_new_rot[i] for i in range(3)])
    W1_rob=[C_rob[i]+A3*u_fore[i] for i in range(3)]
    return H_rob, C_rob, W1_rob, u_fore

def step6_anchor_wrists(W1_rob, W2_rob, W3_rob, TCP_ik, TCP_ref):
    delta=[TCP_ref[i]-TCP_ik[i] for i in range(3)]
    W1f=[W1_rob[i]+delta[i] for i in range(3)]
    W2f=[W2_rob[i]+delta[i] for i in range(3)]
    W3f=[W3_rob[i]+delta[i] for i in range(3)]
    return W1f, W2f, W3f, delta

def step7_final_elbow(H_rob, W1_final, C_rob):
    u = [W1_final[i]-H_rob[i] for i in range(2)]
    u = [u[0], u[1], 0.0]
    u = norm(u)
    perp_suelo = [0.0, 0.0, 1.0]
    v = norm(cross(perp_suelo, u))
    
    C_rot = encontrar_punto_en_plano(H_rob, W1_final, A2, A3, v, C_rob)
    
    if abs(C_rot[0]/u[0] - C_rot[1]/(u[1] if u[1]!=0 else 1e-9)) < 1e-6:
        if abs(u[0]) > 1e-6:
            C_rot[1] = C_rot[0]/u[0] * u[1]
            
    return C_rot

# =============================================================================
# FUNCIONES STEP 5 DIFERENCIADAS
# =============================================================================

# Versión antigua (Incorrecta): usa n_vert_actual
def step5_robot_wrists_incorrect(W1_rob, V_tcp_rot, u_forearm, n_vert_actual, d):
    vmag=dist((0,0,0),V_tcp_rot)
    z_tcp=([x/vmag for x in V_tcp_rot] if vmag>1e-9 else u_forearm)
    n_w2=(n_vert_actual if d!=0 else [0.0,0.0,1.0])
    W2_rob=[W1_rob[i]+D4*n_w2[i] for i in range(3)]
    xw_raw=cross(z_tcp,n_w2); xm=dist((0,0,0),xw_raw)
    if xm<1e-9:
        xw_raw=cross(z_tcp,u_forearm); xm=dist((0,0,0),xw_raw)
        if xm<1e-9:
            xw_raw=cross(z_tcp,[0,1,0]); xm=dist((0,0,0),xw_raw)
    x_w=[x/xm for x in xw_raw]
    W3_rob=[W2_rob[i]+D5*x_w[i] for i in range(3)]
    TCP_ik=[W3_rob[i]+D6*z_tcp[i] for i in range(3)]
    return W2_rob, W3_rob, TCP_ik, z_tcp

# Versión -bk.py (Correcta para muñecas): usa producto vectorial C->W1 y C->H
def step5_robot_wrists_correct(W1_rob, V_tcp_rot, u_forearm, H_rob, C_rob):
    vmag=dist((0,0,0),V_tcp_rot)
    z_tcp=([x/vmag for x in V_tcp_rot] if vmag>1e-9 else u_forearm)
    vec_c_w1 = norm([W1_rob[i] - C_rob[i] for i in range(3)])
    vec_c_h  = norm([H_rob[i] - C_rob[i] for i in range(3)])
    n_w2_raw = cross(vec_c_w1, vec_c_h)
    
    if dist((0,0,0), n_w2_raw) < 1e-6:
        n_w2 = [0.0, 0.0, 1.0]
    else:
        n_w2 = norm(n_w2_raw)
        
    W2_rob=[W1_rob[i]+D4*n_w2[i] for i in range(3)]
    xw_raw=cross(z_tcp,n_w2); xm=dist((0,0,0),xw_raw)
    if xm<1e-9:
        xw_raw=cross(z_tcp,u_forearm); xm=dist((0,0,0),xw_raw)
        if xm<1e-9:
            xw_raw=cross(z_tcp,[0,1,0]); xm=dist((0,0,0),xw_raw)
    x_w=[x/xm for x in xw_raw]
    W3_rob=[W2_rob[i]+D5*x_w[i] for i in range(3)]
    TCP_ik=[W3_rob[i]+D6*z_tcp[i] for i in range(3)]
    return W2_rob, W3_rob, TCP_ik, z_tcp

# =============================================================================
# EXTRACCION DE ESTADOS PARA UN FRAME
# =============================================================================
def get_states(row, l1_max, l2_max, k_prop):
    P=(float(row['Pelvis_Robot_X']),float(row['Pelvis_Robot_Y']),float(row['Pelvis_Robot_Z']))
    W=(float(row['Muneca_R_Robot_X']),float(row['Muneca_R_Robot_Y']),float(row['Muneca_R_Robot_Z']))
    S=(float(row['Hombro_R_Robot_X']),float(row['Hombro_R_Robot_Y']),float(row['Hombro_R_Robot_Z']))
    TCP=(float(row['TCP_R_Robot_X']),float(row['TCP_R_Robot_Y']),float(row['TCP_R_Robot_Z']))

    # Cálculos comunes
    S_new, u, v, d = step1_false_shoulder(P,W,S,l1_max,l2_max)
    S_new_rot,TCP_rot,V_tcp,V_tcp_rot,c_u,c_v,c_n,n_vert = step2_rotate_to_vertical(P,W,S,TCP,S_new,u,v,d)
    H_rob,C_rob,W1_rob,u_fore = step4_robot_arm(P,S_new_rot,W)

    TCP_ref_orig=[P[i]+k_prop*(TCP_rot[i]-P[i]) for i in range(3)]
    
    # -------------------------------------------------------------------------
    # STATE 1: WRIST INCORRECTO (usando n_vert)
    # -------------------------------------------------------------------------
    W2_inc, W3_inc, TCP_ik_inc, z_tcp_inc = step5_robot_wrists_incorrect(W1_rob, V_tcp_rot, u_fore, n_vert, d)
    W1f_inc, W2f_inc, W3f_inc, _ = step6_anchor_wrists(W1_rob, W2_inc, W3_inc, TCP_ik_inc, TCP_ref_orig)
    C_rot_inc = step7_final_elbow(H_rob, W1f_inc, C_rob)
    
    tool0_target_inc = [TCP_ref_orig[i] - 0.1386 * z_tcp_inc[i] for i in range(3)]
    W1_1, W2_1, W3_1, _ = step6_anchor_wrists(W1_rob, W2_inc, W3_inc, TCP_ik_inc, tool0_target_inc)
    C_1 = step7_final_elbow(H_rob, W1_1, C_rot_inc)
    TCP_1 = TCP_ref_orig

    # -------------------------------------------------------------------------
    # STATE 2: WRIST CORRECTO (-bk.py)
    # -------------------------------------------------------------------------
    W2_corr, W3_corr, TCP_ik_corr, z_tcp_corr = step5_robot_wrists_correct(W1_rob, V_tcp_rot, u_fore, H_rob, C_rob)
    W1f_corr, W2f_corr, W3f_corr, _ = step6_anchor_wrists(W1_rob, W2_corr, W3_corr, TCP_ik_corr, TCP_ref_orig)
    C_rot_corr = step7_final_elbow(H_rob, W1f_corr, C_rob)
    
    tool0_target_corr = [TCP_ref_orig[i] - 0.1386 * z_tcp_corr[i] for i in range(3)]
    W1_2, W2_2, W3_2, _ = step6_anchor_wrists(W1_rob, W2_corr, W3_corr, TCP_ik_corr, tool0_target_corr)
    C_2 = step7_final_elbow(H_rob, W1_2, C_rot_corr)
    TCP_2 = TCP_ref_orig

    # Relativo a P
    def r(pt): return [pt[0]-P[0], pt[1]-P[1], pt[2]-P[2]]

    pts_state_inc = np.array([r(P), r(H_rob), r(C_1), r(W1_1), r(W2_1), r(W3_1), r(tool0_target_inc), r(TCP_1)])
    pts_state_corr = np.array([r(P), r(H_rob), r(C_2), r(W1_2), r(W2_2), r(W3_2), r(tool0_target_corr), r(TCP_2)])

    diff_w2 = dist(W2_1, W2_2)

    return pts_state_inc, pts_state_corr, diff_w2


# =============================================================================
# GRAFICADO Y ORQUESTACION
# =============================================================================
def setup_ax(ax):
    ax.set_title('', fontsize=10)
    ax.set_xlabel('X', fontsize=8); ax.set_ylabel('Y', fontsize=8); ax.set_zlabel('Z', fontsize=8)
    ax.set_xlim([-0.8, 0.8]); ax.set_ylim([-0.8, 0.8]); ax.set_zlim([-0.2, 1.0])
    ax.tick_params(labelsize=6)

def generate_comparison_graphs(input_file, out_path_muneca):
    with open(input_file, 'r') as f:
        rows = list(csv.DictReader(f))
    
    if not rows:
        return
        
    l1_max, l2_max, k_prop = step0_scale_factor(rows)
    
    max_diff_w2 = -1
    best_frame_muneca = 0

    states = []
    
    for idx, row in enumerate(rows):
        pts_inc, pts_corr, diff = get_states(row, l1_max, l2_max, k_prop)
        states.append((pts_inc, pts_corr))
            
        if diff > max_diff_w2:
            max_diff_w2 = diff
            best_frame_muneca = idx

    pts_inc, pts_corr = states[best_frame_muneca]
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection='3d')
    setup_ax(ax)
    
    lines = []
    labels = []
    
    # 0. Incorrect Robot
    l0, = ax.plot(pts_inc[:,0], pts_inc[:,1], pts_inc[:,2], marker='o', linestyle='-', color='red', linewidth=1.5, markersize=4)
    lines.append(l0)
    labels.append('Incorrect Calculation')
    
    # 1. Correct Robot (Arm + Gripper) - Same thickness
    l1, = ax.plot(pts_corr[:,0], pts_corr[:,1], pts_corr[:,2], marker='s', linestyle='-', color='green', linewidth=1.5, markersize=5)
    lines.append(l1)
    labels.append('Correct Calculation')
    
    # Orden leyenda: cálculo incorrecto (0), cálculo correcto (1)
    order = [0, 1]
    ordered_lines = [lines[idx] for idx in order]
    ordered_labels = [labels[idx] for idx in order]
    
    ax.legend(ordered_lines, ordered_labels, fontsize=9, loc='upper right')
    
    plt.savefig(out_path_muneca, format='png', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    fechas = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../generated_figures/retargeting_error_analysis"))
    os.makedirs(output_dir, exist_ok=True)
    
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../dataset_processing/opensim_ik/segmented_trajectories/joint_csv"))
    
    for fecha, versions in fechas.items():
        for idx in versions:
            file_names = ["displacing.csv", "picking.csv", "placing.csv"]
            for file_name in file_names:
                ruta = os.path.join(base_dir, fecha, f"v{idx:02d}", file_name)
                
                if not os.path.exists(ruta):
                    continue
                
                traj_name = file_name.replace('.csv', '')
                out_name_muneca = f"{traj_name}_v{idx:02d}_{fecha}_muñeca.png"
                out_path_muneca = os.path.join(output_dir, out_name_muneca)
                
                print(f"Generando gráfica para {traj_name} v{idx:02d} {fecha}...")
                generate_comparison_graphs(ruta, out_path_muneca)

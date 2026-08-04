import csv, math, os, random, shutil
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
# PASO 0 – Factor de proporción k
# =============================================================================
def step0_scale_factor(rows):
    """Calcula l1_max, l2_max y k_prop a partir de todas las filas."""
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
    # k=1
    print(f"L1_max={l1_max:.6f}  L2_max={l2_max:.6f}  k={k:.6f}")
    return l1_max, l2_max, k

# =============================================================================
# PASO 1 – Hombro falso (intersección de circunferencias en el plano P-W-S)
# =============================================================================
def step1_false_shoulder(P, W, S, l1_max, l2_max):
    """
    Devuelve S_new: el punto en el plano P-W-S que maximiza el alcance
    manteniendo |P→S_new|=l1_max y |S_new→W|=l2_max.
    También devuelve la base del plano: u, v, d (distancia P→W).
    """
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

# =============================================================================
# PASO 2 – Rotación al plano vertical + rotación del vector muñeca→TCP
# =============================================================================
def step2_rotate_to_vertical(P, W, S, TCP, S_new, u, v, d):
    """
    Rota el plano P-S_new-W para que sea vertical (normal horizontal).
    Devuelve:
      S_new_rot, TCP_rot, V_tcp, V_tcp_rot,
      c_u, c_v, c_n, n_vert_actual
    """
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
    
    if not S_new_rot[0]/u[0] == S_new_rot[1]/u[1] and abs(S_new_rot[0]/u[0] - S_new_rot[1]/u[1]) < 1e-6:
        S_new_rot[1] = S_new_rot[0] * (u[1]/u[0])
    else: 
        print(f"Advertencia: S_new_rot no está exactamente en la dirección de u por este error {abs(S_new_rot[0]/u[0] - S_new_rot[1]/u[1])}.")

    # Vector muñeca→TCP rotado al plano vertical
    V_tcp=[TCP[i]-W[i] for i in range(3)]
    c_u=dot(V_tcp,u); c_v=dot(V_tcp,v); c_n=dot(V_tcp,n)
    V_tcp_rot=[c_u*u[i]+c_v*v_vert[i]+c_n*n_vert_actual[i] for i in range(3)]
    TCP_rot=[W[i]+V_tcp_rot[i] for i in range(3)]

    return S_new_rot, TCP_rot, V_tcp, V_tcp_rot, c_u, c_v, c_n, n_vert_actual

# =============================================================================
# PASO 3 – Ángulos muñeca→TCP en el plano rotado
# =============================================================================
def step3_tcp_angles(c_u, c_v, c_n):
    """Proyecciones y ángulos del vector muñeca→TCP en la base local."""
    mag_uv=math.sqrt(c_u**2+c_v**2)
    ruv  = math.atan2(c_v,c_u);  rudeg=math.degrees(ruv)
    rperp= math.atan2(c_n,mag_uv); rpdeg=math.degrees(rperp)
    rufv = math.atan2(c_u,c_v);   rvdeg=math.degrees(rufv)
    return ruv,rudeg,rperp,rpdeg,rufv,rvdeg

# =============================================================================
# PASO 4 – Cadena proximal del robot (base→hombro→codo→muñeca 1)
# =============================================================================
def step4_robot_arm(P, S_new_rot, W):
    """
    Coloca H_rob, C_rob, W1_rob en el plano rotado siguiendo
    las longitudes DH (D1, A2, A3).
    """
    H_rob=[P[0],P[1],P[2]+D1]
        
    u_up=norm([S_new_rot[i]-P[i] for i in range(3)])
    C_rob=[H_rob[i]+A2*u_up[i] for i in range(3)]
    
    u_fore=norm([W[i]-S_new_rot[i] for i in range(3)])
    W1_rob=[C_rob[i]+A3*u_fore[i] for i in range(3)]
        
    return H_rob, C_rob, W1_rob, u_fore

# =============================================================================
# PASO 5 – Cadena de muñecas (W1→W2→W3→TCP_ik) usando offsets DH
# =============================================================================
def step5_robot_wrists(W1_rob, V_tcp_rot, u_forearm, H_rob, C_rob):
    """
    Coloca W2, W3 y TCP_ik a partir de W1_rob.
    W2 en dirección n_w2 calculada como producto vectorial Codo->Muñeca1 x Codo->Hombro.
    W3 en dirección x_w = z_tcp × n_w2.
    TCP_ik en dirección z_tcp (approach = dirección V_tcp_rot).
    """
    vmag=dist((0,0,0),V_tcp_rot)
    z_tcp=([x/vmag for x in V_tcp_rot] if vmag>1e-9 else u_forearm)
    
    vec_c_w1 = norm([W1_rob[i] - C_rob[i] for i in range(3)])
    vec_c_h  = norm([H_rob[i] - C_rob[i] for i in range(3)])
    n_w2_raw = cross(vec_c_w1, vec_c_h)
    
    if dist((0,0,0), n_w2_raw) < 1e-6:
        n_w2 = [0.0, 0.0, 1.0] # Fallback si el brazo está totalmente estirado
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
# PASO 6 – Equiparación al TCP de referencia (traslación rígida de muñecas)
# =============================================================================
def step6_anchor_wrists(W1_rob, W2_rob, W3_rob, TCP_ik, TCP_ref):
    """
    Traslada W1/W2/W3 para que TCP_ik coincida con TCP_ref.
    Todos los puntos son coordenadas absolutas.
    delta es el mismo vector para las tres muñecas (cadena rígida).
    """
    delta=[TCP_ref[i]-TCP_ik[i] for i in range(3)]
    W1f=[W1_rob[i]+delta[i] for i in range(3)]
    W2f=[W2_rob[i]+delta[i] for i in range(3)]
    W3f=[W3_rob[i]+delta[i] for i in range(3)]
    return W1f, W2f, W3f, delta

# =============================================================================
# PASO 7 – Codo definitivo: intersección de circunferencias en el plano
#          vertical que contiene Base–H_rob–W1_final
# =============================================================================
def step7_final_elbow(H_rob, W1_final, C_rob):
    """
    Encuentra C_rot en el plano vertical que contiene H_rob y W1_final tal que:
      |H_rob → C_rot| = A2  y  |C_rot → W1_final| = A3.
    Usa las constantes DH directamente (no distancias desde C_rob, que puede
    haberse desplazado por delta y ya no está a A3 de W1_final).
    C_rob se usa sólo como punto de referencia para elegir entre las dos
    soluciones posibles.
    """
    u = [W1_final[i]-H_rob[i] for i in range(2)]
    u = [u[0], u[1], 0.0]  # componente horizontal de H→W1
    u = norm(u)
    perp_suelo = [0.0, 0.0, 1.0]
    v = norm(cross(perp_suelo, u))  # vector normal al plano vertical

    C_rot = encontrar_punto_en_plano(H_rob, W1_final, A2, A3, v, C_rob)

    if abs(C_rot[0]/u[0] - C_rot[1]/u[1]) < 1e-6:
        C_rot[1] = C_rot[0]/u[0] * u[1]
    else:
        print(f"Error: C_rot no está en la dirección de u")
        print(C_rot)

    return C_rot

# =============================================================================
# ORQUESTADOR
# =============================================================================
FIELDNAMES=[
    'Time','pelvis_x','pelvis_y','pelvis_z',
    'hombro_x','hombro_y','hombro_z',
    'hombro_falso_x','hombro_falso_y','hombro_falso_z',
    'hombro_falso_rotado_x','hombro_falso_rotado_y','hombro_falso_rotado_z',
    'muñeca_x','muñeca_y','muñeca_z','tcp_x','tcp_y','tcp_z',
    'tcp_rotado_x','tcp_rotado_y','tcp_rotado_z',
    'vector_muñeca_tcp_x','vector_muñeca_tcp_y','vector_muñeca_tcp_z',
    'vector_muñeca_tcp_rotado_x','vector_muñeca_tcp_rotado_y','vector_muñeca_tcp_rotado_z',
    'comp_tcp_u','comp_tcp_v','comp_tcp_n',
    'theta_uv_rad','theta_uv_deg','theta_perp_rad','theta_perp_deg',
    'theta_u_from_v_rad','theta_u_from_v_deg',
    'hombro_robot_x','hombro_robot_y','hombro_robot_z',
    'codo_robot_x','codo_robot_y','codo_robot_z',
    'muñeca_1_robot_x','muñeca_1_robot_y','muñeca_1_robot_z',
    'muñeca_2_robot_x','muñeca_2_robot_y','muñeca_2_robot_z',
    'muñeca_3_robot_x','muñeca_3_robot_y','muñeca_3_robot_z',
    'tcp_robot_ik_x','tcp_robot_ik_y','tcp_robot_ik_z',
    'tcp_robot_objetivo_x','tcp_robot_objetivo_y','tcp_robot_objetivo_z',
    'traslacion_muñecas_x','traslacion_muñecas_y','traslacion_muñecas_z',
    'muñeca_1_robot_final_x','muñeca_1_robot_final_y','muñeca_1_robot_final_z',
    'muñeca_2_robot_final_x','muñeca_2_robot_final_y','muñeca_2_robot_final_z',
    'muñeca_3_robot_final_x','muñeca_3_robot_final_y','muñeca_3_robot_final_z',
    'codo_robot_rotado_x','codo_robot_rotado_y','codo_robot_rotado_z',
    'tool0_robot_x','tool0_robot_y','tool0_robot_z',
    'muñeca_1_gripper_x','muñeca_1_gripper_y','muñeca_1_gripper_z',
    'muñeca_2_gripper_x','muñeca_2_gripper_y','muñeca_2_gripper_z',
    'muñeca_3_gripper_x','muñeca_3_gripper_y','muñeca_3_gripper_z',
    'codo_robot_def_x','codo_robot_def_y','codo_robot_def_z',
    'traslacion_muñecas_def_x','traslacion_muñecas_def_y','traslacion_muñecas_def_z',
]



def calculate_correction(input_file, output_file):
    with open(input_file,'r') as f:
        rows=list(csv.DictReader(f))

    # Paso 0
    l1_max, l2_max, k_prop = step0_scale_factor(rows)

    with open(output_file,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDNAMES)
        writer.writeheader()

        for row in rows:
            P=(float(row['Pelvis_Robot_X']),float(row['Pelvis_Robot_Y']),float(row['Pelvis_Robot_Z']))
            W=(float(row['Muneca_R_Robot_X']),float(row['Muneca_R_Robot_Y']),float(row['Muneca_R_Robot_Z']))
            S=(float(row['Hombro_R_Robot_X']),float(row['Hombro_R_Robot_Y']),float(row['Hombro_R_Robot_Z']))
            TCP=(float(row['TCP_R_Robot_X']),float(row['TCP_R_Robot_Y']),float(row['TCP_R_Robot_Z']))

            # Paso 1
            S_new, u, v, d = step1_false_shoulder(P,W,S,l1_max,l2_max)

            # Paso 2
            S_new_rot,TCP_rot,V_tcp,V_tcp_rot,c_u,c_v,c_n,n_vert = \
                step2_rotate_to_vertical(P,W,S,TCP,S_new,u,v,d)

            # Paso 3
            tuv,tudeg,tp,tpdeg,tfv,tfdeg = step3_tcp_angles(c_u,c_v,c_n)

            # Paso 4
            H_rob,C_rob,W1_rob,u_fore = step4_robot_arm(P,S_new_rot,W)

            # Paso 5
            W2_rob,W3_rob,TCP_ik,z_tcp = step5_robot_wrists(W1_rob,V_tcp_rot,u_fore,H_rob,C_rob)

            # TCP de referencia (proporcional, en plano rotado) — coordenadas absolutas
            TCP_ref=[P[i]+k_prop*(TCP_rot[i]-P[i]) for i in range(3)]

            # Paso 6
            W1f,W2f,W3f,delta = step6_anchor_wrists(W1_rob,W2_rob,W3_rob,TCP_ik,TCP_ref)

            # Paso 7
            C_rot = step7_final_elbow(H_rob,W1f,C_rob)

            # Paso 8 - Con gripper: offset z = 138.6mm hacia atrás desde el objetivo
            # tool0 (brida del robot) debe estar 138.6mm detrás del TCP_ref a lo largo de z_tcp
            tool0_target = [TCP_ref[i] for i in range(3)]
            TCP_ref = [TCP_ref[i] + 0.1386 * z_tcp[i] for i in range(3)]

            # # Paso 9 - Trasladamos la cadena original para que su tool0 (TCP_ik) coincida con tool0_target
            # W1_def, W2_def, W3_def, delta_def = step6_anchor_wrists(W1_rob, W2_rob, W3_rob, TCP_ik, tool0_target)

            # # Paso 10 - Recalcular el codo definitivo
            # C_def = step7_final_elbow(H_rob, W1_def, C_rot)

            W1_def = W1f
            W2_def = W2f
            W3_def = W3f
            C_def = C_rot
            delta_def=[0 for i in range(3)]

            def r(pt,i): return pt[i]-P[i]   # relativo a pelvis

            row_dict = {
                'Time':row['Time'],
                'pelvis_x':0.0,'pelvis_y':0.0,'pelvis_z':0.0,
                'hombro_x':r(S,0),'hombro_y':r(S,1),'hombro_z':r(S,2),
                'hombro_falso_x':r(S_new,0),'hombro_falso_y':r(S_new,1),'hombro_falso_z':r(S_new,2),
                'hombro_falso_rotado_x':r(S_new_rot,0),'hombro_falso_rotado_y':r(S_new_rot,1),'hombro_falso_rotado_z':r(S_new_rot,2),
                'muñeca_x':r(W,0),'muñeca_y':r(W,1),'muñeca_z':r(W,2),
                'tcp_x':r(TCP,0),'tcp_y':r(TCP,1),'tcp_z':r(TCP,2),
                'tcp_rotado_x':r(TCP_rot,0),'tcp_rotado_y':r(TCP_rot,1),'tcp_rotado_z':r(TCP_rot,2),
                'vector_muñeca_tcp_x':V_tcp[0],'vector_muñeca_tcp_y':V_tcp[1],'vector_muñeca_tcp_z':V_tcp[2],
                'vector_muñeca_tcp_rotado_x':V_tcp_rot[0],'vector_muñeca_tcp_rotado_y':V_tcp_rot[1],'vector_muñeca_tcp_rotado_z':V_tcp_rot[2],
                'comp_tcp_u':c_u,'comp_tcp_v':c_v,'comp_tcp_n':c_n,
                'theta_uv_rad':tuv,'theta_uv_deg':tudeg,
                'theta_perp_rad':tp,'theta_perp_deg':tpdeg,
                'theta_u_from_v_rad':tfv,'theta_u_from_v_deg':tfdeg,
                'hombro_robot_x':r(H_rob,0),'hombro_robot_y':r(H_rob,1),'hombro_robot_z':r(H_rob,2),
                'codo_robot_x':r(C_rob,0),'codo_robot_y':r(C_rob,1),'codo_robot_z':r(C_rob,2),
                'muñeca_1_robot_x':r(W1_rob,0),'muñeca_1_robot_y':r(W1_rob,1),'muñeca_1_robot_z':r(W1_rob,2),
                'muñeca_2_robot_x':r(W2_rob,0),'muñeca_2_robot_y':r(W2_rob,1),'muñeca_2_robot_z':r(W2_rob,2),
                'muñeca_3_robot_x':r(W3_rob,0),'muñeca_3_robot_y':r(W3_rob,1),'muñeca_3_robot_z':r(W3_rob,2),
                'tcp_robot_ik_x':r(TCP_ik,0),'tcp_robot_ik_y':r(TCP_ik,1),'tcp_robot_ik_z':r(TCP_ik,2),
                'tcp_robot_objetivo_x':r(TCP_ref,0),'tcp_robot_objetivo_y':r(TCP_ref,1),'tcp_robot_objetivo_z':r(TCP_ref,2),
                'traslacion_muñecas_x':delta[0],'traslacion_muñecas_y':delta[1],'traslacion_muñecas_z':delta[2],
                'muñeca_1_robot_final_x':r(W1f,0),'muñeca_1_robot_final_y':r(W1f,1),'muñeca_1_robot_final_z':r(W1f,2),
                'muñeca_2_robot_final_x':r(W2f,0),'muñeca_2_robot_final_y':r(W2f,1),'muñeca_2_robot_final_z':r(W2f,2),
                'muñeca_3_robot_final_x':r(W3f,0),'muñeca_3_robot_final_y':r(W3f,1),'muñeca_3_robot_final_z':r(W3f,2),
                'codo_robot_rotado_x':r(C_rot,0),'codo_robot_rotado_y':r(C_rot,1),'codo_robot_rotado_z':r(C_rot,2),
                'tool0_robot_x':r(tool0_target,0),'tool0_robot_y':r(tool0_target,1),'tool0_robot_z':r(tool0_target,2),
                'muñeca_1_gripper_x':r(W1_def,0),'muñeca_1_gripper_y':r(W1_def,1),'muñeca_1_gripper_z':r(W1_def,2),
                'muñeca_2_gripper_x':r(W2_def,0),'muñeca_2_gripper_y':r(W2_def,1),'muñeca_2_gripper_z':r(W2_def,2),
                'muñeca_3_gripper_x':r(W3_def,0),'muñeca_3_gripper_y':r(W3_def,1),'muñeca_3_gripper_z':r(W3_def,2),
                'codo_robot_def_x':r(C_def,0),'codo_robot_def_y':r(C_def,1),'codo_robot_def_z':r(C_def,2),
                'traslacion_muñecas_def_x':delta_def[0],'traslacion_muñecas_def_y':delta_def[1],'traslacion_muñecas_def_z':delta_def[2],
            }
            writer.writerow(row_dict)



    print(f"Guardado CSV principal en: {output_file}")

if __name__=='__main__':
    sd=os.path.dirname(os.path.abspath(__file__))
    
    segmented = True
    
    fechas = {"8-abr-2026": range(1, 16), "4-may-2026": range(1, 86)}
    for fecha, versions in fechas.items():
        if segmented:
            base_input_path = f"data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory_csv/{fecha}"
            auxiliar_path = f"data/dataset_processing/Inverse_Kinematics_Opensim/Segmented_Trajectory/IK_segmented_trajectory_csv_transformed/{fecha}"
            os.makedirs(auxiliar_path, exist_ok=True)
            output_path = f"simulation_projects/IRL_Dataset/{fecha}"
            os.makedirs(output_path, exist_ok=True)
        else: 
            base_input_path = f"data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory_csv/{fecha}"
            auxiliar_path = f"data/dataset_processing/Inverse_Kinematics_Opensim/Full_Trajectory/IK_full_trajectory_csv_transformed/{fecha}"
            os.makedirs(auxiliar_path, exist_ok=True)
        
        for idx in versions:
            mkdir_path = os.path.join(auxiliar_path, f"V{idx}")
            os.makedirs(mkdir_path, exist_ok=True)

            if segmented:
                mkdir_path = os.path.join(output_path, f"V{idx}")
                os.makedirs(mkdir_path, exist_ok=True)
                file_names = [
                    f"V{idx}/displacing.csv",
                    f"V{idx}/picking.csv",
                    f"V{idx}/placing.csv"
                ]
            else:
                file_names = [
                    f"V{idx}/ik_kinematics_v3.csv"
                ]

            # ruta_mot = [
            #     f"drims_ws/simulation_projects/IRL_Dataset/IK_processed/V{idx}/displacing_kinematics_trajectory.csv", 
            #     f"drims_ws/simulation_projects/IRL_Dataset/IK_processed/V{idx}/picking_kinematics_trajectory.csv",
            #     f"drims_ws/simulation_projects/IRL_Dataset/IK_processed/V{idx}/placing_kinematics_trajectory.csv"
            # ]

            for i, file_name in enumerate(file_names):
                ruta = os.path.join(base_input_path, file_name)
                ruta_aux = os.path.join(auxiliar_path, file_name)
                
                # --- NUEVO: Comprobar si el archivo de origen existe antes de leerlo ---
                if not os.path.exists(ruta):
                    print(f"⚠️ Aviso: Se salta {file_name} porque no existe en origen ({ruta})")
                    continue
                # -----------------------------------------------------------------------

                calculate_correction(ruta, ruta_aux)
                


        # calculate_correction(
        #     os.path.join(sd,'/home/drims/drims_ws/simulation_projects/IRL_Dataset/Inverse_Kinematics_Opensim/8-abr-2026/V1/calibrated_model_kinematics_trajectory.csv'),
        #     os.path.join(sd,'/home/drims/drims_ws/simulation_projects/IRL_Dataset/Inverse_Kinematics_Opensim/8-abr-2026/V1/calibrated_model_kinematics_trajectory_corrected.csv'))

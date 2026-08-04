import csv
import os
import tempfile
import xml.etree.ElementTree as ET
import opensim as osim

def update_vtp_mesh_paths(osim_file_path, new_vtp_path):
    """Updates geometry mesh_file (.vtp) paths inside an OSIM model file."""
    tree = ET.parse(osim_file_path)
    root = tree.getroot()

    for mesh_file in root.iter('mesh_file'):
        if mesh_file.text and mesh_file.text.endswith('.vtp'):
            filename = os.path.basename(mesh_file.text)
            new_path = os.path.join(new_vtp_path, filename)
            mesh_file.text = new_path

    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.osim', delete=False)
    tree.write(temp_file.name, encoding='utf-8', xml_declaration=True)
    temp_file.close()

    return temp_file.name

def explore_model_frames(osim_file_path, new_vtp_path=None):
    """Explores all available model physical frames and prints their absolute path strings."""
    if new_vtp_path:
        osim_file_path = update_vtp_mesh_paths(osim_file_path, new_vtp_path)

    model = osim.Model(osim_file_path)
    model.initSystem()

    print("\n" + "=" * 70)
    print("ABSOLUTE PATHS OF AVAILABLE PHYSICAL FRAMES IN MODEL")
    print("=" * 70)

    try:
        for component in model.getComponentsList():
            phys_frame = osim.PhysicalFrame.safeDownCast(component)
            if phys_frame is not None:
                print(f"  {phys_frame.getAbsolutePathString()}")
    except AttributeError:
        try:
            component_list = model.getComponentList()
            for i in range(component_list.getSize()):
                component = component_list.get(i)
                phys_frame = osim.PhysicalFrame.safeDownCast(component)
                if phys_frame is not None:
                    print(f"  {phys_frame.getAbsolutePathString()}")
        except Exception:
            def recurse_component(comp):
                phys_frame = osim.PhysicalFrame.safeDownCast(comp)
                if phys_frame is not None:
                    print(f"  {phys_frame.getAbsolutePathString()}")
                try:
                    if hasattr(comp, 'getComponentList'):
                        for child in comp.getComponentList():
                            recurse_component(child)
                    elif hasattr(comp, 'getComponentsList'):
                        for child in comp.getComponentsList():
                            recurse_component(child)
                except Exception:
                    pass
            recurse_component(model)

    print("=" * 70 + "\n")

def get_tcp_global_position(model, state):
    """Calculates global 3D position of right hand Tool Center Point (TCP)."""
    try:
        hand_frame = osim.PhysicalFrame.safeDownCast(model.getComponent("/bodyset/hand_r"))
        if hand_frame:
            offset_tcp = osim.Vec3(0.055, -0.09, 0)
            pos_tcp = hand_frame.findStationLocationInGround(state, offset_tcp)
            return (pos_tcp.get(0), pos_tcp.get(1), pos_tcp.get(2))
    except Exception as e:
        print(f"  -> Error calculating TCP position: {e}")
    return (0, 0, 0)

def get_global_joint_positions(osim_file_path, new_vtp_path=None):
    """Retrieves 3D global positions of specified human joints in OpenSim model."""
    if new_vtp_path:
        osim_file_path = update_vtp_mesh_paths(osim_file_path, new_vtp_path)

    model = osim.Model(osim_file_path)
    state = model.initSystem()

    joint_paths = {
        "Pelvis": "/jointset/ground_pelvis/pelvis_offset",
        "Torso": "/jointset/back/torso_offset",
        "Hombro_R": "/jointset/acromial_r/humerus_r_offset",
        "Codo_R": "/jointset/elbow_r/ulna_r_offset",
        "Muneca_R": "/jointset/radius_hand_r/hand_r_offset"
    }

    positions = {}

    for name, frame_path in joint_paths.items():
        frame = None
        try:
            frame = model.getComponent(frame_path)
        except Exception:
            try:
                frame = model.findComponent(frame_path)
            except Exception:
                try:
                    frame = model.getComponent(frame_path.lstrip('/'))
                except Exception:
                    pass

        if frame is not None:
            phys_frame = osim.PhysicalFrame.safeDownCast(frame)
            if phys_frame is not None:
                pos_vec3 = phys_frame.getPositionInGround(state)
                positions[name] = (pos_vec3.get(0), pos_vec3.get(1), pos_vec3.get(2))
            else:
                positions[name] = (0, 0, 0)
        else:
            positions[name] = (0, 0, 0)

    positions["TCP_R"] = get_tcp_global_position(model, state)
    return positions

def transform_opensim_to_robot(pos_opensim):
    """
    Transforms 3D coordinates from OpenSim frame to Robot frame.
    OpenSim:  +X forward, +Y up, +Z right
    Robot:    +X left, +Y backward, +Z up
    Transform: (X_robot, Y_robot, Z_robot) = (-Z_osim, -X_osim, Y_osim)
    """
    x_osim, y_osim, z_osim = pos_opensim
    return (-z_osim, -x_osim, y_osim)

def process_inverse_kinematics_csv(osim_file_path, mot_file_path, segmented, new_vtp_path=None):
    """Extracts 3D global Cartesian positions to CSV by iterating over OpenSim motion file (.mot)."""
    if not os.path.exists(mot_file_path):
        print(f"  -> Motion trajectory file not found: {mot_file_path}")
        return

    base_output_path = os.path.splitext(mot_file_path)[0]

    if new_vtp_path:
        osim_file_path = update_vtp_mesh_paths(osim_file_path, new_vtp_path)

    model = osim.Model(osim_file_path)
    state = model.initSystem()

    coord_set = model.updCoordinateSet()
    for i in range(coord_set.getSize()):
        coord = coord_set.get(i)
        if coord.getLocked(state):
            coord.setLocked(state, False)

    joint_paths = {
        "Pelvis": "/jointset/ground_pelvis/pelvis_offset",
        "Torso": "/jointset/back/torso_offset",
        "Hombro_R": "/jointset/acromial_r/humerus_r_offset",
        "Codo_R": "/jointset/elbow_r/ulna_r_offset",
        "Muneca_R": "/jointset/radius_hand_r/hand_r_offset"
    }

    physical_frames = {}
    for name, path in joint_paths.items():
        try:
            frame = model.getComponent(path)
            if frame:
                phys_frame = osim.PhysicalFrame.safeDownCast(frame)
                if phys_frame:
                    physical_frames[name] = phys_frame
        except Exception as e:
            print(f"  -> Error loading frame {name}: {e}")

    if not physical_frames:
        print("  -> Could not extract IK kinematics: missing target frames.")
        return

    mot_storage = osim.Storage(mot_file_path)
    model.getSimbodyEngine().convertDegreesToRadians(mot_storage)
    labels = mot_storage.getColumnLabels()

    if segmented:
        csv_path = f"{base_output_path}.csv".replace("IK_segmented_trajectory", "IK_segmented_trajectory_csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    else:
        csv_path = f"{base_output_path}.csv".replace("IK_full_trajectory", "IK_full_trajectory_csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    header = ['Time']
    for name in physical_frames.keys():
        header.extend([f"{name}_Osim_X", f"{name}_Osim_Y", f"{name}_Osim_Z"])
        header.extend([f"{name}_Robot_X", f"{name}_Robot_Y", f"{name}_Robot_Z"])

    header.extend(["TCP_R_Osim_X", "TCP_R_Osim_Y", "TCP_R_Osim_Z"])
    header.extend(["TCP_R_Robot_X", "TCP_R_Robot_Y", "TCP_R_Robot_Z"])

    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)

        for i in range(mot_storage.getSize()):
            state_vec = mot_storage.getStateVector(i)
            t = state_vec.getTime()
            state.setTime(t)

            data_array = state_vec.getData()

            for j in range(1, labels.getSize()):
                coord_name = labels.get(j)
                if coord_set.contains(coord_name):
                    coord_set.get(coord_name).setValue(state, data_array.get(j - 1), False)

            model.realizePosition(state)

            row = [t]
            for name, phys_frame in physical_frames.items():
                pos = phys_frame.getPositionInGround(state)
                pos_osim = (pos.get(0), pos.get(1), pos.get(2))
                pos_robot = transform_opensim_to_robot(pos_osim)
                row.extend([pos_osim[0], pos_osim[1], pos_osim[2]])
                row.extend([pos_robot[0], pos_robot[1], pos_robot[2]])

            pos_tcp_osim = get_tcp_global_position(model, state)
            pos_tcp_robot = transform_opensim_to_robot(pos_tcp_osim)
            row.extend([pos_tcp_osim[0], pos_tcp_osim[1], pos_tcp_osim[2]])
            row.extend([pos_tcp_robot[0], pos_tcp_robot[1], pos_tcp_robot[2]])

            writer.writerow(row)

    print(f"  -> IK Cartesian trajectory saved to:\n     {csv_path}")

def save_comparative_summary_txt(osim_path, opensim_positions):
    """Saves joint position results and frame transformation summary to text file."""
    base_path = os.path.splitext(osim_path)[0]
    txt_path = f"{base_path}_joint_positions_comparative.txt"

    with open(txt_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("JOINT AND TCP POSITION EXTRACTION SUMMARY\n")
        f.write(f"Model File: {os.path.basename(osim_path)}\n")
        f.write("=" * 80 + "\n\n")

        f.write("COORDINATE FRAME CONVENTIONS:\n")
        f.write("-" * 40 + "\n")
        f.write("OPENSIM (Original):\n")
        f.write("  • X: Forward\n  • Y: Up\n  • Z: Right\n\n")

        f.write("ROBOT (Transformed):\n")
        f.write("  • X: Left\n  • Y: Backward\n  • Z: Up\n")
        f.write("  • Transform: (X, Y, Z)_robot = (-Z_osim, -X_osim, Y_osim)\n\n")

        f.write("=" * 80 + "\n")
        f.write("POSITIONS PER JOINT\n")
        f.write("=" * 80 + "\n\n")

        for joint, pos_osim in opensim_positions.items():
            pos_robot = transform_opensim_to_robot(pos_osim)
            f.write(f"{joint}:\n")
            f.write("  OPENSIM:\n")
            f.write(f"    X: {pos_osim[0]:.6f} m\n    Y: {pos_osim[1]:.6f} m\n    Z: {pos_osim[2]:.6f} m\n\n")
            f.write("  ROBOT:\n")
            f.write(f"    X: {pos_robot[0]:.6f} m\n    Y: {pos_robot[1]:.6f} m\n    Z: {pos_robot[2]:.6f} m\n\n")

    print(f"Summary text file saved to:\n  -> {txt_path}")

if __name__ == '__main__':
    recording_sessions = {"session_20260408": range(1, 16), "session_20260504": range(1, 86)}
    vtp_geometry_path = "/opt/Xsens-to-OpenSim/models/Geometry"
    segmented = True

    for session, trial_versions in recording_sessions.items():
        for idx in trial_versions:
            v_dir = f"v{idx:02d}"
            osim_file = f"dataset_processing/opensim_ik/full_trajectories/ik_full_trajectory/{session}/{v_dir}/calibrated_model.osim"

            if not os.path.exists(osim_file):
                continue

            print(f"\n{'='*80}\nPROCESSING MODEL FILE: {osim_file}\n{'='*80}")
            try:
                opensim_positions = get_global_joint_positions(osim_file, new_vtp_path=vtp_geometry_path)
                save_comparative_summary_txt(osim_file, opensim_positions)

                if segmented:
                    mot_files = [
                        f"dataset_processing/opensim_ik/segmented_trajectories/ik_segmented_trajectory/{session}/{v_dir}/displacing.mot",
                        f"dataset_processing/opensim_ik/segmented_trajectories/ik_segmented_trajectory/{session}/{v_dir}/picking.mot",
                        f"dataset_processing/opensim_ik/segmented_trajectories/ik_segmented_trajectory/{session}/{v_dir}/placing.mot"
                    ]
                else:
                    mot_files = [
                        f"dataset_processing/opensim_ik/full_trajectories/ik_full_trajectory/{session}/{v_dir}/ik_kinematics_v3.mot"
                    ]

                for mot in mot_files:
                    process_inverse_kinematics_csv(osim_file, mot, segmented, new_vtp_path=vtp_geometry_path)

                print("✓ File processed successfully.")
            except Exception as e:
                print(f"❌ Error processing model file {osim_file}: {e}")

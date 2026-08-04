# OpenSim to UR5e: Human Kinematic Retargeting and Inverse Reinforcement Learning Pipeline

This repository implements an end-to-end framework to process human motion capture data from Xsens inertial sensors, perform biomechanical retargeting via OpenSim to a UR5e industrial manipulator, and train robust motion policies using **Adversarial Inverse Reinforcement Learning (AIRL)**, **Genetic Algorithm / Analytical Reward Calibration (GA)**, and **Reinforcement Learning (RL)** in **MuJoCo**.

---

## 📋 Table of Contents
1. [Pipeline Overview](#-pipeline-overview)
2. [Data Processing Workflow (Sensors to Expert Dataset)](#-data-processing-workflow-sensors-to-expert-dataset)
3. [Visualization Suite Structure](#-visualization-suite-structure)
4. [MuJoCo Environment & Multi-Phase Training Pipeline](#-mujoco-environment--multi-phase-training-pipeline)
5. [Training Results & FAIEMA Paper Directory Structure](#-training-results--faiema-paper-directory-structure)

---

## 🔍 Pipeline Overview

The pipeline bridges human motor control biomechanics and robotic manipulation:

```
[Raw Xsens Sensor Data (data/raw_xsens_data/)] 
       │
       ▼
[OpenSim Inverse Kinematics (dataset_processing/opensim_ik/)] ──► Full Body Trajectory (.mot / .csv)
       │
       ▼
[Segmentation (detect_motion_segments.py)] ──► picking / displacing / placing
       │
       ▼
[Kinematic Chain Reconstruction & Frame Mapping] ──► OpenSim to UR5e Coordinate Transformation
       │
       ▼
[Shoulder Correction & Retargeting (kinematic_retargeting/)] ──► DH-based Geometric Transfer
       │
       ▼
[Min-Z Elevation & Collision Clearance] ──► Cleaned Retargeted Dataset (clean_retargeted/)
       │
       ▼
[Kinematic Optimization (Optuna)] ──► Final Joint Trajectories (expert_trajectories_dataset/)
       │
       ▼
[AIRL + GA + RL Pipeline (training_pipeline/)] ──► Trained Robotic Control Policies
```

---

## ⚙️ Data Processing Workflow (Sensors to Expert Dataset)

The raw sensor measurements are transformed through a 7-stage processing pipeline into clean, optimal expert trajectories ready for Inverse Reinforcement Learning:

### Stage 1: Raw Sensor Capture (`data/raw_xsens_data/`)
- **Input**: Raw inertial sensor data (`.txt`, `.mtb`) recorded using Xsens motion capture systems.
- **Organization**: Grouped into session folders (`session_20260408`, `session_20260504`) and trial version folders (`v01`, `v01_calibrated`, `v02`, `v02_calibrated`, ...).

### Stage 2: OpenSim Inverse Kinematics (`dataset_processing/opensim_ik/`)
- **Script**: OpenSim IK engine using `Rajagopal_Unificado.osim`.
- **Output**: Full-body joint angle trajectories (`full_trajectories/opensim_mot/`, `.mot` and `.csv` files).

### Stage 3: Motion Segmentation (`dataset_processing/opensim_ik/detect_motion_segments.py`)
- **Description**: Automatically segments full trajectories into the three sub-movements of a pick-and-place task: `picking`, `displacing`, and `placing`.
- **Methodology**: Combines spatial variance sliding windows ($< 4\text{ cm}$ variance to identify fumbling zones) and directional derivatives of distance to origin ($\frac{d}{dt} \text{dist}_{xy}$) to identify start, pick, transfer, release, and return timestamps.
- **Output**: Writes segment timestamps into `dataset_processing/opensim_ik/config_real.json`.

### Stage 4: Kinematic Chain Reconstruction & Coordinate Frame Mapping (`dataset_processing/kinematic_retargeting/kinematic_chain_reconstruction.py`)
- **Description**: Extracts 3D global Cartesian positions for key anatomical body landmarks (Pelvis, Torso, Right Shoulder, Right Elbow, Right Wrist, and Tool Center Point - TCP).
- **Coordinate System Transformation**: Converts coordinates from OpenSim convention to UR5e Robot convention:
  $$\begin{aligned}
  X_{\text{robot}} &= -Z_{\text{OpenSim}} \quad (\text{Right} \to \text{Left}) \\
  Y_{\text{robot}} &= -X_{\text{OpenSim}} \quad (\text{Forward} \to \text{Backward}) \\
  Z_{\text{robot}} &= Y_{\text{OpenSim}} \quad (\text{Up} \to \text{Up})
  \end{aligned}$$

### Stage 5: Shoulder Kinematic Correction & Retargeting (`dataset_processing/kinematic_retargeting/calculate_shoulder_correction.py`)
- **Description**: Solves structural link-length mismatches between human upper-limb anatomy and UR5e robot manipulator geometry based on Denavit-Hartenberg (DH) parameters ($D_1=0.1625\text{m}$, $A_2=0.425\text{m}$, $A_3=0.3922\text{m}$, $D_4=0.1333\text{m}$, $D_5=0.0997\text{m}$, $D_6=0.0996\text{m}$).
- **Key Steps**:
  1. Computes scaling factor $k_{\text{prop}} = \frac{L_{\text{robot}}}{l_{1,\text{max}} + l_{2,\text{max}}}$.
  2. Constructs a virtual shoulder ($S_{\text{new}}$) in the plane to maximize reachability.
  3. Rotates the arm plane into a vertical plane and computes wrist-to-TCP approach vectors.
  4. Transfers wrist frames ($W_1, W_2, W_3$) to match gripper offset ($138.6\text{ mm}$ back from TCP).
  5. Computes final elbow position ($C_{\text{rot}}$) via circle-circle intersection in the vertical plane.

### Stage 6: Minimum Z Offset & Clearance (`dataset_processing/kinematic_retargeting/calculate_min_z.py`)
- **Description**: Prevents robot workspace collisions with the workbench surface by identifying the minimum TCP Z height and applying a smooth, reachability-preserving elevation offset.
- **Output**: Cleaned joint and Cartesian trajectory CSVs written to `data/intermediate_retargeted_dataset/clean_retargeted/session_[date]/v[NN]/[phase].csv`.

### Stage 7: Robot Kinematic Optimization & Dataset Finalization (`dataset_processing/kinematic_retargeting/validate_kinematics.py`)
- **Description**: Solves inverse kinematics for the full UR5e robot model ($q_0 \dots q_5$) across all trajectory frames using Optuna optimization (supporting both `roboticstoolbox` and PyTorch backends).
- **Objective Function**: Minimizes end-effector spatial tracking error while preserving human motor smoothness (SPARC and LDLJ metrics).
- **Output**: Generates final, ready-to-train expert trajectories in `data/expert_trajectories_dataset/`:
  - `[phase]_robot_trajectory_[timestamp].csv`: Robot joint angles ($q_0..q_5$) and Cartesian positions.
  - `tcp_initial_cartesian_[phase].txt` & `tcp_objective_cartesian_[phase].txt`: Initial and goal Cartesian waypoints.

---

## 📊 Visualization Suite Structure (`visualization_scripts/`)

The visualization tools are organized into 4 functional subdirectories:

```
visualization_scripts/
├── retargeting_diagnostics/      # Anatomical retargeting & offset validation
│   ├── compare_shoulder_corrections.py
│   └── compare_wrist_corrections.py
│
├── trajectory_analysis_3d/       # 3D spatial envelopes, point clouds & TCP trajectories
│   ├── generate_movement_point_clouds.py
│   ├── point_trajectory_visualization.py
│   ├── point_trajectory_visualization_v2.py
│   ├── point_trajectory_visualization_gif.py
│   └── visualize_optimized_trajectory.py
│
├── skeleton_silhouettes/         # Human body & robot posture renderings
│   ├── visualize_silhouettes.py
│   ├── visualize_single_silhouette.py
│   ├── visualize_single_real_human.py
│   └── visualize_single_virtual_human.py
│
└── policy_evaluation/            # AIRL rewards, policy simulations & stroboscopic renders
    ├── plot_airl_reward.py
    ├── simulate_policy.py
    ├── visualize_policy_stroboscopic.py
    └── convert_gifs_to_stroboscopic.py
```

### Policy Evaluation Diagnostics (`visualization_scripts/policy_evaluation/`)

All scripts in this directory feature **smart CLI defaults**, **automatic policy/results discovery**, and **PermissionError fallbacks**:

| Script | Usage & Smart Defaults | Description |
| :--- | :--- | :--- |
| `plot_airl_reward.py` | `python3 visualization_scripts/policy_evaluation/plot_airl_reward.py` | Auto-locates latest results folder in `training_pipeline/results/`. Generates 3-panel reward landscapes (Reward vs Distance, 2D XZ Heatmap, Expert vs Random Distribution). |
| `create_airl_gif.py` | `python3 visualization_scripts/policy_evaluation/create_airl_gif.py` | Auto-detects training phases (`displacing`, `picking`, `placing`) and combines round-by-round renders into evolution GIFs. |
| `simulate_policy.py` | `python3 visualization_scripts/policy_evaluation/simulate_policy.py` | Auto-discovers latest policy `.zip` checkpoint. Simulates policy in MuJoCo viewer or exports GIFs. |
| `visualize_policy_stroboscopic.py` | `python3 visualization_scripts/policy_evaluation/visualize_policy_stroboscopic.py` | Auto-discovers policy `.zip` and generates 4K native MuJoCo stroboscopic motion trail renders. |

---

## 🤖 MuJoCo Environment & Multi-Phase Training Pipeline (`training_pipeline/`)

### Environment Setup (`Ur5eRLEnv`)
- **Implementation**: Defined in `training_pipeline/src/ur5e_rl_env.py` using `mujoco_environment_handler.py` (`MujocoEnvironmentHandler`) and Gymnasium.
- **Robot XML Models**: Stored in `training_pipeline/src/environment_definition/` (`right_ur5e_gripper_2fg7.xml`, `left_ur5e_gripper_2fg7.xml`, `right_ur5e_gripper_3fg15.xml`, `left_ur5e_gripper_3fg15.xml`).
- **Observation Space (Dim 12)**:
  $$\mathcal{O} = \left[ q_0, q_1, q_2, q_3, q_4, q_5, x_{\text{tcp}}, y_{\text{tcp}}, z_{\text{tcp}}, x_{\text{target}}, y_{\text{target}}, z_{\text{target}} \right]$$
- **Action Space (Dim 6)**: Continuous joint velocities bounded in $[-20^\circ/\text{s}, +20^\circ/\text{s}]$.

### Multi-Phase Training Orchestrator (`training_pipeline/train.sh`)

```bash
# Full pipeline execution (AIRL -> GA -> RL -> Eval)
./training_pipeline/train.sh

# Run specific phase with custom split ratio
./training_pipeline/train.sh --irl --train_ratio 0.8 --seed 42 displacing

# Run metric evaluation only
./training_pipeline/train.sh --eval displacing
```

---

## 📁 Training Results & FAIEMA Paper Directory Structure

When training is launched, `train.sh` generates a timestamped experiment directory inside `training_pipeline/results/`:

```
training_pipeline/results/
├── run_[MM]_[DD]_trial_[N]/           # Timestamped training run directory
│   ├── dataset_split_info_[phase].json # Train/Val split indices and seed
│   ├── AIRL_[phase]_reward_net.pt      # Saved AIRL PyTorch reward network
│   ├── AIRL_[phase]_velocity_policy.zip# AIRL policy checkpoint
│   ├── BC_[phase]_velocity_policy.zip  # Behavioral cloning policy baseline
│   ├── irl_stats_[phase].json          # Min/Max normalization stats for IRL reward
│   ├── best_reward_weights_ga_[phase].txt # Calibrated hybrid reward weights
│   ├── best_[phase]/                   # Best model checkpoint folder
│   ├── PPO_[phase]_velocity_agent.zip  # Final RL agent policy checkpoint
│   ├── tb_logs_IRL_[phase]/            # TensorBoard logs for AIRL training
│   ├── tb_logs_RL_[phase]/             # TensorBoard logs for RL training
│   ├── airl_[phase]_analysis.png       # AIRL reward landscape analysis plots
│   ├── airl_[phase]_training_evolution.gif # Combined training evolution GIF
│   └── rl_metrics_[phase].png          # RL metric evolution curves
```

> [!IMPORTANT]
> **Official Experimental Results**:
> The primary experimental results reported in the FAIEMA paper publication are stored in:
> `training_pipeline/results/FAIEMA Results/`

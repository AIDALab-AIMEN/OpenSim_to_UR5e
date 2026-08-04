# OpenSim to UR5e: Human Kinematic Retargeting and Inverse Reinforcement Learning Pipeline

This repository implements an end-to-end framework to process human motion capture data from Xsens inertial sensors, perform biomechanical retargeting via OpenSim to a UR5e industrial manipulator, and train robust motion policies using **Adversarial Inverse Reinforcement Learning (AIRL)**, **Genetic Algorithm / Analytical Reward Calibration (GA)**, and **Reinforcement Learning (RL)** in **MuJoCo**.

---

## 📋 Table of Contents
1. [Pipeline Overview](#-pipeline-overview)
2. [Data Processing Workflow (Sensors to IRL Dataset)](#-data-processing-workflow-sensors-to-irl-dataset)
3. [Plotting and Visualization Scripts](#-plotting-and-visualization-scripts)
4. [MuJoCo Environment & Multi-Phase Training Pipeline](#-mujoco-environment--multi-phase-training-pipeline)
5. [Training Results & FAIEMA Paper Directory Structure](#-training-results--faiema-paper-directory-structure)

---

## 🔍 Pipeline Overview

The pipeline bridges human motor control biomechanics and robotic manipulation:

```
[Raw Xsens Sensor Data] 
       │
       ▼
[OpenSim Inverse Kinematics] ──► Full Body Trajectory (.mot / .csv)
       │
       ▼
[Segmentation (detect_motion_segments.py)] ──► picking / displacing / placing
       │
       ▼
[Kinematic Reconstruction & Frame Mapping] ──► OpenSim to UR5e Coordinate Transformation
       │
       ▼
[Shoulder Correction & Retargeting] ──► DH-based Geometric Transfer
       │
       ▼
[Min-Z Elevation & Collision Clearance] ──► Cleaned Dataset (IRL_Dataset)
       │
       ▼
[Kinematic Optimization (Optuna)] ──► Final Joint Trajectories (IRL_Final_Dataset)
       │
       ▼
[AIRL + GA + RL Pipeline (MuJoCo)] ──► Trained Robotic Control Policies
```

---

## ⚙️ Data Processing Workflow (Sensors to IRL Dataset)

The raw sensor measurements are transformed through a 7-stage processing pipeline into clean, optimal expert trajectories ready for Inverse Reinforcement Learning:

### Stage 1: Raw Sensor Capture (`data/sensors_data/`)
- **Input**: Raw inertial sensor data (`.txt`, `.mtb`) recorded using Xsens motion capture systems.
- **Organization**: Grouped into session folders by date (e.g., `4-may-2026`, `8-abr-2026`) and recording version (`V1` to `V85`).

### Stage 2: OpenSim Inverse Kinematics (`data/dataset_processing/Inverse_Kinematics_Opensim/`)
- **Script**: OpenSim IK engine using `Rajagopal_Unificado.osim`.
- **Output**: Full-body joint angle trajectories (`IK_full_trajectory`, `.mot` and `.csv` files).

### Stage 3: Motion Segmentation (`data/dataset_processing/Inverse_Kinematics_Opensim/detect_motion_segments.py`)
- **Description**: Automatically segments full trajectories into the three sub-movements of a pick-and-place task: `picking`, `displacing`, and `placing`.
- **Methodology**: Combines spatial variance sliding windows ($< 4\text{ cm}$ variance to identify fumbling zones) and directional derivatives of distance to origin ($\frac{d}{dt} \text{dist}_{xy}$) to identify start, pick, transfer, release, and return timestamps.
- **Output**: Writes segment timestamps into `simulation_projects/config_real.json`.

### Stage 4: Kinematic Chain Reconstruction & Coordinate Frame Mapping (`data/dataset_processing/Joint_Cartesian_Coordinates_Scripts/kinematic_chain_reconstruction.py`)
- **Description**: Extracts 3D global Cartesian positions for key anatomical body landmarks (Pelvis, Torso, Right Shoulder, Right Elbow, Right Wrist, and Tool Center Point - TCP).
- **Coordinate System Transformation**: Converts coordinates from OpenSim convention to UR5e Robot convention:
  $$\begin{aligned}
  X_{\text{robot}} &= -Z_{\text{OpenSim}} \quad (\text{Right} \to \text{Left}) \\
  Y_{\text{robot}} &= -X_{\text{OpenSim}} \quad (\text{Forward} \to \text{Backward}) \\
  Z_{\text{robot}} &= Y_{\text{OpenSim}} \quad (\text{Up} \to \text{Up})
  \end{aligned}$$

### Stage 5: Shoulder Kinematic Correction & Retargeting (`data/dataset_processing/Joint_Cartesian_Coordinates_Scripts/calculate_shoulder_correction.py`)
- **Description**: Solves structural link-length mismatches between human upper-limb anatomy and UR5e robot manipulator geometry based on Denavit-Hartenberg (DH) parameters ($D_1=0.1625\text{m}$, $A_2=0.425\text{m}$, $A_3=0.3922\text{m}$, $D_4=0.1333\text{m}$, $D_5=0.0997\text{m}$, $D_6=0.0996\text{m}$).
- **Key Steps**:
  1. Computes scaling factor $k_{\text{prop}} = \frac{L_{\text{robot}}}{l_{1,\text{max}} + l_{2,\text{max}}}$.
  2. Constructs a virtual shoulder ($S_{\text{new}}$) in the plane to maximize reachability.
  3. Rotates the arm plane into a vertical plane and computes wrist-to-TCP approach vectors.
  4. Transfers wrist frames ($W_1, W_2, W_3$) to match gripper offset ($138.6\text{ mm}$ back from TCP).
  5. Computes final elbow position ($C_{\text{rot}}$) via circle-circle intersection in the vertical plane.

### Stage 6: Minimum Z Offset & Clearance (`data/dataset_processing/Joint_Cartesian_Coordinates_Scripts/calculate_min_z.py`)
- **Description**: Prevents robot workspace collisions with the workbench surface by identifying the minimum TCP Z height and applying a smooth, reachability-preserving elevation offset.
- **Output**: Cleaned joint and Cartesian trajectory CSVs written to `simulation_projects/IRL_Dataset/[date]/V[N]/[phase].csv`.

### Stage 7: Robot Kinematic Optimization & Dataset Finalization (`data/dataset_processing/Joint_Cartesian_Coordinates_Scripts/validate_kinematics.py` & `validate_kinematics_pytorch.py`)
- **Description**: Solves the inverse kinematics for the full UR5e robot model ($q_0 \dots q_5$) across all trajectory frames using Optuna optimization (with `roboticstoolbox` or PyTorch backends).
- **Objective Function**: Minimizes end-effector spatial tracking error while preserving human motor smoothness (SPARC and LDLJ metrics).
- **Output**: Generates the final, ready-to-train expert trajectories in `simulation_projects/IRL_Final_Dataset/`:
  - `[phase]_trayectoria_robot_[timestamp].csv`: Robot joint angles ($q_0..q_5$) and Cartesian positions.
  - `tcp_initial_cartesian_[phase].txt` & `tcp_objective_cartesian_[phase].txt`: Initial and goal Cartesian waypoints.

---

## 📊 Plotting and Visualization Scripts

The repository includes a suite of visualization tools divided across dataset processing, training diagnostics, and paper metric evaluations:

### 1. Dataset & Retargeting Visualization (`data/graph_generation_scripts/`)

| Script | Description & Functionality |
| :--- | :--- |
| `visualize_optimized_trajectory.py` | Plots joint angle profiles ($q_0 \dots q_5$) and 3D Cartesian trajectories of optimized UR5e motion vs. original human recordings. |
| `generate_movement_point_clouds.py` | Generates 3D point cloud scatter visualizations depicting the spatial motion envelopes across recording sessions. |
| `point_trajectory_visualization.py`<br>`point_trajectory_visualization_v2.py`<br>`point_trajectory_visualization_gif.py` | 3D static and animated GIF renderings of TCP trajectories, waypoints, and direction vectors. |
| `compare_shoulder_corrections.py` | Compares raw uncorrected human shoulder trajectories against false shoulder and vertical-plane corrected trajectories. |
| `compare_wrist_corrections.py` | Visualizes wrist orientation vectors and gripper offset alignments ($W_1, W_2, W_3 \to \text{tool0} \to \text{TCP}$). |
| `visualize_silhouettes.py`<br>`visualize_single_silhouette.py` | Renders multi-frame 3D skeleton silhouettes showing human body vs. robot arm posture over time. |
| `visualize_single_real_human.py`<br>`visualize_single_virtual_human.py` | 3D kinematic skeleton visualization for subject motion capture vs. OpenSim virtual avatar. |
| `convert_gifs_to_stroboscopic.py` | Processes animated simulation GIFs to produce composite stroboscopic overlay images (multi-exposure motion capture style). |

### 2. AIRL & Policy Training Visualizations (`simulation_projects/UR_RL_Training/src/`)

| Script | Description & Functionality |
| :--- | :--- |
| `plot_airl_reward.py` | Generates 2D/3D reward landscape plots, discriminator accuracy heatmaps, generator KL-divergence, and loss curves per training round. |
| `create_airl_gif.py` | Combines round-by-round simulation renders (`airl_[phase]_sim_round_*.gif`) into a single training evolution GIF. |
| `visualize_policy_stroboscopic.py` | Renders multi-pose stroboscopic composite images of trained MuJoCo policies directly from policy execution checkpoints. |

### 3. Trajectory Benchmark & Paper Metric Generator (`simulation_projects/evaluate_trajectory_metrics.py`)

- **Description**: Computes state-of-the-art motor control quality and naturalness metrics across all dataset trajectories:
  1. **SPARC (Spectral Arc Length)**: Frequency-domain movement smoothness (closer to 0 = smoother).
  2. **LDLJ (Log Dimensionless Jerk)**: Normalized time-domain jerk metric.
  3. **Two-Thirds Power Law ($\beta$ exponent and $R^2$)**: Evaluates compliance with human motor control laws ($v = k \cdot R^{1/3}$, ideal $\beta \approx 0.333$).
  4. **Cross-Track Error (CTE)**: Mean and max deviation from rectilinear end-to-end paths.
- **Signal Filtering**: Applies a 4th-order zero-phase Butterworth low-pass filter ($f_c = 5.0\text{ Hz}$) to eliminate encoder quantization noise outside the human voluntary motor control bandwidth.
- **Output**: Outputs summary statistical tables in console and exports Springer LNCS LaTeX code (`trajectory_metrics_table.tex`) ready for manuscript inclusion.

---

## 🤖 MuJoCo Environment & Multi-Phase Training Pipeline

### Environment Setup (`Ur5eRLEnv`)
- **Implementation**: Defined in `simulation_projects/UR_RL_Training/src/ur5e_rl_env.py` using `Class_Mujoco.py` and Gymnasium.
- **Robot XML Models**: `right_ur5e_gripper_2fg7.xml`, `left_ur5e_gripper_2fg7.xml`, `right_ur5e_gripper_3fg15.xml`.
- **Observation Space (Dim 12)**:
  $$\mathcal{O} = \left[ q_0, q_1, q_2, q_3, q_4, q_5, x_{\text{tcp}}, y_{\text{tcp}}, z_{\text{tcp}}, x_{\text{target}}, y_{\text{target}}, z_{\text{target}} \right]$$
- **Action Space (Dim 6)**: Continuous joint velocities bounded in $[-20^\circ/\text{s}, +20^\circ/\text{s}]$ ($\approx \pm 0.35\text{ rad/s}$).

### Multi-Phase Training Orchestrator (`train.sh`)

The script `simulation_projects/UR_RL_Training/train.sh` orchestrates the complete multi-phase training pipeline:

```bash
# Full pipeline execution (AIRL -> GA -> RL -> Eval)
./train.sh

# Run specific phase with custom split ratio
./train.sh --irl --train_ratio 0.8 --seed 42 displacing

# Run metric evaluation only
./train.sh --eval displacing
```

#### Pipeline Steps:

#### Step 1: AIRL Imitation Learning (`train_irl_imitation.py`)
- Trains a State-Only Adversarial Inverse Reinforcement Learning (AIRL) reward network $R_\psi(s)$ using Stable-Baselines3 PPO as generator.
- Includes **Behavioral Cloning (BC)** pre-training on expert training split to initialize generator policy.
- Evaluates policy generalization on separate **Train vs. Validation** trajectory splits.

#### Step 2: GA / Analytical Reward Calibration (`train_ga_reward.py`)
- Calibrates the weights of the multi-component Hybrid Reward function:
  $$R_{\text{hybrid}} = w_{\text{obj}} R_{\text{obj}} + w_{\text{smooth}} R_{\text{smooth}} + w_{\text{pred}} R_{\text{pred}} + w_{\text{irl}} R_{\text{irl}}$$
- **Fixed Task Weight**: Fixes $w_{\text{obj}} = 0.50$ to guarantee goal completion.
- **Analytical Weight Allocation**: Distributes remaining $0.50$ among style metrics ($w_{\text{smooth}}, w_{\text{pred}}, w_{\text{irl}}$) proportionally to their discriminative gap ($\bar{\Delta}_i = \max(0, \mu_{\text{expert}, i} - \mu_{\text{bad}, i})$) between expert trajectories and synthetic degraded trajectories.

#### Step 3: Reinforcement Learning Agent Training (`train_rl_agent.py`)
- Trains a PPO (or SAC) agent using the hybrid reward wrapper `HybridRewardWrapper`.
- Implements Early Stopping based on evaluation window patience (`PATIENCE = 20`).

#### Step 4: Out-of-Sample Metric Evaluation (`evaluate_metrics.py`)
- Evaluates final policy checkpoints on held-out validation trajectories, recording SPARC, LDLJ, and Cross-Track Error.

---

## 📁 Training Results & FAIEMA Paper Directory Structure

When training is launched, `train.sh` generates a unique timestamped experiment directory inside `simulation_projects/UR_RL_Training/results/`:

```
simulation_projects/UR_RL_Training/results/
├── [DD]_[month]-prueba_[N]/            # Timestamped training run directory
│   ├── dataset_split_info_[phase].json # Train/Val split indices and seed
│   ├── AIRL_[phase]_reward_net.pt      # Saved AIRL PyTorch reward network
│   ├── AIRL_[phase]_velocity_policy.zip# AIRL policy checkpoint
│   ├── BC_[phase]_velocity_policy.zip  # Behavioral cloning policy baseline
│   ├── irl_stats_[phase].json          # Min/Max normalization stats for IRL reward
│   ├── best_reward_weights_ga_[phase].txt # Calibrated hybrid reward weights
│   ├── best_[phase]/                   # Best model checkpoint folder
│   │   └── best_model.zip
│   ├── PPO_[phase]_velocity_agent.zip  # Final RL agent policy checkpoint
│   ├── tb_logs_IRL_[phase]/            # TensorBoard logs for AIRL training
│   ├── tb_logs_RL_[phase]/             # TensorBoard logs for RL training
│   ├── airl_[phase]_analysis.png       # AIRL reward landscape analysis plots
│   ├── airl_[phase]_sim_round_*.gif    # Episode simulation GIFs per round
│   ├── airl_[phase]_training_evolution.gif # Combined training evolution GIF
│   └── rl_metrics_[phase].png          # RL metric evolution curves
```

> [!IMPORTANT]
> **Note on Repository Results Directory**:
> To maintain repository clean state and focus, **only the official experimental results obtained for the FAIEMA paper publication** are currently stored in this repository. 
> These results are located in:
> `simulation_projects/UR_RL_Training/results/FAIEMA Results/`
> 
> This folder contains the exact checkpoints (`AIRL_displacing_reward_net.pt`, policy `.zip` files, evaluation tables, and round-by-round evolution GIFs) reported in the paper.

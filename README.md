# OpenSim to UR5e: Human Kinematic Retargeting and Inverse Reinforcement Learning Pipeline

This repository implements an end-to-end framework to process human motion capture data from Xsens inertial sensors, perform biomechanical retargeting via OpenSim to a UR5e industrial manipulator, and train robust motion policies using **Adversarial Inverse Reinforcement Learning (AIRL)**, **Genetic Algorithm / Analytical Reward Calibration (GA)**, and **Reinforcement Learning (RL)** in **MuJoCo**.

---

## 📋 Table of Contents
1. [Pipeline Overview](#-pipeline-overview)
2. [Data Processing Workflow (Sensors to Expert Dataset)](#-data-processing-workflow-sensors-to-expert-dataset)
3. [Visualization Suite Structure](#-visualization-suite-structure)
4. [MuJoCo Environment & Multi-Phase Training Pipeline](#-mujoco-environment--multi-phase-training-pipeline)
5. [Training Results & Standardized Directory Hierarchy](#-training-results--standardized-directory-hierarchy)
6. [Training Dynamics, Reward Metrics & Logging Nuances](#-training-dynamics-reward-metrics--logging-nuances)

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

### Stage 5: Shoulder & Wrist Kinematic Correction (`dataset_processing/kinematic_retargeting/calculate_shoulder_correction.py`)
- **Description**: Solves structural link-length mismatches between human upper-limb anatomy and UR5e robot manipulator geometry based on Denavit-Hartenberg (DH) parameters ($D_1=0.1625\text{m}$, $A_2=0.425\text{m}$, $A_3=0.3922\text{m}$, $D_4=0.1333\text{m}$, $D_5=0.0997\text{m}$, $D_6=0.0996\text{m}$).
- **Key Algorithmic Steps**:
  1. Computes scaling factor $k_{\text{prop}} = \frac{L_{\text{robot}}}{l_{1,\text{max}} + l_{2,\text{max}}}$.
  2. Constructs a virtual shoulder ($S_{\text{new}}$) in the plane to maximize reachability.
  3. Rotates the arm plane into a vertical plane and computes wrist-to-TCP approach vectors.
  4. Transfers wrist frames ($W_1, W_2, W_3$) to match gripper offset ($138.6\text{ mm}$ back from TCP).
  5. Computes final elbow position ($C_{\text{rot}}$) via circle-circle intersection in the vertical plane.

#### 💡 Justification of Current vs. Legacy Retargeting Formulations
The repository includes dedicated 3D diagnostic comparison tools (`visualization_scripts/retargeting_diagnostics/`) that provide graphical proof as to why the current retargeting formulation was adopted over legacy approaches:

1. **Shoulder Retargeting & Robot Elbow Recalculation** (`plot_shoulder_correction_comparison.py`):
   - *Legacy Failure Mode*: The original shoulder formulation failed when recalculating the robot elbow position ($C_{\text{rot}}$) during inverse kinematics, leading to geometric singularities, link-length distortions, and workspace unreachability.
   - *Current Solution*: The updated virtual shoulder formulation constructs $S_{\text{new}}$ in the plane and solves $C_{\text{rot}}$ via circle-circle intersection in the vertical plane, guaranteeing robust reachability and preserving anatomical proportions.

2. **Wrist Retargeting & Geometric Alignment Constraints** (`plot_wrist_correction_comparison.py`):
   - *Legacy Failure Mode*: The original wrist transformation failed to satisfy key physical alignment constraints required for realistic robotic manipulation:
     - Parallelism of line segment $W_1 W_2$ relative to the horizontal ground plane ($W_1 W_2 \parallel \text{Ground}$).
     - Perpendicularity of line segment $W_2 W_3$ relative to the ground plane ($W_2 W_3 \perp \text{Ground}$).
   - *Current Solution*: The updated wrist transformation explicitly enforces both $W_1 W_2 \parallel \text{Ground}$ and $W_2 W_3 \perp \text{Ground}$ constraints, ensuring natural gripper orientation, valid approach vectors, and realistic UR5e wrist kinematics.

---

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
│   ├── plot_shoulder_correction_comparison.py
│   └── plot_wrist_correction_comparison.py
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
    ├── plot_airl_reward_learning.py
    ├── run_policy_rollout.py
    ├── animate_skeleton_silhouettes.py
    └── core/
        └── convert_policy_gifs_to_stroboscopic.py
```

### Retargeting Diagnostics (`visualization_scripts/retargeting_diagnostics/`)

| Script | Usage | Mathematical & Graphical Justification |
| :--- | :--- | :--- |
| `plot_shoulder_correction_comparison.py` | `python3 visualization_scripts/retargeting_diagnostics/plot_shoulder_correction_comparison.py` | Renders 3D comparative plots demonstrating why the current virtual shoulder formulation is used: shows how legacy elbow ($C_{\text{rot}}$) recalculation failed vs. how the new circle-circle intersection method succeeds. |
| `plot_wrist_correction_comparison.py` | `python3 visualization_scripts/retargeting_diagnostics/plot_wrist_correction_comparison.py` | Renders 3D comparative plots demonstrating why the current wrist formulation is used: shows legacy orientation violations vs. how the new method enforces $W_1 W_2 \parallel \text{Ground}$ and $W_2 W_3 \perp \text{Ground}$ constraints. |

### Policy Evaluation Diagnostics (`visualization_scripts/policy_evaluation/`)

All scripts in this directory feature **smart CLI defaults**, **automatic policy/results discovery**, and **PermissionError fallbacks**:

| Script | Usage & Smart Defaults | Description |
| :--- | :--- | :--- |
| `plot_airl_reward_learning.py` | `python3 visualization_scripts/policy_evaluation/plot_airl_reward_learning.py` | Auto-locates latest results folder in `training_pipeline/results/`. Generates 3-panel reward landscapes (Reward vs Distance, 2D XZ Heatmap, Expert vs Random Distribution). |
| `run_policy_rollout.py` | `python3 visualization_scripts/policy_evaluation/run_policy_rollout.py` | Auto-discovers latest policy `.zip` checkpoint. Simulates policy rollouts in MuJoCo viewer or exports simulation GIFs with stroboscopic renders. |
| `animate_skeleton_silhouettes.py` | `python3 visualization_scripts/policy_evaluation/animate_skeleton_silhouettes.py` | Renders animated GIF comparisons between human motion capture, OpenSim virtual skeleton, and UR5e robot posture. |

---

## 🤖 MuJoCo Environment & Multi-Phase Training Pipeline (`training_pipeline/`)

### Environment Setup (`Ur5eRLEnv`)
- **Implementation**: Defined in `training_pipeline/src/environment/ur5e_rl_env.py` using `mujoco_environment_handler.py` (`MujocoEnvironmentHandler`) and Gymnasium.
- **Robot XML Models**: Stored in `training_pipeline/src/environment/environment_definition/` (`right_ur5e_gripper_2fg7.xml`, `left_ur5e_gripper_2fg7.xml`, `right_ur5e_gripper_3fg15.xml`, `left_ur5e_gripper_3fg15.xml`).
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

## 📁 Training Results & Standardized Directory Hierarchy

When training is launched, `train.sh` generates a timestamped experiment directory inside `training_pipeline/results/` following a standardized subfolder structure:

```
training_pipeline/results/
├── run_[MM]_[DD]_trial_[N]/           # Timestamped experiment directory
│   ├── trained_models/                # Final policy (.zip) and reward net (.pt) artifacts
│   │   ├── AIRL_[phase]_velocity_policy.zip
│   │   ├── AIRL_[phase]_reward_net.pt
│   │   └── BC_[phase]_velocity_policy.zip
│   ├── policy_checkpoints/            # Intermediate policy checkpoints per training round
│   │   └── AIRL_[phase]_policy_round_[NNN].zip
│   ├── analysis_plots/                # Diagnostic reward landscapes and metric plots
│   │   └── airl_[phase]_analysis_round_[NNN].png
│   ├── simulation_animations/         # Rollout GIFs and stroboscopic trajectory renders
│   │   └── airl_[phase]_sim_round_[NNN].gif
│   ├── metrics_and_logs/              # Dataset split info and text metrics reports
│   │   ├── dataset_split_info_[phase].json
│   │   └── training_metrics.txt
│   └── tensorboard_logs/              # TensorBoard log events and progress.csv
│       └── tb_logs_IRL_[phase]/
```

> [!IMPORTANT]
> **Official Experimental Benchmark Results**:
> The reference experimental results reported in the FAIEMA paper publication are stored in:
> `training_pipeline/results/faiema_results/`

---

## 🔬 Training Dynamics, Reward Metrics & Logging Nuances

When monitoring or evaluating the AIRL training pipeline, researchers should take note of the following mathematical logging dynamics:

### 1. Discriminator Warmup & Minimax Equilibrium Dynamics
During the early rounds of AIRL (Rounds 0 to ~80), the discriminator overall accuracy (`disc/disc_acc`) displays a value near **0.495–0.500 (~50%)**. This initial 50% reading is **not** an immediate Minimax (Nash) equilibrium, but rather a temporary classification bias where the uncalibrated discriminator outputs $D(s, a) \approx 1$ for nearly all inputs (`disc_proportion_expert_pred ≈ 0.995`). Consequently:
- Expert accuracy is near 100% (`disc_acc_expert ≈ 0.98-0.99`).
- Generator accuracy is near 0% (`disc_acc_gen ≈ 0.00`).
- The arithmetic average $\frac{0.99 + 0.00}{2} \approx 0.495$.

Around **Rounds 100–120** (~250,000 timesteps), the PPO policy and discriminator reach true adversarial competition: `disc_acc_gen` rises to ~50%, `disc_proportion_expert_pred` drops to ~50%, and the discriminator loss decreases from ~1.56 down to ~0.80.

### 2. AIRL Wrapped Reward vs. Base Physical Reward
Two distinct reward signals are logged during training and policy rollout:

| Metric | Origin / Context | Mathematical Definition | Expected Value Range |
| :--- | :--- | :--- | :---: |
| **AIRL Wrapped Reward** (`ep_rew_wrapped_mean`) | TensorBoard logs (`progress.csv`) during PPO generator updates. | Unnormalized log-likelihood reward from the AIRL reward network:<br>$r_{\text{AIRL}}(s, a) = \log D(s, a) \in (-\infty, 0]$. | **-600 to -5,500** per episode |
| **Base Physical Environment Reward** | MuJoCo simulation rollouts (`run_policy_rollout.py`). | Engineered task reward in `Ur5eRLEnv.py` ($R_{\text{obj}} + R_{\text{prox}} + R_{\text{smooth}}$). | **+30 to +50** per successful episode |

### 3. Collision Penalty Accumulation in Diagnostic Rollouts
During intermediate round callbacks, `run_policy_rollout.py` evaluates the policy using `terminate_on_collision = False` so that full 500-step trajectory GIFs can be rendered without premature termination.

- **Non-colliding trajectories** (where the arm moves cleanly through the air) yield positive base physical rewards (**+49.88**).
- **Colliding trajectories** (where a sampled target condition causes the arm or gripper to touch the table mesh for all 500 steps) accumulate the hardcoded step collision penalty ($\text{COLLISION\_PENALTY} = -50.0$) on every step:
  $$500 \text{ steps} \times (-50.0 \text{ penalty/step}) = -25,000.00$$
  Resulting in episode total rewards of **~ -24,900 to -24,750**.

This large negative magnitude is an expected diagnostic artifact of unconstrained 500-step rollout visualization during early/mid AIRL exploration. Strict collision avoidance and safety constraints are enforced downstream in **Step 2 (GA Calibration)** and **Step 3 (RL Agent Training with Hybrid Reward)**.


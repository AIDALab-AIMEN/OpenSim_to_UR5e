#!/bin/bash
# start_laptop.sh — DRIMS2 Docker Launcher (Laptop)
# Presents an interactive menu to select which Docker environment to launch.
# - Stopping the previously running container of the SAME type before launching.
# - Containers of OTHER types are left untouched.



WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ──────────────────────────────────────────────────────────────
# GPU detection
# ──────────────────────────────────────────────────────────────
setup_gpu_support() {
    if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
        echo "✅ NVIDIA GPU detected — enabling GPU support"
        GPU_FLAGS="--gpus all"
    elif [ -d "/dev/dri" ]; then
        echo "✅ Intel/AMD GPU detected — enabling basic GPU support"
        GPU_FLAGS="--device /dev/dri"
    else
        echo "⚠️  No GPU detected — using software rendering"
        GPU_FLAGS="-e LIBGL_ALWAYS_SOFTWARE=1"
    fi
}

# ──────────────────────────────────────────────────────────────
# X11 / display setup
# ──────────────────────────────────────────────────────────────
setup_display() {
    if [ -n "$WSL_DISTRO_NAME" ]; then
        export DISPLAY="$(grep nameserver /etc/resolv.conf | sed 's/nameserver //'):0"
        echo "✅ WSL2 detected — DISPLAY=$DISPLAY"
    elif [ -n "$DISPLAY" ]; then
        echo "✅ Native Linux X11 detected"
        xhost +local:docker &>/dev/null
    else
        echo "❌ No X11 display detected"
        exit 1
    fi
}

# ──────────────────────────────────────────────────────────────
# Interactive menu
# ──────────────────────────────────────────────────────────────
select_docker_mode() {
    echo ""
    echo "╔══════════════════════════════════════════════════════╗"
    echo "║          DRIMS2 Docker Environment Selector          ║"
    echo "╠══════════════════════════════════════════════════════╣"
    echo "║  1) drims2-training  — RL/IRL Training (no ROS2)     ║"
    echo "║  2) drims2-opensim   — OpenSim + Pose2Sim            ║"
    echo "╚══════════════════════════════════════════════════════╝"
    echo ""
    read -p "  Select environment [1-2]: " choice

    case $choice in
        1)
            CONTAINER_NAME="drims2-training"
            IMAGE_NAME="gabrinovas/drims2-training:latest"
            MODE_LABEL="drims2-training (RL/IRL Training)"
            DOCKER_MODE="training"
            NEEDS_USB=true
            NEEDS_GPU=true
            ;;
        2)
            CONTAINER_NAME="drims2-opensim"
            IMAGE_NAME="gabrinovas/drims2-opensim:latest"
            MODE_LABEL="drims2-opensim (OpenSim + Pose2Sim)"
            DOCKER_MODE="opensim"
            NEEDS_USB=true
            NEEDS_GPU=false
            ;;
        *)
            echo "❌ Invalid selection. Exiting."
            exit 1
            ;;
    esac

    echo ""
    echo "  ▶ Launching: $MODE_LABEL"
    echo ""
}

# ──────────────────────────────────────────────────────────────
# Stop previous container of the SAME type only
# ──────────────────────────────────────────────────────────────
stop_existing_container() {
    if docker ps -a --format "{{.Names}}" | grep -q "^${CONTAINER_NAME}$"; then
        echo "⏹  Stopping existing container: $CONTAINER_NAME"
        docker stop "$CONTAINER_NAME" 2>/dev/null || true
        docker rm   "$CONTAINER_NAME" 2>/dev/null || true
    fi
}

# ──────────────────────────────────────────────────────────────
# Build docker run flags
# ──────────────────────────────────────────────────────────────
build_run_flags() {
    RUN_FLAGS=(
        --name "$CONTAINER_NAME"
        --privileged
        --env="DISPLAY"
        --env="QT_X11_NO_MITSHM=1"
        --env="DRIMS2_ENV=${DOCKER_MODE}"
        --env="RMW_IMPLEMENTATION=rmw_cyclonedds_cpp"
        --env="ROS_LOCALHOST_ONLY=1"
        --env="LD_LIBRARY_PATH=/opt/conda/envs/opensim_env/lib:${LD_LIBRARY_PATH}"
        --net=host
        --ipc=host
        --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw"
        --volume="${WORKSPACE_DIR}/data:/home/drims/data"
        --volume="${WORKSPACE_DIR}/dataset_processing:/home/drims/dataset_processing"
        --volume="${WORKSPACE_DIR}/generated_figures:/home/drims/generated_figures"
        --volume="${WORKSPACE_DIR}/visualization_scripts:/home/drims/visualization_scripts"
        --volume="${WORKSPACE_DIR}/training_pipeline:/home/drims/training_pipeline"
        --group-add video
        --security-opt seccomp=unconfined
        -w /home/drims
    )

    if [ "$NEEDS_GPU" = true ]; then
        RUN_FLAGS+=($GPU_FLAGS)
    fi

    if [ "$NEEDS_USB" = true ]; then
        RUN_FLAGS+=(
            --device=/dev/bus/usb
            --device-cgroup-rule='c 189:* rmw'
            -v /etc/udev/rules.d:/etc/udev/rules.d
        )
    fi
}

# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
select_docker_mode
setup_display
setup_gpu_support

stop_existing_container
build_run_flags

echo "🚀 Starting container: $CONTAINER_NAME  [$IMAGE_NAME]"
docker run -dit "${RUN_FLAGS[@]}" "$IMAGE_NAME"

sleep 2

# Copy bash aliases if they exist
if [ -f "${WORKSPACE_DIR}/.bash_aliases" ]; then
    docker cp "${WORKSPACE_DIR}/.bash_aliases" "$CONTAINER_NAME:/home/drims/.bash_aliases"
fi

echo ""
echo "✅ Container started successfully!"
echo "   Name  : $CONTAINER_NAME"
echo "   Image : $IMAGE_NAME"
echo "   Access: docker exec -it $CONTAINER_NAME bash"
echo ""

docker exec -it "$CONTAINER_NAME" bash

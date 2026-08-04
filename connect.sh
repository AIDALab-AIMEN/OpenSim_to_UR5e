#!/bin/bash
# connect.sh — Reconnect to a running DRIMS2 container
# Shows a menu of running drims2 containers and opens a bash shell.

xhost +local:root 2>/dev/null || true

# ──────────────────────────────────────────────────────────────
# Detect which drims2 containers are currently running
# ──────────────────────────────────────────────────────────────
KNOWN_CONTAINERS=("drims2" "drims2-training" "drims2-opensim")
RUNNING=()

for c in "${KNOWN_CONTAINERS[@]}"; do
    if docker ps --format "{{.Names}}" | grep -q "^${c}$"; then
        RUNNING+=("$c")
    fi
done

if [ ${#RUNNING[@]} -eq 0 ]; then
    echo "❌ No DRIMS2 containers are currently running."
    echo "   Start one with:  ./start_laptop.sh  or  ./start_lab_pc.sh"
    exit 1
fi

# ──────────────────────────────────────────────────────────────
# If exactly one container is running, connect directly
# ──────────────────────────────────────────────────────────────
if [ ${#RUNNING[@]} -eq 1 ]; then
    CONTAINER_NAME="${RUNNING[0]}"
    echo "✅ Connecting to: $CONTAINER_NAME"
    docker exec -it "$CONTAINER_NAME" /bin/bash
    exit 0
fi

# ──────────────────────────────────────────────────────────────
# Multiple containers running — show a menu
# ──────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║        DRIMS2 — Select container to connect          ║"
echo "╠══════════════════════════════════════════════════════╣"
for i in "${!RUNNING[@]}"; do
    printf "║  %d) %-50s║\n" "$((i+1))" "${RUNNING[$i]}"
done
echo "╚══════════════════════════════════════════════════════╝"
echo ""
read -p "  Select [1-${#RUNNING[@]}]: " choice

INDEX=$((choice - 1))
if [ "$INDEX" -lt 0 ] || [ "$INDEX" -ge "${#RUNNING[@]}" ]; then
    echo "❌ Invalid selection."
    exit 1
fi

CONTAINER_NAME="${RUNNING[$INDEX]}"
echo ""
echo "✅ Connecting to: $CONTAINER_NAME"
docker exec -it "$CONTAINER_NAME" /bin/bash

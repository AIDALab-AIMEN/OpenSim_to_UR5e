#!/usr/bin/env bash
# =============================================================================
# train.sh — UR5e Multi-Phase Training Pipeline (src with Train/Val Split)
#
# USAGE:
#   ./train.sh [MODE] [PHASES...] [--train_ratio RATIO] [--seed SEED]
#
# MODE (optional, default: full pipeline):
#   --irl          Run Step 1 (AIRL with Train/Val Split) + Step 2 (GA reward calibration)
#   --ga           Run only Step 2 (GA reward calibration)
#   --rl           Run only Step 3 (RL agent training)
#   --eval         Run Step 4 (Evaluate Metrics on Train vs Validation split)
#
# OPTIONS:
#   --train_ratio  Ratio of expert trajectories for training (default: 0.8)
#   --seed         Random seed for reproducible split (default: 42)
#
# PHASES (optional, default: all three):
#   picking displacing placing   (any combination, space-separated)
#
# EXAMPLES:
#   ./train.sh                                          # Full pipeline, all 3 phases
#   ./train.sh --irl --train_ratio 0.8 --seed 42        # IRL with 80/20 train/val split
#   ./train.sh --eval displacing                        # Evaluate metrics on displacing phase
# =============================================================================

set -euo pipefail

# ── Colors for logs ─────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/src"

# ── Argument Parsing ────────────────────────────────────────────────────────
RUN_IRL=false
RUN_GA=false
RUN_RL=false
RUN_EVAL=false
HAS_MODE=false
PHASES=()
TRAIN_RATIO="0.8"
SEED="42"
CUSTOM_RESULTS_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h)
            sed -n '2,/^# =====/p' "$0" | grep -E "^# " | cut -c 3-
            exit 0
            ;;
        --irl)   RUN_IRL=true; HAS_MODE=true; shift ;;
        --ga)    RUN_GA=true;  HAS_MODE=true; shift ;;
        --rl)    RUN_RL=true;  HAS_MODE=true; shift ;;
        --eval)  RUN_EVAL=true; HAS_MODE=true; shift ;;
        --train_ratio) TRAIN_RATIO="$2"; shift 2 ;;
        --seed)        SEED="$2"; shift 2 ;;
        --results_dir) CUSTOM_RESULTS_DIR="$2"; shift 2 ;;
        picking|displacing|placing) PHASES+=("$1"); shift ;;
        *)
            echo -e "${RED}ERROR: Unknown argument '$1'${NC}"
            echo "Usage: ./train.sh [--irl] [--ga] [--rl] [--eval] [--results_dir DIR] [--train_ratio RATIO] [--seed SEED] [picking] [displacing] [placing]"
            exit 1
            ;;
    esac
done

if [ "$HAS_MODE" = false ]; then
    RUN_IRL=true
    RUN_GA=true
    RUN_RL=true
    RUN_EVAL=true
fi

if [ ${#PHASES[@]} -eq 0 ]; then
    PHASES=("picking" "displacing" "placing")
fi

# ── Generate Unique Results Directory or Resolve Existing ─────────────────
RESULTS_BASE="$SCRIPT_DIR/results"
mkdir -p "$RESULTS_BASE"

if [ -n "$CUSTOM_RESULTS_DIR" ]; then
    RUN_DIR="$CUSTOM_RESULTS_DIR"
elif [ "$RUN_EVAL" = true ] && [ "$RUN_IRL" = false ] && [ "$RUN_GA" = false ] && [ "$RUN_RL" = false ]; then
    LATEST_DIR=$(ls -td "$RESULTS_BASE"/*/ 2>/dev/null | grep "run_" | while read d; do
        if [ -n "$(ls "$d"*.zip 2>/dev/null)" ]; then echo "$d"; break; fi
    done | head -n 1)
    if [ -n "$LATEST_DIR" ]; then
        RUN_DIR="${LATEST_DIR%/}"
        echo -e "${YELLOW}  [Auto-Detect] Using most recent directory with models: $(basename "$RUN_DIR")${NC}"
    else
        day=$(date +%d)
        month=$(date +%m)
        day=$((10#$day))
        prefix="run_${month}_${day}"
        N=1
        while [ -d "$RESULTS_BASE/${prefix}_trial_${N}" ]; do N=$((N+1)); done
        RUN_DIR="$RESULTS_BASE/${prefix}_trial_${N}"
    fi
else
    day=$(date +%d)
    month=$(date +%m)
    day=$((10#$day))
    prefix="run_${month}_${day}"
    N=1
    while [ -d "$RESULTS_BASE/${prefix}_trial_${N}" ]; do N=$((N+1)); done
    RUN_DIR="$RESULTS_BASE/${prefix}_trial_${N}"
fi

mkdir -p "$RUN_DIR"
export UR_RL_RESULTS_DIR="$RUN_DIR"

# ── Banner ────────────────────────────────────────────────────────────────────
echo -e ""
echo -e "${BOLD}${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}${CYAN}║   UR5e Multi-Phase Training Pipeline (src: Train/Val) ║${NC}"
echo -e "${BOLD}${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}"
echo -e "${YELLOW}  Results Dir:  ${BOLD}$RUN_DIR${NC}"
echo -e "${YELLOW}  Phases:       ${BOLD}${PHASES[*]}${NC}"
echo -e "${YELLOW}  Train Ratio:  ${BOLD}$TRAIN_RATIO${NC}"
echo -e "${YELLOW}  Random Seed:  ${BOLD}$SEED${NC}"
echo -e ""

echo -e "${GREEN}Starting TensorBoard background process (http://localhost:6006)...${NC}"
tensorboard --logdir="$RESULTS_BASE" --port=6006 > /dev/null 2>&1 &
TB_PID=$!
echo -e "${YELLOW}TensorBoard PID: $TB_PID (will terminate on script exit)${NC}"

cleanup() {
    echo -e "${YELLOW}Stopping TensorBoard ($TB_PID)...${NC}"
    kill $TB_PID 2>/dev/null || true
}
trap cleanup EXIT

log_step() {
    echo -e ""
    echo -e "${BOLD}${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BOLD}${GREEN}  $1${NC}"
    echo -e "${BOLD}${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e ""
}

log_error() {
    echo -e ""
    echo -e "${BOLD}${RED}✗ ERROR in: $1${NC}"
    echo -e "${RED}  Check log output before proceeding.${NC}"
    echo -e ""
}

PIPELINE_START=$(date +%s)
declare -A PHASE_STATUS

for PHASE in "${PHASES[@]}"; do
    echo -e ""
    echo -e "${BOLD}${CYAN}┌─────────────────────────────────────────────┐${NC}"
    echo -e "${BOLD}${CYAN}│  PHASE: $(echo $PHASE | tr '[:lower:]' '[:upper:]')$(printf '%*s' $((38 - ${#PHASE})) '')│${NC}"
    echo -e "${BOLD}${CYAN}└─────────────────────────────────────────────┘${NC}"

    PHASE_START=$(date +%s)
    PHASE_OK=true

    # Step 1: AIRL Training
    if $RUN_IRL; then
        log_step "[$PHASE] Step 1/4 — AIRL Training (Imitation with Train/Val Split)"
        if python3 "$SRC/training/train_irl_imitation.py" --phase "$PHASE" --train_ratio "$TRAIN_RATIO" --seed "$SEED"; then
            echo -e "${GREEN}  ✓ AIRL (Train/Val) completed for $PHASE${NC}"
        else
            log_error "AIRL — phase $PHASE"
            PHASE_OK=false
        fi
    fi

    import_latest() {
        local file_pattern=$1
        if [ ! -f "$RUN_DIR/$file_pattern" ]; then
            local latest=$(ls -td "$RESULTS_BASE"/*/ 2>/dev/null | grep "run_" | while read d; do
                if [ -f "${d}${file_pattern}" ]; then echo "$d"; break; fi
            done | head -n 1)
            if [ -n "$latest" ]; then
                cp "${latest}${file_pattern}" "$RUN_DIR/"
                echo -e "${YELLOW}  [Auto-Import] Loaded $file_pattern from $(basename "$latest")${NC}"
            fi
        fi
    }

    # Step 2: GA Reward Calibration
    if $RUN_GA && $PHASE_OK; then
        import_latest "AIRL_${PHASE}_reward_net.pt"
        log_step "[$PHASE] Step 2/4 — Reward Calibration (GA)"
        if python3 "$SRC/training/train_ga_reward.py" --phase "$PHASE"; then
            echo -e "${GREEN}  ✓ GA completed for $PHASE${NC}"
        else
            log_error "GA Reward — phase $PHASE"
            PHASE_OK=false
        fi
    fi

    # Step 3: RL Agent Training
    if $RUN_RL && $PHASE_OK; then
        import_latest "AIRL_${PHASE}_reward_net.pt"
        import_latest "best_reward_weights_ga_${PHASE}.txt"
        import_latest "irl_stats_${PHASE}.json"
        
        log_step "[$PHASE] Step 3/4 — RL Agent Training (PPO)"
        if python3 "$SRC/training/train_rl_agent.py" --phase "$PHASE"; then
            echo -e "${GREEN}  ✓ RL Agent completed for $PHASE${NC}"
        else
            log_error "RL Agent — phase $PHASE"
            PHASE_OK=false
        fi
    fi

    # Step 4: Metrics Evaluation
    if $RUN_EVAL && $PHASE_OK; then
        log_step "[$PHASE] Step 4/4 — Metrics Evaluation (Train vs Validation Split)"
        if python3 "$SCRIPT_DIR/metrics_evaluation/evaluate_metrics.py" --results_dir "$RUN_DIR" --phase "$PHASE"; then
            echo -e "${GREEN}  ✓ Metrics Evaluation completed for $PHASE${NC}"
        else
            log_error "Metrics Evaluation — phase $PHASE"
            PHASE_OK=false
        fi
    fi

    PHASE_END=$(date +%s)
    PHASE_ELAPSED=$(( PHASE_END - PHASE_START ))
    PHASE_MM=$(( PHASE_ELAPSED / 60 ))
    PHASE_SS=$(( PHASE_ELAPSED % 60 ))

    if $PHASE_OK; then
        PHASE_STATUS[$PHASE]="✓ OK  (${PHASE_MM}m ${PHASE_SS}s)"
    else
        PHASE_STATUS[$PHASE]="✗ FAILED"
    fi
done

PIPELINE_END=$(date +%s)
PIPELINE_ELAPSED=$(( PIPELINE_END - PIPELINE_START ))
PIPELINE_MM=$(( PIPELINE_ELAPSED / 60 ))
PIPELINE_SS=$(( PIPELINE_ELAPSED % 60 ))

echo -e ""
echo -e "${BOLD}${CYAN}╔══════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}${CYAN}║         TRAINING PIPELINE SUMMARY            ║${NC}"
echo -e "${BOLD}${CYAN}╚══════════════════════════════════════════════╝${NC}"
for PHASE in "${PHASES[@]}"; do
    STATUS="${PHASE_STATUS[$PHASE]}"
    if [[ "$STATUS" == *"OK"* ]]; then
        echo -e "  ${GREEN}${BOLD}${PHASE}:${NC} $STATUS"
    else
        echo -e "  ${RED}${BOLD}${PHASE}:${NC} $STATUS"
    fi
done
echo -e ""
echo -e "  Total execution time: ${BOLD}${PIPELINE_MM}m ${PIPELINE_SS}s${NC}"
echo -e ""

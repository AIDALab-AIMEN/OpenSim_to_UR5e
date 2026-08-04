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

# ── Colores para logs ─────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/src"

# ── Parsear argumentos ────────────────────────────────────────────────────────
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
            echo -e "${RED}ERROR: Argumento desconocido '$1'${NC}"
            echo "Uso: ./train.sh [--irl] [--ga] [--rl] [--eval] [--results_dir DIR] [--train_ratio RATIO] [--seed SEED] [picking] [displacing] [placing]"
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

# Si no se especifican fases, usar las tres
if [ ${#PHASES[@]} -eq 0 ]; then
    PHASES=("picking" "displacing" "placing")
fi

# ── Generar Directorio Único de Resultados o Resolver Existente ─────────────
RESULTS_BASE="$SCRIPT_DIR/results"
mkdir -p "$RESULTS_BASE"

if [ -n "$CUSTOM_RESULTS_DIR" ]; then
    RUN_DIR="$CUSTOM_RESULTS_DIR"
elif [ "$RUN_EVAL" = true ] && [ "$RUN_IRL" = false ] && [ "$RUN_GA" = false ] && [ "$RUN_RL" = false ]; then
    # Buscar la última carpeta prueba_X que contenga modelos guardados
    LATEST_DIR=$(ls -td "$RESULTS_BASE"/*/ 2>/dev/null | grep "prueba_" | while read d; do
        if [ -n "$(ls "$d"*.zip 2>/dev/null)" ]; then echo "$d"; break; fi
    done | head -n 1)
    if [ -n "$LATEST_DIR" ]; then
        RUN_DIR="${LATEST_DIR%/}"
        echo -e "${YELLOW}  [Auto-Detect] Usando directorio más reciente con modelos: $(basename "$RUN_DIR")${NC}"
    else
        day=$(date +%d)
        month=$(date +%m)
        case $month in
          01) m="enero" ;; 02) m="febrero" ;; 03) m="marzo" ;; 04) m="abril" ;;
          05) m="mayo" ;; 06) m="junio" ;; 07) m="julio" ;; 08) m="agosto" ;;
          09) m="septiembre" ;; 10) m="octubre" ;; 11) m="noviembre" ;; 12) m="diciembre" ;;
        esac
        day=$((10#$day))
        prefix="${day}_de_${m}"
        N=1
        while [ -d "$RESULTS_BASE/${prefix}-prueba_${N}" ]; do N=$((N+1)); done
        RUN_DIR="$RESULTS_BASE/${prefix}-prueba_${N}"
    fi
else
    day=$(date +%d)
    month=$(date +%m)
    case $month in
      01) m="enero" ;; 02) m="febrero" ;; 03) m="marzo" ;; 04) m="abril" ;;
      05) m="mayo" ;; 06) m="junio" ;; 07) m="julio" ;; 08) m="agosto" ;;
      09) m="septiembre" ;; 10) m="octubre" ;; 11) m="noviembre" ;; 12) m="diciembre" ;;
    esac
    day=$((10#$day))
    prefix="${day}_de_${m}"
    N=1
    while [ -d "$RESULTS_BASE/${prefix}-prueba_${N}" ]; do N=$((N+1)); done
    RUN_DIR="$RESULTS_BASE/${prefix}-prueba_${N}"
fi

mkdir -p "$RUN_DIR"
export UR_RL_RESULTS_DIR="$RUN_DIR"

# ── Banner ────────────────────────────────────────────────────────────────────
echo -e ""
echo -e "${BOLD}${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}${CYAN}║   UR5e Multi-Phase Training Pipeline (src: Train/Val) ║${NC}"
echo -e "${BOLD}${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}"
echo -e "${YELLOW}  Carpetas:     ${BOLD}$RUN_DIR${NC}"
echo -e "${YELLOW}  Fases:        ${BOLD}${PHASES[*]}${NC}"
echo -e "${YELLOW}  Train Ratio:  ${BOLD}$TRAIN_RATIO${NC}"
echo -e "${YELLOW}  Random Seed:  ${BOLD}$SEED${NC}"
echo -e ""

# Lanzar TensorBoard automáticamente en segundo plano
echo -e "${GREEN}Iniciando TensorBoard en background (http://localhost:6006)...${NC}"
tensorboard --logdir="$RESULTS_BASE" --port=6006 > /dev/null 2>&1 &
TB_PID=$!
echo -e "${YELLOW}TensorBoard PID: $TB_PID (se cerrará al terminar el script)${NC}"

# Función para matar TensorBoard al salir
cleanup() {
    echo -e "${YELLOW}Deteniendo TensorBoard ($TB_PID)...${NC}"
    kill $TB_PID 2>/dev/null || true
}
trap cleanup EXIT

# ── Función auxiliar de logging ───────────────────────────────────────────────
log_step() {
    echo -e ""
    echo -e "${BOLD}${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BOLD}${GREEN}  $1${NC}"
    echo -e "${BOLD}${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e ""
}

log_error() {
    echo -e ""
    echo -e "${BOLD}${RED}✗ ERROR en: $1${NC}"
    echo -e "${RED}  Revisa el error anterior y corrige antes de continuar.${NC}"
    echo -e ""
}

# ── Registro de tiempos ───────────────────────────────────────────────────────
PIPELINE_START=$(date +%s)
declare -A PHASE_STATUS

# ── Loop principal ────────────────────────────────────────────────────────────
for PHASE in "${PHASES[@]}"; do
    echo -e ""
    echo -e "${BOLD}${CYAN}┌─────────────────────────────────────────────┐${NC}"
    echo -e "${BOLD}${CYAN}│  FASE: $(echo $PHASE | tr '[:lower:]' '[:upper:]')$(printf '%*s' $((38 - ${#PHASE})) '')│${NC}"
    echo -e "${BOLD}${CYAN}└─────────────────────────────────────────────┘${NC}"

    PHASE_START=$(date +%s)
    PHASE_OK=true

    # ── Paso 1: IRL (AIRL con Train/Val Split) ────────────────────────────────
    if $RUN_IRL; then
        log_step "[$PHASE] Paso 1/4 — Entrenamiento AIRL (Imitación con Train/Val Split)"
        if python3 "$SRC/train_irl_imitation.py" --phase "$PHASE" --train_ratio "$TRAIN_RATIO" --seed "$SEED"; then
            echo -e "${GREEN}  ✓ AIRL (Train/Val) completado para $PHASE${NC}"
        else
            log_error "AIRL — fase $PHASE"
            PHASE_OK=false
        fi
    fi

    # ── Auto-Importar dependencias si faltan ──────────────────────────────────
    import_latest() {
        local file_pattern=$1
        if [ ! -f "$RUN_DIR/$file_pattern" ]; then
            local latest=$(ls -td "$RESULTS_BASE"/*/ 2>/dev/null | grep "prueba_" | while read d; do
                if [ -f "${d}${file_pattern}" ]; then echo "$d"; break; fi
            done | head -n 1)
            if [ -n "$latest" ]; then
                cp "${latest}${file_pattern}" "$RUN_DIR/"
                echo -e "${YELLOW}  [Auto-Import] Cargado $file_pattern de $(basename "$latest")${NC}"
            fi
        fi
    }

    # ── Paso 2: GA Reward Calibration ─────────────────────────────────────────
    if $RUN_GA && $PHASE_OK; then
        import_latest "AIRL_${PHASE}_reward_net.pt"
        log_step "[$PHASE] Paso 2/4 — Calibración de Recompensa (GA)"
        if python3 "$SRC/train_ga_reward.py" --phase "$PHASE"; then
            echo -e "${GREEN}  ✓ GA completado para $PHASE${NC}"
        else
            log_error "GA Reward — fase $PHASE"
            PHASE_OK=false
        fi
    fi

    # ── Paso 3: RL Agent ──────────────────────────────────────────────────────
    if $RUN_RL && $PHASE_OK; then
        import_latest "AIRL_${PHASE}_reward_net.pt"
        import_latest "best_reward_weights_ga_${PHASE}.txt"
        import_latest "irl_stats_${PHASE}.json"
        
        log_step "[$PHASE] Paso 3/4 — Entrenamiento del Agente RL (PPO)"
        if python3 "$SRC/train_rl_agent.py" --phase "$PHASE"; then
            echo -e "${GREEN}  ✓ Agente RL completado para $PHASE${NC}"
        else
            log_error "RL Agent — fase $PHASE"
            PHASE_OK=false
        fi
    fi

    # ── Paso 4: Evaluación de Métricas (Train vs Validation) ──────────────────
    if $RUN_EVAL && $PHASE_OK; then
        log_step "[$PHASE] Paso 4/4 — Evaluación de Métricas (Train vs Validation Split)"
        if python3 "$SCRIPT_DIR/metrics_obtention/evaluate_metrics.py" --results_dir "$RUN_DIR" --phase "$PHASE"; then
            echo -e "${GREEN}  ✓ Evaluación de Métricas completada para $PHASE${NC}"
        else
            log_error "Evaluación de Métricas — fase $PHASE"
            PHASE_OK=false
        fi
    fi

    # ── Resumen de fase ───────────────────────────────────────────────────────
    PHASE_END=$(date +%s)
    PHASE_ELAPSED=$(( PHASE_END - PHASE_START ))
    PHASE_MM=$(( PHASE_ELAPSED / 60 ))
    PHASE_SS=$(( PHASE_ELAPSED % 60 ))

    if $PHASE_OK; then
        PHASE_STATUS[$PHASE]="✓ OK  (${PHASE_MM}m ${PHASE_SS}s)"
    else
        PHASE_STATUS[$PHASE]="✗ FALLO"
    fi
done

# ── Resumen final ─────────────────────────────────────────────────────────────
PIPELINE_END=$(date +%s)
PIPELINE_ELAPSED=$(( PIPELINE_END - PIPELINE_START ))
PIPELINE_MM=$(( PIPELINE_ELAPSED / 60 ))
PIPELINE_SS=$(( PIPELINE_ELAPSED % 60 ))

echo -e ""
echo -e "${BOLD}${CYAN}╔══════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}${CYAN}║     RESUMEN DEL ENTRENAMIENTO (src)   ║${NC}"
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
echo -e "  Tiempo total: ${BOLD}${PIPELINE_MM}m ${PIPELINE_SS}s${NC}"
echo -e ""

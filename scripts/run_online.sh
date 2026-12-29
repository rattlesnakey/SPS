set -e
MODEL=${1:-qwen3_4b}
DATA=${2:-data/aime24.jsonl}
CONFIG=${4:-configs/sps.yaml}
ARGS=(--config "$CONFIG" --model "$MODEL" --data "$DATA")
if [ -n "${3:-}" ]; then ARGS+=(--num-rollouts "$3"); fi
python -m online.run_sps "${ARGS[@]}"

set -e
MODEL=${1:-qwen3_4b}
CONFIG=${2:-configs/sps.yaml}
GEN_ARGS=()
EVAL_ARGS=(--config "$CONFIG")
if [ -n "${3:-}" ]; then
  GEN_ARGS+=(--num-rollouts "$3")
  EVAL_ARGS+=(--num-rollouts "$3")
fi
if [ -n "${4:-}" ]; then EVAL_ARGS+=(--pass-k "$4"); fi
OUTPUT_DIR=$(python -c 'import sys; from sps.config import evaluation_config, load_config, model_config, output_dir; cfg = load_config(sys.argv[1]); model_config(cfg, sys.argv[2]); evaluation_config(cfg, *(int(arg) if arg else None for arg in sys.argv[3:])); print(output_dir(cfg, sys.argv[2]))' "$CONFIG" "$MODEL" "${3:-}" "${4:-}")
for DATA in data/math500.jsonl data/Minerva-Math-272.jsonl data/olym.jsonl data/aime24.jsonl data/aime25.jsonl data/hmmt25.jsonl data/gpqa_diamond.jsonl data/strategyqa.jsonl data/livecodebench_release_v5_2024_08_01.jsonl
do
  STEM=$(basename "$DATA" .jsonl)
  PREDICTIONS="$OUTPUT_DIR/${STEM}_sps.jsonl"
  python -m online.run_sps --config "$CONFIG" --model "$MODEL" --data "$DATA" --output "$PREDICTIONS" "${GEN_ARGS[@]}"
  if [[ "$STEM" == livecodebench_* ]]; then
    SUBMISSION="$OUTPUT_DIR/${STEM}_submissions.json"
    python -m online.evaluate "${EVAL_ARGS[@]}" --data "$DATA" --predictions "$PREDICTIONS" --export-livecodebench "$SUBMISSION"
    printf 'LiveCodeBench submissions exported to %s; run the official grader before aggregating metrics (see README).\n' "$SUBMISSION"
  else
    python -m online.evaluate "${EVAL_ARGS[@]}" --data "$DATA" --predictions "$PREDICTIONS" --output "$OUTPUT_DIR/${STEM}_metrics.json"
  fi
done

set -e
MODE=${1:-sample}
MODEL=${2:-qwen3_4b}
if [ "$MODE" = "sample" ]; then
  python -m analysis.annotation_validation sample --annotations "outputs/$MODEL/candidate_annotations.jsonl" --output "outputs/$MODEL/human_validation.jsonl"
else
  python -m analysis.annotation_validation aggregate --reviews "outputs/$MODEL/human_validation.jsonl" --output "outputs/$MODEL/human_validation_summary.json"
fi

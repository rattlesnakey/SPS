set -e
MODEL=${1:-qwen3_4b}
CONFIG=${2:-configs/sps.yaml}
python -m analysis.probe_layers --config "$CONFIG" --model "$MODEL"

set -e
MODEL=${1:-qwen3_4b}
CONFIG=${2:-configs/sps.yaml}
NEEDS_DEDUP=$(python -c 'import sys; from pathlib import Path; from sps.config import load_config; d = load_config(sys.argv[1])["dedup"]; print(int(d["enabled"] and not Path(d["thresholds_path"]).is_file()))' "$CONFIG")
if [ "$NEEDS_DEDUP" = 1 ]; then
  python -m analysis.calibrate_dedup_thresholds --config "$CONFIG"
fi
python -m offline.prepare_calibration --config "$CONFIG" --model "$MODEL"
python -m offline.generate_and_annotate --config "$CONFIG" --model "$MODEL"
python -m offline.construct_bank --config "$CONFIG" --model "$MODEL"

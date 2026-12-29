set -e
CONFIG=${1:-configs/sps.yaml}
python -m analysis.calibrate_dedup_thresholds --config "$CONFIG"

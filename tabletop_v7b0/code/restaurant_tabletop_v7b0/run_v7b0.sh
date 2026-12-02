#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
case "${1:-help}" in
  tests) python3 -m unittest discover -s tests -v ;;
  audit) python3 integration_v7b0.py audit --input validation_data/v7a48 --out results/v7b0_handoff_audit.json ;;
  export) python3 integration_v7b0.py export --input validation_data/v7a48 --out results/v7b0_camera_observations.csv ;;
  audit-original) python3 integration_v7b0.py audit --input "${2:?Please provide path to original ZIP}" --out results/v7b0_original_zip_audit.json ;;
  help) echo "Usage: bash run_v7b0.sh {tests|audit|export|audit-original /path/to/debug.zip}" ;;
  *) echo "Unknown action. Run: bash run_v7b0.sh help"; exit 2 ;;
esac

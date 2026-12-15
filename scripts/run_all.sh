#!/usr/bin/env bash
# End-to-end demo on macOS / Linux. Run from the project root: bash scripts/run_all.sh
set -eu
exec deid evaluate --out "${1:-reports}" --data data/benchmark --images 30 --seed 41

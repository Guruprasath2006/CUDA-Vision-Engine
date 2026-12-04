#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make
mkdir -p artifacts
./image_batch "${1:-100}" "${2:-256}" "${3:-256}" | tee artifacts/execution.log
zip -q -r proof_of_execution.zip artifacts

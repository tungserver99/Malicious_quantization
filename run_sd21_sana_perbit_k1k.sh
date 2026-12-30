#!/usr/bin/env bash
set -euo pipefail

GENERATION_BATCH="${1:-16}"
if [[ ! "$GENERATION_BATCH" =~ ^[1-9][0-9]*$ ]]; then
  echo "Usage: bash run_sd21_sana_perbit_k1k.sh [generation_batch]" >&2
  exit 2
fi

SD21_PERBIT_GENERATION_BATCH="$GENERATION_BATCH" python -m sd21_perbit_k1k.pipeline all

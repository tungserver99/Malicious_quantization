#!/usr/bin/env bash
set -euo pipefail

python -m sd21_sana_rssf.pipeline "${1:-all}"

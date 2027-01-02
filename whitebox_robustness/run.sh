#!/usr/bin/env bash
set -euo pipefail

python -m whitebox_robustness.pipeline "$@"

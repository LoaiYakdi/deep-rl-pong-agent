#!/usr/bin/env bash

set -euo pipefail

CONFIG=${1:-configs/default.yaml}
shift || true

python train.py --config "$CONFIG" "$@"

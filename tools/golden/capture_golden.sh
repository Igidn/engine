#!/usr/bin/env bash
# Capture golden outputs from a llama.cpp reference server.
# See FORMAT.md for the dataset contract and typical invocations.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/capture_golden.py" "$@"

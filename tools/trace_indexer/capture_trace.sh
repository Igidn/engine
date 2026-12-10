#!/usr/bin/env bash
# Capture an indexer-selection trace from an instrumented reference run.
# See FORMAT.md for the dataset contract and typical invocations.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/capture_trace.py" "$@"

#!/bin/bash
# ============================================================
#  Tata Power Platform — Start Script
#  Works on: macOS (local) | Ubuntu (Oracle Cloud VM)
#  Usage:  bash start.sh
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$SCRIPT_DIR/backend"

# Default LLM settings — override via environment variable
# Local (Mac + LM Studio):  nothing to set, auto-detected
# Oracle Cloud (Ollama):    export LM_STUDIO_MODEL=gemma4:2b
export LM_STUDIO_MODEL="${LM_STUDIO_MODEL:-google/gemma-4-e2b}"
export PORT="${PORT:-8000}"

echo "======================================================"
echo "  Tata Power Causal AI Platform"
echo "  Model : $LM_STUDIO_MODEL"
echo "  Port  : $PORT"
echo "======================================================"

cd "$BACKEND_DIR"
python3 app.py


#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "Install uv or load it on Scholar, then rerun setup.sh." >&2
    exit 1
fi

case "${1:-gpu}" in
    cpu|local) uv sync --locked ;;
    gpu) uv sync --locked --group gpu ;;
    *) echo "Usage: ./setup.sh [gpu|cpu]" >&2; exit 2 ;;
esac

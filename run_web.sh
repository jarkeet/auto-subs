#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec uv run --no-sync streamlit run auto_sub/web/app.py --server.port "${PORT:-8502}" "$@"

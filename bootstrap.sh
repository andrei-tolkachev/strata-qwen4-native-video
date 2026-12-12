#!/usr/bin/env bash
# Isolated install with a CPU-only verification step.
set -euo pipefail
cd "$(dirname "$0")"
python="${PYTHON:-python3}"
"$python" -c 'import sys; assert sys.version_info >= (3, 12), "Use Python 3.12 or newer"'
for program in git c++ cmake ffmpeg ffprobe; do
    command -v "$program" >/dev/null || { echo "Install $program first" >&2; exit 1; }
done
if [[ $# -ne 0 && ( $# -ne 2 || ( "$1" != "--archive" && "$1" != "--checkout" ) ) ]]; then
    echo "Usage: bash bootstrap.sh [--archive FILE | --checkout DIR]" >&2
    exit 2
fi
"$python" -IB prepare.py "$@"
"$python" -m venv .work/venv
.work/venv/bin/python -m pip install --only-binary=:all: -r .work/Strata/terminal/requirements.txt 'pytest>=8,<10'
.work/venv/bin/python -B build.py
echo "CPU checks complete. See README for the separate CUDA build and launch."

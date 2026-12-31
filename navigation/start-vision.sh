#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=/usr/lib/python3/dist-packages
export LOADER_INFERENCE_BACKEND="${LOADER_INFERENCE_BACKEND:-hailo}"
exec /home/admin/stone_env/bin/python -u server.py --host 127.0.0.1 --port 8771 --vision-xy

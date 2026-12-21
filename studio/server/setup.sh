#!/bin/bash
# One-time setup for SideStep Studio on Linux with an NVIDIA GPU. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"
TOOLS=.tools
mkdir -p "$TOOLS"

for tool in uv node npm git curl tar sha256sum nvidia-smi; do
  command -v "$tool" >/dev/null || { echo "$tool is missing." >&2; exit 1; }
done
if [[ ! -x "$TOOLS/ffmpeg/bin/ffmpeg" ]] && ! command -v ffmpeg >/dev/null; then
  echo "ffmpeg is missing. Install it (e.g. sudo apt install ffmpeg) or put it in $TOOLS/ffmpeg/bin." >&2
  exit 1
fi

fetch() { # url target sha256
  local url=$1 target=$2 sum=$3 part
  if [[ -f "$target" ]] && echo "$sum  $target" | sha256sum -c --status; then return; fi
  part=$(mktemp "$target.XXXX")
  curl -fL --retry 2 -o "$part" "$url"
  echo "$sum  $part" | sha256sum -c -
  mv "$part" "$target"
}

[[ -d .venv ]] || uv venv -q --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -q -r requirements-server.txt
[[ -d .venv-gpu ]] || uv venv -q --python 3.10 .venv-gpu
VIRTUAL_ENV=$PWD/.venv-gpu uv pip install -q --index-strategy unsafe-best-match -r requirements-gpu.txt
# Spark packs the trained splats into SPZ.
npm ci --no-audit --no-fund --ignore-scripts --silent

# Brush 0.3.0 trains the classic COLMAP rooms.
brush="$TOOLS/brush-app-x86_64-unknown-linux-gnu/brush_app"
if ! echo "13d28ee06a388bc4e987774e890b594d60a75bba26064e82b4ee338a78f158a4  $brush" | sha256sum -c --status 2>/dev/null; then
  curl -fL --retry 2 https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-x86_64-unknown-linux-gnu.tar.xz \
    | tar -xJ -C "$TOOLS"
  echo "13d28ee06a388bc4e987774e890b594d60a75bba26064e82b4ee338a78f158a4  $brush" | sha256sum -c -
fi

# Pi3 code and Pi3X weights (see the Pi3 licence before any commercial use).
if [[ ! -d "$TOOLS/pi3repo/.git" ]]; then
  git clone -q https://github.com/yyfz/Pi3.git "$TOOLS/pi3repo"
fi
git -C "$TOOLS/pi3repo" -c advice.detachedHead=false checkout -q a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99
fetch https://huggingface.co/yyfz233/Pi3X/resolve/main/model.safetensors "$TOOLS/pi3x.safetensors" \
  69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a

# Depth Anything V2 Small, used by the COLMAP pipeline.
fetch https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx \
  "$TOOLS/depth-small.onnx" afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c

# 150k-splat copies of the demo rooms for phones and headsets.
mkdir -p "$TOOLS/demos-light"
for demo in ../../docs/demos/room-*.spz; do
  target="$TOOLS/demos-light/$(basename "$demo")"
  [[ -f "$target" ]] || PYTHONPATH=. .venv-gpu/bin/python light.py "$demo" "$target"
done

echo "Ready. Start with: $(pwd)/start.sh"

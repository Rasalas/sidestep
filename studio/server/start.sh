#!/bin/bash
# Starts SideStep Studio. Settings: SIDESTEP_LISTEN (default 127.0.0.1), SIDESTEP_PORT (8750),
# SIDESTEP_HOSTS (extra host names, e.g. LAN or Tailscale), RAUMSPUR_LIBRARY (rooms folder).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.tools/ffmpeg/bin:$HOME/.local/bin:$PATH"
export GLOG_logtostderr=1 GLOG_minloglevel=1
exec .venv/bin/python serve.py

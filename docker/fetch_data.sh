#!/bin/bash
# Download the authors' preprocessed KITTI tracking sequence 0013 (654 MB zip, Google Drive)
# Usage: docker/fetch_data.sh <data_dir>    -> <data_dir>/kitti_0013
# OMD swinging_4_unconstrained alternative: Drive id 1vNSPRcxiDF4f7gsgFkDubGbqQjy1lPdJ
set -e
D=${1:-./data}; ID=${2:-1zdgelbpe0O4MDkLi6HvDUnFfUedEz_l0}
mkdir -p "$D"; cd "$D"
command -v gdown >/dev/null || { python3 -m venv .venv && .venv/bin/pip -q install gdown && export PATH=$PWD/.venv/bin:$PATH; }
gdown "$ID" -O seq.zip
unzip -q seq.zip && rm seq.zip
ls

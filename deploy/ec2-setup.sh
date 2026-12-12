#!/usr/bin/env bash
# Prepare a fresh Ubuntu 24.04 EC2 instance to run a Swarm coordinator or node.
#   REPO=https://github.com/<you>/swarm.git MODEL=Qwen/Qwen2.5-0.5B-Instruct bash ec2-setup.sh
# Then set the shared secret (an env var keeps it out of `ps`) and start one role:
#   read -rs SWARM_TOKEN && export SWARM_TOKEN
#   coordinator:  cd swarm && .venv/bin/python -m swarm.coordinator --model "$MODEL"
#   node:         cd swarm && .venv/bin/python -m swarm.node --coordinator <coordinator-ip>:50051
set -euo pipefail
: "${REPO:?set REPO to the git URL of this project}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

sudo apt-get update -y
sudo apt-get install -y python3-venv git
[ -d swarm ] || git clone "$REPO" swarm
cd swarm
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
# Download the whole model now, so a re-shard after a failure loads from disk instead of the internet.
.venv/bin/hf download "$MODEL"

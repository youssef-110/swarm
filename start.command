#!/bin/bash
# Double-click on a Mac to start the demo. The first start installs what is needed.
cd "$(dirname "$0")" || exit 1
if [ ! -f .venv/.installed ]; then
  if command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ]; then
    PATH="$HOME/.local/bin:$PATH"
    [ -x .venv/bin/python ] || uv venv --python 3.11 .venv || exit 1
    uv pip install --python .venv/bin/python -r requirements.txt || exit 1
  else
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt || exit 1
  fi
  touch .venv/.installed  # only now: an interrupted install must run again
fi
exec .venv/bin/python -m swarm.demo "$@"

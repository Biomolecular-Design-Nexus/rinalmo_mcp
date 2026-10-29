#!/usr/bin/env bash
# Reproducible setup for rinalmo_mcp. All generated data stays outside the repo
# when WORK_ROOT is set to the approved /data1024 location.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
WORK_ROOT="${RINALMO_WORK_ROOT:-/data1024/macromnex}"
UPSTREAM_COMMIT="2c2c5c14a5ae609d8c560a5d9ca32e51e0288955"
RUNTIME="${RINALMO_RUNTIME_ROOT:-$WORK_ROOT/runtime/rinalmo_mcp}"
UPSTREAM="$RUNTIME/upstream/RiNALMo"
ENV_DIR="$RUNTIME/venv"

mkdir -p "$RUNTIME/upstream" "$RUNTIME/home" "$WORK_ROOT/cache/pip/rinalmo_mcp"

if [ ! -d "$UPSTREAM/.git" ]; then
    git clone https://github.com/lbcb-sci/RiNALMo.git "$UPSTREAM"
fi
git -C "$UPSTREAM" fetch --depth=1 origin "$UPSTREAM_COMMIT"
git -C "$UPSTREAM" checkout --detach "$UPSTREAM_COMMIT"

python3 -m venv "$ENV_DIR"
export HOME="$RUNTIME/home"
export PIP_CACHE_DIR="$WORK_ROOT/cache/pip/rinalmo_mcp"
export TMPDIR="$WORK_ROOT/tmp/rinalmo_mcp"
mkdir -p "$TMPDIR"
"$ENV_DIR/bin/python" -m pip install --upgrade "pip==26.2.2" "setuptools==80.9.0" "wheel==0.45.1"
"$ENV_DIR/bin/python" -m pip install -r "$ROOT/requirements.txt"

ln -sfn "$UPSTREAM" "$ROOT/repo/RiNALMo" 2>/dev/null || {
    mkdir -p "$ROOT/repo"
    ln -sfn "$UPSTREAM" "$ROOT/repo/RiNALMo"
}
ln -sfn "$ENV_DIR" "$ROOT/env"

echo "Setup complete."
echo "Python: $ROOT/env/bin/python"
echo "Official RiNALMo: $UPSTREAM @ $UPSTREAM_COMMIT"
echo "Real inference auto-selects standard attention on CPU/pre-Ampere and flash-attn on Ampere+."
echo "Scientific heads still require a matching fine-tuned task checkpoint."

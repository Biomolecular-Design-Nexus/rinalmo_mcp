#!/bin/bash
# Quick setup script for RiNALMo MCP
# Comprehensive RNA sequence analysis using RiNALMo (650M parameter RNA Language Model)

set -e
cd "$(dirname "$0")"

echo "Setting up RiNALMo MCP..."

# Create environment from RiNALMo's environment.yml (requires conda/mamba)
if [ -f repo/RiNALMo/environment.yml ]; then
    (command -v mamba >/dev/null 2>&1 && mamba env create -f repo/RiNALMo/environment.yml -p ./env) || \
    (command -v conda >/dev/null 2>&1 && conda env create -f repo/RiNALMo/environment.yml -p ./env) || \
    (echo "Warning: Neither mamba nor conda found, cannot create RiNALMo environment" && exit 1)
else
    # Fallback: create basic environment
    (command -v mamba >/dev/null 2>&1 && mamba create -p ./env python=3.10 -y) || \
    (command -v conda >/dev/null 2>&1 && conda create -p ./env python=3.10 -y) || \
    (echo "Warning: Neither mamba nor conda found, creating venv instead" && python3 -m venv ./env)
fi

# Install MCP dependencies
./env/bin/pip install fastmcp loguru --ignore-installed

echo "Setup complete for RiNALMo MCP!"
echo "To activate: conda activate ./env"

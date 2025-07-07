#!/bin/bash
set -e

# Install uv if not already installed
if ! command -v uv &> /dev/null; then
    echo "Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# Create virtual environment using uv
echo "Creating virtual environment..."
uv venv

# Detect platform and install appropriate dependencies
if [[ "$(uname -m)" == "arm64" && "$(uname -s)" == "Darwin" ]]; then
    echo "Detected Apple Silicon - Installing with MPS support..."
    uv pip install -e ".[mps,dev]" --index-url https://pypi.org/simple
elif command -v nvidia-smi &> /dev/null; then
    echo "Detected NVIDIA GPU - Installing with CUDA support..."
    uv pip install -e ".[cuda,dev]" --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu118
else
    echo "Installing CPU-only version..."
    uv pip install -e ".[cpu,dev]" --index-url https://pypi.org/simple
fi

echo "Setup complete! Activate the virtual environment with: source .venv/bin/activate"
echo ""
if [[ "$(uname -m)" == "arm64" && "$(uname -s)" == "Darwin" ]]; then
    echo "Note: PyTorch is configured to use MPS (Metal Performance Shaders) for acceleration on this Apple Silicon machine."
    echo "To use MPS in your code, use: device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')"
fi 
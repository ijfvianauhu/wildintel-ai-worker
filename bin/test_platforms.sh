#!/bin/bash
set -e

echo "Testing platform configurations..."

# Function to run the test in Docker
run_docker_test() {
    local dockerfile=$1
    local tag=$2
    local extra_args=$3
    echo -e "\n[Testing $tag build]"
    echo "Building Docker image..."
    docker build -t trapper-worker:$tag -f $dockerfile .
    echo "Running platform test..."
    docker run --rm $extra_args trapper-worker:$tag python3 src/test_platform.py
}

# Test local installation
echo -e "\n[Testing local installation]"
if [ ! -d ".venv" ]; then
    echo "Setting up local environment..."
    ./bin/setup.sh
fi

# Ensure we're in the virtual environment
source .venv/bin/activate
echo "Running platform test..."
python3 src/test_platform.py
deactivate

# Test CUDA Docker build
if command -v nvidia-smi &> /dev/null; then
    run_docker_test "docker/Dockerfile" "cuda" "--gpus all"
else
    echo -e "\n[Skipping CUDA test - No NVIDIA GPU detected]"
fi

# Test CPU-only Docker build
run_docker_test "docker/Dockerfile.nocuda" "cpu" ""

echo -e "\nAll platform tests completed!" 
#!/bin/bash
set -e

# Default values
REGISTRY=${CI_REGISTRY_IMAGE:-"registry.gitlab.com/trapperai/trapper-ai-worker"}
TAG=${CI_COMMIT_SHA:-"latest"}
PUSH=false
LOAD=false
VARIANT="both"  # can be "cpu", "cuda", or "both"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --push)
      PUSH=true
      shift
      ;;
    --load)
      LOAD=true
      shift
      ;;
    --registry)
      REGISTRY="$2"
      shift 2
      ;;
    --tag)
      TAG="$2"
      shift 2
      ;;
    --variant)
      VARIANT="$2"
      if [[ ! "$VARIANT" =~ ^(cpu|cuda|both)$ ]]; then
        echo "Error: variant must be one of: cpu, cuda, both"
        exit 1
      fi
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

# Ensure buildx is available
echo "Setting up Docker buildx..."

# Always set up multi-platform support with docker-container driver
echo "Setting up docker-container driver for multi-platform support..."

# Remove existing builder if it exists
docker buildx rm trapper-builder 2>/dev/null || true

# Create a new builder with docker-container driver for multi-platform support
docker buildx create \
  --name trapper-builder \
  --driver docker-container \
  --bootstrap \
  --use

# Verify the builder supports the required platforms
echo "Available platforms:"
docker buildx inspect --bootstrap

# Build flags
COMMON_BUILD_FLAGS="--progress=plain --cache-from type=registry,ref=$REGISTRY:buildcache"
if [ "$PUSH" = true ]; then
  COMMON_BUILD_FLAGS="$COMMON_BUILD_FLAGS --push --cache-to type=registry,ref=$REGISTRY:buildcache,mode=max"
elif [ "$LOAD" = true ]; then
  COMMON_BUILD_FLAGS="$COMMON_BUILD_FLAGS --load"
fi

# Build CUDA version if requested (cuda or both)
if [[ "$VARIANT" =~ ^(cuda|both)$ ]]; then
  echo "Building CUDA version (x86_64 only)..."
  if ! docker buildx build $COMMON_BUILD_FLAGS \
    --platform linux/amd64 \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    $([ -n "$TAG" ] && echo "--tag $REGISTRY:$TAG") \
    -f docker/Dockerfile \
    .; then
    echo "Failed to build CUDA version"
    exit 1
  fi
fi

# Build CPU version if requested (cpu or both)
if [[ "$VARIANT" =~ ^(cpu|both)$ ]]; then
  echo "Building CPU version (multiplatform)..."
  if ! docker buildx build $COMMON_BUILD_FLAGS \
    --platform linux/amd64,linux/arm64 \
    --build-arg BUILDKIT_INLINE_CACHE=1 \
    --build-arg UV_INDEX_STRATEGY=unsafe-best-match \
    $([ -n "$TAG" ] && echo "--tag $REGISTRY:${TAG}-cpu") \
    -f docker/Dockerfile.nocuda \
    .; then
    echo "Failed to build CPU version"
    exit 1
  fi
fi

echo "Build completed successfully!" 
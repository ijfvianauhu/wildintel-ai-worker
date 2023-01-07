
#!/bin/bash

set -e

export IMAGE_NAME=trapper-ai-megadetector-runtime
export IMAGE_TAG_WORKER=local
DOCKERFILE=docker/Dockerfile

export TRAPPERAI_USERNAME=ai_queue_user
export TRAPPERAI_PASSWORD=trapperai_pass
export TRAPPERAI_URL=http://192.168.33.99:8090
export TRAPPERAI_RABBIT_URL=192.168.33.99:8072

export QUEUE_NAME=trapperai_runtime__default

export CODE_DIR=$PWD
export DEV_MODE=1

docker build -t $IMAGE_NAME:$IMAGE_TAG_WORKER -f $DOCKERFILE .
docker-compose -f docker/docker-compose.base.yml -f docker/docker-compose.dev.yml up
# docker run --rm -it \
#     -e DEV_MODE=1 \
#     -v $(pwd):/code \
#     -e TRAPPERAI_LOG_LEVEL=info \
#     --name trapper-ai-runtime \
#     $IMAGE
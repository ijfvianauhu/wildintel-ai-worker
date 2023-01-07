#!/bin/bash

set -e

export PYTHONPATH=$PYTHONPATH:/code/src
exec ./bin/run.sh celery -A worker worker -l "$TRAPPERAI_LOG_LEVEL" -Q "$QUEUE_NAME" -c 1 --pool prefork


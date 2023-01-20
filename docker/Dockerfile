FROM nvidia/cuda:11.1.1-runtime-ubuntu20.04 as base

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONFAULTHANDLER=1 \
    PYTHONHASHSEED=random \
    PYTHONUNBUFFERED=1 \
    TZ=Etc/UTC

RUN apt-get update && \
    apt-get install \
    build-essential \
    python3.8 python3-pip python3-setuptools python3-distutils \
    ffmpeg libsm6 libxext6 \
    libpq-dev \
    -y --no-install-recommends

RUN mkdir /code && mkdir /model_cache

ADD requirements.txt /code
WORKDIR /code

RUN python3.8 -m pip install --upgrade pip --no-cache-dir
RUN python3.8 -m pip install \
    -r requirements.txt \
    --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu113

RUN chown -R 1000:1000 /model_cache

ADD . /code

ENV TRAPPERAI_LOG_LEVEL=info

CMD ["./bin/worker.sh"]

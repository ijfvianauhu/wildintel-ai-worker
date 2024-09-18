# FROM nvidia/cuda:11.1.1-runtime-ubuntu20.04 as base
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONFAULTHANDLER=1 \
    PYTHONHASHSEED=random \
    PYTHONUNBUFFERED=1 \
    TZ=Etc/UTC

RUN apt-get update && \
    apt-get install \
    build-essential \
    python3 python3-pip python3-setuptools python3-distutils \
    ffmpeg libsm6 libxext6 sudo \
    -y --no-install-recommends

# RUN useradd -m docker && echo "docker:docker" | chpasswd && adduser docker sudo
USER root

RUN mkdir /code && mkdir /model_cache

ADD requirements.txt /code
WORKDIR /code

RUN python3 -m pip install --upgrade pip --no-cache-dir
RUN python3 -m pip install \
    -r requirements.txt \
    --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu118

RUN chown -R 1000:1000 /model_cache

ADD . /code

ENV TRAPPERAI_LOG_LEVEL=info

EXPOSE 8888

CMD ["./bin/worker.sh"]

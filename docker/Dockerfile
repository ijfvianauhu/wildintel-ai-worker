FROM tensorflow/tensorflow:2.7.0-gpu

RUN rm /etc/apt/sources.list.d/cuda.list
RUN rm /etc/apt/sources.list.d/nvidia-ml.list

RUN apt-get update && \
    apt-get install \
    build-essential \
    python3.8 python3-pip python3-setuptools python3-distutils \
    ffmpeg libsm6 libxext6 \
    libpq-dev \
    -y --no-install-recommends

ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
RUN mkdir /code && mkdir /model_cache

ADD requirements.txt /code
WORKDIR /code

RUN python3.8 -m pip install --upgrade pip --no-cache-dir
RUN python3.8 -m pip install -r requirements.txt --no-cache-dir

RUN chown -R 1000:1000 /model_cache

ADD . /code

ENV TRAPPERAI_LOG_LEVEL=info

CMD ["./bin/worker.sh"]

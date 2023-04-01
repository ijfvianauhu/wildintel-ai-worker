# Trapper AI Worker

### Installation (Docker)

In order to deploy TrapperAI Worker using docker you will need Docker and docker-compose installed on your system.

#### Configuration

You will need to create `.env` file containing configuration options for TrapperAI Worker

- `TRAPPERAI_USERNAME` required; username in TrapperAI for this runtime worker
- `TRAPPERAI_PASSWORD` required; password in TrapperAI for this runtime worker
- `TRAPPERAI_URL` URL to the main TrapperAI app
- `TRAPPERAI_RABBIT_URL` RabbitMQ URL for TrapperAI instance. By default it will be the same host as ./TrapperAI main instance, and port 8072
- `BUILD_IMAGES` optional; when set to `1` all docker images will be build locally, otherwise images will be pulled from docker registry.
  By default, images are pulled from docker registry. Make sure that docker is authorized to pull images from `oscf/trapper-ai-worker` registry,
  for example by logging in using `docker login registry.gitlab.com`
- `ACTIVE_BRANCH` optional; default: `master`; Branch to use for pulling images.
- `COMPOSE_PROJECT_NAME` prefix used eg. for docker-compose container names, defaults to `trapper-ai-worker`
- `IMAGE_NAME` defaults to `registry.gitlab.com/oscf/trapper-ai-worker`
- `TRAPPERAI_LOG_LEVEL` defaults to `info`
- `DEV_MODE` if set to `1` project directory will be mounted as a docker volume. Gunicorn and celery workers will be restarted on each code change.
- `MOUNT_VOLUMES` if set to `1` volumes will be mounted to local file system, otherwise mounted volumes will be used
- `VOLUMES_DIR` defaults to `./volumes` and is used as mount point for volumes when `MOUNT_VOLUMES` is enabled
- `USE_GPU` if set to 1, GPU will be used in AI worker

#### TrapperAI deployment commands

You can use `./trapperai_worker.sh` script to deploy entire TrapperAI stack

- `./trapperai_worker.sh start` start entire stack using `.env` config
- `./trapperai_worker.sh start-i` start "interactive", so stack will be stopped when you use ctrl+c
- `./trapperai_worker.sh logs` attach to container logs for all containers
- `./trapperai_worker.sh stop` stop running stack
- `./trapperai_worker.sh shell` starts new interactive bash session in the `web` container

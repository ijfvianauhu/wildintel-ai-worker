import enum
import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import numpy as np
from pydantic import BaseModel

import structlog
from celery import Celery
from celery import signals

import requests

from urllib.parse import urljoin
from predictors.predictor_factory import AIPredictorFactory

from predictors.predictors import AIPredictor
from celery.utils.log import get_task_logger


QUEUE_NAME_PREFIX = "trapper-ai-runtime"

app = Celery(
    "TrapperAI Runtime Worker",
)

os.environ["CELERY_CONFIG_MODULE"] = "celeryconfig"


logger: structlog.BoundLogger = structlog.wrap_logger(get_task_logger(__name__))


@signals.task_prerun.connect
def on_task_prerun(sender, task_id, task, args, kwargs, **_):
    structlog.contextvars.bind_contextvars(task_id=task_id, task_name=task.name)


class ModelInfo(BaseModel):
    id: str
    model_file_hash: str
    predictor_class: str
    model_config: dict


class ResourceInfo(BaseModel):
    id: str
    status: str


class MinimalPredictionJob(BaseModel):
    id: str
    prediction_model_id: str


class ResourceBatch(BaseModel):
    id: str
    resources: List[ResourceInfo]
    processing_stage: str
    processing_status: str
    job: MinimalPredictionJob


class Predictions(BaseModel):
    bboxes: List[List[float]]
    scores: List[float]
    classes: List[float]


class ResourceProcessingResult(BaseModel):
    id: str
    errors: Optional[List[str]]
    predictions: Optional[Predictions]


class ResourceProcessingResultList(BaseModel):
    __root__: List[ResourceProcessingResult]


# Those values must match exactly values specified in TrapperAI
class ProcessingStage(enum.Enum):
    CREATED = 100
    RESOURCE_DOWNLOADING = 200
    RESOURCE_DOWNLOADING_FINISHED = 250
    PREDICTION = 300
    FINISHED = 400


class TrapperAIClient:
    access_token: Optional[str]
    refresh_token: Optional[str]

    def __init__(self) -> None:
        self.trapperai_url = os.environ["TRAPPERAI_URL"]
        self.trapperai_username = os.environ["TRAPPERAI_USERNAME"]
        self.trapperai_password = os.environ["TRAPPERAI_PASSWORD"]
        self.access_token = None
        self.refresh_token = None

    def obtain_new_token(self):
        response = requests.post(
            urljoin(self.trapperai_url, "/api/token/"),
            json={
                "username": self.trapperai_username,
                "password": self.trapperai_password,
            },
        )

        response.raise_for_status()

        self.access_token = response.json()["access"]
        self.refresh_token = response.json()["refresh"]

    def refresh_token(self):
        response = requests.post(
            urljoin(self.trapperai_url, "/api/token/refresh/"),
            {
                "refresh": self.refresh_token,
            },
        )

        response.raise_for_status()

        self.access_token = response.json()["access"]
        self.refresh_token = response.json()["refresh"]

    def _get(self, endpoint: str, is_json=True):
        response = requests.get(
            urljoin(self.trapperai_url, endpoint),
            headers={"Authorization": f"Bearer {self.access_token}"},
        )

        response.raise_for_status()

        if is_json:
            return response.json()
        return response.content

    def _post(self, endpoint: str, data: dict):
        response = requests.post(
            urljoin(self.trapperai_url, endpoint),
            json=data,
            headers={"Authorization": f"Bearer {self.access_token}"},
        )

        if response.status_code == 400:
            logger.error(
                "Error during communication with TrapperAI server",
                error=response.json(),
            )

        response.raise_for_status()

        return response.json()

    def _patch(self, endpoint: str, data: dict):
        response = requests.patch(
            urljoin(self.trapperai_url, endpoint),
            json=data,
            headers={"Authorization": f"Bearer {self.access_token}"},
        )

        if response.status_code == 400:
            logger.error(
                "Error during communication with TrapperAI server",
                error=response.json(),
            )

        response.raise_for_status()

        return response.json()

    def fetch_batch_data(self, batch_id: str):
        data = self._get(f"/api/resource_batches/{batch_id}/")
        return ResourceBatch.parse_obj(data)

    def fetch_image(self, resource_id: str):
        data = self._get(f"/api/resources/{resource_id}/image/", is_json=False)

        return cv2.imdecode(np.fromstring(data, np.uint8), cv2.IMREAD_COLOR)

    def fetch_model_info(self, model_id: str):
        data = self._get(f"/api/prediction_models/{model_id}/")
        return ModelInfo.parse_obj(data)

    def fetch_model_file(self, model_id: str):
        return self._get(
            f"/api/prediction_models/{model_id}/model_file/", is_json=False
        )

    def save_batch_results(
        self, batch_id: str, results: List[ResourceProcessingResult]
    ):
        logger.info("save_batch_results", results=results)
        return self._post(
            f"/api/resource_batches/{batch_id}/save_results/",
            data=ResourceProcessingResultList(__root__=results).dict()["__root__"],
        )

    def update_batch_processing_stage(self, batch_id: str, new_stage: ProcessingStage):
        self._patch(
            f"/api/resource_batches/{batch_id}/", {"processing_stage": new_stage.value}
        )


class PredictionModelManager:
    loaded_models: Dict[str, AIPredictor]

    def __init__(self) -> None:
        self.loaded_models = dict()
        self.model_cache_dir = Path("/model_cache")
        self.model_cache_dir.mkdir(exist_ok=True)
        self.factory = AIPredictorFactory()

    def _calculate_checksum(self, file_path: Path) -> str:
        with file_path.open("rb") as f:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(4096), b""):
                h.update(chunk)
            return h.hexdigest()

    def _get_model_file_name(self, model_info: ModelInfo):
        ext = self.factory.get_model_file_extension(model_info.predictor_class)
        return f"{model_info.id}{ext}"

    def get_predictor(self, client: TrapperAIClient, model_info: ModelInfo):
        if model_info.id in self.loaded_models:
            logger.info("Predictor already loaded", model_info=model_info)
            return self.loaded_models[model_info.id]

        model_file_path = self.model_cache_dir / self._get_model_file_name(model_info)

        if (
            not model_file_path.exists()
            or self._calculate_checksum(model_file_path) != model_info.model_file_hash
        ):
            logger.info("Downloading model", model_info=model_info)
            with model_file_path.open("wb") as f:
                f.write(client.fetch_model_file(model_info.id))

            assert (
                self._calculate_checksum(model_file_path) == model_info.model_file_hash
            )

            logger.info("Model downloaded", model_info=model_info)

        logger.info("Loading model", model_info=model_info)
        predictor = self.factory.create_predictor(
            predictor_class=model_info.predictor_class,
            model_file_path=model_file_path,
            model_config=model_info.model_config,
        )

        self.loaded_models[model_info.id] = predictor

        return predictor


prediction_model_manager = PredictionModelManager()


@app.task(name="trapperai_runtime.run_batch_prediction")
def run_batch_prediction(batch_id: str):
    try:
        log = logger.bind(batch_id=batch_id)

        log.info("Started processing of resource batch")

        client = TrapperAIClient()
        log.info("Obtaining auth token")
        client.obtain_new_token()

        client.update_batch_processing_stage(batch_id, ProcessingStage.PREDICTION)

        log.info("Fetching resource batch data")
        batch = client.fetch_batch_data(batch_id)

        log.info("Fetching prediction model info")
        model_info = client.fetch_model_info(batch.job.prediction_model_id)

        log.info("Preparing predictor")
        predictor = prediction_model_manager.get_predictor(client, model_info)

        results = []

        for i, resource in enumerate(batch.resources):
            log.info(
                "Processing resource",
                resource_no=i + 1,
                batch_size=len(batch.resources),
            )

            image = client.fetch_image(resource.id)

            bboxes = predictor.predict(image)
            print(bboxes)

            result = ResourceProcessingResult(
                id=resource.id, predictions=Predictions.parse_obj(bboxes)
            )
            results.append(result)

            log.info(
                "Prediction for resource finished",
                resource_no=i + 1,
                batch_size=len(batch.resources),
                result=result,
            )

        log.info("Saving processing results")
        client.save_batch_results(batch.id, results)
        client.update_batch_processing_stage(batch_id, ProcessingStage.FINISHED)

        log.info("Batch processing finished")
    except Exception as ex:
        logger.exception(ex)

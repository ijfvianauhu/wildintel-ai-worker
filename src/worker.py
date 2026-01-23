import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Dict, List, Optional
import cv2
import warnings


import structlog
from celery import Celery, Task
from celery import signals

# Suppress PyTorch autocast deprecation warning
warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*torch.cuda.amp.autocast.*"
)

import requests

from urllib.parse import urljoin

from tenacity import (
    before_log,
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_fixed,
    RetryError,
)
from api_models import (
    ModelInfo,
    Predictions,
    ProcessingStatus,
    ProcessingStage,
    ResourceBatch,
    ResourceInfo,
    ResourceProcessingResult,
    ResourceProcessingResultList,
    ResourceProcessingStatus,
    TrapperDetectedObject,
)
from predictors.predictor_factory import AIPredictorFactory

from predictors.base import AIPredictor, Bbox
from celery.utils.log import get_task_logger

from trackers.majority_voting_tracker import MajorityVotingTracker
from trackers.tracker_factory import TrackerFactory


QUEUE_NAME_PREFIX = "trapper-ai-runtime"

app = Celery(
    "TrapperAI Runtime Worker",
)

os.environ["CELERY_CONFIG_MODULE"] = "celeryconfig"


logger: structlog.BoundLogger = structlog.wrap_logger(get_task_logger(__name__))


@signals.task_prerun.connect
def on_task_prerun(sender, task_id, task, args, kwargs, **_):
    structlog.contextvars.bind_contextvars(task_id=task_id, task_name=task.name)


class TrapperAIClient:
    _access_token: Optional[str]
    _refresh_token: Optional[str]

    def __init__(self) -> None:
        self.trapperai_url = os.environ["TRAPPERAI_URL"]
        self.trapperai_username = os.environ["TRAPPERAI_USERNAME"]
        self.trapperai_password = os.environ["TRAPPERAI_PASSWORD"]
        self._access_token = None
        self._refresh_token = None

    def obtain_new_token(self):
        response = requests.post(
            urljoin(self.trapperai_url, "/api/token/"),
            json={
                "username": self.trapperai_username,
                "password": self.trapperai_password,
            },
        )

        response.raise_for_status()

        self._access_token = response.json()["access"]
        self._refresh_token = response.json()["refresh"]

    def refresh_token(self):
        if not self._refresh_token:
            self.obtain_new_token()
            return
        try:
            response = requests.post(
                urljoin(self.trapperai_url, "/api/token/refresh/"),
                json={
                    "refresh": self._refresh_token,
                },
            )

            if response.status_code == 400:
                logger.error("refresh token request failed", r=response.content)

            response.raise_for_status()

            logger.info("refresh", r=response.json())

            self._access_token = response.json()["access"]
            # self._refresh_token = response.json()["refresh"]
        except requests.RequestException:
            self.obtain_new_token()

    def _get(
        self,
        endpoint: str,
        is_json=True,
        timeout: Optional[int] = None,
        streaming=False,
        token_just_refreshed=False,
    ):
        response = requests.get(
            urljoin(self.trapperai_url, endpoint),
            headers={"Authorization": f"Bearer {self._access_token}"},
            timeout=timeout,
            stream=streaming,
        )

        if not response.ok:
            logger.error(
                "Error during communication with TrapperAI server",
                endpoint=endpoint,
                status_code=response.status_code,
                error=response.content,
            )
            if response.status_code == 401 and not token_just_refreshed:
                logger.info("Request failed with 401, trying to refresh token")
                self.refresh_token()
                return self._get(
                    endpoint=endpoint,
                    is_json=is_json,
                    timeout=timeout,
                    streaming=streaming,
                    token_just_refreshed=True,
                )

        response.raise_for_status()

        if streaming:
            return response

        if is_json:
            return response.json()
        return response.content

    def _post(self, endpoint: str, data: dict, token_just_refreshed=False):
        response = requests.post(
            urljoin(self.trapperai_url, endpoint),
            json=data,
            headers={"Authorization": f"Bearer {self._access_token}"},
        )

        if response.status_code == 400:
            logger.error(
                "Error during communication with TrapperAI server",
                error=response.json(),
            )

        if response.status_code == 401 and not token_just_refreshed:
            logger.info("Request failed with 401, trying to refresh token")
            self.refresh_token()
            return self._post(endpoint=endpoint, data=data, token_just_refreshed=True)

        response.raise_for_status()

        return response.json()

    def _patch(self, endpoint: str, data: dict):
        response = requests.patch(
            urljoin(self.trapperai_url, endpoint),
            json=data,
            headers={"Authorization": f"Bearer {self._access_token}"},
        )

        if response.status_code == 400:
            logger.error(
                "Error during communication with TrapperAI server",
                error=response.json(),
            )

        response.raise_for_status()

        return response.json()

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_fixed(1),
        before=before_log(logger, logging.INFO),  # type: ignore
    )
    def fetch_batch_data(self, batch_id: str):
        data = self._get(f"/api/resource_batches/{batch_id}/")
        return ResourceBatch.parse_obj(data)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_fixed(1),
        before=before_log(logger, logging.INFO),  # type: ignore
    )
    def fetch_resource_to_file(self, resource_id: str, file_path: Path):
        response = self._get(
            f"/api/resources/{resource_id}/image/",
            is_json=False,
            timeout=300,
            streaming=True,
        )
        with file_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=4096):
                f.write(chunk)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_fixed(1),
        before=before_log(logger, logging.INFO),
    )
    def fetch_model_info(self, model_id: str):
        data = self._get(f"/api/prediction_models/{model_id}/")
        return ModelInfo.parse_obj(data)

    def fetch_model_file(self, model_id: str):
        return self._get(
            f"/api/prediction_models/{model_id}/model_file/",
            is_json=False,
            timeout=600,
            streaming=True,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_fixed(1),
        before=before_log(logger, logging.INFO),
    )
    def save_batch_results(
        self, batch_id: str, results: List[ResourceProcessingResult]
    ):
        return self._post(
            f"/api/resource_batches/{batch_id}/save_results/",
            data=ResourceProcessingResultList(__root__=results).dict()["__root__"],
        )

    def update_batch_processing_stage(self, batch_id: str, new_stage: ProcessingStage):
        self._patch(
            f"/api/resource_batches/{batch_id}/", {"processing_stage": new_stage.value}
        )

    def update_batch_processing_status(
        self, batch_id: str, new_status: ProcessingStatus, error_msg: str = ""
    ):
        self._patch(
            f"/api/resource_batches/{batch_id}/",
            {"processing_status": new_status.value, "processing_error_msg": error_msg},
        )


class PredictionModelManager:
    loaded_models: Dict[str, AIPredictor]
    loaded_models_config: Dict[str, dict]
    loaded_models_file_hash: Dict[str, str]

    def __init__(self) -> None:
        self.loaded_models = dict()
        self.loaded_models_config = dict()
        self.loaded_models_file_hash = dict()
        self.model_cache_dir = Path(os.environ.get("MODEL_CACHE_DIR", "/model_cache"))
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
        import gc

        gc.collect()
        if model_info.id in self.loaded_models:
            if json.dumps(model_info.model_config, sort_keys=True) != json.dumps(
                self.loaded_models_config[model_info.id], sort_keys=True
            ):
                logger.info(
                    "Predictor already loaded, but with different config",
                    model_info=model_info,
                )
            elif (
                model_info.model_file_hash
                != self.loaded_models_file_hash[model_info.id]
            ):
                logger.info(
                    "Predictor already loaded, but with different model file",
                    model_info=model_info,
                )
            else:
                logger.info("Predictor already loaded", model_info=model_info)
                return self.loaded_models[model_info.id]

        model_file_path = self.model_cache_dir / self._get_model_file_name(model_info)

        if (
            not model_file_path.exists()
            or self._calculate_checksum(model_file_path) != model_info.model_file_hash
        ):
            logger.info("Downloading model", model_info=model_info)
            with model_file_path.open("wb") as f:
                response = client.fetch_model_file(model_info.id)
                for chunk in response.iter_content(chunk_size=4096):
                    f.write(chunk)

            logger.info("Verifying model file checksum", model_info=model_info)
            downloaded_file_checksum = self._calculate_checksum(model_file_path)
            if downloaded_file_checksum != model_info.model_file_hash:
                logger.error(
                    "Model file checksum does not match",
                    model_info=model_info,
                    downloaded_file_checksum=downloaded_file_checksum,
                )
                raise RuntimeError("Model file checksum does not match")

            logger.info("Model downloaded", model_info=model_info)

        logger.info("Loading model from file", model_info=model_info)
        predictor = self.factory.create_predictor(
            predictor_class=model_info.predictor_class,
            model_file_path=model_file_path,
            model_config=model_info.model_config,
        )
        logger.info("Model loaded", model_info=model_info)

        self.loaded_models[model_info.id] = predictor
        self.loaded_models_config[model_info.id] = model_info.model_config
        self.loaded_models_file_hash[model_info.id] = model_info.model_file_hash

        return predictor


prediction_model_manager = PredictionModelManager()


class BatchPredictionProcessor:
    def __init__(self) -> None:
        super().__init__()

        self.client = TrapperAIClient()

    def process_batch(self, batch_id: str):
        log = logger.bind(batch_id=batch_id)

        log.info("Started processing of resource batch")

        log.info("Obtaining auth token")
        client = self.client
        client.refresh_token()

        client.update_batch_processing_stage(batch_id, ProcessingStage.PREDICTION)

        log.info("Fetching resource batch data")
        batch = client.fetch_batch_data(batch_id)

        if batch.processing_status.value == ProcessingStatus.CANCELED:
            log.info("This batch was cancelled, skipping!")

        log.info("Fetching prediction model info")
        model_info = client.fetch_model_info(batch.job.prediction_model_id)

        log.info("Preparing predictor")
        tracker_config = model_info.model_config.pop("tracker_config", {})
        predictor = prediction_model_manager.get_predictor(client, model_info)

        results = []

        for i, resource in enumerate(batch.resources):
            log.info(
                "Processing resource",
                resource_no=i + 1,
                batch_size=len(batch.resources),
            )

            if resource.status.value != ResourceProcessingStatus.IN_PROGRESS:
                log.warning("Invalid resource state, skipping", resource_id=resource.id)

            try:
                result = self.process_resource(
                    resource, batch, predictor, client, log, tracker_config
                )
                log.info(
                    "Prediction for resource finished",
                    resource_no=i + 1,
                    batch_size=len(batch.resources),
                    detected_objects=len(result.predictions.detected_objects),
                )
            except RetryError as e:
                log.error(
                    "RetryError", exc=e, resource_id=resource.id, resource_no=i + 1
                )
                err_str = str(e.last_attempt.result())
                result = ResourceProcessingResult(id=resource.id, errors=[err_str])
            except Exception as e:
                log.error(
                    "Error during resource processing",
                    exc=e,
                    resource_id=resource.id,
                    resource_no=i + 1,
                )
                result = ResourceProcessingResult(id=resource.id, errors=[str(e)])

            results.append(result)

        log.info("Saving processing results")
        client.save_batch_results(batch.id, results)
        client.update_batch_processing_stage(batch_id, ProcessingStage.FINISHED)

        log.info("Batch processing finished")

    @retry(
        stop=stop_after_attempt(1),
        wait=wait_fixed(1),
        before=before_log(logger, logging.INFO),
        retry=retry_if_not_exception_type(RetryError),
    )
    def process_resource(
        self,
        resource: ResourceInfo,
        batch: ResourceBatch,
        predictor: AIPredictor,
        client: TrapperAIClient,
        log: structlog.BoundLogger,
        tracker_config: dict,
    ):
        existing_detected_objects = (
            json.loads(resource.detected_objects) if resource.detected_objects else None
        )
        # existing_detected_objects is a list of dictionaries with (label, bboxes)
        # we need to get list of bboxes for each frame

        if existing_detected_objects is not None:
            logger.info("Using majority voting tracker")
            existing_detected_ocjects_parsed = []
            for obj in existing_detected_objects:
                bboxes = obj["bboxes"]
                bboxes_parsed = []
                for bbox in bboxes:
                    if bbox is None:
                        bboxes_parsed.append(None)
                    else:
                        bboxes_parsed.append(Bbox.from_yxhw(bbox))
                existing_detected_ocjects_parsed.append(bboxes_parsed)
            tracker = MajorityVotingTracker(existing_detected_ocjects_parsed)
        else:
            logger.info("Using configured tracker")
            tracker_type = tracker_config.pop("tracker_type", None)
            logger.info("Creating tracker", tracker_type=tracker_type)
            tracker = TrackerFactory.create_tracker(
                tracker_type, tracker_config, predictor=predictor
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / f"{resource.id}.bin"
            log.info("Fetching resource image", resource_id=resource.id)
            client.fetch_resource_to_file(resource.id, tmp_file)
            log.info("Resource image fetched", resource_id=resource.id)

            vid = cv2.VideoCapture(str(tmp_file))
            frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
            log.info("Estimated number of frames", frames=frames)
            if frames < 0:
                frames = 1
            log.info("Frames", frames=frames)
            current_frame = 0
            target_fps = batch.job.target_fps
            current_fps = int(vid.get(cv2.CAP_PROP_FPS))
            if not target_fps or target_fps > current_fps:
                logger.info("Not downsampling frames", current_fps=current_fps)
                frame_mod = 1
            else:
                frame_mod = current_fps // target_fps
                logger.info(
                    "Downsampling frames",
                    current_fps=current_fps,
                    target_fps=target_fps,
                    frame_mod=frame_mod,
                )
            while True:
                ret, frame = vid.read()
                if not ret:
                    break
                if current_frame % frame_mod != 0:
                    current_frame += 1
                    continue
                if existing_detected_objects is not None:
                    current_frame_existing_objects = []
                    for obj in existing_detected_objects:
                        bboxes = obj["bboxes"]
                        if len(bboxes) <= current_frame:
                            continue
                        bbox = bboxes[current_frame]
                        if not bbox:
                            continue
                        current_frame_existing_objects.append(bbox)
                else:
                    current_frame_existing_objects = None
                current_frame += 1
                log.info("Frame", frame_no=current_frame, frames=frames)

                if current_frame_existing_objects is None:
                    predictions = predictor.predict(frame)
                else:
                    predictions = predictor.predict_with_existing_objects(
                        frame, detected_objects=current_frame_existing_objects
                    )
                predictions.log_stats()
                tracker.process_frame(predictions, frame)

        logger.info("Getting detected objects")
        detected_objects = tracker.get_detected_objects()
        logger.info("Getting first frame detections")
        first_frame_detections = (
            detected_objects.get_first_frame_detected_objects().to_trapper_detections()
        )
        logger.info("Converting detected objects to TrapperDetectedObject")
        trapper_detected_objects = []
        for obj in detected_objects.objects:
            det = TrapperDetectedObject(
                bboxes=[],
                confidence_per_frame=obj.confidence_per_frame,
                confidence=obj.confidence,
                class_id=obj.class_id,
            )
            for bbox in obj.bboxes:
                if bbox is not None:
                    det.bboxes.append(bbox.to_xyxy())
                else:
                    det.bboxes.append(None)
            trapper_detected_objects.append(det)

        predictions = Predictions(
            bboxes=first_frame_detections["bboxes"],
            scores=first_frame_detections["scores"],
            classes=first_frame_detections["classes"],
            detected_objects=trapper_detected_objects,
        )

        result = ResourceProcessingResult(id=resource.id, predictions=predictions)

        return result

    def report_failure(self, batch_id: str, exception: Exception | str):
        self.client.refresh_token()
        self.client.update_batch_processing_status(
            batch_id, ProcessingStatus.FAILED, str(exception)
        )


class CeleryBatchPredictionTask(Task):
    name = "trapperai_runtime.run_batch_prediction"
    acks_late = True
    autoretry_for = (Exception,)
    retry_backoff = 5
    retry_jitter = True
    max_retries = 1
    track_started = True
    default_retry_delay = 15

    def __init__(self) -> None:
        self.processor = BatchPredictionProcessor()

    def run(self, batch_id: str):
        try:
            self.processor.process_batch(batch_id)
        except RetryError as e:
            # handle tenacity RetryError explicitly because it breaks celery autoretry
            logger.error("RetryError", exc=e)
            raise self.retry()

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error("on_failure", task_id=task_id, args=args, kwargs=kwargs)
        batch_id = kwargs["batch_id"]
        self.processor.report_failure(batch_id, exc)


app.register_task(CeleryBatchPredictionTask())

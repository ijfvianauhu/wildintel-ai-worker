import enum
from typing import Dict, Generic, List, Optional, TypeVar
from pydantic import BaseModel
from pydantic.generics import GenericModel

import supervision as sv


class ModelInfo(BaseModel):
    id: str
    model_file_hash: str
    predictor_class: str
    model_config: dict


# Those values must match exactly values specified in TrapperAI


class ProcessingStage(enum.Enum):
    CREATED = 100
    RESOURCE_DOWNLOADING = 200
    RESOURCE_DOWNLOADING_FINISHED = 250
    PREDICTION = 300
    FINISHED = 400


class ProcessingStatus(enum.Enum):
    CREATED = 100
    IN_PROGRESS = 200
    SUCCEEDED = 300
    FAILED = 400
    CANCELED = 500


class ResourceProcessingStage(enum.Enum):
    INITIAL = 0
    IMAGE_CRAWLING = 100
    IMAGE_PREPROCESSING = 200
    MODEL_PREDICTION = 300
    FINISHED = 400


class ResourceProcessingStatus(enum.Enum):
    INITIAL = 0
    IN_PROGRESS = 100
    FINISHED = 200
    FAILED = 300


StatusT = TypeVar("StatusT")


class StatusDto(GenericModel, Generic[StatusT]):
    label: str
    value: StatusT


class ResourceInfo(BaseModel):
    id: str
    detected_objects: str | None  # JSON string
    status: StatusDto[ResourceProcessingStatus]
    stage: StatusDto[ResourceProcessingStage]


class MinimalPredictionJob(BaseModel):
    id: str
    prediction_model_id: str
    target_fps: int | None = None


class ResourceBatch(BaseModel):
    id: str
    resources: List[ResourceInfo]
    processing_stage: StatusDto[ProcessingStage]
    processing_status: StatusDto[ProcessingStatus]
    job: MinimalPredictionJob


class TrapperDetectedObject(BaseModel):
    bboxes: List[Optional[List[float]]]
    confidence_per_frame: List[Optional[float]]
    confidence: Optional[float]
    class_id: float


class Predictions(BaseModel):
    bboxes: List[List[float]]
    scores: List[float]
    classes: List[float]
    detected_objects: Optional[List[TrapperDetectedObject]]


class ResourceProcessingResult(BaseModel):
    id: str
    errors: Optional[List[str]]
    predictions: Optional[Predictions]


class ResourceProcessingResultList(BaseModel):
    __root__: List[ResourceProcessingResult]


class DetectedObjects:
    detected_objects: Dict[int, TrapperDetectedObject]

    def __init__(self):
        self.detected_objects = {}
        self.current_frame = 0

    def set_frame(self, frame):
        assert frame > self.current_frame
        diff = frame - self.current_frame
        self.current_frame = frame
        for obj in self.detected_objects.values():
            obj.confidence_per_frame.extend([None] * diff)
            obj.bboxes.extend([None] * diff)

    def update_object(self, tracker_id, class_id, bbox, confidence):
        obj = self.detected_objects.get(tracker_id)
        if obj is None:
            obj = TrapperDetectedObject(
                class_id=class_id,
                bboxes=[None] * self.current_frame,
                confidence_per_frame=[None] * self.current_frame,
            )
            self.detected_objects[tracker_id] = obj
        obj.bboxes[self.current_frame - 1] = bbox
        obj.confidence_per_frame[self.current_frame - 1] = confidence

    def update_detections(self, detections: sv.Detections):
        if detections.tracker_id is None:
            return
        if len(detections.tracker_id) == 0:
            return
        for xyxy, _, confidence, class_id, tracker_id, _ in detections:
            self.update_object(
                tracker_id=int(tracker_id),
                class_id=float(class_id),
                confidence=float(confidence),
                bbox=list(xyxy),
            )

    def get_objects(self):
        return list(self.detected_objects.values())

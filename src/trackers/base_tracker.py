from abc import abstractmethod
from pydantic import BaseModel, Field
import numpy as np

from predictors.base import Detection, SingleFrameDetections, Bbox


class DetectedObject(BaseModel):
    bboxes: list[Bbox | None]
    confidence_per_frame: list[float | None]
    confidence: float | None
    class_id: float


class MultiFrameDetections(BaseModel):
    objects: list[DetectedObject] = Field(default_factory=list)

    def to_trapper_detections(self) -> dict:
        bboxes = []
        classes = []
        scores = []
        for obj in self.objects:
            classes.append(obj.class_id)
            scores.append(obj.confidence)
            frame_bboxes = []
            for bbox in obj.bboxes:
                if bbox is not None:
                    frame_bboxes.append(bbox.to_xyxy())
                else:
                    frame_bboxes.append(None)
            bboxes.append(frame_bboxes)
        return {
            "bboxes": bboxes,
            "classes": classes,
            "scores": scores,
        }

    def get_first_frame_detected_objects(self) -> SingleFrameDetections:
        detections = SingleFrameDetections()
        for obj in self.objects:
            if obj.bboxes and obj.bboxes[0] is not None:
                detection = Detection(
                    bbox=obj.bboxes[0],
                    score=obj.confidence_per_frame[0],
                    class_id=obj.class_id,
                )
                detections.detections.append(detection)
        return detections


class BaseTracker:
    def __init__(self):
        pass

    @abstractmethod
    def process_frame(self, detections: SingleFrameDetections, frame: np.ndarray):
        pass

    @abstractmethod
    def get_detected_objects(self) -> MultiFrameDetections:
        pass

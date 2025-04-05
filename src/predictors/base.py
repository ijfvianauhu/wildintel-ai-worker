import numpy as np
from abc import abstractmethod
from typing import List, Optional, Tuple, TypedDict
from pydantic import BaseModel


class Bbox(BaseModel):
    """
    Bounding box with x, y, w, h coordinates
    x, y - top left corner
    w, h - width and height
    """

    x: float
    y: float
    w: float
    h: float

    def to_trapper_bbox(self) -> Tuple[float, float, float, float]:
        """
        Convert bbox to Trapper format: tuple of (x_left, y_top, width, height)
        """
        return self.x, self.y, self.w, self.h

    def to_yolo_bbox(self) -> Tuple[float, float, float, float]:
        """
        Convert bbox to YOLO format: tuple of (x_center, y_center, width, height)
        """
        return self.x + self.w / 2, self.y + self.h / 2, self.w, self.h

    def to_xyxy(self) -> Tuple[float, float, float, float]:
        """
        Convert bbox to xyxy format: tuple of (x_left, y_top, x_right, y_bottom)
        """
        return self.x, self.y, self.x + self.w, self.y + self.h

    @staticmethod
    def from_trapper_bbox(bbox: Tuple[float, float, float, float]) -> "Bbox":
        """
        Create Bbox from Trapper format (x_left, y_top, width, height)
        """
        return Bbox(x=bbox[0], y=bbox[1], w=bbox[2], h=bbox[3])

    @staticmethod
    def from_yolo_bbox(bbox: Tuple[float, float, float, float]) -> "Bbox":
        """
        Create Bbox from YOLO format (x_center, y_center, width, height)
        """
        x_center, y_center, w, h = bbox
        return Bbox(x=x_center - w / 2, y=y_center - h / 2, w=w, h=h)

    @staticmethod
    def from_xyxy(bbox: Tuple[float, float, float, float]) -> "Bbox":
        """
        Create Bbox from xyxy format (x1, y1, x2, y2)
        """
        x1, y1, x2, y2 = bbox
        return Bbox(x=x1, y=y1, w=x2 - x1, h=y2 - y1)


class Detection(BaseModel):
    bbox: Bbox
    score: float
    class_id: float


class TrapperDetection(TypedDict):
    bboxes: List[Tuple[float, float, float, float] | None]
    scores: List[float]
    classes: List[float]


class SingleFrameDetections(BaseModel):
    detections: List[Detection] = []

    @staticmethod
    def from_trapper_detections(detections: dict) -> "SingleFrameDetections":
        scores = detections["scores"]
        classes = detections["classes"]
        bboxes = detections["bboxes"]
        return SingleFrameDetections(
            detections=[
                Detection(bbox=Bbox.from_xyxy(bbox), score=score, class_id=class_id)
                for score, class_id, bbox in zip(scores, classes, bboxes)
            ]
        )

    def to_trapper_detections(self) -> dict:
        return {
            "scores": [detection.score for detection in self.detections],
            "classes": [detection.class_id for detection in self.detections],
            "bboxes": [detection.bbox.to_xyxy() for detection in self.detections],
        }


class AIPredictor:
    @abstractmethod
    def predict(self, image_matrix: np.array) -> SingleFrameDetections:
        """
        Predict without existing objects
        """
        raise NotImplementedError(
            "This predictor does not support prediction without existing objects"
        )

    @abstractmethod
    def predict_with_existing_objects(
        self, image_matrix: np.array, detected_objects: Optional[List[float]] = None
    ) -> SingleFrameDetections:
        """
        Predict with existing objects
        """

        # if predictor does not support prediction with existing objects,
        # we will use the default predict method
        return self.predict(image_matrix)

import numpy as np
from abc import abstractmethod
from typing import List, Optional, Tuple, TypedDict
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from structlog import get_logger

logger = get_logger(__name__)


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

    def to_xywh(self) -> Tuple[float, float, float, float]:
        """
        Convert bbox to xywh format: tuple of (x_left, y_top, width, height)
        """
        return self.x, self.y, self.w, self.h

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

    @staticmethod
    def from_yxhw(bbox: Tuple[float, float, float, float]) -> "Bbox":
        """
        Create Bbox from yxhw format (y_top, x_left, height, width)
        """
        y, x, h, w = bbox
        return Bbox(x=x, y=y, w=w, h=h)

    def iou(self, other: "Bbox") -> float:
        """
        Calculate IoU between two bboxes
        """
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.w, other.x + other.w)
        y2 = min(self.y + self.h, other.y + other.h)
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        union = self.w * self.h + other.w * other.h - intersection
        if union == 0:
            return 0
        return intersection / union


class ClassConfidence(BaseModel):
    class_id: float
    confidence: float


class Detection(BaseModel):
    bbox: Bbox
    score: float
    class_id: float
    all_classes: List[ClassConfidence] | None = None


class TrapperDetection(TypedDict):
    bboxes: List[Tuple[float, float, float, float] | None]
    scores: List[float]
    classes: List[float]


class SingleFrameDetections(BaseModel):
    detections: List[Detection] = Field(default_factory=list)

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

    def without_zero_area_bboxes(self) -> "SingleFrameDetections":
        detections = []
        for detection in self.detections:
            if detection.bbox.w > 0 and detection.bbox.h > 0:
                detections.append(detection)
        return SingleFrameDetections(detections=detections)

    def to_ultralytics(self):
        return [
            [
                detection.bbox.x,
                detection.bbox.y,
                detection.bbox.x + detection.bbox.w,
                detection.bbox.y + detection.bbox.h,
                detection.score,
                detection.class_id,
            ]
            for detection in self.detections
        ]

    def log_stats(self):
        logger.info(
            "Predictions stats",
            num_detections=len(self.detections),
            detections=[
                {
                    "score": detection.score,
                    "class_id": detection.class_id,
                }
                for detection in self.detections
            ],
        )

    def count_detections(self) -> int:
        return len(self.detections)


class AIPredictor:
    @abstractmethod
    def predict(self, image_matrix: NDArray) -> SingleFrameDetections:
        """
        Predict without existing objects

        Args:
            image_matrix: Input image as numpy array

        Returns:
            SingleFrameDetections object containing the predictions
        """
        raise NotImplementedError(
            "This predictor does not support prediction without existing objects"
        )

    def predict_with_existing_objects(
        self,
        image_matrix: NDArray,
        detected_objects: Optional[list[tuple[float, float, float, float]]] = None,
    ) -> SingleFrameDetections:
        """
        Predict with existing objects

        Args:
            image_matrix: Input image as numpy array
            detected_objects: Optional list of existing object IDs

        Returns:
            SingleFrameDetections object containing the predictions
        """
        # if predictor does not support prediction with existing objects,
        # we will use the default predict method
        return self.predict(image_matrix)

    @abstractmethod
    def compute_appearance_features(
        self, image_matrix: NDArray, detections: List[Bbox]
    ) -> NDArray:
        """
        Compute appearance features for a list of detections

        Args:
            image_matrix: Input image as numpy array
            detections: List of bounding boxes to compute features for

        Returns:
            Numpy array of appearance features
        """
        raise NotImplementedError(
            "This predictor does not support appearance feature computation"
        )

    def requires_existing_detections(self) -> bool:
        """
        Check if the predictor requires existing detections
        """
        return False

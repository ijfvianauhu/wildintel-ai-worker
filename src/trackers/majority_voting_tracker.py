import numpy as np
from pydantic import BaseModel
from predictors.base import Bbox, SingleFrameDetections
from trackers.base_tracker import BaseTracker, MultiFrameDetections, DetectedObject
from structlog import get_logger

logger = get_logger(__name__)


class ClassWithConfidence(BaseModel):
    class_id: float
    confidence: float
    iou: float


class FinalDetectedObject(BaseModel):
    source_bboxes: list[Bbox | None]
    target_bboxes: list[Bbox | None]
    class_with_confidence: list[ClassWithConfidence]


class MajorityVotingTracker(BaseTracker):
    IOU_THRESHOLD = 0.5

    def __init__(self, base_detected_objects: list[list[Bbox]]):
        super().__init__()
        self.final_detected_objects = [
            FinalDetectedObject(
                source_bboxes=bboxes,
                target_bboxes=[],
                class_with_confidence=[],
            )
            for bboxes in base_detected_objects
        ]
        self.current_frame = 0

    def process_frame(self, detections: SingleFrameDetections, _frame: np.ndarray):
        self.current_frame += 1
        new_detections = sorted(
            detections.detections, key=lambda x: x.score, reverse=True
        )
        frame_idx = self.current_frame - 1
        for obj in self.final_detected_objects:
            obj.target_bboxes.append(None)
        for detection in new_detections:
            best_iou = 0
            best_bbox_index = None
            for j, obj in enumerate(self.final_detected_objects):
                if obj.source_bboxes[frame_idx] is None:
                    continue
                if obj.target_bboxes[frame_idx] is not None:
                    continue
                iou = detection.bbox.iou(obj.source_bboxes[frame_idx])
                if iou > best_iou:
                    best_iou = iou
                    best_bbox_index = j

            if best_bbox_index is not None and best_iou > self.IOU_THRESHOLD:
                best_match = self.final_detected_objects[best_bbox_index]
                best_match.target_bboxes[frame_idx] = detection.bbox
                best_match.class_with_confidence.append(
                    ClassWithConfidence(
                        class_id=detection.class_id,
                        confidence=detection.score,
                        iou=best_iou,
                    )
                )
            else:
                logger.info(
                    "No match found",
                    detection=detection,
                    best_bbox_index=best_bbox_index,
                    best_iou=best_iou,
                )

    def get_detected_objects(self) -> MultiFrameDetections:
        detections = MultiFrameDetections()
        for obj in self.final_detected_objects:
            if not obj.class_with_confidence:
                continue
            confidence_per_class = {}
            cnt_per_class = {}
            for class_with_confidence in obj.class_with_confidence:
                if class_with_confidence.class_id not in confidence_per_class:
                    confidence_per_class[class_with_confidence.class_id] = 0
                    cnt_per_class[class_with_confidence.class_id] = 0
                confidence_per_class[class_with_confidence.class_id] += (
                    class_with_confidence.confidence
                )
                cnt_per_class[class_with_confidence.class_id] += 1
            max_confidence_class_id = max(
                confidence_per_class, key=confidence_per_class.get
            )
            confidence = (
                confidence_per_class[max_confidence_class_id]
                / cnt_per_class[max_confidence_class_id]
            )
            logger.info(
                "Adding detected object",
                confidence=confidence,
                class_id=max_confidence_class_id,
            )
            confidence_per_frame = [confidence for _ in range(self.current_frame)]
            detections.objects.append(
                DetectedObject(
                    bboxes=obj.target_bboxes,
                    confidence=confidence,
                    class_id=max_confidence_class_id,
                    confidence_per_frame=confidence_per_frame,
                )
            )
        return detections

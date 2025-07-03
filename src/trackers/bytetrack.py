from predictors.base import Bbox, SingleFrameDetections
from predictors.utils import remove_zero_area_bboxes, trapperai_results_to_supervision
from .base_tracker import BaseTracker, MultiFrameDetections, DetectedObject
import supervision as sv
import numpy as np


class DetectedObjectsCollection:
    detected_objects: dict[int, DetectedObject]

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
            obj = DetectedObject(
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
                bbox=Bbox.from_xyxy(xyxy),
            )

    def get_objects(self):
        return list(self.detected_objects.values())


class ByteTrackTracker(BaseTracker):
    def __init__(self, config=None):
        super().__init__()
        self.current_frame = 0
        self.detected_objects = DetectedObjectsCollection()

        self.tracker = sv.ByteTrack(**config)

    def process_frame(self, detections: SingleFrameDetections, _frame: np.ndarray):
        self.current_frame += 1
        self.detected_objects.set_frame(self.current_frame)
        detections = detections.to_trapper_detections()
        detections = remove_zero_area_bboxes(detections)
        sv_detections = trapperai_results_to_supervision(detections)
        sv_detections = self.tracker.update_with_detections(sv_detections)
        self.detected_objects.update_detections(sv_detections)

    def get_detected_objects(self) -> MultiFrameDetections:
        detections = MultiFrameDetections(objects=self.detected_objects.get_objects())
        return detections

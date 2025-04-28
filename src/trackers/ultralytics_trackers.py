import argparse
from dataclasses import dataclass
from predictors.base import AIPredictor, Bbox, SingleFrameDetections
from .base_tracker import BaseTracker, MultiFrameDetections, DetectedObject
import numpy as np
from ultralytics.trackers import BYTETracker, BOTSORT
import logging

logger = logging.getLogger(__name__)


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

    def update_object(
        self, tracker_id: int, class_id: float, bbox: Bbox, confidence: float
    ):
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

    def get_objects(self):
        return list(self.detected_objects.values())


@dataclass
class TrackerInput:
    xywh: np.ndarray
    cls: np.ndarray
    conf: np.ndarray


class BaseUltralyticsTracker(BaseTracker):
    tracker: BYTETracker | BOTSORT

    def __init__(self, predictor: AIPredictor | None = None):
        super().__init__()
        self.current_frame = 0
        self.detected_objects = DetectedObjectsCollection()
        self.tracker = None
        self.predictor = predictor
        self.use_reid = False

    def process_frame(self, detections: SingleFrameDetections, frame: np.ndarray):
        self.current_frame += 1
        self.detected_objects.set_frame(self.current_frame)
        detections = detections.without_zero_area_bboxes()
        num_detections = detections.count_detections()
        tracker_input = TrackerInput(
            xywh=np.zeros((num_detections, 4)),
            cls=np.zeros((num_detections,)),
            conf=np.zeros((num_detections,)),
        )
        for i, detection in enumerate(detections.detections):
            tracker_input.xywh[i] = detection.bbox.to_yolo_bbox()
            tracker_input.cls[i] = detection.class_id
            tracker_input.conf[i] = detection.score
        if self.use_reid:
            bboxes = [detection.bbox for detection in detections.detections]
            appearance_features = self.predictor.compute_appearance_features(
                frame, bboxes
            )
        else:
            appearance_features = None
        tracked_objects = self.tracker.update(
            tracker_input, img=frame, feats=appearance_features
        )
        for obj in tracked_objects:
            [x1, y1, x2, y2, track_id, score, cls, idx] = obj
            bbox = Bbox.from_xyxy((x1, y1, x2, y2))
            self.detected_objects.update_object(track_id, cls, bbox, score)

    def get_detected_objects(self) -> MultiFrameDetections:
        detections = MultiFrameDetections(objects=self.detected_objects.get_objects())
        return detections


class ByteTrackUltralyticsTracker(BaseUltralyticsTracker):
    tracker: BYTETracker

    def __init__(self, args=None):
        super().__init__()
        if args is None:
            args = argparse.Namespace()
        self.tracker = BYTETracker(args)


class BotSortUltralyticsTracker(BaseUltralyticsTracker):
    tracker: BOTSORT

    def __init__(self, args=None, predictor: AIPredictor | None = None):
        super().__init__(predictor=predictor)
        self.use_reid = True
        if args is None:
            args = argparse.Namespace()
        logger.info("Initializing BOTSORT")
        self.tracker = BOTSORT(args)
        logger.info("BOTSORT initialized")

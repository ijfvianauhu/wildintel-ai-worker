from numpy.typing import NDArray
from predictors.base import AIPredictor, SingleFrameDetections
from predictors.utils import truncate_float, truncate_float_array

import numpy as np
import torch
from ultralytics import YOLO

import logging

log = logging.getLogger(__name__)


class MegaDetectorV5Predictor(AIPredictor):
    MODEL_FILE_EXTENSION = ".pt"
    STRIDE = 64
    BATCH_SIZE = 4
    CONF_DIGITS = 3
    COORD_DIGITS = 8
    IMAGE_SIZE = 1280
    # It is smaller than in V4.0 as it was
    # recommended in MD docs
    PROBABILITY_THRESHOLD = 0.7

    def __init__(
        self,
        checkpoint_path: str,
        use_cpu: bool = True,
        probability_threshold: float = PROBABILITY_THRESHOLD,
        image_size: int = IMAGE_SIZE,
        stride: int = STRIDE,
        conf_digits: int = CONF_DIGITS,
        coord_digits: int = COORD_DIGITS,
        swap_bgr: bool = False,
    ):
        self.probability_threshold = probability_threshold
        self.image_size = image_size
        self.stride = stride
        self.conf_digits = conf_digits
        self.coord_digits = coord_digits

        self.device = (
            torch.device("cuda:0")
            if torch.cuda.is_available() and not use_cpu
            else "cpu"
        )
        self.device = "cpu"
        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")

        self.model = YOLO(checkpoint_path)
        if self.device != "cpu":
            log.info("Sending model to GPU")
            self.model.to(self.device)

        self.swap_bgr = swap_bgr

    def predict(self, image_matrix: NDArray) -> SingleFrameDetections:
        if self.swap_bgr:
            image_matrix = image_matrix[:, :, ::-1]

        results = self.model.predict(
            image_matrix,
            imgsz=self.image_size,
            conf=self.probability_threshold,
            device=self.device,
        )[0]

        if results.boxes is None:
            return SingleFrameDetections.from_trapper_detections(
                {"bboxes": [], "scores": [], "classes": []}
            )

        boxes = results.boxes.xyxy.cpu()
        # Convert to relative coordinates
        boxes[:, 0] = boxes[:, 0] / image_matrix.shape[1]  # x1
        boxes[:, 1] = boxes[:, 1] / image_matrix.shape[0]  # y1
        boxes[:, 2] = boxes[:, 2] / image_matrix.shape[1]  # x2
        boxes[:, 3] = boxes[:, 3] / image_matrix.shape[0]  # y2

        boxes = [
            truncate_float_array(box.tolist(), precision=self.coord_digits)
            for box in boxes
        ]
        scores = [
            truncate_float(conf, precision=self.conf_digits)
            for conf in results.boxes.conf.cpu().tolist()
        ]
        # MegaDetector output format's categories start at 1, but this model's start at 0
        classes = [float(int(cls) + 1) for cls in results.boxes.cls.cpu().tolist()]

        return SingleFrameDetections.from_trapper_detections(
            {"bboxes": boxes, "scores": scores, "classes": classes}
        )

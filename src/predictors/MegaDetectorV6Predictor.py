from numpy.typing import NDArray
import torch
from predictors.base import AIPredictor, SingleFrameDetections, Bbox
from predictors.utils import get_device

import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import save_one_box

from pathlib import Path


class MegaDetectorV6Predictor(AIPredictor):
    """
    MegaDetector V6 object detection based on YOLOv9 (MDV6b-yolov9c)

    This class is implementing Detector class from official MDv6 repository
    https://github.com/microsoft/CameraTraps/blob/main/PytorchWildlife/models/detection/ultralytics_based/megadetectorv6.py#L8
    """

    MODEL_FILE_EXTENSION = ".pt"
    DEFAULT_CONFIDENCE_THRESHOLD = 0.1
    DEFAULT_IOU_THRESHOLD = 0.7
    DEFAULT_AGNOSTIC_NMS = True

    def __init__(
        self,
        weights_path: Path,
        image_size: int,
        device: str = "auto",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        agnostic_nms: bool = DEFAULT_AGNOSTIC_NMS,
    ):
        self.device = get_device(device)
        self.model = YOLO(model=weights_path).to(self.device)
        self.image_size = image_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.agnostic_nms = agnostic_nms

    def predict(self, image_matrix: NDArray) -> SingleFrameDetections:
        """
        YOLO-based MegaDetector object detection model predict objects classes
        """

        all_boxes = []
        all_scores = []
        all_classes = []

        for result in self.model(
            image_matrix,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            agnostic_nms=self.agnostic_nms,
            verbose=False,
        ):
            predictions = result.boxes.data.cpu().numpy()
            boxes = predictions[:, :4].copy()

            boxes[:, 0] = predictions[:, 1] / image_matrix.shape[0]
            boxes[:, 1] = predictions[:, 0] / image_matrix.shape[1]
            boxes[:, 2] = predictions[:, 3] / image_matrix.shape[0]
            boxes[:, 3] = predictions[:, 2] / image_matrix.shape[1]

            all_boxes.extend(boxes.tolist())
            all_scores.extend(predictions[:, 4].tolist())
            all_classes.extend(predictions[:, 5].tolist())

        return SingleFrameDetections.from_trapper_detections(
            {"bboxes": all_boxes, "scores": all_scores, "classes": all_classes}
        )

    def compute_appearance_features(
        self, image_matrix: NDArray, detections: list[Bbox]
    ) -> NDArray:
        if not hasattr(self, "reid_model"):
            checkpoint_path = self.model.ckpt_path
            if checkpoint_path is None:
                raise ValueError("Checkpoint path is not set")
            self.reid_model = YOLO(model=checkpoint_path).to(self.device)
            self.reid_model(
                embed=[len(self.model.model.model) - 2],  # type: ignore
                verbose=False,
            )

        if not detections:
            return np.array([])

        model = self.reid_model
        detections_xyxy = np.array([bbox.to_xyxy() for bbox in detections])
        feats: NDArray = np.array(
            model(
                [
                    save_one_box(det, image_matrix, save=False)
                    for det in torch.from_numpy(detections_xyxy)
                ]
            )
        )
        return feats

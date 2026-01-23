from numpy.typing import NDArray
from predictors.base import AIPredictor, SingleFrameDetections
from predictors.utils import get_device

import yolov5

from pathlib import Path


class Yolov5Predictor(AIPredictor):
    MODEL_FILE_EXTENSION = ".pt"
    CONFIDENCE_THRESHOLD: float = 0.25
    IOU_THRESHOLD: float = 0.6
    CLASS_AGNOSTIC: bool = False
    MULTI_LABEL: bool = False
    MAX_DET: int = 1000

    def __init__(self, weights_path: Path, image_size: int, device: str = "auto"):
        # Get the appropriate device
        device = get_device(device)
        self.model = yolov5.load(str(weights_path), device=device)

        self.model.conf = self.CONFIDENCE_THRESHOLD  # type: ignore
        self.model.iou = self.IOU_THRESHOLD  # type: ignore
        self.model.agnostic = self.CLASS_AGNOSTIC  # type: ignore
        self.model.multi_label = self.MULTI_LABEL  # type: ignore
        self.model.max_det = self.MAX_DET  # type: ignore

        self.image_size = image_size

    def predict(self, image_matrix: NDArray) -> SingleFrameDetections:
        results = self.model(image_matrix, size=self.image_size)
        predictions = results.pred[0].cpu()
        boxes = predictions[:, :4].detach().clone()

        boxes[:, 0] = predictions[:, 1] / image_matrix.shape[0]
        boxes[:, 1] = predictions[:, 0] / image_matrix.shape[1]
        boxes[:, 2] = predictions[:, 3] / image_matrix.shape[0]
        boxes[:, 3] = predictions[:, 2] / image_matrix.shape[1]

        boxes = boxes.tolist()

        scores = predictions[:, 4].tolist()
        classes = predictions[:, 5].tolist()

        return SingleFrameDetections.from_trapper_detections(
            {"bboxes": boxes, "scores": scores, "classes": classes}
        )

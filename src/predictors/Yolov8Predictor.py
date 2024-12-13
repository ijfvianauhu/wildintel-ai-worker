from predictors.base import AIPredictor

import numpy as np
from ultralytics import YOLO


from pathlib import Path
from typing import List, Optional


class Yolov8Predictor(AIPredictor):
    MODEL_FILE_EXTENSION = ".pt"
    CONFIDENCE_THRESHOLD: float = 0.25
    IOU_THRESHOLD: float = 0.7
    AGNOSTIC_NMS: bool = True

    def __init__(self, weights_path: Path, image_size: int):
        self.model = YOLO(model=weights_path)
        self.image_size = image_size

    def predict(self, image_matrix: np.array, detected_objects: Optional[List[dict]] = None) -> dict:
        all_boxes = []
        all_scores = []
        all_classes = []

        if not detected_objects:
            for result in self.model(
                image_matrix,
                imgsz=self.image_size,
                conf=self.CONFIDENCE_THRESHOLD,
                iou=self.IOU_THRESHOLD,
                agnostic_nms=self.AGNOSTIC_NMS,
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
        else:
            # TODO: klasyfikacja na cropach
            print(f'[DEBUG] Klasyfikacja na CROPACH')
            print(f'[DEBUG] detected_objects | {detected_objects}')
            print(f'[DEBUG] Klasyfikacja na CROPACH')
            pass

        print({"bboxes": all_boxes, "scores": all_scores, "classes": all_classes})

        return {"bboxes": all_boxes, "scores": all_scores, "classes": all_classes}

from numpy.typing import NDArray
from predictors.base import AIPredictor
from predictors.utils import (
    get_device_onnx,
    trapper2yolo_bbox,
    yolo2pixels_bbox,
    crop_square_cv_to_pil,
)

import numpy as np
import onnxruntime as ort

from typing import List, Optional


class DeerAIClassificationPredictor(AIPredictor):
    """
    DeerAI ONNX model
    """

    MODEL_FILE_EXTENSION = ".onnx"

    def __init__(
        self, weights_path, num_classes: int, crop_size: int, device: str = "auto"
    ):
        self.device = get_device_onnx(device)
        self.model = ort.InferenceSession(weights_path, providers=[self.device])
        self.num_classes = num_classes
        self.crop_size = crop_size

    def normalize_images(self, input_image):
        """Function to normalize images. Normalize to [0, 1] range."""
        return input_image / 255.0

    def predict(
        self, image_matrix: NDArray, detected_objects: Optional[List[dict]] = None
    ) -> dict:
        all_boxes = []
        all_scores = []
        all_classes = []

        if detected_objects:
            for sample in detected_objects:
                # Empty bboxes is possible when human or vehicle was detected
                # by detection step or the image is empty
                trapper_bbox = sample.get("bboxes", None)
                if trapper_bbox:
                    trapper_bbox = trapper_bbox[0]

                    # Convert Trapper bbox to YOLO bbox format
                    yolo_bbox = trapper2yolo_bbox(trapper_bbox)

                    # Convert YOLO bbox format to pixels
                    pixels_bbox = yolo2pixels_bbox(image_matrix, yolo_bbox)

                    # Convert pixels to Trapper bbox
                    w0 = pixels_bbox[1] / image_matrix.shape[0]
                    w1 = pixels_bbox[0] / image_matrix.shape[1]
                    w2 = pixels_bbox[3] / image_matrix.shape[0]
                    w4 = pixels_bbox[2] / image_matrix.shape[1]
                    new_trapper_bbox = [w0, w1, w2, w4]

                    # Crop image as square based on pixels
                    cropped_image = crop_square_cv_to_pil(image_matrix, pixels_bbox)

                    cropped_image = cropped_image.resize(
                        (self.crop_size, self.crop_size)
                    )

                    # Normalize the image
                    normalized_image = self.normalize_images(np.array(cropped_image))

                    # Expand dimensions to add a batch dimension
                    # shape: (1, height, width, channels)
                    input_data = np.expand_dims(normalized_image, axis=0)

                    input_data = input_data.astype(np.float32)

                    input_name = self.model.get_inputs()[0].name

                    output = self.model.run(None, {input_name: input_data})

                    all_boxes.append(new_trapper_bbox)
                    all_scores.append(float(np.max(output[0][0])))
                    all_classes.append(int(np.argmax(output[0][0])))
        else:
            # raise NotImplementedError("[DeepFaune] Classifier expect to work with bboxes")
            print("[DeerAI] Classifier expect to work with bboxes")

        return {"bboxes": all_boxes, "scores": all_scores, "classes": all_classes}

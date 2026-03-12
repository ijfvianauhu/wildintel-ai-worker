from PIL.Image import Image
from numpy.typing import NDArray
from predictors.base import (
    AIPredictor,
    Bbox,
    ClassConfidence,
    Detection,
    SingleFrameDetections,
)
from predictors.utils import (
    get_device_torch,
    trapper2yolo_bbox,
    yolo2pixels_bbox,
    crop_square_cv_to_pil,
)

import numpy as np
from ultralytics import YOLO

from pathlib import Path
from typing import List, Optional

import timm
import torch
import torch.nn as nn
from torch import tensor
from torchvision.transforms import InterpolationMode, transforms

from structlog import get_logger

logger = get_logger(__name__)


class DeepFauneDetectionPredictor(AIPredictor):
    """
    DeepFaune object detection v1.1

    This class is implementing Detector class from official DF repository
    https://plmlab.math.cnrs.fr/deepfaune/software/-/blob/master/detectTools.py?#L57-129
    """

    MODEL_FILE_EXTENSION = ".pt"
    CONFIDENCE_THRESHOLD: float = 0.6
    IOU_THRESHOLD: float = 0.7
    AGNOSTIC_NMS: bool = True

    def __init__(self, weights_path: Path, image_size: int, device: str = "auto"):
        self.device = get_device_torch(device)
        self.model = YOLO(model=weights_path).to(self.device)
        self.image_size = image_size

    def predict(self, image_matrix: NDArray) -> SingleFrameDetections:
        """
        YOLO-based DeepFaune object detection model predict objects classes
        """

        all_boxes = []
        all_scores = []
        all_classes = []

        for result in self.model(
            image_matrix,
            imgsz=self.image_size,
            conf=self.CONFIDENCE_THRESHOLD,
            iou=self.IOU_THRESHOLD,
            agnostic_nms=self.AGNOSTIC_NMS,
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


class DeepFauneBackboneModel(nn.Module):
    """
    DeepFaune backbone model

    This class is implementing Model class from official DF repository
    https://plmlab.math.cnrs.fr/deepfaune/software/-/blob/master/classifTools.py#L77-137
    """

    BACKBONE = "vit_large_patch14_dinov2.lvd142m"

    def __init__(self, num_classes: int, device: torch.device, image_size: int):
        """
        Constructor of classifier model
        """
        super().__init__()

        # Number of unique animal species classes
        # In DF the value is represented by "txt_animalclasses" dict
        self.num_classes = num_classes

        self.base_model = timm.create_model(
            self.BACKBONE,
            pretrained=False,
            num_classes=self.num_classes,
            dynamic_img_size=False,
        )
        self.backbone = self.BACKBONE

        self.device = device
        self.image_size = image_size

    def forward(self, input):
        x = self.base_model(input)
        return x

    def predict(self, data, with_softmax=True):
        """
        Predict on test DataLoader
        :param test_loader: test dataloader: torch.utils.data.DataLoader
        :return: numpy array of predictions without soft max
        """

        total_output = []

        with torch.no_grad():
            x = data.to(self.device)

            if with_softmax:
                output = self.forward(x).softmax(dim=1)
            else:
                output = self.forward(x)

            total_output += output.tolist()

        return np.array(total_output)

    def load_weights(self, path):
        """
        :param path: path of .pt save of model
        """
        try:
            params = torch.load(path, map_location=self.device)

            args = params["args"]
            num_classes = args.get("num_classes", 0)

            if self.num_classes != num_classes:
                raise Exception(
                    f"[DeepFaune] You load a model ({num_classes})"
                    f" that does not have the same number of class ({self.num_classes})"
                )
            self.backbone = args["backbone"]
            self.load_state_dict(params["state_dict"])

            self.base_model.set_input_size(
                (self.image_size, self.image_size),
            )

            self.base_model.eval()
            self.base_model.to(self.device)
        except Exception as e:
            print(f"[DeepFaune] Can't load checkpoint model because: {str(e)}")
            raise e


class DeepFauneClassificationPredictor(AIPredictor):
    """
    DeepFaune species classifier v1.2 and v1.3

    This class is implementing Classifier class from official DF repository
    https://plmlab.math.cnrs.fr/deepfaune/software/-/blob/master/classifTools.py#L55-74
    """

    def __init__(
        self,
        weights_path: Path,
        num_classes: int,
        crop_size: int,
        device: str = "auto",
        target_classes: Optional[List[int]] = None,
    ):
        """Constructor of classifier predictor.

        Args:
            weights_path (str): Path of .pt save of model.
            num_classes (int): Number of unique animal species classes.
            crop_size (int): Size of the square crop to be fed to the model.
            device (str): Device to run the model on (e.g., "cpu", "cuda:0", "auto").
            target_classes (list[int], optional): List of class indices to consider. If None or empty, all classes will
            be considered.
        """

        self.device = get_device_torch(device)
        self.model = DeepFauneBackboneModel(
            num_classes=num_classes, device=self.device, image_size=crop_size
        )
        self.model.load_weights(weights_path)

        if target_classes is None or len(target_classes) == 0:
            self.target_classes = list(range(0,num_classes))
        else:
            logger.warning(
                "[DeepFaune] Classifier expect to work with all classes, "
                "but you set target_classes. This parameter will be ignored."
            )
            is_valid = len(target_classes) > 0 and min(target_classes) >= 0 and max(target_classes) < num_classes

            if not is_valid:
                logger.warning(
                    "[DeepFaune] target_classes is not valid. It should be a list of integers between 0 and num_classes-1."
                )
            self.target_classes = target_classes

        # model_input_dim = self.model.base_model.patch_embed.img_size[0]
        model_input_dim = crop_size

        self.transforms = transforms.Compose(
            [
                transforms.Resize(
                    size=(model_input_dim, model_input_dim),
                    interpolation=InterpolationMode.BICUBIC,
                    max_size=None,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=tensor([0.4850, 0.4560, 0.4060]),
                    std=tensor([0.2290, 0.2240, 0.2250]),
                ),
            ]
        )

    def predict_on_batch(self, batch_tensor, with_softmax=True):
        return self.model.predict(batch_tensor, with_softmax)

    def preprocess_image(self, cropped_image: Image) -> torch.Tensor:
        preprocess_image = self.transforms(cropped_image)

        return preprocess_image.unsqueeze(dim=0)  # type: ignore

    def predict_with_existing_objects(
        self,
        image_matrix: NDArray,
        detected_objects: Optional[list[tuple[float, float, float, float]]] = None,
    ) -> SingleFrameDetections:
        """
        DeepFaune species model predict animal class for each individual crop
        """

        detections: List[Detection] = []

        if detected_objects is None:
            logger.warning("[DeepFaune] Classifier expect to work with bboxes")
            return SingleFrameDetections(detections=detections)

        for trapper_bbox in detected_objects:
            # Empty bboxes is possible when human or vehicle was detected
            # by detection step or the image is empty
            if trapper_bbox:
                # Convert Trapper bbox to YOLO bbox format
                yolo_bbox = trapper2yolo_bbox(trapper_bbox)

                # Convert YOLO bbox format to pixels
                pixels_bbox = yolo2pixels_bbox(image_matrix, yolo_bbox)

                # Convert pixels to Trapper bbox
                w0 = pixels_bbox[1] / image_matrix.shape[0]
                w1 = pixels_bbox[0] / image_matrix.shape[1]
                w2 = pixels_bbox[3] / image_matrix.shape[0]
                w4 = pixels_bbox[2] / image_matrix.shape[1]
                new_trapper_bbox = (w0, w1, w2, w4)

                # Crop image as square based on pixels
                cropped_image = crop_square_cv_to_pil(image_matrix, pixels_bbox)

                batch_tensor = self.preprocess_image(cropped_image)
                scores = self.predict_on_batch(batch_tensor)
                filtered_scores =  0 * scores[0, :]
                filtered_scores[self.target_classes] = scores[0, self.target_classes]

                # Normalize scores to sum to 1
                total = filtered_scores.sum()
                if total > 0:
                    scores[0] = filtered_scores / total
                else:
                    logger.warning("[DeepFaune] All scores are zero for this crop, can't normalize.")

                species_max_confidence = np.argmax(scores[0, :])

                bbox = Bbox.from_xyxy(new_trapper_bbox)
                score = float(scores[0][species_max_confidence])
                all_classes = []
                for class_id, confidence in enumerate(scores[0]):
                    all_classes.append(
                        ClassConfidence(class_id=class_id, confidence=confidence)
                    )

                detections.append(
                    Detection(
                        bbox=bbox,
                        score=score,
                        class_id=species_max_confidence,
                        all_classes=all_classes,
                    )
                )

        return SingleFrameDetections(detections=detections)

    def requires_existing_detections(self) -> bool:
        """
        Check if the predictor requires existing detections
        """
        return True

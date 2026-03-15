from pathlib import Path
from .Yolov5Predictor import Yolov5Predictor

from .MegaDetectorV5Predictor import MegaDetectorV5Predictor
from .MegaDetectorV6Predictor import MegaDetectorV6Predictor
from .Yolov8Predictor import (
    Yolov8Predictor,
)
from .DeepFaunePredictor import (
    DeepFauneDetectionPredictor,
    DeepFauneClassificationPredictor,
    DFYOLO_NAME,
)
from .DeerAIPredictor import DeerAIClassificationPredictor

predictor_classes = {
    "MegaDetectorV5Predictor": MegaDetectorV5Predictor,
    "MegaDetectorV6Predictor": MegaDetectorV6Predictor,
    "Yolov8Predictor": Yolov8Predictor,
    "DeepFauneDetectionPredictor": DeepFauneDetectionPredictor,
    "DeepFauneClassificationPredictor": DeepFauneClassificationPredictor,
    "DeerAIClassificationPredictor": DeerAIClassificationPredictor,
    "Yolov5Predictor": Yolov5Predictor,
}


class AIPredictorFactory:
    def create_predictor(
        self,
        predictor_class: str,
        model_file_path: Path,
        model_config: dict,
        device: str = "auto",
    ):
        if predictor_class == "MegaDetectorV5Predictor":
            return MegaDetectorV5Predictor(
                model_file_path,
                device=device,
                probability_threshold=model_config.get("probability_threshold", 0.1),
                swap_bgr=model_config.get("swap_bgr", False),
            )
        elif predictor_class == "MegaDetectorV6Predictor":
            return MegaDetectorV6Predictor(
                model_file_path,
                device=device,
                image_size=model_config.get("image_size", 640),
                confidence_threshold=model_config.get(
                    "confidence_threshold",
                    MegaDetectorV6Predictor.DEFAULT_CONFIDENCE_THRESHOLD,
                ),
                iou_threshold=model_config.get(
                    "iou_threshold", MegaDetectorV6Predictor.DEFAULT_IOU_THRESHOLD
                ),
                agnostic_nms=model_config.get(
                    "agnostic_nms", MegaDetectorV6Predictor.DEFAULT_AGNOSTIC_NMS
                ),
            )
        elif predictor_class == "DeepFauneDetectionPredictor":
            deepfaune_variant = model_config.get(
                "deepfaune_variant", model_config.get("name", DFYOLO_NAME)
            )
            return DeepFauneDetectionPredictor(
                model_file_path,
                device=device,
                # 640px was mentioned in the DeepFaune paper
                # image_size=model_config.get("image_size", 640),
                image_size=model_config.get("image_size", 960),
                name=deepfaune_variant,

            )
        elif predictor_class == "DeepFauneClassificationPredictor":
            return DeepFauneClassificationPredictor(
                model_file_path,
                num_classes=model_config.get("num_classes", 30),
                crop_size=model_config.get("crop_size", 182),
                target_classes=model_config.get("target_classes"),
                device=device,
            )
        elif predictor_class == "DeerAIClassificationPredictor":
            return DeerAIClassificationPredictor(
                model_file_path,
                num_classes=model_config.get("num_classes", 22),
                crop_size=model_config.get("crop_size", 256),
                device=device,
            )
        elif predictor_class == "Yolov5Predictor":
            return Yolov5Predictor(
                model_file_path,
                image_size=model_config.get("image_size", 1000),
                device=device,
            )
        elif predictor_class == "Yolov8Predictor":
            return Yolov8Predictor(
                model_file_path,
                image_size=model_config.get("image_size", 1024),
                device=device,
            )
        elif predictor_class == "YoloRPredictor":
            from .YoloRPredictor import YoloRPredictor

            return YoloRPredictor(
                model_file_path,
                image_size=model_config.get("image_size", 640),
                swap_bgr=model_config.get("swap_bgr", True),
                config_name=model_config.get("config_name", "yolor_csp"),
                confidence_threshold=model_config.get("confidence_threshold", 0.25),
                iou_threshold=model_config.get("iou_threshold", 0.5),
                device=device,
            )
        elif predictor_class == "DarknetPredictor":
            from .DarknetPredictor import DarknetPredictor

            return DarknetPredictor(
                model_file_path,
                image_size=model_config.get("image_size", 640),
                swap_bgr=model_config.get("swap_bgr", False),
                config_name=model_config.get("config_name", "yolor_csp"),
                confidence_threshold=model_config.get("confidence_threshold", 0.25),
                iou_threshold=model_config.get("iou_threshold", 0.5),
                device=device,
            )
        else:
            raise NotImplementedError

    def get_model_file_extension(self, predictor_class: str):
        cls = predictor_classes.get(predictor_class)
        if not cls:
            return ".pt"
        ext = getattr(cls, "MODEL_FILE_EXTENSION", ".pt")
        return ext

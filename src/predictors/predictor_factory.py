from click import Path
from .predictors import (
    MegaDetectorV4Predictor,
    MegaDetectorV5Predictor,
    Yolov5Predictor,
    Yolov8Predictor,
)


class AIPredictorFactory:
    def create_predictor(
        self, predictor_class: str, model_file_path: Path, model_config: dict
    ):
        if predictor_class == "MegaDetectorV5Predictor":
            return MegaDetectorV5Predictor(
                model_file_path,
                use_cpu=False,
                probability_threshold=model_config.get("probability_threshold", 0.1),
            )
        elif predictor_class == "MegaDetectorV4Predictor":
            return MegaDetectorV4Predictor(
                model_file_path,
                use_cpu=False,
                probability_threshold=model_config.get("probability_threshold", 0.1),
            )
        elif predictor_class == "Yolov5Predictor":
            return Yolov5Predictor(
                model_file_path,
                image_size=model_config.get("image_size", 1000),
            )
        elif predictor_class == "Yolov8Predictor":
            return Yolov8Predictor(
                model_file_path,
                image_size=model_config.get("image_size", 1024),
            )
        else:
            raise NotImplementedError

    def get_model_file_extension(self, predictor_class: str):
        if predictor_class == "MegaDetectorV4Predictor":
            return ".pb"

        return ".pt"

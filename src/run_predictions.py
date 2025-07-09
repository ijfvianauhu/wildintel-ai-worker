import argparse
import json
import os
import sys
import torch
import cv2
import logging
import warnings
from pathlib import Path
from predictors.predictor_factory import AIPredictorFactory
from predictors.utils import download_file_from_url
from predictors.base import SingleFrameDetections
from typing import Optional

# Suppress PyTorch autocast deprecation warning
warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*torch.cuda.amp.autocast.*"
)

# Configure logging
logging.basicConfig(
    level=logging.ERROR,  # Changed from DEBUG to ERROR
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Load model configurations from JSON
with open("prediction_models_config.json", "r") as f:
    MODEL_CONFIGS = json.load(f)

# Convert JSON configs to our format
DEFAULT_MODELS = {}
for model in MODEL_CONFIGS:
    if model["is_active"]:
        DEFAULT_MODELS[model["code"]] = {
            "predictor_class": model["predictor_class"],
            "model_url": model["model_url"],
            "config": model.get("model_config", {}),
        }


def get_device():
    """Get the device to use for computations"""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def download_model(url: str, path: Path) -> None:
    """Download a model if it doesn't exist"""
    if not path.exists():
        logger.info(f"Downloading model from {url} to {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        download_file_from_url(url, path)
    else:
        logger.info(f"Model already exists at {path}")


def process_image(
    image_path: str,
    detector_model,
    classifier_model=None,
    existing_detections: Optional[SingleFrameDetections] = None,
):
    """Process a single image with detection and optional classification"""
    image = cv2.imread(str(image_path))
    if image is None:
        logger.error(f"Failed to load image: {image_path}")
        return None

    # Run detection or use existing detections
    if existing_detections and hasattr(detector_model, "predict_with_existing_objects"):
        # Filter detections above threshold if they exist
        high_conf_detections = [
            d for d in existing_detections.detections if d.score > 0.7
        ]
        if high_conf_detections:
            detections = detector_model.predict_with_existing_objects(
                image, [d.bbox.to_xyxy() for d in high_conf_detections]
            )
        else:
            return None
    else:
        # Regular detection
        detections = detector_model.predict(image)

    if not isinstance(detections, SingleFrameDetections):
        detections = SingleFrameDetections.from_trapper_detections(detections)
    logger.info(f"Found {len(detections.detections)} objects in {image_path}")

    # Run classification if available
    if classifier_model and len(detections.detections) > 0:
        classifications = classifier_model.predict_with_existing_objects(
            image, [detection.bbox.to_xyxy() for detection in detections.detections]
        )
        if not isinstance(classifications, SingleFrameDetections):
            classifications = SingleFrameDetections.from_trapper_detections(
                classifications
            )
        logger.info(
            f"Classified {len(classifications.detections)} objects in {image_path}"
        )
        return classifications
    return detections


def process_video(video_path: str, detector_model, classifier_model=None):
    """Process a video with detection and optional classification"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error(f"Failed to load video: {video_path}")
        return None

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        logger.info(f"Processing frame {frame_count} of {video_path}")

        # Run detection
        detections = detector_model.predict(frame)
        if not isinstance(detections, SingleFrameDetections):
            detections = SingleFrameDetections.from_trapper_detections(detections)
        logger.info(
            f"Found {len(detections.detections)} objects in frame {frame_count}"
        )

        # Run classification if available
        if classifier_model and len(detections.detections) > 0:
            classifications = classifier_model.predict_with_existing_objects(
                frame, [detection.bbox.to_xyxy() for detection in detections.detections]
            )
            if not isinstance(classifications, SingleFrameDetections):
                classifications = SingleFrameDetections.from_trapper_detections(
                    classifications
                )
            logger.info(
                f"Classified {len(classifications.detections)} objects in frame {frame_count}"
            )
            yield frame_count, classifications
        else:
            yield frame_count, detections

    cap.release()


def main():
    parser = argparse.ArgumentParser(
        description="Run AI predictions on images and videos"
    )
    parser.add_argument(
        "--detector", choices=list(DEFAULT_MODELS.keys()), help="Detector model to use"
    )
    parser.add_argument(
        "--classifier",
        choices=list(DEFAULT_MODELS.keys()),
        help="Classifier model to use",
    )
    parser.add_argument(
        "--image_dir",
        default="test_data_local",
        help="Directory containing images to process",
    )
    args = parser.parse_args()

    device = get_device()
    logger.info(f"Using device: {device}")

    # Create predictor factory
    predictor_factory = AIPredictorFactory()

    # Initialize detector
    detector_config = DEFAULT_MODELS[args.detector]
    detector_path = Path(f"models/{args.detector}.pt")
    download_model(detector_config["model_url"], detector_path)
    detector = predictor_factory.create_predictor(
        predictor_class=detector_config["predictor_class"],
        model_file_path=detector_path,
        model_config=detector_config["config"],
    )

    # Initialize classifier if specified
    classifier = None
    if args.classifier:
        classifier_config = DEFAULT_MODELS[args.classifier]
        classifier_path = Path(f"models/{args.classifier}.pt")
        download_model(classifier_config["model_url"], classifier_path)
        classifier = predictor_factory.create_predictor(
            predictor_class=classifier_config["predictor_class"],
            model_file_path=classifier_path,
            model_config=classifier_config["config"],
        )

    # Process files
    image_dir = Path(args.image_dir)
    for file_path in image_dir.glob("*"):
        suffix = file_path.suffix.lower()
        try:
            if suffix in [".jpg", ".jpeg", ".png"]:
                results = process_image(str(file_path), detector, classifier)
                if results:
                    logger.info(f"Results for {file_path}:")
                    for i, detection in enumerate(results.detections):
                        logger.info(
                            f"  Detection {i}: "
                            f"Class {detection.class_id}, "
                            f"Score {detection.score:.3f}, "
                            f"Bbox {detection.bbox.to_xyxy()}"
                        )
            elif suffix in [".mp4", ".avi", ".mov"]:
                logger.info(f"Processing video: {file_path}")
                for frame_num, results in process_video(
                    str(file_path), detector, classifier
                ):
                    if results:
                        logger.info(f"Results for {file_path} frame {frame_num}:")
                        for i, detection in enumerate(results.detections):
                            logger.info(
                                f"  Detection {i}: "
                                f"Class {detection.class_id}, "
                                f"Score {detection.score:.3f}, "
                                f"Bbox {detection.bbox.to_xyxy()}"
                            )
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")


if __name__ == "__main__":
    main()

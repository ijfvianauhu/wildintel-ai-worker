#!/usr/bin/env python3

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any

from predictors.predictor_factory import AIPredictorFactory
from predictors.utils import download_file_from_url
from predictors.base import SingleFrameDetections
from run_predictions import process_image, get_device

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_model_configs() -> Dict[str, Any]:
    """Load model configurations from JSON file"""
    with open("prediction_models_config.json", "r") as f:
        configs = json.load(f)

    # Convert to our format and filter active models
    models = {}
    for model in configs:
        if model["is_active"]:
            models[model["code"]] = {
                "name": model["name"],
                "predictor_class": model["predictor_class"],
                "model_url": model["model_url"],
                "config": model.get("model_config", {}),
            }
    return models


def initialize_model(
    model_code: str, model_config: Dict[str, Any], predictor_factory: AIPredictorFactory
) -> Any:
    """Initialize a model from its configuration"""
    model_path = Path(f"models/{model_code}.pt")
    download_file_from_url(model_config["model_url"], model_path)

    return predictor_factory.create_predictor(
        predictor_class=model_config["predictor_class"],
        model_file_path=model_path,
        model_config=model_config["config"],
    )


def test_model(model_code: str, model: Any, image_files: List[Path]) -> None:
    """Test a single model on all image files"""
    logger.info(f"\nTesting model: {model_code}")
    logger.info("=" * 50)

    for image_path in image_files:
        try:
            results = process_image(str(image_path), model)
            if results:
                logger.info(f"\nResults for {image_path}:")
                for i, detection in enumerate(results.detections):
                    logger.info(
                        f"  Detection {i}: "
                        f"Class {detection.class_id}, "
                        f"Score {detection.score:.3f}, "
                        f"Bbox {detection.bbox.to_xyxy()}"
                    )
        except Exception as e:
            logger.error(f"Error processing {image_path} with {model_code}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Test all AI models on image files")
    parser.add_argument(
        "--image_dir",
        default="test_data_local",
        help="Directory containing images to process",
    )
    parser.add_argument(
        "--extensions",
        default=".jpg,.jpeg",
        help="Comma-separated list of file extensions to process (e.g., '.jpg,.jpeg,.png')",
    )
    parser.add_argument(
        "--models",
        help="Comma-separated list of model codes to test. If not provided, all models will be tested.",
    )
    args = parser.parse_args()

    # Get device
    device = get_device()
    logger.info(f"Using device: {device}")

    # Load model configurations
    models = load_model_configs()

    # Filter models if specified
    if args.models:
        model_codes = args.models.split(",")
        models = {k: v for k, v in models.items() if k in model_codes}
        if not models:
            logger.error("No valid model codes provided")
            sys.exit(1)

    # Get image files
    image_dir = Path(args.image_dir)
    extensions = args.extensions.split(",")
    image_files = []
    for ext in extensions:
        image_files.extend(image_dir.glob(f"*{ext}"))

    if not image_files:
        logger.error(f"No images found with extensions {extensions} in {image_dir}")
        sys.exit(1)

    logger.info(f"Found {len(image_files)} images to process")

    # Create predictor factory
    predictor_factory = AIPredictorFactory()

    # Test each model
    for model_code, model_config in models.items():
        try:
            model = initialize_model(model_code, model_config, predictor_factory)
            test_model(model_code, model, image_files)
        except Exception as e:
            logger.error(f"Error initializing model {model_code}: {e}")


if __name__ == "__main__":
    main()

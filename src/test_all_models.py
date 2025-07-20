#!/usr/bin/env python3

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import warnings
import cv2

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
)
import time
from statistics import mean, stdev

from predictors.predictor_factory import AIPredictorFactory
from predictors.utils import download_file_from_url, get_device
from predictors.base import AIPredictor, SingleFrameDetections

PRIMARY_DETECTOR_MODEL = "md6_YOLOv10x"

# Suppress PyTorch autocast deprecation warning
warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*torch.cuda.amp.autocast.*"
)


def configure_logging(log_level: str = "ERROR"):
    """Configure logging with the specified level"""
    # Convert string to logging level
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    # Configure root logger
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,  # Force reconfiguration
    )

    # Set root logger level
    logging.getLogger().setLevel(numeric_level)

    # Configure other noisy loggers (only suppress if log level is higher than INFO)
    if numeric_level >= logging.WARNING:
        for logger_name in [
            "PIL",
            "matplotlib",
            "urllib3",
            "requests",
            "torch",
            "tqdm",
        ]:
            logging.getLogger(logger_name).setLevel(logging.ERROR)


logger = logging.getLogger(__name__)
console = Console()

# Supported file extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}


class ModelTester:
    def __init__(self, devices: List[str], target_fps: int | None = None):
        self.detections: Dict[
            str, Dict[str, Dict[str, list[SingleFrameDetections]]]
        ] = {}  # device -> file -> model -> detections
        self.console = Console()
        self.devices = devices
        self.target_fps = target_fps
        self.model_cache_dir = Path(os.environ.get("MODEL_CACHE_DIR", "/model_cache"))

    def process_media(
        self,
        file_path: str,
        detector_model: AIPredictor,
        target_fps: int | None = None,
        existing_detections: Optional[list[SingleFrameDetections]] = None,
        stats: Optional[Dict[str, Any]] = None,
    ):
        """Process an image or video file with detection.
        Uses cv2.VideoCapture for both media types for consistency."""

        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            logger.error(f"Failed to load media: {file_path}")
            return None

        # Get frame count and FPS settings
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frames < 2:  # This is an image
            frames = 1
            frame_mod = 1
        else:  # This is a video
            current_fps = int(cap.get(cv2.CAP_PROP_FPS))
            if not target_fps or target_fps > current_fps:
                logger.info(f"Using original video FPS: {current_fps}")
                frame_mod = 1
            else:
                frame_mod = current_fps // target_fps
                logger.info(
                    f"Downsampling frames - Original FPS: {current_fps}, Target FPS: {target_fps}, Frame mod: {frame_mod}"
                )

        frame_count = 0
        processed_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            # Skip frames based on target FPS
            if frame_count % frame_mod != 0:
                continue

            processed_count += 1
            logger.info(f"Processing frame {frame_count} of {file_path}")

            # Get existing high confidence detections if available
            existing_boxes = None
            frame_existing_detections = None
            if existing_detections:
                frame_existing_detections = existing_detections[processed_count - 1]

            if frame_existing_detections:
                high_conf_detections = [
                    d for d in frame_existing_detections.detections if d.score > 0.7
                ]
                if high_conf_detections:
                    existing_boxes = [d.bbox.to_xyxy() for d in high_conf_detections]  # type: ignore

            # Run detection with existing boxes if available and measure time
            start_time = time.time()
            if detector_model.requires_existing_detections():
                detections = detector_model.predict_with_existing_objects(
                    frame, existing_boxes
                )
            else:
                detections = detector_model.predict(frame)
            predict_time = time.time() - start_time

            if stats is not None:
                stats["per_frame_times"].append(predict_time)

            if not isinstance(detections, SingleFrameDetections):
                detections = SingleFrameDetections.from_trapper_detections(detections)

            yield processed_count, detections

        cap.release()

    def load_model_configs(self) -> Dict[str, Any]:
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
        self,
        model_code: str,
        model_config: Dict[str, Any],
        predictor_factory: AIPredictorFactory,
        device: str,
    ) -> Any:
        """Initialize a model from its configuration"""
        # Get the model extension based on predictor class
        if model_config["predictor_class"] == "DeerAIClassificationPredictor":
            model_extension = ".onnx"
        else:
            model_extension = ".pt"

        model_path = self.model_cache_dir / f"{model_code}{model_extension}"
        model_path.parent.mkdir(parents=True, exist_ok=True)

        if not model_path.exists():
            logger.info(
                f"Downloading model {model_code} from {model_config['model_url']}"
            )
            temp_path = model_path.with_suffix(f"{model_extension}.download")
            try:
                download_file_from_url(model_config["model_url"], temp_path)
                temp_path.rename(model_path)
            except Exception as e:
                if temp_path.exists():
                    temp_path.unlink()  # Clean up partial download on error
                raise e
            logger.info(f"Successfully downloaded model {model_code}")
        else:
            logger.info(f"Using existing model file for {model_code} at {model_path}")

        return predictor_factory.create_predictor(
            predictor_class=model_config["predictor_class"],
            model_file_path=model_path,
            model_config=model_config["config"],
            device=device,
        )

    def test_model(
        self,
        model_code: str,
        model: Any,
        files: List[Path],
        device: str,
        existing_detections: Dict[str, list[SingleFrameDetections]] | None = None,
        progress: Progress | None = None,
    ) -> Dict[str, Any]:
        """Test a single model on all files with rich visualization"""
        self.console.print(
            Panel(
                f"[bold blue]Testing Model: {model_code} on {device}[/]", expand=False
            )
        )

        stats = {
            "total_files": len(files),
            "successful_files": 0,
            "failed_files": 0,
            "total_detections": 0,
            "total_frames": 0,
            "confidence_scores": [],
            "per_frame_times": [],
            "errors": [],
            "device": device,
        }

        # Create a task for this model's files if progress is provided
        task = None
        if progress:
            task = progress.add_task(
                f"[cyan]Processing {model_code} on {device}[/]", total=len(files)
            )

        for file_path in files:
            if progress and task is not None:
                progress.update(task, description=f"Processing {file_path.name}")

            try:
                frame_count = 0
                total_file_detections = 0

                file_existing_detections = (
                    existing_detections[str(file_path)] if existing_detections else None
                )

                # Process frames
                for frame_num, results in self.process_media(
                    str(file_path),
                    model,
                    self.target_fps,
                    existing_detections=file_existing_detections,
                    stats=stats,
                ):
                    frame_count += 1
                    if results:
                        # Store detections for this frame
                        if device not in self.detections:
                            self.detections[device] = {}
                        if str(file_path) not in self.detections[device]:
                            self.detections[device][str(file_path)] = {}
                        if model_code not in self.detections[device][str(file_path)]:
                            self.detections[device][str(file_path)][model_code] = []

                        self.detections[device][str(file_path)][model_code].append(
                            results
                        )
                        total_file_detections += len(results.detections)
                        stats["confidence_scores"].extend(
                            [d.score for d in results.detections]
                        )

                if frame_count > 0:
                    stats["successful_files"] += 1
                    stats["total_frames"] += frame_count
                    stats["total_detections"] += total_file_detections
                else:
                    stats["failed_files"] += 1
                    stats["errors"].append(f"No detections found for {file_path.name}")
                    self.console.print(
                        f"[red]Error processing {file_path.name}: No detections found[/]"
                    )

            except Exception as e:
                stats["failed_files"] += 1
                stats["errors"].append(str(e))
                self.console.print(
                    f"[red]Error processing {file_path.name}: {str(e)}[/]",
                )
                logger.error(
                    f"Error processing {file_path.name}: {str(e)}", exc_info=True
                )

            if progress and task is not None:
                progress.advance(task)

        if progress and task is not None:
            progress.remove_task(task)

        self.console.print(
            f"[green]✓[/] Model testing completed for {model_code} on {device} ({stats['successful_files']} successful files, {stats['failed_files']} failed files)\n"
        )
        return stats

    def display_summary(self, all_stats: Dict[str, Dict[str, Dict[str, Any]]]):
        """Display a summary of all model tests across devices"""

        # Create performance summary table
        perf_table = Table(title="Model Performance Summary")
        perf_table.add_column("Model", style="cyan")
        perf_table.add_column("Device", style="magenta")
        perf_table.add_column("Success Rate", justify="right")
        perf_table.add_column("Total Detections", justify="right")
        perf_table.add_column("Total Frames", justify="right")
        perf_table.add_column("Avg Confidence", justify="right")
        perf_table.add_column("Failed Files", justify="right", style="red")

        # Create timing statistics table
        time_table = Table(title="Processing Time Statistics (seconds per frame)")
        time_table.add_column("Model", style="cyan")
        for device in self.devices:
            time_table.add_column(
                f"{device} Time (mean ± std)", justify="right", style="magenta"
            )

        # Collect timing stats per model across devices
        model_timing_stats = {}
        for device, device_stats in all_stats.items():
            for model_code, stats in device_stats.items():
                if model_code not in model_timing_stats:
                    model_timing_stats[model_code] = {}
                if stats["per_frame_times"]:
                    model_timing_stats[model_code][device] = {
                        "mean": mean(stats["per_frame_times"]),
                        "stdev": stdev(stats["per_frame_times"])
                        if len(stats["per_frame_times"]) > 1
                        else 0,
                    }
                else:
                    model_timing_stats[model_code][device] = None

        # Add rows to performance table
        for device, device_stats in all_stats.items():
            for model_code, stats in device_stats.items():
                success_rate = (
                    (stats["successful_files"] / stats["total_files"] * 100)
                    if stats["total_files"] > 0
                    else 0
                )
                avg_confidence = (
                    mean(stats["confidence_scores"])
                    if stats["confidence_scores"]
                    else 0
                )

                perf_table.add_row(
                    model_code,
                    device,
                    f"{success_rate:.1f}%",
                    str(stats["total_detections"]),
                    str(stats["total_frames"]),
                    f"{avg_confidence:.3f}",
                    str(stats["failed_files"]),
                )

        # Add rows to timing table
        for model_code in model_timing_stats:
            row = [model_code]
            for device in self.devices:
                timing = model_timing_stats[model_code].get(device)
                if timing is not None:
                    row.append(f"{timing['mean']:.3f} ± {timing['stdev']:.3f}")
                else:
                    row.append("N/A")
            time_table.add_row(*row)

        self.console.print(perf_table)
        self.console.print("\n")
        self.console.print(time_table)

        # Display error summary if any errors occurred
        error_models = {}
        for device, device_stats in all_stats.items():
            for model, stats in device_stats.items():
                if stats["errors"]:
                    if model not in error_models:
                        error_models[model] = {}
                    error_models[model][device] = stats["errors"]

        if error_models:
            self.console.print("\n[bold red]Error Summary:[/]")
            error_table = Table(show_header=True, header_style="bold red")
            error_table.add_column("Model")
            error_table.add_column("Device")
            error_table.add_column("Errors")

            for model, device_errors in error_models.items():
                for device, errors in device_errors.items():
                    unique_errors = set(errors)
                    error_table.add_row(
                        model,
                        device,
                        "\n".join(f"• {error}" for error in unique_errors),
                    )

            self.console.print(error_table)

    def sort_models(self, models: Dict[str, Any]) -> List[str]:
        """Sort models by execution order - MegaDetector first, then others"""
        md_models = []
        other_models = []

        for model_code in models.keys():
            if model_code.startswith("md"):
                md_models.append(model_code)
            else:
                other_models.append(model_code)

        # Sort each group alphabetically for consistency
        return sorted(md_models) + sorted(other_models)

    def get_available_detections(
        self, files: List[Path], device: str
    ) -> Dict[str, list[SingleFrameDetections]] | None:
        """Get available detections for a model if needed"""

        # For DeepFaune models, look for MegaDetector results
        md_detections = {}
        for file_path in files:
            str_path = str(file_path)
            results = self.get_megadetector_results(str_path, device)
            if results:
                md_detections[str_path] = results

        return md_detections if md_detections else None

    def create_error_stats(
        self, num_files: int, error: Exception, device: str
    ) -> Dict[str, Any]:
        """Create error statistics for a failed model"""
        return {
            "total_files": num_files,
            "successful_files": 0,
            "failed_files": num_files,
            "total_detections": 0,
            "total_frames": 0,
            "confidence_scores": [],
            "per_frame_times": [],  # Changed from processing_times to per_frame_times
            "errors": [str(error)],
            "device": device,
        }

    def get_megadetector_results(
        self, file_path: str, device: str
    ) -> list[SingleFrameDetections] | None:
        """Get filtered high-confidence MegaDetector results for a file"""
        if device not in self.detections:
            return None
        if file_path not in self.detections[device]:
            return None
        if PRIMARY_DETECTOR_MODEL not in self.detections[device][file_path]:
            return None

        # Get the first frame's detections (frame 1 for images, first processed frame for videos)
        frame_detections = self.detections[device][file_path][PRIMARY_DETECTOR_MODEL]

        return frame_detections

    def run_single_model(
        self,
        model_code: str,
        model_config: Dict[str, Any],
        files: List[Path],
        predictor_factory: AIPredictorFactory,
        device: str,
        progress: Progress | None = None,
    ) -> Dict[str, Any]:
        """Run a single model on all files and collect its statistics"""
        try:
            model = self.initialize_model(
                model_code, model_config, predictor_factory, device
            )
            available_detections = self.get_available_detections(files, device)
            stats = self.test_model(
                model_code, model, files, device, available_detections, progress
            )
            return stats
        except Exception as e:
            self.console.print(
                f"[red]Error running model {model_code} on {device}: {e}[/]"
            )
            return self.create_error_stats(len(files), e, device)

    def run_models(
        self,
        models: Dict[str, Any],
        files: List[Path],
        predictor_factory: AIPredictorFactory,
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Run all models in the correct order on all files and collect statistics"""
        all_stats = {device: {} for device in self.devices}
        sorted_model_codes = self.sort_models(models)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=self.console,
        ) as progress:
            for device in self.devices:
                for model_code in sorted_model_codes:
                    all_stats[device][model_code] = self.run_single_model(
                        model_code,
                        models[model_code],
                        files,
                        predictor_factory,
                        device,
                        progress,
                    )

        return all_stats


def main():
    """Main function to run model tests"""
    parser = argparse.ArgumentParser(
        description="Test AI models on sample images and videos"
    )
    parser.add_argument(
        "--models",
        help="Specific models to test (e.g., md5_5a, md6_YOLOv9c)",
        default=None,
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=["auto", "cuda", "mps", "cpu"],
        default=["auto"],
        help="List of devices to use for model inference (default: auto)",
    )
    parser.add_argument(
        "--target_fps",
        type=int,
        default=None,
        help="Target FPS for video processing (default: use original video FPS)",
    )
    parser.add_argument(
        "--include_videos",
        action="store_true",
        help="Include videos in the test",
    )
    parser.add_argument(
        "--log_level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="ERROR",
        help="Set the logging level (default: ERROR)",
    )
    args = parser.parse_args()

    # Configure logging with the specified level
    configure_logging(args.log_level)

    # Re-create logger after configuration
    global logger
    logger = logging.getLogger(__name__)

    # Get test files
    test_dirs = [Path("test_images"), Path("test_data_local")]
    test_files = []
    extensions = IMAGE_EXTENSIONS
    if args.include_videos:
        extensions |= VIDEO_EXTENSIONS
    for test_dir in test_dirs:
        for file in test_dir.glob("*"):
            if file.suffix.lower() in extensions:
                test_files.append(file)
    test_files.sort()
    print(f"Found {len(test_files)} files to process")

    # Print device information
    devices = [get_device(device) for device in args.devices]
    print(f"Using devices: {', '.join(devices)}")

    # Load model configurations
    tester = ModelTester(devices=devices, target_fps=args.target_fps)
    all_models = tester.load_model_configs()

    # Filter specific model if requested
    if args.models:
        models = {model: all_models[model] for model in args.models.split(",")}
    else:
        models = all_models

    # if dfc_ is in models, make sure md6_ is also in models
    is_dfc = False
    for model in models:
        if model.startswith("dfc_"):
            is_dfc = True
            break
    if is_dfc and PRIMARY_DETECTOR_MODEL not in models:
        models[PRIMARY_DETECTOR_MODEL] = all_models[PRIMARY_DETECTOR_MODEL]

    # Create predictor factory with model configs
    predictor_factory = AIPredictorFactory()

    # Run tests with progress tracking
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        transient=True,
    ) as progress:
        all_stats = tester.run_models(models, test_files, predictor_factory)

    # Display summary
    tester.display_summary(all_stats)


if __name__ == "__main__":
    main()

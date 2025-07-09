#!/usr/bin/env python3

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any
import warnings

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
from predictors.utils import download_file_from_url
from predictors.base import SingleFrameDetections
from run_predictions import process_image, get_device

# Suppress PyTorch autocast deprecation warning
warnings.filterwarnings(
    "ignore", category=FutureWarning, message=".*torch.cuda.amp.autocast.*"
)

# Configure logging and rich console
logging.basicConfig(
    level=logging.ERROR,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
# Set root logger to ERROR
logging.getLogger().setLevel(logging.ERROR)

# Disable other noisy loggers
for logger_name in ["PIL", "matplotlib", "urllib3", "requests", "torch", "tqdm"]:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

logger = logging.getLogger(__name__)
console = Console()


class ModelTester:
    def __init__(self):
        self.image_detections: Dict[str, Dict[str, SingleFrameDetections]] = {}
        self.console = Console()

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
    ) -> Any:
        """Initialize a model from its configuration"""
        # Get the model extension from the predictor factory
        model_extension = predictor_factory.get_model_file_extension()

        model_path = Path("model_cache") / f"{model_code}{model_extension}"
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
        )

    def test_model(
        self,
        model_code: str,
        model: Any,
        image_files: List[Path],
        md6_detections: Dict[str, SingleFrameDetections] | None = None,
        progress: Progress | None = None,
    ) -> Dict[str, Any]:
        """Test a single model on all image files with rich visualization"""
        self.console.print(
            Panel(f"[bold blue]Testing Model: {model_code}[/]", expand=False)
        )

        stats = {
            "total_images": len(image_files),
            "successful_images": 0,
            "failed_images": 0,
            "total_detections": 0,
            "confidence_scores": [],
            "processing_times": [],
            "errors": [],
        }

        # Create a task for this model's images if progress is provided
        task = None
        if progress:
            task = progress.add_task(
                f"[cyan]Processing {model_code}[/]", total=len(image_files)
            )

        for image_path in image_files:
            if progress and task is not None:
                progress.update(task, description=f"Processing {image_path.name}")

            try:
                start_time = time.time()

                # Get existing detections if available
                existing_detections = None
                if md6_detections and str(image_path) in md6_detections:
                    existing_detections = md6_detections[str(image_path)]

                # Process image with unified logic
                results = process_image(
                    str(image_path), model, existing_detections=existing_detections
                )

                processing_time = time.time() - start_time
                stats["processing_times"].append(processing_time)

                if results:
                    # Store detections for this image and model
                    if str(image_path) not in self.image_detections:
                        self.image_detections[str(image_path)] = {}
                    self.image_detections[str(image_path)][model_code] = results

                    stats["successful_images"] += 1
                    stats["total_detections"] += len(results.detections)
                    stats["confidence_scores"].extend(
                        [d.score for d in results.detections]
                    )

            except Exception as e:
                stats["failed_images"] += 1
                stats["errors"].append(str(e))
                self.console.print(
                    f"[red]Error processing {image_path.name}: {str(e)}[/]"
                )

            if progress and task is not None:
                progress.advance(task)

        if progress and task is not None:
            progress.remove_task(task)

        self.console.print("[green]✓[/] Model testing completed\n")
        return stats

    def display_summary(self, all_stats: Dict[str, Dict[str, Any]]):
        """Display a summary of all model tests"""

        # Create performance summary table
        perf_table = Table(title="Model Performance Summary")
        perf_table.add_column("Model", style="cyan")
        perf_table.add_column("Success Rate", justify="right")
        perf_table.add_column("Total Detections", justify="right")
        perf_table.add_column("Avg Confidence", justify="right")
        perf_table.add_column("Failed Images", justify="right", style="red")

        # Create timing statistics table
        time_table = Table(title="Processing Time Statistics (seconds)")
        time_table.add_column("Model", style="cyan")
        time_table.add_column("Mean", justify="right")
        time_table.add_column("Min", justify="right")
        time_table.add_column("Max", justify="right")
        time_table.add_column("StdDev", justify="right")

        for model_code, stats in all_stats.items():
            success_rate = (stats["successful_images"] / stats["total_images"]) * 100
            avg_confidence = (
                mean(stats["confidence_scores"]) if stats["confidence_scores"] else 0
            )

            # Add performance stats
            perf_table.add_row(
                model_code,
                f"{success_rate:.1f}%",
                str(stats["total_detections"]),
                f"{avg_confidence:.3f}",
                str(stats["failed_images"]),
            )

            # Calculate timing statistics
            if stats["processing_times"]:
                mean_time = mean(stats["processing_times"])
                min_time = min(stats["processing_times"])
                max_time = max(stats["processing_times"])
                try:
                    std_time = stdev(stats["processing_times"])
                except:
                    std_time = 0.0

                time_table.add_row(
                    model_code,
                    f"{mean_time:.3f}",
                    f"{min_time:.3f}",
                    f"{max_time:.3f}",
                    f"{std_time:.3f}",
                )
            else:
                time_table.add_row(
                    model_code,
                    "N/A",
                    "N/A",
                    "N/A",
                    "N/A",
                )

        self.console.print(perf_table)
        self.console.print("\n")
        self.console.print(time_table)

        # Display error summary if any errors occurred
        error_models = {
            model: stats["errors"]
            for model, stats in all_stats.items()
            if stats["errors"]
        }
        if error_models:
            self.console.print("\n[bold red]Error Summary:[/]")
            error_table = Table(show_header=True, header_style="bold red")
            error_table.add_column("Model")
            error_table.add_column("Errors")

            for model, errors in error_models.items():
                unique_errors = set(errors)
                error_table.add_row(
                    model, "\n".join(f"• {error}" for error in unique_errors)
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

    def get_megadetector_results(self, image_path: str) -> SingleFrameDetections | None:
        """Get filtered high-confidence MegaDetector results for an image"""
        if image_path not in self.image_detections:
            return None

        # Find the first available MegaDetector results
        for model_code, detections in self.image_detections[image_path].items():
            if not model_code.startswith("md"):
                continue

            # Filter detections above 70% threshold
            high_conf_detections = [d for d in detections.detections if d.score > 0.7]
            if high_conf_detections:
                return SingleFrameDetections(detections=high_conf_detections)

        return None

    def get_available_detections(
        self, model_code: str, image_files: List[Path]
    ) -> Dict[str, SingleFrameDetections] | None:
        """Get available detections for a model if needed"""
        if not model_code.startswith("dfc_"):
            return None

        # For DeepFaune models, look for MegaDetector results
        md_detections = {}
        for img_path in image_files:
            str_path = str(img_path)
            results = self.get_megadetector_results(str_path)
            if results:
                md_detections[str_path] = results

        return md_detections if md_detections else None

    def store_model_detections(
        self,
        model_code: str,
        stored_detections: Dict[str, Dict[str, SingleFrameDetections]],
    ):
        """Store detections from a model in the stored_detections dictionary"""
        for img_path, model_results in self.image_detections.items():
            if model_code not in model_results:
                continue

            if img_path not in stored_detections:
                stored_detections[img_path] = {}
            stored_detections[img_path][model_code] = model_results[model_code]

    def create_error_stats(self, num_images: int, error: Exception) -> Dict[str, Any]:
        """Create error statistics for a failed model"""
        return {
            "total_images": num_images,
            "successful_images": 0,
            "failed_images": num_images,
            "total_detections": 0,
            "confidence_scores": [],
            "processing_times": [],
            "errors": [str(error)],
        }

    def run_single_model(
        self,
        model_code: str,
        model_config: Dict[str, Any],
        image_files: List[Path],
        predictor_factory: AIPredictorFactory,
        stored_detections: Dict[str, Dict[str, SingleFrameDetections]],
        progress: Progress | None = None,
    ) -> Dict[str, Any]:
        """Run a single model and collect its statistics"""
        try:
            model = self.initialize_model(model_code, model_config, predictor_factory)
            available_detections = self.get_available_detections(
                model_code, image_files
            )
            stats = self.test_model(
                model_code, model, image_files, available_detections, progress
            )
            self.store_model_detections(model_code, stored_detections)
            return stats
        except Exception as e:
            self.console.print(f"[red]Error running model {model_code}: {e}[/]")
            return self.create_error_stats(len(image_files), e)

    def run_models(
        self,
        models: Dict[str, Any],
        image_files: List[Path],
        predictor_factory: AIPredictorFactory,
    ) -> Dict[str, Dict[str, Any]]:
        """Run all models in the correct order and collect statistics"""
        all_stats = {}
        sorted_model_codes = self.sort_models(models)
        stored_detections: Dict[str, Dict[str, SingleFrameDetections]] = {}

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=self.console,
        ) as progress:
            for model_code in sorted_model_codes:
                all_stats[model_code] = self.run_single_model(
                    model_code,
                    models[model_code],
                    image_files,
                    predictor_factory,
                    stored_detections,
                    progress,
                )

        # Update instance detections with all stored results
        self.image_detections = stored_detections

        return all_stats


def main():
    parser = argparse.ArgumentParser(description="Test all AI models on image files")
    parser.add_argument(
        "--image_dirs",
        nargs="+",
        default=["test_images"],
        help="List of directories containing images to process",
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
    console.print(f"[blue]Using device:[/] {device}")

    # Create model tester instance
    model_tester = ModelTester()

    # Load model configurations
    models = model_tester.load_model_configs()

    # Filter models if specified
    if args.models:
        model_codes = args.models.split(",")
        models = {k: v for k, v in models.items() if k in model_codes}
        if not models:
            console.print("[red]No valid model codes provided[/]")
            sys.exit(1)

    # Get image files from all directories
    image_files = []
    extensions = args.extensions.split(",")
    for image_dir in args.image_dirs:
        image_dir = Path(image_dir)
        for ext in extensions:
            image_files.extend(image_dir.glob(f"*{ext}"))

    if not image_files:
        console.print(
            f"[red]No images found with extensions {extensions} in directories {args.image_dirs}[/]"
        )
        sys.exit(1)

    console.print(f"[blue]Found[/] {len(image_files)} [blue]images to process[/]")

    # Create predictor factory
    predictor_factory = AIPredictorFactory()

    # Run all models in the correct order and collect statistics
    all_stats = model_tester.run_models(models, image_files, predictor_factory)

    # Display summary of all tests
    model_tester.display_summary(all_stats)


if __name__ == "__main__":
    main()

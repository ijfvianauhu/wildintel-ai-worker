import argparse
import gc
import json
from pathlib import Path

import cv2
from predictors.predictor_factory import AIPredictorFactory

from trackers.tracker_factory import TrackerFactory

import logging

# Configure logging to stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictor_class", type=str, required=True)
    parser.add_argument("--model_file_path", type=str, required=True)
    parser.add_argument("--model_config", type=str, default="{}")
    parser.add_argument("--resource_path", type=str, required=True)
    parser.add_argument("--tracker_type", type=str, default="botsort_ultralytics")
    parser.add_argument("--force_gc", action="store_true")
    parser.add_argument(
        "--target_fps",
        type=int,
        default=None,
        help="If provided, the video will be downsampled to this FPS",
    )
    args = parser.parse_args()

    predictor_factory = AIPredictorFactory()

    predictor = predictor_factory.create_predictor(
        predictor_class=args.predictor_class,
        model_file_path=args.model_file_path,
        model_config=json.loads(args.model_config),
    )

    vid = cv2.VideoCapture(args.resource_path)
    frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Frames: {frames}")

    target_fps = args.target_fps
    current_fps = int(vid.get(cv2.CAP_PROP_FPS))
    if not target_fps or target_fps > current_fps:
        print(f"Not downsampling frames, current FPS: {current_fps}")
        frame_mod = 1
    else:
        frame_mod = current_fps // target_fps
        print(
            f"Downsampling frames, current FPS: {current_fps}, target FPS: {target_fps}, frame_mod: {frame_mod}",
        )

    tracker = TrackerFactory.create_tracker(args.tracker_type, predictor=predictor)

    frame_number = 0

    annotation_frame_idx = 0

    while True:
        ret, frame = vid.read()
        if not ret:
            break
        if frame_number % frame_mod != 0:
            frame_number += 1
            continue
        frame_number += 1
        print(f"Frame: {frame_number}/{frames}")

        results = predictor.predict(frame)
        tracker.process_frame(results, frame)
        current_detections = tracker.get_detected_objects()
        print("--------------------------------")
        print(f"Annotation frame: {annotation_frame_idx}")
        print("Frame results:")
        for i, obj in enumerate(results.detections):
            print(f"Detection {i}: {obj.class_id} Score: {obj.score} Bbox: {obj.bbox}")
        print("Tracker results:")
        for i, detection in enumerate(current_detections.objects):
            print(
                f"Detection {i}: {detection.class_id} Score: {detection.confidence_per_frame[annotation_frame_idx]} Bbox: {detection.bboxes[annotation_frame_idx]}"
            )
        print("--------------------------------")
        annotation_frame_idx += 1
        if args.force_gc:
            gc.collect()


if __name__ == "__main__":
    main()

# python3 ./src/run_predictor.py --predictor_class MegaDetectorV5Predictor --model_file /model_cache/9d0c7971-12bb-448f-aeb4-c356e922ad3d.pt --resource_path ./test_data_local/15wolves.mp4
# clear && python src/run_predictor.py --predictor_class MegaDetectorV6Predictor --model_file_path /model_cache/35c60f85-88ca-4ce3-8caa-e6b7b96606da.pt --target_fps 2 --resource_path ./test_data_local/dziki.mp4

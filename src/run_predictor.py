import argparse
import gc
import json
from pathlib import Path

import cv2
from predictors.predictor_factory import AIPredictorFactory
from predictors.utils import remove_zero_area_bboxes, trapperai_results_to_supervision

import supervision as sv

from api_models import DetectedObjects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictor_class", type=str, required=True)
    parser.add_argument("--model_file_path", type=str, required=True)
    parser.add_argument("--model_config", type=str, default="{}")
    parser.add_argument("--resource_path", type=str, required=True)
    parser.add_argument("--force_gc", action="store_true")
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

    tracker = sv.ByteTrack(track_activation_threshold=0.1)

    frame_number = 0

    detected_objects = DetectedObjects()

    while True:
        ret, frame = vid.read()
        if not ret:
            break
        frame_number += 1
        print(f"Frame: {frame_number}/{frames}")
        detected_objects.set_frame(frame_number)

        results = predictor.predict(frame)
        results = remove_zero_area_bboxes(results)
        detections = trapperai_results_to_supervision(results)
        detections = tracker.update_with_detections(detections)
        print(detections)
        detected_objects.update_detections(detections)
        # print(detected_objects.get_objects())
        if args.force_gc:
            gc.collect()


if __name__ == "__main__":
    main()

# python3 ./src/run_predictor.py --predictor_class MegaDetectorV5Predictor --model_file /model_cache/9d0c7971-12bb-448f-aeb4-c356e922ad3d.pt --resource_path ./test_data_local/15wolves.mp4

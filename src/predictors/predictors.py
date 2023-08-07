from abc import abstractmethod
from pathlib import Path
from typing import Dict, List

import numpy as np
import tensorflow as tf
import torch
import yolov5
from ultralytics import YOLO

from .utils import (
    letterbox,
    non_max_suppression,
    scale_coords,
    truncate_float,
    truncate_float_array,
    yolo2xyxy,
)

import logging

log = logging.getLogger("Predictors")


class AIPredictor:
    """
    Abstract class for AI models (predictors)
    as an object-oriented schema for Trapper AI
    """

    @abstractmethod
    def predict(self, image_matrix: np.array) -> dict:
        pass


class Yolov5Predictor(AIPredictor):
    MODEL_FILE_EXTENSION = ".pt"
    CONFIDENCE_THRESHOLD: float = 0.25
    IOU_THRESHOLD: float = 0.6
    CLASS_AGNOSTIC: bool = False
    MULTI_LABEL: bool = False
    MAX_DET: int = 1000

    def __init__(self, weights_path: Path, image_size: int):
        self.model = yolov5.load(str(weights_path))

        self.model.conf = self.CONFIDENCE_THRESHOLD  # NMS confidence threshold
        self.model.iou = self.IOU_THRESHOLD  # NMS IoU threshold
        self.model.agnostic = self.CLASS_AGNOSTIC  # NMS class-agnostic
        self.model.multi_label = self.MULTI_LABEL  # NMS multiple labels per box
        self.model.max_det = self.MAX_DET  # maximum number of detections per image

        self.image_size = image_size

    def predict(self, image_matrix: np.array) -> dict:
        results = self.model(image_matrix, size=self.image_size)
        predictions = results.pred[0].cpu()
        boxes = predictions[:, :4].detach().clone()

        boxes[:, 0] = predictions[:, 1] / image_matrix.shape[0]
        boxes[:, 1] = predictions[:, 0] / image_matrix.shape[1]
        boxes[:, 2] = predictions[:, 3] / image_matrix.shape[0]
        boxes[:, 3] = predictions[:, 2] / image_matrix.shape[1]

        boxes = boxes.tolist()

        scores = predictions[:, 4].tolist()
        classes = predictions[:, 5].tolist()

        return {"bboxes": boxes, "scores": scores, "classes": classes}


class Yolov8Predictor(AIPredictor):
    MODEL_FILE_EXTENSION = ".pt"
    CONFIDENCE_THRESHOLD: float = 0.25
    IOU_THRESHOLD: float = 0.7
    AGNOSTIC_NMS: bool = False

    def __init__(self, weights_path: Path, image_size: int):
        self.model = YOLO(model=weights_path)
        self.image_size = image_size

    def predict(self, image_matrix: np.array) -> dict:
        all_boxes = []
        all_scores = []
        all_classes = []

        for result in self.model(
                image_matrix,
                imgsz=self.image_size,
                conf=self.CONFIDENCE_THRESHOLD,
                iou=self.IOU_THRESHOLD,
                agnostic_nms=self.AGNOSTIC_NMS
        ):
            predictions = result.boxes.data.cpu().numpy()
            boxes = predictions[:, :4].copy()

            boxes[:, 0] = predictions[:, 1] / image_matrix.shape[0]
            boxes[:, 1] = predictions[:, 0] / image_matrix.shape[1]
            boxes[:, 2] = predictions[:, 3] / image_matrix.shape[0]
            boxes[:, 3] = predictions[:, 2] / image_matrix.shape[1]

            boxes = boxes.tolist()

            scores = predictions[:, 4].tolist()
            classes = predictions[:, 5].tolist()

            all_boxes.extend(boxes)
            all_scores.extend(scores)
            all_classes.extend(classes)

        return {"bboxes": all_boxes, "scores": all_scores, "classes": all_classes}


class MegaDetectorV5Predictor(AIPredictor):
    MODEL_FILE_EXTENSION = ".pt"
    STRIDE = 64
    BATCH_SIZE = 4
    CONF_DIGITS = 3
    COORD_DIGITS = 4
    IMAGE_SIZE = 1280
    # It is smaller than in V4.0 as it was
    # recommended in MD docs
    PROBABILITY_THRESHOLD = 0.7

    def __init__(
        self,
        checkpoint_path: str,
        use_cpu: bool = True,
        probability_threshold: float = PROBABILITY_THRESHOLD,
        image_size: int = IMAGE_SIZE,
        stride: int = STRIDE,
        conf_digits: int = CONF_DIGITS,
        coord_digits: int = COORD_DIGITS,
    ):
        self.probability_threshold = probability_threshold
        self.image_size = image_size
        self.stride = stride
        self.conf_digits = conf_digits
        self.coord_digits = coord_digits

        self.device = (
            torch.device("cuda:0")
            if torch.cuda.is_available() and not use_cpu
            else "cpu"
        )

        self.model = yolov5.load(checkpoint_path)
        # self.model = checkpoint['model'].float().fuse().eval()  # FP32 model

        if (self.device != "cpu") and torch.cuda.is_available():
            log.info("Sending model to GPU")
            self.model.to(self.device)

    def _preprocess_input_image(self, img_original):
        # padded resize
        # JIT requires auto=False
        img = letterbox(
            img_original, new_shape=self.image_size, stride=self.stride, auto=True
        )[0]

        # HWC to CHW; PIL Image is RGB already
        img = img.transpose((2, 0, 1))
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img)
        img = img.to(self.device)
        img = img.float()
        img /= 255

        if (
            len(img.shape) == 3
        ):  # always true for now, TODO add inference using larger batch size
            img = torch.unsqueeze(img, 0)

        return img

    def predict(self, image_matrix: np.array):
        bboxes = []
        scores = []
        classes = []

        try:
            img = self._preprocess_input_image(image_matrix)

            # NMS
            log.info("Using probability threshold of %s", self.probability_threshold)
            pred = non_max_suppression(
                prediction=self.model(img), conf_thres=self.probability_threshold
            )

            # format detections/bounding boxes
            gn = torch.tensor(image_matrix.shape)[
                [0, 1, 0, 1]
            ]  # normalization gain hwhw

            for det in pred:
                if len(det):
                    # Rescale boxes from img_size to im0 size
                    det[:, :4] = scale_coords(
                        img.shape[2:], det[:, :4], image_matrix.shape
                    ).round()

                    for *xyxy, conf, cls in reversed(det):
                        xyxy = (
                            (yolo2xyxy(torch.tensor(xyxy).view(1, 4)) / gn)
                            .view(-1)
                            .tolist()
                        )
                        conf = truncate_float(conf.tolist(), precision=self.conf_digits)

                        # MegaDetector output format's categories start at 1, but this model's start at 0
                        cls = int(cls.tolist()) + 1
                        if cls not in (1, 2, 3):
                            raise KeyError(f"{cls} is not a valid class.")

                        bboxes.append(
                            truncate_float_array(xyxy, precision=self.coord_digits)
                        )
                        scores.append(conf)
                        classes.append(float(cls))
        except Exception as e:
            print("Predictor: image failed during inference: {}".format(str(e)))

        return {"bboxes": bboxes, "scores": scores, "classes": classes}


class MegaDetectorV4Predictor(AIPredictor):
    MODEL_FILE_EXTENSION = ".pb"
    PROBABILITY_THRESHOLD = 0.9
    BATCH_SIZE = 4

    def __init__(
        self,
        checkpoint_path: str,
        use_cpu: bool = True,
        probability_threshold: float = PROBABILITY_THRESHOLD,
        batch_size: bool = BATCH_SIZE,
    ):
        self.config = self._build_config(use_cpu)

        self.detection_graph = self._load_graph(checkpoint_path)

        self.probability_threshold = probability_threshold
        self.batch_size = batch_size

    @staticmethod
    def _build_config(use_cpu: bool) -> tf.compat.v1.ConfigProto:
        """
        Turn on CPU or GPU for predictions
        """

        if use_cpu:
            return tf.compat.v1.ConfigProto(device_count={"GPU": 0})
        else:
            return tf.compat.v1.ConfigProto()

    @staticmethod
    def _load_graph(checkpoint_path: str) -> tf.Graph:
        """
        Load graph model for making future predictions
        """

        detection_graph = tf.compat.v1.Graph()

        with detection_graph.as_default():
            od_graph_def = tf.compat.v1.GraphDef()

            with tf.io.gfile.GFile(checkpoint_path, "rb") as f:
                od_graph_def.ParseFromString(f.read())
                tf.import_graph_def(od_graph_def, name="")

        return detection_graph

    @staticmethod
    def _get_filtered_batch_result(
        boxes: List[List[float]],
        scores: List[float],
        classes: List[float],
        probability_threshold: float,
    ) -> List[Dict]:
        """
        Filter boxes, scores and classes by given probability threshold,
        returns filtered results for minibatch
        """
        result = []

        for img_boxes, img_scores, img_classes in zip(boxes, scores, classes):
            cleaned_boxes = []
            cleaned_scores = []
            cleaned_classes = []

            for _box, _score, _class in zip(img_boxes, img_scores, img_classes):
                if _score > probability_threshold:
                    cleaned_boxes.append(_box.tolist())
                    cleaned_scores.append(_score)
                    cleaned_classes.append(_class)

            result.append(
                {
                    "bboxes": cleaned_boxes,
                    "scores": cleaned_scores,
                    "classes": cleaned_classes,
                }
            )

        return result

    def predict(self, image_matrix: np.array) -> dict:
        """
        Return bbox with object class value and probability
        """

        with self.detection_graph.as_default():
            with tf.compat.v1.Session(
                graph=self.detection_graph, config=self.config
            ) as sess:
                image_tensor = self.detection_graph.get_tensor_by_name("image_tensor:0")
                boxes_tensor = self.detection_graph.get_tensor_by_name(
                    "detection_boxes:0"
                )
                scores_tensor = self.detection_graph.get_tensor_by_name(
                    "detection_scores:0"
                )
                classes_tensor = self.detection_graph.get_tensor_by_name(
                    "detection_classes:0"
                )

                boxes, scores, classes = sess.run(
                    [boxes_tensor, scores_tensor, classes_tensor],
                    feed_dict={image_tensor: np.expand_dims(image_matrix, axis=0)},
                )

                return self._get_filtered_batch_result(
                    boxes, scores, classes, self.probability_threshold
                )[0]

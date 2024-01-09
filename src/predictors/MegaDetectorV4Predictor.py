import tensorflow as tf
from typing import Dict, List
import numpy as np

from .base import AIPredictor

import logging

log = logging.getLogger(__name__)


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

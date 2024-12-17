from predictors.base import AIPredictor
from predictors.utils import (
    trapper2yolo_bbox,
    yolo2pixels_bbox,
    crop_square_cv_to_pil
)

import numpy as np
from ultralytics import YOLO

from pathlib import Path
from typing import List, Optional

import timm
import torch
import torch.nn as nn
from torch import tensor
from torchvision.transforms import InterpolationMode, transforms
from PIL import Image


class DeepFauneDetectionPredictor(AIPredictor):
    MODEL_FILE_EXTENSION = ".pt"
    CONFIDENCE_THRESHOLD: float = 0.25
    IOU_THRESHOLD: float = 0.7
    AGNOSTIC_NMS: bool = True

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
            agnostic_nms=self.AGNOSTIC_NMS,
        ):
            predictions = result.boxes.data.cpu().numpy()
            boxes = predictions[:, :4].copy()

            boxes[:, 0] = predictions[:, 1] / image_matrix.shape[0]
            boxes[:, 1] = predictions[:, 0] / image_matrix.shape[1]
            boxes[:, 2] = predictions[:, 3] / image_matrix.shape[0]
            boxes[:, 3] = predictions[:, 2] / image_matrix.shape[1]

            all_boxes.extend(boxes.tolist())
            all_scores.extend(predictions[:, 4].tolist())
            all_classes.extend(predictions[:, 5].tolist())

        return {"bboxes": all_boxes, "scores": all_scores, "classes": all_classes}


class DeepFauneSpeciesModel(nn.Module):
    BACKBONE = "vit_large_patch14_dinov2.lvd142m"
    CROP_SIZE = 182

    txt_animalclasses = {
        "en": [
            "badger", "ibex", "beaver", "red deer", "chamois", "cat", "goat", "roe deer", "dog", "fallow deer",
            "squirrel", "equid", "genet", "hedgehog", "lagomorph", "wolf", "otter", "lynx", "marmot", "micromammal",
            "mouflon", "sheep", "mustelid", "bird", "bear", "nutria", "raccoon", "fox", "wild boar", "cow"
        ],
    }

    def __init__(self):
        """
        Constructor of model classifier
        """
        super().__init__()

        self.base_model = timm.create_model(
            self.BACKBONE,
            pretrained=False,
            num_classes=len(self.txt_animalclasses['en']),
            dynamic_img_size=True
        )
        self.backbone = self.BACKBONE
        self.nbclasses = len(self.txt_animalclasses['en'])

    def forward(self, input):
        x = self.base_model(input)
        return x

    def predict(self, data, withsoftmax=True):
        """
        Predict on test DataLoader
        :param test_loader: test dataloader: torch.utils.data.DataLoader
        :return: numpy array of predictions without soft max
        """
        self.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        total_output = []
        with torch.no_grad():
            x = data.to(device)
            if withsoftmax:
                output = self.forward(x).softmax(dim=1)
            else:
                output = self.forward(x)
            total_output += output.tolist()

        return np.array(total_output)

    def loadWeights(self, path):
        """
        :param path: path of .pt save of model
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            params = torch.load(path, map_location=device)
            args = params['args']
            if self.nbclasses != args['num_classes']:
                raise Exception("You load a model ({}) that does not have the same number of class"
                                "({})".format(args['num_classes'], self.nbclasses))
            self.backbone = args['backbone']
            self.nbclasses = args['num_classes']
            self.load_state_dict(params['state_dict'])
        except Exception as e:
            print("Can't load checkpoint model because :\n\n " + str(e), file=sys.stderr)
            raise e


class DeepFauneClassificationPredictor(AIPredictor):
    MODEL_FILE_EXTENSION = ".pt"

    CROP_SIZE = 182

    def __init__(self, weights_path):
        self.model = DeepFauneSpeciesModel()
        self.model.loadWeights(weights_path)

        self.transforms = transforms.Compose([
            transforms.Resize(
                size=(self.CROP_SIZE, self.CROP_SIZE),
                interpolation=InterpolationMode.BICUBIC,
                max_size=None,
                antialias=None
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=tensor([0.4850, 0.4560, 0.4060]),
                std=tensor([0.2290, 0.2240, 0.2250])
            )
        ])

    def cropSquareCVtoPIL(self, imagecv, box):
        x1, y1, x2, y2 = box
        xsize = (x2 - x1)
        ysize = (y2 - y1)

        if xsize > ysize:
            y1 = y1 - int((xsize - ysize) / 2)
            y2 = y2 + int((xsize - ysize) / 2)
        if ysize > xsize:
            x1 = x1 - int((ysize - xsize) / 2)
            x2 = x2 + int((ysize - xsize) / 2)

        height, width, _ = imagecv.shape

        croppedimagecv = imagecv[max(0, int(y1)):min(int(y2), height), max(0, int(x1)):min(int(x2), width)]

        croppedimage = Image.fromarray(croppedimagecv[:, :, (2, 1, 0)])  # converted to PIL BGR image

        return croppedimage

    def predictOnBatch(self, batchtensor, withsoftmax=True):
        return self.model.predict(batchtensor, withsoftmax)

    def preprocessImage(self, croppedimage):
        preprocess_image = self.transforms(croppedimage)

        return preprocess_image.unsqueeze(dim=0)

    def predict(self, image_matrix: np.array, detected_objects: Optional[List[dict]] = None) -> dict:
        all_boxes = []
        all_scores = []
        all_classes = []

        print(f'[DEBUG] Klasyfikacja na CROPACH')
        print(f'[DEBUG] detected_objects | {detected_objects}')
        print(f'[DEBUG] Klasyfikacja na CROPACH')

        if not detected_objects:
            raise NotImplementedError("DeepFaune classifier expect to have bboxes")
        else:
            for sample in detected_objects:
                raw_bbox = sample["bboxes"][0]

                # Convert Trapper bbox to YOLO bbox
                yolo_bbox = trapper2yolo_bbox(raw_bbox)

                # cropped_img = self.cropSquareCVtoPIL(image_matrix, raw_bbox)
                # Convert YOLO bbox to pixels
                pixels_bbox = yolo2pixels_bbox(
                    image_matrix,
                    yolo_bbox
                )

                # Crop image as square based on pixels
                crop_image = crop_square_cv_to_pil(
                    image_matrix,
                    pixels_bbox
                )

                batch = self.preprocessImage(crop_image)
                scores = self.predictOnBatch(batch)
                species_max_confidence = np.argmax(scores[0, :])

                all_boxes.append(
                    raw_bbox
                )
                all_scores.append(
                    float(scores[0][species_max_confidence])
                )
                all_classes.append(
                    species_max_confidence
                )

        print({"bboxes": all_boxes, "scores": all_scores, "classes": all_classes})

        return {"bboxes": all_boxes, "scores": all_scores, "classes": all_classes}

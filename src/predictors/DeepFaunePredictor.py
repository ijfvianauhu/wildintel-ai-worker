import os
import hashlib
from urllib.request import urlretrieve

from PIL.Image import Image
from numpy.typing import NDArray
from predictors.base import (
    AIPredictor,
    Bbox,
    ClassConfidence,
    Detection,
    SingleFrameDetections,
)
from predictors.utils import (
    get_device_torch,
    trapper2yolo_bbox,
    yolo2pixels_bbox,
    crop_square_cv_to_pil,
)

import numpy as np
from ultralytics import YOLO

from torchvision.ops import batched_nms
from yolov5.utils.augmentations import letterbox
from yolov5.utils.general import non_max_suppression, scale_boxes
import cv2
from ultralytics.engine.results import Results

from pathlib import Path
from typing import List, Optional, Union

import timm
import torch
import torch.nn as nn
from torch import tensor
from torchvision.transforms import InterpolationMode, transforms

from structlog import get_logger

logger = get_logger(__name__)

# ----------------------------------
# Detection
# ----------------------------------

DFYOLO_NAME = "DF"
DFYOLO_WIDTH = 960 # image width
DFYOLO_THRES = 0.6
DFPATH = os.path.abspath(os.path.dirname(__file__))
DFYOLO_WEIGHTS = os.path.join(DFPATH, 'deepfaune-yolov8s_960.pt')

MDSYOLO_NAME = "MDS"
MDSYOLO_WIDTH = 960 # image width
MDSYOLO_THRES = 0.5
MDSYOLO_WEIGHTS = os.path.join(DFPATH, 'md_v1000.0.0-sorrel.pt')

MDRYOLO_NAME = "MDR"
MDRYOLO_WIDTH = 1280
MDRYOLO_THRES = 0.5
MDRYOLO_WEIGHTS = os.path.join(DFPATH, 'md_v1000.0.0-redwood.pt')

DEEPFAUNE_DETECTION_VARIANTS = {
    "DF": DFYOLO_NAME,
    "MDS": MDSYOLO_NAME,
    "DFBSMDS": DFYOLO_NAME + "bs" + MDSYOLO_NAME,
    "DFMDS": DFYOLO_NAME + MDSYOLO_NAME,
    "MDR": MDRYOLO_NAME,
}

class YOLOEnsemble:
    def __init__(
        self,
        weightA: Union[str, Path],
        weightB: Optional[Union[str, Path]] = None,
        imgszA: Optional[int] = None,
        imgszB: Optional[int] = None,
        thresA: Optional[float] = None,
        thresB: Optional[float] = None,
        backstop: bool = True,
    ):
        """Initialize an ensemble wrapper around one or two YOLO models.

        This class can work in two modes:

        - Single-model mode, when only ``weightA`` is provided.
        - Dual-model mode, when both ``weightA`` and ``weightB`` are provided.

        In dual-model mode, the ensemble can behave either as a backstop pipeline
        or as a true ensemble, depending on the value of ``backstop``.

        Args:
            weightA (str | Path): Path or identifier of the primary YOLO model
                weights.
            weightB (str | Path | None): Optional path or identifier of the
                secondary YOLO model weights. If ``None``, the ensemble uses
                only the primary model.
            imgszA (int | None): Optional inference image size for the primary
                model. If not provided, the size can still be supplied later in
                ``__call__``.
            imgszB (int | None): Optional inference image size for the secondary
                model. Used only when ``weightB`` is provided.
            thresA (float | None): Optional confidence threshold for the primary
                model. If not provided, the threshold can still be supplied
                later in ``__call__``.
            thresB (float | None): Optional confidence threshold for the
                secondary model. Used only when ``weightB`` is provided.
            backstop (bool): If ``True``, the secondary model is used as a
                fallback only when the primary model does not produce relevant
                detections. If ``False``, detections from both models are
                merged with NMS.
        """
        self.yoloA = YOLO(weightA)
        self.yoloB = None if weightB is None else YOLO(weightB)
        self.imgszA = imgszA
        self.imgszB = imgszB
        self.thresA = thresA
        self.thresB = thresB
        self.backstop = backstop

    def to(self, *args, **kwargs):
        """Move and/or cast the model(s) to the given device/dtype.

        Behaves like YOLO.to() / nn.Module.to(): propaga la llamada a yoloA
        y, si existe, a yoloB. Retorna self para permitir encadenamiento.

        Args:
            *args: Positional arguments forwarded to each internal YOLO model's .to()
                   (e.g. a torch.device, a torch.dtype or a Tensor).
            **kwargs: Keyword arguments forwarded to each internal YOLO model's .to()
                      (e.g. device=, dtype=, non_blocking=, memory_format=).

        Returns:
            YOLOEnsemble: self
        """
        self.yoloA.to(*args, **kwargs)
        if self.yoloB is not None:
            self.yoloB.to(*args, **kwargs)
        return self


    def __call__(
        self,
        source=None,
        stream: bool = False,
        **kwargs,
    ):
        """Alias de predict compatible con la firma de YOLO.__call__.

        Args:
            source: Imagen o ruta, igual que en YOLO.__call__.
            stream (bool): Si True, trata source como stream continuo.
            **kwargs: Argumentos extra (imgsz, conf, iou, agnostic_nms, verbose, device, etc.).
                      Los valores de instancia (imgszA/thresA) se usan como fallback si no se pasan.
        """
        # Extraer parámetros con fallback a los valores de instanciaMDRedwood
        imgszA = kwargs.pop("imgsz", self.imgszA)
        thresA = kwargs.pop("conf", self.thresA)
        verbose = kwargs.pop("verbose", False)

        try:
            resultsA = self.yoloA(source, stream=stream, imgsz=imgszA, conf=thresA, verbose=verbose, **kwargs)
        except FileNotFoundError:
            raise FileNotFoundError
        except Exception as err:
            print(err)
            raise err

        # Single model case:
        if self.yoloB is None:
            return resultsA

        # Two models case:
        # Are there any relevant boxes found by A?
        detectionA = resultsA[0].cpu().numpy().boxes
        # Yes. Stop here in backstop mode or continue in ensemble mode
        if len(detectionA.cls) > 0 and self.backstop:
            return resultsA
        # Are there any relevant boxes found by B?
        resultsB = self.yoloB(source, stream=stream, imgsz=self.imgszB, conf=self.thresB, verbose=verbose, **kwargs)
        detectionB = resultsB[0].cpu().numpy().boxes
        # Yes. Stop here in backstop mode
        if self.backstop:
            return resultsB
        # Concat A and B in ensemble mode
        boxes = np.concatenate((detectionA.xyxy, detectionB.xyxy))
        scores = np.concatenate((detectionA.conf, detectionB.conf))
        classes = np.concatenate((detectionA.cls, detectionB.cls))
        # NMS per category
        keep = list(
            batched_nms(torch.Tensor(boxes), torch.Tensor(scores), torch.Tensor(classes), iou_threshold=0.7).numpy())
        # Keep tensor type so downstream code can safely call .cpu().numpy().
        merged = np.concatenate((boxes, np.expand_dims(scores, 1), np.expand_dims(classes, 1)), axis=1)[keep]
        resultsA[0].update(torch.as_tensor(merged, dtype=torch.float32))  # update is replace
        return resultsA

class MDRedwood:
  IMAGE_SIZE = MDRYOLO_WIDTH  # The class must have an IMAGE_WIDTH attribute

  def __init__(self, weight=None, imgsz=None, thres=None, device=None):
      self.device = device if device else "cuda" if torch.cuda.is_available() else "cpu"
      self.imgsz = imgsz
      self.thres = thres
      checkpoint = torch.load(weight, map_location=device, weights_only=False)
      self.model = checkpoint["model"].float().fuse().eval().to(self.device)
      for m in self.model.modules():
          if isinstance(m, torch.nn.Upsample):
              m.recompute_scale_factor = None

  def transform(self, np_img):
      img = letterbox(np_img, new_shape=self.imgsz, stride=64, auto=False)[0]
      img = torch.from_numpy(np.ascontiguousarray(img.transpose((2, 0, 1)))).float() / 255.0
      return img

  def __call__(
      self,
      source=None,
      stream: bool = False,
      **kwargs,
  ):
      """Alias de predict compatible con la firma de YOLO.__call__.

      Args:
          source: Imagen o ruta, igual que en YOLO.__call__.
          stream (bool): Si True, trata source como stream continuo (no usado internamente).
          **kwargs: Argumentos extra ignorados para mantener compatibilidad con la firma de YOLO.
      """
      try:
          img = cv2.imread(source) if isinstance(source, str) else source
          imagecv = self.transform(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
          preds = self.model(imagecv.unsqueeze(0).to(self.device))[0]
          preds = torch.cat(non_max_suppression(prediction=preds, conf_thres=self.thres), dim=0)
          preds[:, :4] = scale_boxes([self.IMAGE_SIZE] * 2, preds[:, :4], img.shape).round()
          results = [Results(orig_img=img, path="", names={0: "animal", 1: "person", 2: "vehicle"})]
          results[0].update(preds)
          return results
      except FileNotFoundError:
          raise FileNotFoundError
      except Exception as err:
          print(err)
          raise err


class DeepFauneDetectionPredictor(AIPredictor):
    """
    DeepFaune object detection v1.4

    This class is implementing Detector class from official DF repository
    https://plmlab.math.cnrs.fr/deepfaune/software/-/blob/master/detectTools.py?#L57-129
    """

    MODEL_FILE_EXTENSION = ".pt"
    CONFIDENCE_THRESHOLD: float = 0.6
    IOU_THRESHOLD: float = 0.7
    AGNOSTIC_NMS: bool = True
    AVAILABLE_DETECTOR_VARIANTS = tuple(DEEPFAUNE_DETECTION_VARIANTS.values())

    def _normalize_detector_variant(self, name: str) -> str:
        normalized = str(name).replace("_", "").replace("-", "").upper()
        return DEEPFAUNE_DETECTION_VARIANTS.get(normalized, name)

    def _calculate_md5(self, file_path: Path) -> str:
        md5 = hashlib.md5()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                md5.update(chunk)
        return md5.hexdigest()

    def load_models(self, weights_path: Path, name: str):
        """Ensure DeepFaune model files exist and are valid in the weights directory.

        The method resolves the parent directory of ``weights_path`` and makes
        sure the required DeepFaune model files are present there. For each
        known file, it validates the local copy against the expected MD5 hash.
        If the file is missing or the checksum does not match, the file is
        downloaded again from the official DeepFaune URL.

        Args:
            weights_path (Path): Path to the main weights file. Its parent
                directory is used as the target directory for the auxiliary
                model files.
            name (str): Detector name requested by the caller. It is accepted
                for API compatibility, although it is not currently used to
                filter which files are downloaded.

        Returns:
            dict[str, Path]: Mapping with the resolved base directory and the
            main auxiliary detector weights used by this predictor. The mapping
            contains the keys ``base_dir``, ``sorrel`` and ``redwood``.

        Raises:
            ValueError: If a downloaded file does not match its expected MD5
                checksum.
            Exception: Propagates download, filesystem, or checksum calculation
                errors when a required file cannot be prepared correctly.
        """
        base_dir = weights_path.resolve().parent
        base_dir.mkdir(parents=True, exist_ok=True)

        model_md5 = {
            "deepfaune-vit_large_patch14_dinov2.lvd142m.v4.pt" : "44db99f4e049de4dbcf3649593eb5985",
            "deepfaune-vit_large_patch14_dinov2.lvd142m.v4-bird_head.pt" : "e964a91ae3b99ac6857dd4d0b5a29131",
            "md_v1000.0.0-sorrel.pt" : "5b4acbf7bb67b676f08c117d33a38aa5",
            "md_v1000.0.0-redwood.pt" : "74474b3aec9cf1a990da38b37ddf9197",
        }

        model_urls = {
            "md_v1000.0.0-sorrel.pt": "https://pbil.univ-lyon1.fr/software/download/deepfaune/v1.4/md_v1000.0.0-sorrel.pt",
            "md_v1000.0.0-redwood.pt": "https://pbil.univ-lyon1.fr/software/download/deepfaune/v1.4/md_v1000.0.0-redwood.pt",
            "deepfaune-vit_large_patch14_dinov2.lvd142m.v4.pt": "https://pbil.univ-lyon1.fr/software/download/deepfaune/v1.4/deepfaune-vit_large_patch14_dinov2.lvd142m.v4.pt",
            "deepfaune-vit_large_patch14_dinov2.lvd142m.v4-bird_head.pt": "https://pbil.univ-lyon1.fr/software/download/deepfaune/v1.4/deepfaune-vit_large_patch14_dinov2.lvd142m.v4-bird_head.pt",
        }

        for filename, url in model_urls.items():
            dst = base_dir / filename
            expected_md5 = model_md5[filename]
            needs_download = not dst.exists()

            if dst.exists():
                try:
                    current_md5 = self._calculate_md5(dst)
                    if current_md5 != expected_md5:
                        logger.warning(
                            f"[DeepFaune] Corrupted model detected for {filename}: md5 {current_md5} != {expected_md5}. Redownloading."
                        )
                        dst.unlink()
                        needs_download = True
                except Exception as err:
                    logger.warning(f"[DeepFaune] Could not validate md5 for {filename}: {err}. Redownloading.")
                    if dst.exists():
                        dst.unlink()
                    needs_download = True

            if needs_download:
                logger.info(f"[DeepFaune] Downloading model {filename} to {dst}")
                try:
                    urlretrieve(url, dst)
                    downloaded_md5 = self._calculate_md5(dst)
                    if downloaded_md5 != expected_md5:
                        if dst.exists():
                            dst.unlink()
                        raise ValueError(
                            f"[DeepFaune] Invalid md5 for downloaded file {filename}: {downloaded_md5} != {expected_md5}"
                        )
                except Exception as err:
                    logger.error(f"[DeepFaune] Failed downloading {filename} from {url}: {err}")
                    raise

        return {
            "base_dir": base_dir,
            "sorrel": base_dir / "md_v1000.0.0-sorrel.pt",
            "redwood": base_dir / "md_v1000.0.0-redwood.pt",
        }

    def __init__(self, weights_path: Path, image_size: int, device: str = "auto", name=DFYOLO_NAME):
        self.device = get_device_torch(device)
        model_paths = self.load_models(weights_path=weights_path, name=name)

        name = self._normalize_detector_variant(name)

        logger.info(f"Using {name} for detection")

        if name not in self.AVAILABLE_DETECTOR_VARIANTS:
            requested_name = name
            name = DFYOLO_NAME
            logger.warning(
                f"Detector model {requested_name} not found. Using {DFYOLO_NAME} instead. "
                f"Available variants: {', '.join(self.AVAILABLE_DETECTOR_VARIANTS)}"
            )
        if name == DFYOLO_NAME:
            self.model = YOLOEnsemble(weights_path, imgszA=DFYOLO_WIDTH, thresA=DFYOLO_THRES).to(device)
            #self.model = YOLOEnsemble(DFYOLO_WEIGHTS, imgszA=DFYOLO_WIDTH, thresA=DFYOLO_THRES).to(device)
        if name == MDSYOLO_NAME:
            self.model = YOLOEnsemble(model_paths["sorrel"], imgszA=MDSYOLO_WIDTH, thresA=MDSYOLO_THRES).to(device)
        if name == DFYOLO_NAME + "bs" + MDSYOLO_NAME:  # backstop method
            self.model = YOLOEnsemble(weights_path, model_paths["sorrel"], imgszA=DFYOLO_WIDTH, imgszB=MDSYOLO_WIDTH,
                                     thresA=DFYOLO_THRES, thresB=MDSYOLO_THRES, backstop=True).to(device)
        if name == DFYOLO_NAME + MDSYOLO_NAME:  # ensemble method
            self.model = YOLOEnsemble(weights_path, model_paths["sorrel"], imgszA=DFYOLO_WIDTH, imgszB=MDSYOLO_WIDTH,
                                     thresA=DFYOLO_THRES, thresB=MDSYOLO_THRES, backstop=False).to(device)
        if name == MDRYOLO_NAME:
            self.model = MDRedwood(model_paths["redwood"], MDRYOLO_WIDTH, MDRYOLO_THRES, device=device)

        self.image_size = image_size

    def predict(self, image_matrix: NDArray) -> SingleFrameDetections:
        """
        YOLO-based DeepFaune object detection model predict objects classes
        """

        all_boxes = []
        all_scores = []
        all_classes = []

        for result in self.model(
            image_matrix,
            imgsz=self.image_size,
            conf=self.CONFIDENCE_THRESHOLD,
            iou=self.IOU_THRESHOLD,
            agnostic_nms=self.AGNOSTIC_NMS,
            verbose=False,
        ):
            boxes_data = result.boxes.data
            predictions = boxes_data if isinstance(boxes_data, np.ndarray) else boxes_data.cpu().numpy()
            boxes = predictions[:, :4].copy()

            boxes[:, 0] = predictions[:, 1] / image_matrix.shape[0]
            boxes[:, 1] = predictions[:, 0] / image_matrix.shape[1]
            boxes[:, 2] = predictions[:, 3] / image_matrix.shape[0]
            boxes[:, 3] = predictions[:, 2] / image_matrix.shape[1]

            all_boxes.extend(boxes.tolist())
            all_scores.extend(predictions[:, 4].tolist())
            all_classes.extend(predictions[:, 5].tolist())

        return SingleFrameDetections.from_trapper_detections(
            {"bboxes": all_boxes, "scores": all_scores, "classes": all_classes}
        )


class DeepFauneBackboneModel(nn.Module):
    """
    DeepFaune backbone model

    This class is implementing Model class from official DF repository
    https://plmlab.math.cnrs.fr/deepfaune/software/-/blob/master/classifTools.py#L77-137
    """

    BACKBONE = "vit_large_patch14_dinov2.lvd142m"

    def __init__(self, num_classes: int, device: torch.device, image_size: int):
        """
        Constructor of classifier model
        """
        super().__init__()

        # Number of unique animal species classes
        # In DF the value is represented by "txt_animalclasses" dict
        self.num_classes = num_classes

        self.base_model = timm.create_model(
            self.BACKBONE,
            pretrained=False,
            num_classes=self.num_classes,
            dynamic_img_size=False,
        )
        self.backbone = self.BACKBONE

        self.device = device
        self.image_size = image_size

    def forward(self, input):
        x = self.base_model(input)
        return x

    def predict(self, data, with_softmax=True):
        """
        Predict on test DataLoader
        :param test_loader: test dataloader: torch.utils.data.DataLoader
        :return: numpy array of predictions without soft max
        """

        total_output = []

        with torch.no_grad():
            x = data.to(self.device)

            if with_softmax:
                output = self.forward(x).softmax(dim=1)
            else:
                output = self.forward(x)

            total_output += output.tolist()

        return np.array(total_output)

    def load_weights(self, path):
        """
        :param path: path of .pt save of model
        """
        try:
            params = torch.load(path, map_location=self.device)

            args = params["args"]
            num_classes = args.get("num_classes", 0)

            if self.num_classes != num_classes:
                raise Exception(
                    f"[DeepFaune] You load a model ({num_classes})"
                    f" that does not have the same number of class ({self.num_classes})"
                )
            self.backbone = args["backbone"]
            self.load_state_dict(params["state_dict"])

            self.base_model.set_input_size(
                (self.image_size, self.image_size),
            )

            self.base_model.eval()
            self.base_model.to(self.device)
        except Exception as e:
            print(f"[DeepFaune] Can't load checkpoint model because: {str(e)}")
            raise e


class DeepFauneClassificationPredictor(AIPredictor):
    """
    DeepFaune species classifier v1.2, v1.3 and v1.4

    This class is implementing Classifier class from official DF repository
    https://plmlab.math.cnrs.fr/deepfaune/software/-/blob/master/classifTools.py#L55-74
    """

    def __init__(
        self,
        weights_path: Path,
        num_classes: int,
        crop_size: int,
        device: str = "auto",
        target_classes: Optional[List[int]] = None,
    ):
        """Constructor of classifier predictor.

        Args:
            weights_path (str): Path of .pt save of model.
            num_classes (int): Number of unique animal species classes.
            crop_size (int): Size of the square crop to be fed to the model.
            device (str): Device to run the model on (e.g., "cpu", "cuda:0", "auto").
            target_classes (list[int], optional): List of class indices to consider. If None or empty, all classes will
            be considered.
        """

        self.device = get_device_torch(device)
        self.model = DeepFauneBackboneModel(
            num_classes=num_classes, device=self.device, image_size=crop_size
        )
        self.model.load_weights(weights_path)

        if target_classes is None or len(target_classes) == 0:
            self.target_classes = list(range(0,num_classes))
        else:
            logger.warning(
                "[DeepFaune] Classifier expect to work with all classes, "
                "but you set target_classes. This parameter will be ignored."
            )
            is_valid = len(target_classes) > 0 and min(target_classes) >= 0 and max(target_classes) < num_classes

            if not is_valid:
                logger.warning(
                    "[DeepFaune] target_classes is not valid. It should be a list of integers between 0 and num_classes-1."
                )
            self.target_classes = target_classes

        # model_input_dim = self.model.base_model.patch_embed.img_size[0]
        model_input_dim = crop_size

        self.transforms = transforms.Compose(
            [
                transforms.Resize(
                    size=(model_input_dim, model_input_dim),
                    interpolation=InterpolationMode.BICUBIC,
                    max_size=None,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=tensor([0.4850, 0.4560, 0.4060]),
                    std=tensor([0.2290, 0.2240, 0.2250]),
                ),
            ]
        )

    def predict_on_batch(self, batch_tensor, with_softmax=True):
        return self.model.predict(batch_tensor, with_softmax)

    def preprocess_image(self, cropped_image: Image) -> torch.Tensor:
        preprocess_image = self.transforms(cropped_image)

        return preprocess_image.unsqueeze(dim=0)  # type: ignore

    def predict_with_existing_objects(
        self,
        image_matrix: NDArray,
        detected_objects: Optional[list[tuple[float, float, float, float]]] = None,
    ) -> SingleFrameDetections:
        """
        DeepFaune species model predict animal class for each individual crop
        """

        detections: List[Detection] = []

        if detected_objects is None:
            logger.warning("[DeepFaune] Classifier expect to work with bboxes")
            return SingleFrameDetections(detections=detections)

        for trapper_bbox in detected_objects:
            # Empty bboxes is possible when human or vehicle was detected
            # by detection step or the image is empty
            if trapper_bbox:
                # Convert Trapper bbox to YOLO bbox format
                yolo_bbox = trapper2yolo_bbox(trapper_bbox)

                # Convert YOLO bbox format to pixels
                pixels_bbox = yolo2pixels_bbox(image_matrix, yolo_bbox)

                # Convert pixels to Trapper bbox
                w0 = float(pixels_bbox[1] / image_matrix.shape[0])
                w1 = float(pixels_bbox[0] / image_matrix.shape[1])
                w2 = float(pixels_bbox[3] / image_matrix.shape[0])
                w4 = float(pixels_bbox[2] / image_matrix.shape[1])
                new_trapper_bbox = (w0, w1, w2, w4)

                # Crop image as square based on pixels
                cropped_image = crop_square_cv_to_pil(image_matrix, pixels_bbox)

                batch_tensor = self.preprocess_image(cropped_image)
                scores = self.predict_on_batch(batch_tensor)
                filtered_scores =  0 * scores[0, :]
                filtered_scores[self.target_classes] = scores[0, self.target_classes]

                # Normalize scores to sum to 1
                total = filtered_scores.sum()
                if total > 0:
                    scores[0] = filtered_scores / total
                else:
                    logger.warning("[DeepFaune] All scores are zero for this crop, can't normalize.")

                species_max_confidence = int(np.argmax(scores[0, :]))

                bbox = Bbox.from_xyxy(new_trapper_bbox)
                score = float(scores[0][species_max_confidence])
                all_classes = []
                for class_id, confidence in enumerate(scores[0]):
                    all_classes.append(
                        ClassConfidence(class_id=class_id, confidence=confidence)
                    )

                detections.append(
                    Detection(
                        bbox=bbox,
                        score=score,
                        class_id=species_max_confidence,
                        all_classes=all_classes,
                    )
                )

        return SingleFrameDetections(detections=detections)

    def requires_existing_detections(self) -> bool:
        """
        Check if the predictor requires existing detections
        """
        return True

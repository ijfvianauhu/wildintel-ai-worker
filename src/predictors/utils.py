import math
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import cv2
from PIL import Image

from numpy.typing import NDArray
import torch
import torchvision

import supervision as sv

import logging

Bbox = Tuple[float, float, float, float]


LOGGER = logging.getLogger(__name__)


def truncate_float_array(xs, precision=3):
    """
    Vectorized version of truncate_float(...)

    Args:
    x         (list of float) List of floats to truncate
    precision (int)           The number of significant digits to preserve, should be
                              greater or equal 1
    """

    return [truncate_float(x, precision=precision) for x in xs]


def truncate_float(x, precision=3):
    """
    Function for truncating a float scalar to the defined precision.
    For example: truncate_float(0.0003214884) --> 0.000321
    This function is primarily used to achieve a certain float representation
    before exporting to JSON

    Args:
    x         (float) Scalar to truncate
    precision (int)   The number of significant digits to preserve, should be
                      greater or equal 1
    """

    assert precision > 0

    if np.isclose(x, 0):
        return 0
    else:
        # Determine the factor, which shifts the decimal point of x
        # just behind the last significant digit
        factor = math.pow(10, precision - 1 - math.floor(math.log10(abs(x))))
        # Shift decimal point by multiplicatipon with factor, flooring, and
        # division by factor
        return math.floor(x * factor) / factor


def clip_coords(boxes, shape):
    # Clip bounding xyxy bounding boxes to image shape (height, width)
    if isinstance(boxes, torch.Tensor):  # faster individually
        boxes[:, 0].clamp_(0, shape[1])  # x1
        boxes[:, 1].clamp_(0, shape[0])  # y1
        boxes[:, 2].clamp_(0, shape[1])  # x2
        boxes[:, 3].clamp_(0, shape[0])  # y2
    else:  # np.array (faster grouped)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])  # x1, x2
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])  # y1, y2


def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    # Rescale coords (xyxy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(
            img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1]
        )  # gain  = old / new
        pad = (
            (img1_shape[1] - img0_shape[1] * gain) / 2,
            (img1_shape[0] - img0_shape[0] * gain) / 2,
        )  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords


def letterbox(
    im,
    new_shape=(640, 640),
    color=(114, 114, 114),
    auto=True,
    scaleFill=False,
    scaleup=True,
    stride=32,
):
    # Resize and pad image while meeting stride-multiple constraints
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(
        im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )  # add border
    return im, ratio, (dw, dh)


def yolo2xyxy(x):
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 1] = x[:, 0]  # x center
    y[:, 0] = x[:, 1]  # y center
    y[:, 3] = x[:, 2]  # width
    y[:, 2] = x[:, 3]  # height

    return y


def xywh2xyxy(x):
    # Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y


def box_area(box):
    # box = xyxy(4,n)
    return (box[2] - box[0]) * (box[3] - box[1])


def box_iou(box1, box2, eps=1e-7):
    # https://github.com/pytorch/vision/blob/master/torchvision/ops/boxes.py
    """
    Return intersection-over-union (Jaccard index) of boxes.
    Both sets of boxes are expected to be in (x1, y1, x2, y2) format.
    Arguments:
        box1 (Tensor[N, 4])
        box2 (Tensor[M, 4])
    Returns:
        iou (Tensor[N, M]): the NxM matrix containing the pairwise
            IoU values for every element in boxes1 and boxes2
    """

    # inter(N,M) = (rb(N,M,2) - lt(N,M,2)).clamp(0).prod(2)
    (a1, a2), (b1, b2) = box1[:, None].chunk(2, 2), box2.chunk(2, 1)
    inter = (torch.min(a2, b2) - torch.max(a1, b1)).clamp(0).prod(2)

    # IoU = inter / (area1 + area2 - inter)
    return inter / (box_area(box1.T)[:, None] + box_area(box2.T) - inter + eps)


def non_max_suppression(
    prediction,
    conf_thres=0.25,
    iou_thres=0.45,
    classes=None,
    agnostic=False,
    multi_label=False,
    labels=(),
    max_det=300,
):
    """Non-Maximum Suppression (NMS) on inference results to reject overlapping bounding boxes

    Returns:
         list of detections, on (n,6) tensor per image [xyxy, conf, cls]
    """

    bs = prediction.shape[0]  # batch size
    nc = prediction.shape[2] - 5  # number of classes
    xc = prediction[..., 4] > conf_thres  # candidates

    # Checks
    assert 0 <= conf_thres <= 1, (
        f"Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0"
    )
    assert 0 <= iou_thres <= 1, (
        f"Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0"
    )

    # Settings
    # min_wh = 2  # (pixels) minimum box width and height
    max_wh = 7680  # (pixels) maximum box width and height
    max_nms = 30000  # maximum number of boxes into torchvision.ops.nms()
    time_limit = 0.3 + 0.03 * bs  # seconds to quit after
    redundant = True  # require redundant detections
    multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)
    merge = False  # use merge-NMS

    t = time.time()
    output = [torch.zeros((0, 6), device=prediction.device)] * bs
    for xi, x in enumerate(prediction):  # image index, image inference
        # Apply constraints
        # x[((x[..., 2:4] < min_wh) | (x[..., 2:4] > max_wh)).any(1), 4] = 0  # width-height
        x = x[xc[xi]]  # confidence

        # Cat apriori labels if autolabelling
        if labels and len(labels[xi]):
            lb = labels[xi]
            v = torch.zeros((len(lb), nc + 5), device=x.device)
            v[:, :4] = lb[:, 1:5]  # box
            v[:, 4] = 1.0  # conf
            v[range(len(lb)), lb[:, 0].long() + 5] = 1.0  # cls
            x = torch.cat((x, v), 0)

        # If none remain process next image
        if not x.shape[0]:
            continue

        # Compute conf
        x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

        # Box (center x, center y, width, height) to (x1, y1, x2, y2)
        box = xywh2xyxy(x[:, :4])

        # Detections matrix nx6 (xyxy, conf, cls)
        if multi_label:
            i, j = (x[:, 5:] > conf_thres).nonzero(as_tuple=False).T
            x = torch.cat((box[i], x[i, j + 5, None], j[:, None].float()), 1)
        else:  # best class only
            conf, j = x[:, 5:].max(1, keepdim=True)
            x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]

        # Filter by class
        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]

        # Apply finite constraint
        # if not torch.isfinite(x).all():
        #     x = x[torch.isfinite(x).all(1)]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
        elif n > max_nms:  # excess boxes
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]  # sort by confidence

        # Batched NMS
        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
        if i.shape[0] > max_det:  # limit detections
            i = i[:max_det]
        if merge and (1 < n < 3e3):  # Merge NMS (boxes merged using weighted mean)
            # update boxes as boxes(i,4) = weights(i,n) * boxes(n,4)
            iou = box_iou(boxes[i], boxes) > iou_thres  # iou matrix
            weights = iou * scores[None]  # box weights
            x[i, :4] = torch.mm(weights, x[:, :4]).float() / weights.sum(
                1, keepdim=True
            )  # merged boxes
            if redundant:
                i = i[iou.sum(1) > 1]  # require redundancy

        output[xi] = x[i]
        if (time.time() - t) > time_limit:
            LOGGER.warning(f"WARNING: NMS time limit {time_limit:.3f}s exceeded")
            break  # time limit exceeded

    return output


def trapper2yolo_bbox(
    trapper_bbox: Tuple[float, float, float, float], precision: int = 5
) -> Tuple[float, float, float, float]:
    """
    Converts a bounding box from the Trapper format (x,y,w,h) to the YOLO format (center_x, center_y, w, h).
    Args:
        trapper_bbox: bounding box in the Trapper format (x,y,w,h)
        precision: number of decimal places to round to
    Returns: bounding box in the YOLO format
    """
    assert len(trapper_bbox) == 4, "Bbox size should have only 4 coordinates."

    x, y, w, h = trapper_bbox

    center_x = round(x + w / 2, precision)
    center_y = round(y + h / 2, precision)

    w = round(w, precision)
    h = round(h, precision)

    return center_x, center_y, w, h


def yolo2pixels_bbox(
    image_matrix: NDArray, yolo_bbox: Tuple[float, float, float, float]
) -> Tuple[int, int, int, int]:
    """
    Function for transforming YOLO bbox to pixel coordinates.
    """

    h, w = image_matrix.shape[:2]

    x_center, y_center = int(float(yolo_bbox[0]) * w), int(float(yolo_bbox[1]) * h)
    box_width, box_height = int(float(yolo_bbox[2]) * w), int(float(yolo_bbox[3]) * h)

    x_min = int(x_center - (box_width / 2))
    y_min = int(y_center - (box_height / 2))

    return x_min, y_min, x_min + box_width, y_min + box_height


def crop_square_cv_to_pil(
    image_matrix: NDArray, box: Tuple[int, int, int, int]
) -> Image.Image:
    """
    Function for image cropping return a new Image.
    """

    x1, y1, x2, y2 = box
    x_size = x2 - x1
    y_size = y2 - y1

    if x_size > y_size:
        y1 = y1 - int((x_size - y_size) / 2)
        y2 = y2 + int((x_size - y_size) / 2)

    if y_size > x_size:
        x1 = x1 - int((y_size - x_size) / 2)
        x2 = x2 + int((y_size - x_size) / 2)

    height, width, _ = image_matrix.shape

    cropped_image_cv = image_matrix[
        max(0, int(y1)) : min(int(y2), height), max(0, int(x1)) : min(int(x2), width)
    ]

    # Convert to PIL BGR image
    cropped_image = Image.fromarray(cropped_image_cv[:, :, (2, 1, 0)])

    return cropped_image


def remove_zero_area_bboxes(results: dict):
    bboxes = results["bboxes"]
    scores = results["scores"]
    classes = results["classes"]
    results = {
        "bboxes": [],
        "scores": [],
        "classes": [],
    }
    for bbox, score, class_id in zip(bboxes, scores, classes):
        if bbox[2] - bbox[0] > 0 and bbox[3] - bbox[1] > 0:
            results["bboxes"].append(bbox)
            results["scores"].append(score)
            results["classes"].append(class_id)
    return results


def trapperai_results_to_supervision(results: dict) -> sv.Detections:
    bboxes = results["bboxes"]
    scores = results["scores"]
    classes = results["classes"]
    detections = sv.Detections(
        xyxy=np.asarray(bboxes).astype(np.float64).reshape(-1, 4),
        confidence=np.asarray(scores).astype(np.float64),
        class_id=np.asarray(classes).astype(int),
    )
    return detections


def download_file_from_url(url: str, dest_path: Path) -> None:
    """Download a file from a URL to a destination path."""
    import requests
    from tqdm import tqdm

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    block_size = 8192

    with (
        open(dest_path, "wb") as f,
        tqdm(
            desc=f"Downloading {dest_path.name}",
            total=total_size,
            unit="iB",
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar,
    ):
        for data in response.iter_content(block_size):
            size = f.write(data)
            pbar.update(size)


def get_device(device: str = "auto") -> str:
    """
    Get the appropriate device for AI operations.

    Args:
        device (str): Device to use. Can be "auto", "cuda", "mps", or "cpu".
                     If "auto", will try to use CUDA first, then MPS, then CPU.

    Returns:
        str: Device to use ("cuda", "mps", or "cpu")
    """
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    elif device == "cuda" and torch.cuda.is_available():
        return "cuda"
    elif device == "mps" and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def get_device_torch(device: str = "auto") -> torch.device:
    """
    Get the appropriate device for PyTorch operations.
    """
    device = get_device(device)
    if device == "cuda":
        return torch.device("cuda:0")
    elif device == "mps":
        return torch.device("mps")
    else:
        return torch.device("cpu")


def get_device_onnx(device: str = "auto") -> str:
    """
    Get the appropriate device for ONNX operations.
    """
    import onnxruntime as ort

    providers = ort.get_available_providers()

    auto_providers = [
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]

    if device == "auto":
        for provider in auto_providers:
            if provider in providers:
                return provider
        return "CPUExecutionProvider"
    elif device == "cuda" and "CUDAExecutionProvider" in providers:
        return "CUDAExecutionProvider"
    else:
        return "CPUExecutionProvider"

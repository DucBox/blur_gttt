"""Exact replicas of the production Triton pre-processing of the blur check.

    idcard-quality-cut-card            image bytes + OCR json -> card (BGR uint8), see cut_card()
    idcard-quality-blur-detection-pre  card BGR -> RGB
    *-pre-transform (TorchScript)      RGB uint8 HWC -> CHW -> Resize((H, W), bilinear, antialias) -> float / 255,
                                       see ScriptTransform (same module, so it can be re-scripted for Triton)
    idcard-quality-blur-detection-post softmax(logits)[1] > threshold -> card_too_blur

four_point_transform / rotate_image / the checks in cut_card are copied from
idcard-quality-cut-card/1/model.py; keep them identical when production changes.
"""

from typing import List

import cv2
import numpy as np
import torch
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

MIN_CARD_RESOLUTION = (200, 300)

NO_CARD = "image_has_no_idcard"
MULTIPLE_CARD = "image_has_multiple_idcards"
CARD_SMALL = "card_too_small"
WARP_FAILED = "warp_failed"


# ------------------------------------------------------------ idcard-quality-cut-card
def image_from_bytes(_bytes: bytes):
    img = np.frombuffer(_bytes, np.uint8)
    return cv2.imdecode(img, cv2.IMREAD_COLOR)


def distance(point1, point2):
    return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


def rotate_image(image, angle):
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        return image


def four_point_transform(image: np.array, coordinates: List[List[int]], warped_size: List[int] = None):
    top_left, top_right, bottom_right, bottom_left = coordinates
    rect = np.array([top_left, top_right, bottom_right, bottom_left], dtype='float32')
    if warped_size is None:
        bottom_width = round(distance(bottom_left, bottom_right))
        top_width = round(distance(top_right, top_left))
        right_height = round(distance(top_right, bottom_right))
        left_height = round(distance(top_left, bottom_left))
        warped_size = (max(top_width, bottom_width), max(left_height, right_height))
    dst = np.array([
        [0, 0],
        [warped_size[0] - 1, 0],
        [warped_size[0] - 1, warped_size[1] - 1],
        [0, warped_size[1] - 1]], dtype="float32")
    pers_trans_matrix = cv2.getPerspectiveTransform(rect, dst)
    warped_image = cv2.warpPerspective(image, pers_trans_matrix, warped_size)
    return warped_image, pers_trans_matrix


def cut_card(image_bytes: bytes, ocr: dict):
    """Returns (card_bgr or None, error, card_type), like the production model (error '' = ok)."""
    informations = ocr.get('information')
    if informations is None or len(informations) == 0:
        return None, NO_CARD, ""
    if len(informations) > 1:
        return None, MULTIPLE_CARD, ""
    information = informations[0]
    card_type = str(information.get('document', '')).lower()
    card_size = information['card_size']
    too_small = (min(card_size) < min(MIN_CARD_RESOLUTION)
                 or max(card_size) < max(MIN_CARD_RESOLUTION))
    if too_small:
        return None, CARD_SMALL, card_type

    image = image_from_bytes(image_bytes)
    try:
        card, _ = four_point_transform(image, information['card_location'], tuple(card_size))
    except cv2.error:
        return None, WARP_FAILED, card_type
    card = rotate_image(card, round(information['card_angle']))
    return card, "", card_type


# ------------------------------------------------------------ idcard-quality-blur-detection-pre
def card_to_rgb(card_bgr):
    return cv2.cvtColor(card_bgr, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------ *-pre-transform (TorchScript in Triton)
class ScriptTransform(torch.nn.Module):
    """Same module as the production pre-transform: RGB uint8 HWC tensor -> float CHW in [0, 1].
    The resize runs on the uint8 tensor, so torchvision rounds the result back to uint8 before the /255."""

    def __init__(self, height: int, width: int, interpolation: str = "bilinear", antialias: bool = True):
        super().__init__()
        self.resize = T.Resize((height, width), interpolation=InterpolationMode(interpolation),
                               antialias=antialias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.resize(image.permute(2, 0, 1)).to(torch.float32) / 255.


def pre_transform_from_cfg(input_cfg):
    return ScriptTransform(int(input_cfg["height"]), int(input_cfg["width"]),
                           input_cfg.get("interpolation", "bilinear"), bool(input_cfg.get("antialias", True)))

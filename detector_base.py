from dataclasses import dataclass, asdict
from typing import List
import numpy as np


@dataclass
class Detection:
    bbox: list[float]          # [x1, y1, x2, y2]，原图像素坐标
    label: str                 # helmet / no_helmet
    score: float
    label_cn: str = ""

    def to_dict(self):
        return asdict(self)


class BaseDetector:
    def __init__(self, name, weight, device="0", conf_th=0.25, iou_th=0.5, imgsz=640):
        self.name = name
        self.weight = str(weight)
        self.device = device
        self.conf_th = conf_th
        self.iou_th = iou_th
        self.imgsz = imgsz

    def load(self):
        raise NotImplementedError

    def detect(self, image_bgr: np.ndarray):
        """返回 (List[Detection], inference_ms)"""
        raise NotImplementedError

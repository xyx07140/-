import time
from .detector_base import BaseDetector, Detection
from ..config import CLASS_CN
from algorithms.yolo.infer import HelmetDetector


class YOLODetector(BaseDetector):
    def load(self):
        self.model = HelmetDetector(
            weights=self.weight,
            device=self.device,
            conf=self.conf_th,
            iou=self.iou_th,
            imgsz=self.imgsz,
        )
        return self

    def detect(self, image_bgr):
        t0 = time.perf_counter()
        raw = self.model.detect(image_bgr)
        ms = (time.perf_counter() - t0) * 1000
        dets = []
        for d in raw:
            label = d["label"]
            dets.append(Detection(
                bbox=[float(x) for x in d["bbox"]],
                label=label,
                score=float(d["score"]),
                label_cn=CLASS_CN.get(label, label),
            ))
        return dets, ms

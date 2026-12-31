import time
import torch
torch.backends.cudnn.enabled = False
from ultralytics import RTDETR
from .detector_base import BaseDetector, Detection
from ..config import CLASS_CN


class RTDETRDetector(BaseDetector):
    def load(self):
        torch.backends.cudnn.enabled = False
        self.model = RTDETR(self.weight)
        return self

    def detect(self, image_bgr):
        t0 = time.perf_counter()
        r = self.model.predict(
            source=image_bgr,
            imgsz=self.imgsz,
            conf=self.conf_th,
            iou=self.iou_th,
            device=self.device,
            verbose=False,
        )[0]
        ms = (time.perf_counter() - t0) * 1000

        names = self.model.names
        dets = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cls_id = int(b.cls[0])
            label = names[cls_id] if isinstance(names, dict) else names[cls_id]
            dets.append(Detection(
                bbox=[float(x1), float(y1), float(x2), float(y2)],
                label=label,
                score=float(b.conf[0]),
                label_cn=CLASS_CN.get(label, label),
            ))
        return dets, ms

import threading
from ..config import MODEL_CONFIGS
from .yolo_detector import YOLODetector
from .rtdetr_detector import RTDETRDetector


class ModelManager:
    def __init__(self):
        self._models = {}
        self._locks = {}
        self._classes = {
            "yolo": YOLODetector,
            "rtdetr": RTDETRDetector,
        }

    def get(self, name: str):
        name = name.lower()
        if name not in self._classes:
            raise ValueError(f"Unsupported model: {name}")
        if name not in self._models:
            cfg = MODEL_CONFIGS[name]
            det = self._classes[name](name=name, **cfg)
            det.load()
            self._models[name] = det
            self._locks[name] = threading.Lock()
        return self._models[name]

    def detect(self, name: str, image_bgr):
        det = self.get(name)
        with self._locks[name]:
            return det.detect(image_bgr)

    def list_models(self):
        return list(self._classes.keys())

    def loaded_models(self):
        return list(self._models.keys())


manager = ModelManager()

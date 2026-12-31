from pathlib import Path
import os
import sys
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]      # 仓库根目录
BACKEND_DIR = Path(__file__).resolve().parents[1]    # system/backend

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv(BACKEND_DIR / ".env")


def _env_path(key: str, default: Path) -> Path:
    v = os.getenv(key)
    p = Path(v) if v else default
    return p if p.is_absolute() else (REPO_ROOT / p)


DATA_DIR = REPO_ROOT / "data"
DATA_SPLIT_DIR = DATA_DIR / "splits"

YOLO_DIR = REPO_ROOT / "algorithms" / "yolo"
YOLO_WEIGHT = _env_path("YOLO_WEIGHT", YOLO_DIR / "weights" / "best.pt")
YOLO_FINAL_DIR = YOLO_DIR / "results" / "final"
YOLO_METRICS = YOLO_FINAL_DIR / "metrics_test.json"
YOLO_ANALYSIS = YOLO_FINAL_DIR / "analysis_summary.json"
YOLO_PER_IMAGE = YOLO_FINAL_DIR / "per_image_metrics.csv"
YOLO_VIS_DIR = YOLO_FINAL_DIR / "visualizations"
YOLO_FAIL_DIR = YOLO_FINAL_DIR / "failure_cases"
YOLO_PR_CURVE = YOLO_FINAL_DIR / "test_PR_curve.png"
YOLO_F1_CURVE = YOLO_FINAL_DIR / "test_F1_curve.png"

RTDETR_DIR = REPO_ROOT / "algorithms" / "rtdetr"
RTDETR_WEIGHT = _env_path("RTDETR_WEIGHT", RTDETR_DIR / "weights" / "best.pt")
RTDETR_RESULTS_DIR = RTDETR_DIR / "results"
RTDETR_VIS_DIR = RTDETR_DIR / "vis"
RTDETR_METRICS_CANDIDATES = [
    RTDETR_RESULTS_DIR / "metrics_test.json",
    RTDETR_DIR / "stats" / "metrics_test.json",
    REPO_ROOT / "evaluation" / "rtdetr_metrics.json",
]
RTDETR_EVAL_MD_CANDIDATES = [
    RTDETR_RESULTS_DIR / "eval_test.md",
    RTDETR_DIR / "docs" / "eval_test.md",
]
RTDETR_RESULTS_CSV = RTDETR_RESULTS_DIR / "results.csv"

RECORD_DB = _env_path("RECORD_DB", BACKEND_DIR / "data" / "records.db")

CLASS_NAMES = {0: "helmet", 1: "no_helmet"}
CLASS_CN = {"helmet": "已戴安全帽", "no_helmet": "未戴安全帽"}

DEFAULT_DEVICE = os.getenv("DEVICE", "0")
DEFAULT_CONF = float(os.getenv("CONF_TH", "0.25"))
DEFAULT_IOU = float(os.getenv("IOU_TH", "0.5"))
DEFAULT_IMGSZ = int(os.getenv("IMGSZ", "640"))

MODEL_CONFIGS = {
    "yolo": {
        "weight": YOLO_WEIGHT,
        "device": DEFAULT_DEVICE,
        "conf_th": DEFAULT_CONF,
        "iou_th": DEFAULT_IOU,
        "imgsz": DEFAULT_IMGSZ,
    },
    "rtdetr": {
        "weight": RTDETR_WEIGHT,
        "device": DEFAULT_DEVICE,
        "conf_th": DEFAULT_CONF,
        "iou_th": DEFAULT_IOU,
        "imgsz": DEFAULT_IMGSZ,
    },
}

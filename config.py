"""
统一配置模块 —— 所有路径和超参数集中管理。

支持环境变量覆盖（优先级高于默认值）:
  SFA_YOLO_WEIGHTS       YOLO 模型权重路径
  SFA_OUTPUT_DIR         输出目录
  SFA_IMAGE_SIZE         输入图像尺寸
  SFA_BATCH_SIZE         批大小
  SFA_HF_ENDPOINT        HuggingFace 镜像地址（国内用户可设 https://hf-mirror.com）
  SFA_ANOMALY_THRESH_FASTENER   扣件异常阈值
  SFA_ANOMALY_THRESH_SLEEPER    轨枕异常阈值
"""

import os
from pathlib import Path


# ============================================================
# 项目根目录
# ============================================================
PROJECT_ROOT = Path(os.path.dirname(os.path.abspath(__file__)))


# ============================================================
# 路径配置
# ============================================================
YOLO_WEIGHTS = os.environ.get(
    "SFA_YOLO_WEIGHTS",
    str(PROJECT_ROOT / "models" / "yolo_best.pt"),
)

OUTPUT_DIR = os.environ.get(
    "SFA_OUTPUT_DIR",
    str(PROJECT_ROOT / "output"),
)

PATCHCORE_FASTENER_MODEL = os.path.join(OUTPUT_DIR, "patchcore_fastener.pt")
PATCHCORE_SLEEPER_MODEL = os.path.join(OUTPUT_DIR, "patchcore_sleeper.pt")
THRESHOLD_JSON = os.path.join(OUTPUT_DIR, "anomaly_thresholds.json")
CALIBRATION_DIR = os.path.join(OUTPUT_DIR, "calibration")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
NORMAL_ROIS_DIR = os.path.join(OUTPUT_DIR, "normal_rois")


# ============================================================
# HuggingFace 镜像（国内用户设置环境变量即可启用）
# ============================================================
_HF_ENDPOINT = os.environ.get("SFA_HF_ENDPOINT", "")
if _HF_ENDPOINT and "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = _HF_ENDPOINT


# ============================================================
# 模型超参数
# ============================================================
IMAGE_SIZE = int(os.environ.get("SFA_IMAGE_SIZE", "256"))
CORESET_RATIO = float(os.environ.get("SFA_CORESET_RATIO", "0.1"))
MAX_TRAIN_SAMPLES = int(os.environ.get("SFA_MAX_TRAIN_SAMPLES", "5000"))
ROI_MARGIN = int(os.environ.get("SFA_ROI_MARGIN", "0"))
BATCH_SIZE = int(os.environ.get("SFA_BATCH_SIZE", "16"))
BACKBONE = os.environ.get("SFA_BACKBONE", "wide_resnet50_2")
LAYERS = ("layer2", "layer3")
NUM_NEIGHBORS = int(os.environ.get("SFA_NUM_NEIGHBORS", "9"))


# ============================================================
# 异常阈值（默认值，使用前建议通过 calibrate 模式校准）
# ============================================================
ANOMALY_THRESHOLDS = {
    "fastener": float(os.environ.get("SFA_ANOMALY_THRESH_FASTENER", "0.5")),
    "sleeper": float(os.environ.get("SFA_ANOMALY_THRESH_SLEEPER", "0.5")),
}


# ============================================================
# 从 patchcore_yolo.txt 读取训练图像列表路径
# ============================================================
def load_patchcore_yolo_config() -> str | None:
    """从 patchcore_yolo.txt 读取第一行非注释内容作为训练列表路径。"""
    config_path = PROJECT_ROOT / "patchcore_yolo.txt"
    if not config_path.exists():
        return None
    with open(config_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                return line
    return None

"""
Anomalib PatchCore 训练脚本
  - 用已训练的 YOLO 模型提取扣件(fastener)和轨枕(sleeper) 的 ROI
  - 只使用被确认为"正常/良品"的图像训练 PatchCore
  - 为每个类别分别训练一个 PatchCore 模型

用法:
  python train_anomalib.py --normal-list normal_images.txt
  python train_anomalib.py --normal-dir /path/to/normal_fasteners/
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anomalib_core import AnomalibPatchCore, resize_with_padding


# ============================================================
# 1. ROI 提取器 —— 用 YOLO 从图像中裁剪目标区域（与旧版完全一致）
# ============================================================
class YOLORoiExtractor:
    """用训练好的 YOLO 模型提取目标 ROI。"""

    def __init__(
        self,
        yolo_weights: str,
        conf_threshold: float = 0.5,
        device: str = "cuda",
    ):
        from ultralytics import YOLO
        self.yolo = YOLO(yolo_weights)
        self.conf_threshold = conf_threshold
        self.device = device
        self.names = self.yolo.model.names

    def extract_rois(self, image_path: str, margin: int = 2) -> dict:
        """从一张图像中提取所有 ROI。"""
        img = cv2.imread(image_path)
        if img is None:
            print(f"[警告] 无法读取图像: {image_path}")
            return {"fastener": [], "sleeper": []}

        h, w = img.shape[:2]
        results = self.yolo(image_path, conf=self.conf_threshold, verbose=False)

        rois = {"fastener": [], "sleeper": []}

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls)
                cls_name = self.names.get(cls_id, f"class_{cls_id}")

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(w, x2 + margin)
                y2 = min(h, y2 + margin)

                roi = img[y1:y2, x1:x2]
                if roi.size == 0:
                    continue

                rois[cls_name].append(roi)

        return rois

    def batch_extract(
        self, image_list: list, output_dir: str,
        margin: int = 2, max_per_class: int = None,
    ):
        """批量提取 ROI 并保存到目录。"""
        output_dir = Path(output_dir)
        for cls_name in self.names.values():
            (output_dir / cls_name).mkdir(parents=True, exist_ok=True)

        counters = {name: 0 for name in self.names.values()}

        for img_path in tqdm(image_list, desc="提取 ROI"):
            rois = self.extract_rois(str(img_path), margin=margin)

            for cls_name, roi_list in rois.items():
                for roi in roi_list:
                    if max_per_class and counters[cls_name] >= max_per_class:
                        break
                    save_path = output_dir / cls_name / f"{counters[cls_name]:08d}.jpg"
                    cv2.imwrite(str(save_path), roi)
                    counters[cls_name] += 1

        for cls_name, count in counters.items():
            print(f"  [{cls_name}] 提取了 {count} 个 ROI")

        return counters


# ============================================================
# 2. ROI 数据集类（与旧版完全一致）
# ============================================================
class ROIDataset(Dataset):
    """加载 ROI 图像用于 PatchCore 训练"""

    def __init__(self, image_dir: str, image_size: int = 256):
        self.image_dir = Path(image_dir)
        self.image_size = image_size

        self.images = []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
            self.images.extend(sorted(self.image_dir.glob(ext)))

        if len(self.images) == 0:
            raise FileNotFoundError(f"在 {image_dir} 中没有找到图像文件")

        print(f"[数据集] 从 {image_dir} 加载了 {len(self.images)} 张图像")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            return torch.zeros(3, self.image_size, self.image_size)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = resize_with_padding(img, target_size=self.image_size)
        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return img


# ============================================================
# 3. 完整训练流程
# ============================================================
def train_patchcore_for_class(
    normal_roi_dir: str,
    output_path: str,
    class_name: str = "unknown",
    image_size: int = 256,
    batch_size: int = 32,
    coreset_ratio: float = 0.1,
    max_samples: int = 500,
    device: str = "cuda",
):
    """
    为一个类别的正常 ROI 训练 PatchCore 模型。

    Args:
        normal_roi_dir: 存放正常 ROI 的目录
        output_path: 模型保存路径
        class_name: 类别名称
        image_size: 输入图像尺寸
        batch_size: batch 大小
        coreset_ratio: coreset 保留比例
        max_samples: 最多使用的图像数
        device: 计算设备
    """
    print(f"\n{'='*60}")
    print(f"训练 PatchCore [{class_name}]")
    print(f"样本目录: {normal_roi_dir}")
    print(f"输出路径: {output_path}")
    print(f"{'='*60}")

    # 创建数据集和 DataLoader
    dataset = ROIDataset(normal_roi_dir, image_size=image_size)
    total = len(dataset)
    if max_samples and total > max_samples:
        indices = torch.randperm(total)[:max_samples].tolist()
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"[信息] 随机选取 {max_samples}/{total} 张图像用于训练")
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # 初始化 AnomalibPatchCore
    model = AnomalibPatchCore(
        backbone="wide_resnet50_2",
        layers=("layer2", "layer3"),
        coreset_ratio=coreset_ratio,
        device=device,
        image_size=image_size,
    )

    # 训练
    model.fit(dataloader, output_path=output_path, verbose=True)

    return model


def train_from_yolo_extraction(
    normal_image_list: str,
    yolo_weights: str,
    output_dir: str,
    image_size: int = 256,
    coreset_ratio: float = 0.1,
    roi_margin: int = 2,
    device: str = "cuda",
    class_filter: str = None,
):
    """
    完整训练流程：
      1. 用 YOLO 从正常图像中提取 ROI
      2. 为每个类别训练 PatchCore

    Args:
        normal_image_list: 包含正常（无缺陷）图像路径的 txt 文件
        yolo_weights: YOLO 模型权重路径
        output_dir: 输出根目录
        class_filter: 只训练指定类别，None 表示全部训练
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 读取正常图像列表（处理 UTF-8 BOM）
    with open(normal_image_list, "r", encoding="utf-8-sig") as f:
        image_paths = [line.strip() for line in f if line.strip()]

    print(f"[信息] 正常图像总数: {len(image_paths)}")

    # 1. 提取 ROI
    print("\n[步骤 1/2] 用 YOLO 提取 ROI...")
    roi_dir = output_dir / "normal_rois"
    extractor = YOLORoiExtractor(yolo_weights, device=device)
    extractor.batch_extract(image_paths, str(roi_dir), margin=roi_margin)

    # 2. 为每个类别训练 PatchCore
    print("\n[步骤 2/2] 训练 PatchCore...")
    models = {}
    for cls_name in extractor.names.values():
        if class_filter and cls_name != class_filter:
            continue
        cls_roi_dir = roi_dir / cls_name
        if not cls_roi_dir.exists() or len(list(cls_roi_dir.glob("*.jpg"))) == 0:
            print(f"[跳过] {cls_name} 没有 ROI 样本")
            continue

        model_path = output_dir / f"patchcore_{cls_name}.pt"
        model = train_patchcore_for_class(
            normal_roi_dir=str(cls_roi_dir),
            output_path=str(model_path),
            class_name=cls_name,
            image_size=image_size,
            coreset_ratio=coreset_ratio,
            device=device,
        )
        models[cls_name] = model

    print(f"\n训练完成！共训练了 {len(models)} 个 PatchCore 模型")
    for cls_name, model in models.items():
        print(f"  {cls_name}: {output_dir / f'patchcore_{cls_name}.pt'}")

    return models


# ============================================================
# 4. 命令行入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Anomalib PatchCore 训练 —— 为扣件/轨枕缺陷检测训练无监督异常检测模型"
    )
    parser.add_argument("--normal-list", type=str, default=None,
                        help="正常图像的 txt 列表（每行一个路径），将用 YOLO 自动提取 ROI 后训练")
    parser.add_argument("--normal-dir", type=str, default=None,
                        help="直接指定正常 ROI 目录（跳过 YOLO 提取步骤）")
    parser.add_argument("--class-name", type=str, default="fastener",
                        help="类别名称 (默认: fastener)")
    parser.add_argument("--yolo-weights", type=str,
                        default=config.YOLO_WEIGHTS,
                        help="YOLO 模型权重路径")
    parser.add_argument("--output-dir", type=str,
                        default=config.OUTPUT_DIR,
                        help="输出目录")
    parser.add_argument("--image-size", type=int, default=256,
                        help="PatchCore 输入图像尺寸")
    parser.add_argument("--coreset-ratio", type=float, default=0.1,
                        help="Coreset 降采样比例")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch 大小")
    parser.add_argument("--device", type=str, default="cuda",
                        help="计算设备 (cuda/cpu)")

    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    if args.normal_dir:
        train_patchcore_for_class(
            normal_roi_dir=args.normal_dir,
            output_path=os.path.join(args.output_dir, f"patchcore_{args.class_name}.pt"),
            class_name=args.class_name,
            image_size=args.image_size,
            batch_size=args.batch_size,
            coreset_ratio=args.coreset_ratio,
            device=device,
        )
    elif args.normal_list:
        train_from_yolo_extraction(
            normal_image_list=args.normal_list,
            yolo_weights=args.yolo_weights,
            output_dir=args.output_dir,
            image_size=args.image_size,
            coreset_ratio=args.coreset_ratio,
            device=device,
        )
    else:
        print("请指定 --normal-list 或 --normal-dir")
        print("\n示例:")
        print("  # 方式1: 用正常图像列表，自动提取ROI后训练")
        print("  python train_anomalib.py --normal-list normal_images.txt")
        print()
        print("  # 方式2: 直接用已提取的ROI训练")
        print("  python train_anomalib.py --normal-dir /path/to/normal_fasteners/ --class-name fastener")


if __name__ == "__main__":
    main()

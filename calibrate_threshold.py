"""
异常阈值校准脚本 (Anomalib 版)
  用正常样本的异常分数分布自动确定合理阈值。

方法: 计算正常样本的异常分数均值 μ 和标准差 σ → threshold = μ + k*σ

用法:
  python calibrate_threshold.py --normal-dir /path/to/normal_rois/fastener/ --model output/patchcore_fastener.pt
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from anomalib_core import AnomalibPatchCore
from train_anomalib import ROIDataset


def calibrate_threshold(
    model_path: str,
    normal_dir: str,
    k_sigma: float = 3.0,
    image_size: int = 256,
    batch_size: int = 32,
    device: str = "cuda",
    output_dir: str = None,
):
    """
    用正常样本校准异常阈值。

    Args:
        model_path: 训练好的 Anomalib PatchCore 模型路径
        normal_dir: 正常 ROI 图像目录
        k_sigma: 阈值 = μ + k*σ
        image_size: 图像尺寸
        batch_size: batch 大小
        device: 计算设备
        output_dir: 输出目录（保存分析图）

    Returns:
        推荐的异常阈值
    """
    device = device if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    # 加载 Anomalib 模型
    model = AnomalibPatchCore.load(model_path, device=device)

    # 加载正常样本
    dataset = ROIDataset(normal_dir, image_size=image_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=0)

    # 计算所有正常样本的异常分数
    all_scores = []
    print(f"\n计算 {len(dataset)} 张正常样本的异常分数...")

    for batch in tqdm(dataloader):
        images = batch.to(device)
        for i in range(images.shape[0]):
            try:
                _, score = model.detect(images[i:i + 1], return_map=False)
                all_scores.append(score.item())
            except Exception as e:
                print(f"[错误] 推理失败: {e}")
                continue

    if len(all_scores) == 0:
        raise RuntimeError("未能计算任何异常分数，请检查模型和数据集。")

    scores = np.array(all_scores)
    mu = np.mean(scores)
    sigma = np.std(scores)
    threshold_k3 = mu + 3 * sigma
    threshold_k4 = mu + 4 * sigma
    threshold_k2 = mu + 2 * sigma
    p99 = np.percentile(scores, 99)
    p995 = np.percentile(scores, 99.5)
    p_max = np.max(scores)

    print(f"\n{'='*60}")
    print(f"正常样本异常分数分布 (n={len(scores)})")
    print(f"{'='*60}")
    print(f"  均值 μ:     {mu:.4f}")
    print(f"  标准差 σ:   {sigma:.4f}")
    print(f"  最大值:     {p_max:.4f}")
    print(f"  99分位:     {p99:.4f}")
    print(f"  99.5分位:   {p995:.4f}")
    print(f"  ─────────────────────────")
    print(f"  推荐阈值:")
    print(f"    μ + 2σ =  {threshold_k2:.4f}  (宽松)")
    print(f"    μ + 3σ =  {threshold_k3:.4f}  (标准，推荐)")
    print(f"    μ + 4σ =  {threshold_k4:.4f}  (严格)")
    print(f"    P99    =  {p99:.4f}  (百分位)")
    print(f"  ─────────────────────────")
    print(f"\n  建议 anomaly_threshold = {threshold_k3:.4f} (μ+3σ)")

    # 可视化
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        ax = axes[0]
        ax.hist(scores, bins=50, alpha=0.7, color="steelblue", edgecolor="white")
        for label, thresh, color in [
            ("μ+2σ", threshold_k2, "orange"),
            ("μ+3σ", threshold_k3, "red"),
            ("μ+4σ", threshold_k4, "darkred"),
        ]:
            ax.axvline(thresh, color=color, linestyle="--", linewidth=2, label=f"{label}={thresh:.4f}")
        ax.set_xlabel("Anomaly Score")
        ax.set_ylabel("Count")
        ax.set_title("Normal Samples Anomaly Score Distribution")
        ax.legend()

        axes[1].boxplot(scores, vert=True)
        axes[1].set_ylabel("Anomaly Score")
        axes[1].set_title("Box Plot of Normal Scores")
        axes[1].axhline(threshold_k3, color="red", linestyle="--", label=f"μ+3σ={threshold_k3:.4f}")
        axes[1].legend()

        plt.tight_layout()
        fig_path = output_dir / "threshold_calibration.png"
        plt.savefig(fig_path, dpi=150)
        print(f"\n[保存] 分布图: {fig_path}")

    return threshold_k3


def main():
    parser = argparse.ArgumentParser(description="校准 Anomalib PatchCore 异常阈值")
    parser.add_argument("--normal-dir", type=str, required=True,
                        help="正常 ROI 样本目录")
    parser.add_argument("--model", type=str, required=True,
                        help="训练好的 PatchCore 模型路径")
    parser.add_argument("--k-sigma", type=float, default=3.0,
                        help="σ 倍数 (默认 3)")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str,
                        default=config.CALIBRATION_DIR)

    args = parser.parse_args()

    threshold = calibrate_threshold(
        model_path=args.model,
        normal_dir=args.normal_dir,
        k_sigma=args.k_sigma,
        image_size=args.image_size,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir,
    )

    print(f"\n>>> 建议将 --anomaly-threshold 设为 {threshold:.4f}")


if __name__ == "__main__":
    main()

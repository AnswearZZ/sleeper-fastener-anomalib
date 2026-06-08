"""
Anomalib PatchCore 异常热力图可视化工具
  将 PatchCore 输出的 anomaly_map 渲染为彩色热力图并叠加到原图上

用法:
  python heatmap_visualizer.py                           # 交互模式
  python heatmap_visualizer.py -i /path/to/test.jpg            # 单张图推理 + 热力图
  python heatmap_visualizer.py -d /path/to/images/             # 目录批量推理 + HTML 报告
  python heatmap_visualizer.py -i /path/to/test.jpg --side-by-side  # 三列对比模式
  python heatmap_visualizer.py --from-json results/detection_report.json
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Tuple
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from inference_pipeline import YOLOPatchCoreDetector, visualize_result


# ============================================================
# 配置（沿用 config.py 中的路径）
# ============================================================
PROJECT_ROOT = config.PROJECT_ROOT
OUTPUT_ROOT = Path(config.OUTPUT_DIR) / "heatmaps"
THRESHOLD_JSON = Path(config.THRESHOLD_JSON)

COLORMAP_NAMES = {
    "jet": cv2.COLORMAP_JET,
    "inferno": cv2.COLORMAP_INFERNO,
    "hot": cv2.COLORMAP_HOT,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "plasma": cv2.COLORMAP_PLASMA,
    "turbo": cv2.COLORMAP_TURBO,
}

DEFAULT_CONFIG = {
    "yolo_weights": config.YOLO_WEIGHTS,
    "patchcore_fastener": config.PATCHCORE_FASTENER_MODEL,
    "patchcore_sleeper": config.PATCHCORE_SLEEPER_MODEL,
    "image_size": config.IMAGE_SIZE,
    "conf": 0.25,
    "edge_margin": 5,
    "skip_edge_detections": False,
    "colormap": "jet",
    "heatmap_alpha": 0.45,
    "composite_alpha": 0.40,
    "anomaly_thresholds": dict(config.ANOMALY_THRESHOLDS),
}


def load_thresholds():
    """加载校准过的阈值"""
    if THRESHOLD_JSON.exists():
        with open(THRESHOLD_JSON, "r", encoding="utf-8") as f:
            calibrated = json.load(f)
        DEFAULT_CONFIG["anomaly_thresholds"].update(calibrated)
        return DEFAULT_CONFIG["anomaly_thresholds"]
    return DEFAULT_CONFIG["anomaly_thresholds"]


# ============================================================
# 热力图工具函数
# ============================================================
def anomaly_map_to_heatmap(
    anomaly_map: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    将 anomaly_map (H, W) 归一化并映射为 BGR 彩色热力图。
    返回 None 如果输入无效。
    """
    if anomaly_map is None or anomaly_map.size == 0:
        return None

    amap = anomaly_map.copy()

    # 去掉多余维度（batch / channel）
    while amap.ndim > 2:
        if amap.shape[0] == 1:
            amap = amap.squeeze(0)
        else:
            amap = amap[0]

    vmin, vmax = amap.min(), amap.max()
    if vmax - vmin > 1e-8:
        amap = (amap - vmin) / (vmax - vmin) * 255.0
    else:
        amap = np.zeros_like(amap)

    amap_u8 = amap.astype(np.uint8)
    return cv2.applyColorMap(amap_u8, colormap)


def overlay_heatmap_on_roi(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    bbox: Tuple[int, int, int, int],
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """将 anomaly_map 缩放到 bbox 大小，以 alpha 透明度叠加到原图 ROI 区域。"""
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return image

    heatmap = anomaly_map_to_heatmap(anomaly_map, colormap)
    if heatmap is None:
        return image

    heatmap_resized = cv2.resize(heatmap, (bw, bh), interpolation=cv2.INTER_LINEAR)
    roi_region = image[y1:y2, x1:x2]
    blended = cv2.addWeighted(roi_region, 1.0 - alpha, heatmap_resized, alpha, 0)
    image[y1:y2, x1:x2] = blended
    return image


def composite_full_heatmap(
    image: np.ndarray,
    detections: list,
    alpha: float = 0.40,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    将所有 ROI 的热力图融合到一张全图上。
    ROI 区域叠加半透明热力图，非 ROI 区域略微变暗以突出异常区域。
    """
    h, w = image.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    weight = np.zeros((h, w, 1), dtype=np.float32)

    for det in detections:
        anomaly_map = det.get("anomaly_map")
        if anomaly_map is None:
            continue

        x1, y1, x2, y2 = det["bbox"]
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue

        heatmap = anomaly_map_to_heatmap(anomaly_map, colormap)
        if heatmap is None:
            continue

        heatmap_resized = cv2.resize(
            heatmap.astype(np.float32), (bw, bh), interpolation=cv2.INTER_LINEAR
        )
        canvas[y1:y2, x1:x2] += heatmap_resized
        weight[y1:y2, x1:x2] += 1.0

    valid = weight[:, :, 0] > 0
    if valid.sum() == 0:
        return image.copy()

    canvas[valid] /= weight[valid]
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    mask_3ch = np.repeat(weight > 0, 3, axis=2)
    result = image.copy().astype(np.float32)
    result[mask_3ch] = (
        result[mask_3ch] * (1.0 - alpha) + canvas[mask_3ch] * alpha
    )
    result = np.clip(result, 0, 255).astype(np.uint8)

    # 非 ROI 区域变暗
    darken = (result.astype(np.float32) * 0.75).astype(np.uint8)
    result[~mask_3ch] = darken[~mask_3ch]

    return result


def make_side_by_side(
    original: np.ndarray,
    bbox_view: np.ndarray,
    heatmap_view: np.ndarray,
    title_height: int = 32,
    gap: int = 6,
) -> np.ndarray:
    """三列对比图 —— 原图 | 检测框 | 合成热力图"""
    h, w = original.shape[:2]
    views = [original, bbox_view, heatmap_view]
    labels = ["Original", "Detections (BBox)", "Anomaly Heatmap"]

    panels = []
    for v, label in zip(views, labels):
        if v.shape[:2] != (h, w):
            v = cv2.resize(v, (w, h))
        panel = np.zeros((h + title_height, w, 3), dtype=np.uint8)
        panel[:title_height, :] = (40, 40, 40)
        cv2.putText(panel, label, (8, title_height - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        panel[title_height:, :] = v
        panels.append(panel)

    gap_bar = np.ones((h + title_height, gap, 3), dtype=np.uint8) * 60
    result = panels[0]
    for i in range(1, len(panels)):
        result = np.hstack([result, gap_bar, panels[i]])
    return result


# ============================================================
# 热力图绘制
# ============================================================
def draw_heatmap_result(
    result: dict,
    colormap: int = cv2.COLORMAP_JET,
    heatmap_alpha: float = 0.45,
    composite_alpha: float = 0.40,
) -> dict:
    """
    根据检测结果生成全部热力图视图。

    Returns:
        {"original": ndarray, "bbox": ndarray, "heatmap_roi": ndarray,
         "composite": ndarray, "side_by_side": ndarray}
    """
    original = cv2.imread(result["image_path"])
    if original is None:
        h, w = result.get("image_size", (640, 640))
        original = np.zeros((h, w, 3), dtype=np.uint8)

    h, w = original.shape[:2]

    # ---- 1. 检测框视图（复用现有可视化） ----
    bbox_view = visualize_result(
        result, output_path=None, show_labels=True, anomaly_highlight=True,
    )

    # ---- 2. ROI 热力图视图（每个 ROI 叠加热力图 + 框线 + 标签） ----
    heatmap_roi = original.copy()
    for det in result.get("detections", []):
        anomaly_map = det.get("anomaly_map")
        if anomaly_map is None:
            # 无热力图数据的检测：画一个灰色虚线框表示
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(heatmap_roi, (x1, y1), (x2, y2), (140, 140, 140), 1)
            continue

        x1, y1, x2, y2 = det["bbox"]
        is_anomaly = det.get("is_anomaly")
        score = det.get("anomaly_score")
        cls_name = det.get("class_name", "")

        # 叠加热力图
        overlay_heatmap_on_roi(
            heatmap_roi, anomaly_map, (x1, y1, x2, y2),
            alpha=heatmap_alpha, colormap=colormap,
        )

        # 判定框颜色与标签
        if is_anomaly:
            color, thickness, tag = (0, 0, 220), 2, "ANOMALY"
        elif is_anomaly is False:
            color, thickness, tag = (0, 200, 0), 1, "OK"
        else:
            color, thickness, tag = (160, 160, 160), 1, "N/A"

        cv2.rectangle(heatmap_roi, (x1, y1), (x2, y2), color, thickness)

        label = f"[{tag}] {cls_name}"
        if score is not None:
            label += f" AS:{score:.2f}"

        font_scale = 0.40
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        label_y = y1 - th - 4 if y1 - th - 4 > 8 else y2 + th + 4
        cv2.rectangle(heatmap_roi, (x1, label_y - th - 2),
                      (x1 + tw + 6, label_y + 2), color, -1)
        cv2.putText(heatmap_roi, label, (x1 + 3, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)

    # ---- 3. 合成热力图 ----
    composite = composite_full_heatmap(
        original.copy(),
        result.get("detections", []),
        alpha=composite_alpha,
        colormap=colormap,
    )

    # ---- 4. 状态栏 ----
    summary = result.get("summary", {})
    total = summary.get("total_detections", 0)
    anomaly_n = summary.get("anomaly_count", 0)
    normal_n = summary.get("normal_count", 0)
    edge_n = summary.get("edge_cropped_count", 0)

    for view in [bbox_view, heatmap_roi, composite]:
        overlay_bar = view.copy()
        cv2.rectangle(overlay_bar, (0, 0), (w, 38), (25, 25, 25), -1)
        view[:] = cv2.addWeighted(view, 0.7, overlay_bar, 0.3, 0)[:]

        status_color = (0, 0, 255) if anomaly_n > 0 else (0, 255, 0)
        status_line = f"Total:{total}  Normal:{normal_n}  Anomaly:{anomaly_n}  Edge:{edge_n}"
        cv2.putText(view, status_line, (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

    views = {
        "original": original,
        "bbox": bbox_view,
        "heatmap_roi": heatmap_roi,
        "composite": composite,
    }
    views["side_by_side"] = make_side_by_side(original, bbox_view, composite)

    return views


# ============================================================
# HTML 报告
# ============================================================
def generate_html_report(
    all_results: list,
    output_path: str,
    colormap: int = cv2.COLORMAP_JET,
    heatmap_alpha: float = 0.45,
    composite_alpha: float = 0.40,
):
    """生成可直接用浏览器打开的 HTML 热力图报告"""
    rows_html = ""
    anomaly_count = 0
    total_count = 0
    edge_total = 0

    for r in all_results:
        if "error" in r:
            continue
        img_name = Path(r["image_path"]).stem

        # 渲染全部视图
        views = draw_heatmap_result(r, colormap=colormap,
                                     heatmap_alpha=heatmap_alpha,
                                     composite_alpha=composite_alpha)

        heatmap_path = OUTPUT_ROOT / f"{img_name}_heatmap.jpg"
        composite_path = OUTPUT_ROOT / f"{img_name}_composite.jpg"
        sidebyside_path = OUTPUT_ROOT / f"{img_name}_side_by_side.jpg"
        cv2.imwrite(str(heatmap_path), views["heatmap_roi"])
        cv2.imwrite(str(composite_path), views["composite"])
        cv2.imwrite(str(sidebyside_path), views["side_by_side"])

        s = r.get("summary", {})
        total_count += s.get("total_detections", 0)
        n_anomaly = s.get("anomaly_count", 0)
        n_edge = s.get("edge_cropped_count", 0)
        anomaly_count += n_anomaly
        edge_total += n_edge

        # 行颜色
        if n_anomaly > 0:
            row_color = "#ffebee"
            status_text = f"<span style='color:red;font-weight:bold'>⚠ {n_anomaly} 异常</span>"
        elif n_edge > 0:
            row_color = "#fff8e1"
            status_text = f"<span style='color:#e67e00'>✂ {n_edge} 边缘截断</span>"
        else:
            row_color = "#e8f5e9"
            status_text = "<span style='color:green'>✓ 全部正常</span>"

        # 每个检测的详细行
        det_rows = ""
        for d in r.get("detections", []):
            is_anom = d.get("is_anomaly")
            is_edge = d.get("is_edge_cropped", False)
            edge_info = d.get("edge_info", "")

            if is_edge and is_anom:
                det_color, det_tag = "#c0392b", f"✂边缘+异常({edge_info})"
            elif is_edge and is_anom is False:
                det_color, det_tag = "#f39c12", f"✂边缘→正常({edge_info})"
            elif is_edge and is_anom is None:
                det_color, det_tag = "#e67e00", f"✂边缘({edge_info})"
            elif is_anom:
                det_color, det_tag = "#ff5252", "异常!"
            elif is_anom is False:
                det_color, det_tag = "#4caf50", "正常"
            else:
                det_color, det_tag = "#ffc107", "N/A"

            as_val = d.get("anomaly_score")
            as_str = f"{as_val:.3f}" if as_val is not None else "N/A"
            det_rows += f"""
            <tr>
              <td style="color:{det_color};font-weight:bold">{det_tag}</td>
              <td>{d['class_name']}</td>
              <td>{d['bbox']}</td>
              <td>{d['yolo_conf']:.2f}</td>
              <td>{as_str}</td>
            </tr>"""

        rows_html += f"""
        <tr style="background:{row_color}">
          <td><b>{img_name}</b></td>
          <td>{status_text}</td>
          <td>{s.get('total_detections', 0)}</td>
          <td>{n_anomaly}</td>
          <td>
            <a href="{img_name}_side_by_side.jpg" target="_blank">
              <img src="{img_name}_side_by_side.jpg" width="180" style="border:1px solid #ccc;border-radius:4px">
            </a>
          </td>
          <td>
            <a href="{img_name}_heatmap.jpg" target="_blank">ROI热力图</a> |
            <a href="{img_name}_composite.jpg" target="_blank">合成图</a>
          </td>
        </tr>
        <tr style="background:{row_color}">
          <td colspan="6" style="padding:0 0 10px 30px">
            <table style="font-size:12px;width:95%">
              <tr style="color:#666"><th>状态</th><th>类别</th><th>位置</th><th>YOLO</th><th>异常分数</th></tr>
              {det_rows}
            </table>
          </td>
        </tr>"""

    # 总体状态
    if anomaly_count > 0:
        overall_status = "❌ 发现异常!"
        overall_color = "#c62828"
    elif edge_total > 0:
        overall_status = "✂ 含边缘截断"
        overall_color = "#e67e00"
    else:
        overall_status = "✅ 全部正常"
        overall_color = "#2e7d32"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Anomalib PatchCore 热力图检测报告</title>
<style>
  body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; margin:20px; background:#f5f5f5 }}
  .header {{ background:white; padding:20px; border-radius:8px; margin-bottom:20px; box-shadow:0 2px 4px rgba(0,0,0,0.1) }}
  .header h1 {{ margin:0; color:#333 }}
  .header .status {{ font-size:24px; margin:10px 0 }}
  .stats {{ display:flex; gap:20px; margin-top:10px; flex-wrap:wrap }}
  .stat-box {{ background:#f5f5f5; padding:12px 20px; border-radius:6px; text-align:center }}
  .stat-box .value {{ font-size:28px; font-weight:bold }}
  .stat-box .label {{ font-size:12px; color:#666 }}
  table {{ width:100%; border-collapse:collapse; background:white; border-radius:8px; overflow:hidden; box-shadow:0 2px 4px rgba(0,0,0,0.1) }}
  th {{ background:#333; color:white; padding:10px; text-align:left }}
  td {{ padding:8px 10px; border-bottom:1px solid #eee }}
  .footer {{ text-align:center; color:#999; margin-top:20px; font-size:12px }}
</style>
</head>
<body>
<div class="header">
  <h1>🔥 Anomalib PatchCore 异常热力图检测报告</h1>
  <div class="status" style="color:{overall_color}">{overall_status}</div>
  <div class="stats">
    <div class="stat-box"><div class="value">{len(all_results)}</div><div class="label">检测图像</div></div>
    <div class="stat-box"><div class="value">{total_count}</div><div class="label">总目标数</div></div>
    <div class="stat-box"><div class="value" style="color:red">{anomaly_count}</div><div class="label">异常目标</div></div>
    <div class="stat-box"><div class="value">{total_count - anomaly_count}</div><div class="label">正常目标</div></div>
    <div class="stat-box"><div class="value" style="color:#e67e00">{edge_total}</div><div class="label">边缘截断</div></div>
    <div class="stat-box"><div class="value">{anomaly_count / max(1, total_count) * 100:.1f}%</div><div class="label">异常率</div></div>
  </div>
  <div style="margin-top:10px;color:#888;font-size:12px">
    生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
    阈值: fastener={DEFAULT_CONFIG['anomaly_thresholds']['fastener']:.3f},
          sleeper={DEFAULT_CONFIG['anomaly_thresholds']['sleeper']:.3f} |
    热力图: {DEFAULT_CONFIG['colormap']}, α={DEFAULT_CONFIG['heatmap_alpha']}
  </div>
</div>

<table>
<tr><th>图像</th><th>状态</th><th>目标数</th><th>异常数</th><th>对比预览</th><th>链接</th></tr>
{rows_html}
</table>

<div class="footer">YOLO + Anomalib PatchCore 联合推理 · 热力图自动生成</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return output_path


# ============================================================
# HeatmapTester —— 仿照 VisualTester 的主类
# ============================================================
class HeatmapTester:
    """异常热力图可视化测试器。"""

    def __init__(self):
        thresholds = load_thresholds()
        print(f"📊 阈值: fastener={thresholds['fastener']:.3f}, sleeper={thresholds['sleeper']:.3f}")
        print(f"🎨 颜色映射: {DEFAULT_CONFIG['colormap']}, 透明度: {DEFAULT_CONFIG['heatmap_alpha']}")

        self.detector = YOLOPatchCoreDetector(
            yolo_weights=DEFAULT_CONFIG["yolo_weights"],
            patchcore_models={
                "fastener": DEFAULT_CONFIG["patchcore_fastener"],
                "sleeper": DEFAULT_CONFIG["patchcore_sleeper"],
            },
            conf_threshold=DEFAULT_CONFIG["conf"],
            anomaly_thresholds=thresholds,
            device="cuda" if torch.cuda.is_available() else "cpu",
            image_size=DEFAULT_CONFIG["image_size"],
            edge_margin=DEFAULT_CONFIG.get("edge_margin", 5),
            skip_edge_detections=DEFAULT_CONFIG.get("skip_edge_detections", False),
        )

        self.colormap_name = DEFAULT_CONFIG["colormap"]
        self.colormap = COLORMAP_NAMES.get(self.colormap_name, cv2.COLORMAP_JET)
        self.heatmap_alpha = DEFAULT_CONFIG["heatmap_alpha"]
        self.composite_alpha = DEFAULT_CONFIG["composite_alpha"]

    # ----------------------------------------------------------
    def test_single(self, image_path: str, show: bool = True, side_by_side: bool = False):
        """单张图推理 + 热力图可视化"""
        if not os.path.exists(image_path):
            print(f"❌ 图片不存在: {image_path}")
            return None

        print(f"\n🔥 检测: {image_path}")
        result = self.detector.detect_single(image_path)

        # 打印结果
        print(f"\n{'─'*60}")
        print(f"  检测到 {result['summary']['total_detections']} 个目标")
        print(f"{'─'*60}")
        for det in result["detections"]:
            is_anom = det.get("is_anomaly")
            is_edge = det.get("is_edge_cropped", False)
            edge_info = det.get("edge_info", "")

            if is_edge and is_anom:
                status = "⚠✂边缘+异常"
            elif is_edge and is_anom is False:
                status = "✂边缘→正常"
            elif is_edge and is_anom is None:
                status = f"✂边缘({edge_info})"
            elif is_anom:
                status = "⚠ 异常!"
            elif is_anom is False:
                status = "✓ 正常"
            else:
                status = "? 未知"

            as_str = f"{det.get('anomaly_score', 0):.3f}" if det.get('anomaly_score') is not None else "N/A"
            print(f"  {status:16s} | {det['class_name']:10s} | "
                  f"YOLO:{det['yolo_conf']:.2f} | AS:{as_str} | {det['bbox']}")

        s = result["summary"]
        print(f"\n{'─'*60}")
        print(f"  正常: {s['normal_count']}  |  异常: {s['anomaly_count']}  |  "
              f"边缘截断: {s.get('edge_cropped_count', 0)}  |  "
              f"异常率: {s['anomaly_count']/max(1,s['total_detections'])*100:.1f}%")

        # 渲染热力图
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        views = draw_heatmap_result(
            result,
            colormap=self.colormap,
            heatmap_alpha=self.heatmap_alpha,
            composite_alpha=self.composite_alpha,
        )

        stem = Path(image_path).stem
        cv2.imwrite(str(OUTPUT_ROOT / f"{stem}_bbox.jpg"), views["bbox"])
        cv2.imwrite(str(OUTPUT_ROOT / f"{stem}_heatmap.jpg"), views["heatmap_roi"])
        cv2.imwrite(str(OUTPUT_ROOT / f"{stem}_composite.jpg"), views["composite"])
        cv2.imwrite(str(OUTPUT_ROOT / f"{stem}_side_by_side.jpg"), views["side_by_side"])

        print(f"\n💾 热力图保存:")
        print(f"   检测框视图:   {OUTPUT_ROOT / f'{stem}_bbox.jpg'}")
        print(f"   ROI热力图:    {OUTPUT_ROOT / f'{stem}_heatmap.jpg'}")
        print(f"   合成热力图:   {OUTPUT_ROOT / f'{stem}_composite.jpg'}")
        print(f"   对比视图:     {OUTPUT_ROOT / f'{stem}_side_by_side.jpg'}")

        if show:
            if side_by_side:
                os.startfile(str(OUTPUT_ROOT / f"{stem}_side_by_side.jpg"))
            else:
                os.startfile(str(OUTPUT_ROOT / f"{stem}_composite.jpg"))

        return result

    # ----------------------------------------------------------
    def test_directory(self, dir_path: str, max_images: int = 200, open_html: bool = True):
        """批量推理 → 热力图 HTML 报告"""
        image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = [p for p in Path(dir_path).rglob("*")
                  if p.suffix.lower() in image_exts][:max_images]

        if not images:
            print(f"❌ 目录中没有图片: {dir_path}")
            return

        print(f"\n🔥 批量检测 {len(images)} 张图片...")
        results = self.detector.detect_batch([str(p) for p in images])

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        html_path = OUTPUT_ROOT / "report_heatmap.html"
        generate_html_report(
            results, str(html_path),
            colormap=self.colormap,
            heatmap_alpha=self.heatmap_alpha,
            composite_alpha=self.composite_alpha,
        )

        total_det = sum(r.get("summary", {}).get("total_detections", 0) for r in results if "error" not in r)
        total_anom = sum(r.get("summary", {}).get("anomaly_count", 0) for r in results if "error" not in r)
        total_edge = sum(r.get("summary", {}).get("edge_cropped_count", 0) for r in results if "error" not in r)
        n_error = sum(1 for r in results if "error" in r)

        print(f"\n{'='*60}")
        print(f"  批量检测完成!")
        print(f"{'='*60}")
        print(f"  图像数:     {len(results)}")
        print(f"  错误:       {n_error}")
        print(f"  总目标:     {total_det}")
        print(f"  异常目标:   {total_anom}  ({total_anom/max(1,total_det)*100:.1f}%)")
        print(f"  边缘截断:   {total_edge}")
        print(f"\n📄 HTML 报告: {html_path}")

        if open_html:
            os.startfile(str(html_path))

        return results


# ============================================================
# 交互模式
# ============================================================
def interactive_mode():
    """交互式菜单"""
    print("=" * 60)
    print("  🔥 YOLO + Anomalib PatchCore 异常热力图可视化")
    print("=" * 60)

    tester = HeatmapTester()

    while True:
        print(f"\n{'─'*60}")
        print("  1. 单张图片 → 热力图")
        print("  2. 整个目录 → HTML 热力图报告")
        print("  3. 三列对比模式 (原图|检测框|热力图)")
        print("  4. 修改颜色映射 / 透明度")
        print("  5. 修改异常阈值")
        print("  0. 退出")
        print(f"{'─'*60}")

        try:
            choice = input("选择 [0-5]: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "1":
            path = input("图片路径: ").strip().strip('"')
            if path and os.path.exists(path):
                tester.test_single(path, side_by_side=False)
            else:
                print(f"❌ 找不到: {path}")

        elif choice == "2":
            path = input("目录路径: ").strip().strip('"')
            if path and os.path.isdir(path):
                max_n = input("最多检测多少张? (默认200): ").strip()
                max_n = int(max_n) if max_n.isdigit() else 200
                tester.test_directory(path, max_images=max_n)
            else:
                print(f"❌ 找不到目录: {path}")

        elif choice == "3":
            path = input("图片路径: ").strip().strip('"')
            if path and os.path.exists(path):
                tester.test_single(path, side_by_side=True)
            else:
                print(f"❌ 找不到: {path}")

        elif choice == "4":
            print(f"  当前颜色映射: {tester.colormap_name}")
            print(f"  可选: jet / inferno / hot / viridis / plasma / turbo")
            cmap = input("  颜色映射 (回车保持): ").strip().lower()
            if cmap in COLORMAP_NAMES:
                tester.colormap_name = cmap
                tester.colormap = COLORMAP_NAMES[cmap]
                DEFAULT_CONFIG["colormap"] = cmap

            alpha_str = input(f"  热力图透明度 (当前={tester.heatmap_alpha}, 回车保持): ").strip()
            if alpha_str:
                try:
                    tester.heatmap_alpha = float(alpha_str)
                    DEFAULT_CONFIG["heatmap_alpha"] = float(alpha_str)
                except ValueError:
                    print("  ⚠ 无效值，保持原设置")

            print(f"  ✓ 当前: colormap={tester.colormap_name}, alpha={tester.heatmap_alpha}")

        elif choice == "5":
            for cls in ["fastener", "sleeper"]:
                cur = DEFAULT_CONFIG["anomaly_thresholds"][cls]
                try:
                    val = input(f"  {cls} 阈值 (当前={cur:.3f}): ").strip()
                    if val:
                        DEFAULT_CONFIG["anomaly_thresholds"][cls] = float(val)
                except (EOFError, KeyboardInterrupt):
                    break
            # 重建 detector 使阈值生效
            tester.detector.anomaly_thresholds = dict(DEFAULT_CONFIG["anomaly_thresholds"])
            print(f"  ✓ 阈值已更新: {DEFAULT_CONFIG['anomaly_thresholds']}")

        elif choice == "0":
            print("再见 👋")
            break
        else:
            print("❌ 无效选择")


# ============================================================
# 命令行入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Anomalib PatchCore 异常热力图可视化工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python heatmap_visualizer.py                          # 交互模式
  python heatmap_visualizer.py -i /path/to/test.jpg           # 单张图
  python heatmap_visualizer.py -i /path/to/test.jpg --side-by-side  # 三列对比
  python heatmap_visualizer.py -d /path/to/images/            # 目录批量
  python heatmap_visualizer.py -i /path/to/test.jpg --colormap inferno --alpha 0.6
        """,
    )
    parser.add_argument("-i", "--image", type=str, default=None, help="单张图片路径")
    parser.add_argument("-d", "--dir", type=str, default=None, help="图片目录路径（批量）")
    parser.add_argument("--max", type=int, default=200, help="目录模式最大图片数")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 置信度阈值")
    parser.add_argument("--colormap", type=str, default="jet",
                        choices=["jet", "inferno", "hot", "viridis", "plasma", "turbo"],
                        help="热力图颜色映射")
    parser.add_argument("--alpha", type=float, default=0.45, help="ROI 热力图透明度 (0~1)")
    parser.add_argument("--composite-alpha", type=float, default=0.40,
                        help="合成热力图透明度 (0~1)")
    parser.add_argument("--side-by-side", action="store_true",
                        help="打开三列对比图而非合成热力图")
    parser.add_argument("--no-open", action="store_true", help="不自动打开结果")

    args = parser.parse_args()

    # 更新配置
    if args.colormap != "jet":
        DEFAULT_CONFIG["colormap"] = args.colormap
    if args.alpha != 0.45:
        DEFAULT_CONFIG["heatmap_alpha"] = args.alpha
    if args.composite_alpha != 0.40:
        DEFAULT_CONFIG["composite_alpha"] = args.composite_alpha
    if args.conf != 0.25:
        DEFAULT_CONFIG["conf"] = args.conf
    if args.side_by_side:
        DEFAULT_CONFIG["side_by_side"] = True

    if args.image or args.dir:
        tester = HeatmapTester()
        tester.colormap_name = args.colormap
        tester.colormap = COLORMAP_NAMES.get(args.colormap, cv2.COLORMAP_JET)
        tester.heatmap_alpha = args.alpha
        tester.composite_alpha = args.composite_alpha

        if args.image:
            tester.test_single(args.image, show=not args.no_open,
                               side_by_side=args.side_by_side)
        elif args.dir:
            tester.test_directory(args.dir, max_images=args.max,
                                  open_html=not args.no_open)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()

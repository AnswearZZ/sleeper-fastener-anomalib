"""
YOLO + Anomalib PatchCore 联合推理 Pipeline
  YOLO 定位物体 → 裁剪 ROI → Anomalib PatchCore 判断该 ROI 是否异常

用法:
  # 单张图像
  python inference_pipeline.py --image /path/to/test.jpg

  # 批量检测
  python inference_pipeline.py --image-list images.txt --output results/

  # 视频
  python inference_pipeline.py --video /path/to/test.mp4 --output results/
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Tuple
import numpy as np
import cv2
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from anomalib_core import AnomalibPatchCore, resize_with_padding


# ============================================================
# 1. 联合检测器
# ============================================================
class YOLOPatchCoreDetector:
    """
    YOLO 定位 + Anomalib PatchCore 判异常的联合检测器。

    工作流程:
      1. YOLO 检测图像中的所有目标（扣件/轨枕）
      2. 对每个检测到的 ROI 裁剪
      3. Anomalib PatchCore 对每个 ROI 计算异常分数
      4. 综合输出：位置 + 类别 + 异常分数 + 异常热力图
    """

    def __init__(
        self,
        yolo_weights: str,
        patchcore_models: dict,
        conf_threshold: float = 0.25,
        anomaly_thresholds: dict = None,
        device: str = "cuda",
        image_size: int = 256,
        edge_margin: int = 5,
        skip_edge_detections: bool = True,
    ):
        from ultralytics import YOLO

        self.device = device if torch.cuda.is_available() else "cpu"
        self.image_size = image_size
        self.edge_margin = edge_margin
        self.skip_edge_detections = skip_edge_detections

        # 加载 YOLO
        self.yolo = YOLO(yolo_weights)
        self.yolo_names = self.yolo.model.names
        self.conf_threshold = conf_threshold

        # 加载 Anomalib PatchCore 模型（每个类别一个）
        self.patchcore_models = {}
        for cls_name, model_path in patchcore_models.items():
            if model_path and os.path.exists(model_path):
                self.patchcore_models[cls_name] = AnomalibPatchCore.load(
                    model_path, device=self.device
                )
                print(f"[加载] PatchCore [{cls_name}]: {model_path}")
            else:
                print(f"[警告] PatchCore [{cls_name}] 模型不存在: {model_path}")

        # 异常阈值
        self.anomaly_thresholds = anomaly_thresholds or {
            "fastener": 15.0,
            "sleeper": 10.0,
        }

    def _is_edge_cropped(self, x1, y1, x2, y2, img_w, img_h) -> Tuple[bool, str]:
        """检查检测框是否触及图像边缘"""
        margin = self.edge_margin
        edges = []
        if x1 <= margin:
            edges.append("left")
        if y1 <= margin:
            edges.append("top")
        if x2 >= img_w - margin:
            edges.append("right")
        if y2 >= img_h - margin:
            edges.append("bottom")

        is_cropped = len(edges) > 0
        edge_info = "+".join(edges) if edges else ""
        return is_cropped, edge_info

    def _preprocess_roi(self, roi_bgr: np.ndarray) -> torch.Tensor:
        """将 ROI (BGR) 转为 PatchCore 输入 tensor"""
        if roi_bgr.size == 0:
            return None
        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        roi_resized = resize_with_padding(roi_rgb, target_size=self.image_size)
        tensor = torch.from_numpy(roi_resized).permute(2, 0, 1).float() / 255.0
        return tensor.unsqueeze(0)  # (1, 3, H, W)

    def detect_single(self, image_path: str) -> dict:
        """
        对单张图像执行联合检测。
        """
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")
        h, w = img.shape[:2]

        # YOLO 检测
        yolo_results = self.yolo(image_path, conf=self.conf_threshold, verbose=False)

        detections = []
        for r in yolo_results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls)
                cls_name = self.yolo_names.get(cls_id, f"class_{cls_id}")
                conf = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                is_edge_cropped, edge_info = self._is_edge_cropped(x1, y1, x2, y2, w, h)

                # 裁剪 ROI
                x1_c = max(0, x1)
                y1_c = max(0, y1)
                x2_c = min(w, x2)
                y2_c = min(h, y2)
                roi = img[y1_c:y2_c, x1_c:x2_c]

                # PatchCore 异常检测
                anomaly_score = None
                is_anomaly = None
                anomaly_map = None

                if is_edge_cropped and self.skip_edge_detections:
                    pass  # 跳过边缘截断的目标
                else:
                    patchcore = self.patchcore_models.get(cls_name)
                    if patchcore is not None and roi.size > 0:
                        roi_tensor = self._preprocess_roi(roi)
                        if roi_tensor is not None:
                            try:
                                anomaly_map, anomaly_score = patchcore.detect(
                                    roi_tensor, return_map=True
                                )
                                anomaly_score = anomaly_score.item()
                                # v2: 去掉边缘目标的 1.8 倍阈值乘数，异物遮挡正常检出
                                threshold = self.anomaly_thresholds.get(cls_name, 15.0)
                                is_anomaly = anomaly_score > threshold
                                if hasattr(anomaly_map, 'cpu'):
                                    anomaly_map = anomaly_map.cpu().numpy()
                            except Exception as e:
                                import traceback
                                print(f"[错误] PatchCore 推理失败: {e}")
                                traceback.print_exc()

                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "bbox": [x1, y1, x2, y2],
                    "yolo_conf": conf,
                    "anomaly_score": anomaly_score,
                    "is_anomaly": is_anomaly,
                    "is_edge_cropped": is_edge_cropped,
                    "edge_info": edge_info,
                    "anomaly_map": anomaly_map,
                })

        anomaly_count = sum(1 for d in detections if d.get("is_anomaly"))
        edge_count = sum(1 for d in detections if d.get("is_edge_cropped"))
        return {
            "image_path": image_path,
            "image_size": [h, w],
            "detections": detections,
            "summary": {
                "total_detections": len(detections),
                "anomaly_count": anomaly_count,
                "normal_count": len(detections) - anomaly_count,
                "edge_cropped_count": edge_count,
            },
        }

    def detect_batch(self, image_list: list) -> list:
        """批量检测"""
        results = []
        for img_path in tqdm(image_list, desc="联合检测"):
            try:
                r = self.detect_single(str(img_path))
                results.append(r)
            except Exception as e:
                print(f"[错误] {img_path}: {e}")
                results.append({"image_path": str(img_path), "error": str(e)})
        return results


# ============================================================
# 2. 可视化（与旧版完全一致）
# ============================================================
def visualize_result(
    result: dict,
    output_path: str = None,
    show_labels: bool = True,
    anomaly_highlight: bool = True,
) -> np.ndarray:
    """
    可视化联合检测结果。
    - 正常目标：绿色框
    - 异常目标：红色框 + 异常分数标注
    """
    img = cv2.imread(result["image_path"])
    if img is None:
        h, w = result.get("image_size", (640, 640))
        img = np.zeros((h, w, 3), dtype=np.uint8)

    for det in result.get("detections", []):
        x1, y1, x2, y2 = det["bbox"]
        is_anomaly = det.get("is_anomaly")
        cls_name = det["class_name"]
        yolo_conf = det["yolo_conf"]
        anomaly_score = det.get("anomaly_score")
        is_edge_cropped = det.get("is_edge_cropped", False)
        edge_info = det.get("edge_info", "")

        if is_edge_cropped and is_anomaly is None:
            color = (0, 140, 255)
            thickness = 2
            label = f"[EDGE] {cls_name} | YOLO:{yolo_conf:.2f} | crop:{edge_info}"
        elif is_edge_cropped and is_anomaly:
            color = (255, 0, 255)
            thickness = 3
            label = f"[EDGE+异常] {cls_name} | YOLO:{yolo_conf:.2f}"
            if anomaly_score is not None:
                label += f" | AS:{anomaly_score:.1f}"
        elif is_edge_cropped and is_anomaly is False:
            color = (0, 180, 255)
            thickness = 2
            label = f"[EDGE] {cls_name} | conf:{yolo_conf:.2f} | crop:{edge_info}"
        elif is_anomaly and anomaly_highlight:
            color = (0, 0, 255)
            thickness = 3
            label = f"[异常] {cls_name} | YOLO:{yolo_conf:.2f}"
            if anomaly_score is not None:
                label += f" | AS:{anomaly_score:.1f}"
        elif is_anomaly is False:
            color = (0, 255, 0)
            thickness = 2
            label = f"{cls_name} | conf:{yolo_conf:.2f}"
        else:
            color = (255, 0, 0)
            thickness = 2
            label = f"{cls_name} | conf:{yolo_conf:.2f} (无异常检测)"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        if show_labels:
            font_scale = 0.5
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1 - 2), color, -1)
            cv2.putText(img, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)

    # 顶部汇总栏
    summary = result.get("summary", {})
    total = summary.get("total_detections", 0)
    anomaly_n = summary.get("anomaly_count", 0)
    normal_n = summary.get("normal_count", 0)
    edge_n = summary.get("edge_cropped_count", 0)
    status_line = f"Total:{total} | Normal:{normal_n} | Anomaly:{anomaly_n} | Edge:{edge_n}"

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 36), (30, 30, 30), -1)
    img = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
    cv2.putText(img, status_line, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, img)
        print(f"[保存] 可视化结果: {output_path}")

    return img


# ============================================================
# 3. 生成检测报告（与旧版完全一致）
# ============================================================
def generate_report(results: list, output_path: str):
    """生成 JSON 格式的检测报告"""
    report = {
        "total_images": len(results),
        "images_with_anomalies": 0,
        "total_detections": 0,
        "total_anomalies": 0,
        "total_edge_cropped": 0,
        "per_class": {},
        "details": [],
    }

    for r in results:
        if "error" in r:
            continue

        summary = r.get("summary", {})
        has_anomaly = summary.get("anomaly_count", 0) > 0
        if has_anomaly:
            report["images_with_anomalies"] += 1

        report["total_detections"] += summary.get("total_detections", 0)
        report["total_anomalies"] += summary.get("anomaly_count", 0)
        report["total_edge_cropped"] += summary.get("edge_cropped_count", 0)

        for det in r.get("detections", []):
            cls_name = det["class_name"]
            if cls_name not in report["per_class"]:
                report["per_class"][cls_name] = {"total": 0, "anomalies": 0, "edge_cropped": 0}
            report["per_class"][cls_name]["total"] += 1
            if det.get("is_anomaly"):
                report["per_class"][cls_name]["anomalies"] += 1
            if det.get("is_edge_cropped"):
                report["per_class"][cls_name]["edge_cropped"] += 1

        # 序列化时排除 anomaly_map（太大了）
        clean_detections = []
        for d in r.get("detections", []):
            clean_detections.append({
                "class_name": d["class_name"],
                "bbox": d["bbox"],
                "yolo_conf": d["yolo_conf"],
                "anomaly_score": d.get("anomaly_score"),
                "is_anomaly": d.get("is_anomaly"),
                "is_edge_cropped": d.get("is_edge_cropped", False),
                "edge_info": d.get("edge_info", ""),
            })

        report["details"].append({
            "image_path": r["image_path"],
            "summary": summary,
            "detections": clean_detections,
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"检测报告: {output_path}")
    print(f"{'='*60}")
    print(f"  总图像数:      {report['total_images']}")
    print(f"  含异常图像:    {report['images_with_anomalies']}")
    print(f"  总检测目标:    {report['total_detections']}")
    print(f"  总异常目标:    {report['total_anomalies']}")
    print(f"  边缘截断:      {report['total_edge_cropped']}")
    print(f"  异常率:        {report['total_anomalies']/max(1,report['total_detections'])*100:.1f}%")
    print(f"\n  各类别统计:")
    for cls_name, stats in report["per_class"].items():
        ar = stats["anomalies"] / max(1, stats["total"]) * 100
        print(f"    {cls_name}: {stats['total']} 检测, {stats['anomalies']} 异常 ({ar:.1f}%)")


# ============================================================
# 4. 命令行入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="YOLO + Anomalib PatchCore 联合推理"
    )
    parser.add_argument("--image", type=str, default=None, help="单张图像路径")
    parser.add_argument("--image-list", type=str, default=None, help="图像列表文件")
    parser.add_argument("--video", type=str, default=None, help="视频路径")
    parser.add_argument("--output", type=str, default=config.RESULTS_DIR,
                        help="结果输出目录")
    parser.add_argument("--yolo-weights", type=str,
                        default=config.YOLO_WEIGHTS,
                        help="YOLO 模型权重")
    parser.add_argument("--patchcore-fastener", type=str,
                        default=config.PATCHCORE_FASTENER_MODEL,
                        help="扣件 PatchCore 模型")
    parser.add_argument("--patchcore-sleeper", type=str,
                        default=config.PATCHCORE_SLEEPER_MODEL,
                        help="轨枕 PatchCore 模型")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 置信度阈值")
    parser.add_argument("--anomaly-thresh-fastener", type=float,
                        default=config.ANOMALY_THRESHOLDS["fastener"],
                        help="扣件异常阈值")
    parser.add_argument("--anomaly-thresh-sleeper", type=float,
                        default=config.ANOMALY_THRESHOLDS["sleeper"],
                        help="轨枕异常阈值")
    parser.add_argument("--edge-margin", type=int, default=5)
    parser.add_argument("--no-skip-edge", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-vis", action="store_true")
    parser.add_argument("--report-only", action="store_true")

    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    detector = YOLOPatchCoreDetector(
        yolo_weights=args.yolo_weights,
        patchcore_models={
            "fastener": args.patchcore_fastener,
            "sleeper": args.patchcore_sleeper,
        },
        conf_threshold=args.conf,
        anomaly_thresholds={
            "fastener": args.anomaly_thresh_fastener,
            "sleeper": args.anomaly_thresh_sleeper,
        },
        device=device,
        edge_margin=args.edge_margin,
        skip_edge_detections=not args.no_skip_edge,
    )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.image:
        print(f"\n检测: {args.image}")
        result = detector.detect_single(args.image)

        for det in result["detections"]:
            is_anom = det.get("is_anomaly")
            is_edge = det.get("is_edge_cropped", False)
            if is_edge and is_anom is None:
                status = f"✂边缘({det.get('edge_info','?')})"
            elif is_edge and is_anom:
                status = "✂边缘+异常!"
            elif is_edge and is_anom is False:
                status = "✂边缘→正常"
            elif is_anom:
                status = "异常!"
            elif is_anom is False:
                status = "正常"
            else:
                status = "未知"
            print(f"  [{status}] {det['class_name']} @ {det['bbox']} "
                  f"YOLO:{det['yolo_conf']:.2f} AS:{det.get('anomaly_score', 'N/A')}")

        print(f"\n汇总: {result['summary']}")

        if not args.no_vis and not args.report_only:
            vis_path = output_dir / f"{Path(args.image).stem}_result.jpg"
            visualize_result(result, str(vis_path))

        if args.report_only:
            json_path = output_dir / f"{Path(args.image).stem}_report.json"
            generate_report([result], str(json_path))

    elif args.image_list:
        with open(args.image_list, "r") as f:
            image_paths = [line.strip() for line in f if line.strip()]
        print(f"\n批量检测 {len(image_paths)} 张图像...")

        results = detector.detect_batch(image_paths)

        json_path = output_dir / "detection_report.json"
        generate_report(results, str(json_path))

        if not args.no_vis:
            vis_dir = output_dir / "visualizations"
            vis_dir.mkdir(parents=True, exist_ok=True)
            for r in tqdm(results, desc="保存可视化"):
                if "error" not in r:
                    img_name = Path(r["image_path"]).stem
                    visualize_result(r, str(vis_dir / f"{img_name}_result.jpg"))

    elif args.video:
        print(f"\n视频检测: {args.video}")
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        video_output = str(output_dir / f"{Path(args.video).stem}_result.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(video_output, fourcc, fps, (width, height))

        all_results = []
        pbar = tqdm(total=total_frames, desc="处理帧")

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            temp_path = str(output_dir / f"_temp_{frame_idx}.jpg")
            cv2.imwrite(temp_path, frame)

            try:
                result = detector.detect_single(temp_path)
                all_results.append(result)
                vis_frame = visualize_result(result)
                out.write(vis_frame)
            except Exception as e:
                print(f"[错误] 第{frame_idx}帧: {e}")
                out.write(frame)

            if os.path.exists(temp_path):
                os.remove(temp_path)

            frame_idx += 1
            pbar.update(1)

        pbar.close()
        cap.release()
        out.release()
        print(f"[保存] 视频结果: {video_output}")

        json_path = output_dir / "video_report.json"
        generate_report(all_results, str(json_path))

    else:
        parser.print_help()
        print("\n示例:")
        print("  # 单张图像")
        print("  python inference_pipeline.py --image /path/to/test.jpg")
        print()
        print("  # 批量检测")
        print("  python inference_pipeline.py --image-list images.txt --output results/")


if __name__ == "__main__":
    main()

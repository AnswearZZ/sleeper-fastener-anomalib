"""
Anomalib PatchCore 可视化测试工具 —— 一键测试、直观查看结果

用法:
  python visual_test.py                           # 交互模式
  python visual_test.py -i /path/to/test.jpg            # 单张图推理
  python visual_test.py -d /path/to/images/             # 目录批量推理 + HTML 报告
"""

import os, sys, argparse, json, webbrowser
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from inference_pipeline import YOLOPatchCoreDetector, visualize_result, generate_report

# ============================================================
# 配置（沿用 config.py 中的路径）
# ============================================================
PROJECT_ROOT = config.PROJECT_ROOT
OUTPUT_ROOT = Path(config.RESULTS_DIR)
THRESHOLD_JSON = Path(config.THRESHOLD_JSON)

DEFAULT_CONFIG = {
    "yolo_weights": config.YOLO_WEIGHTS,
    "patchcore_fastener": config.PATCHCORE_FASTENER_MODEL,
    "patchcore_sleeper": config.PATCHCORE_SLEEPER_MODEL,
    "image_size": config.IMAGE_SIZE,
    "conf": 0.25,
    "edge_margin": 5,
    "skip_edge_detections": False,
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
# 可视化增强
# ============================================================
def draw_detailed_result(result: dict):
    """在图像上画出详细标注"""
    img = cv2.imread(result["image_path"])
    if img is None:
        h, w = result.get("image_size", (640, 640))
        img = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(img, "IMAGE NOT FOUND", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    h, w = img.shape[:2]

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 65), (20, 20, 20), -1)
    img = cv2.addWeighted(img, 0.65, overlay, 0.35, 0)

    summary = result.get("summary", {})
    total = summary.get("total_detections", 0)
    anomaly_n = summary.get("anomaly_count", 0)
    normal_n = summary.get("normal_count", 0)
    edge_n = summary.get("edge_cropped_count", 0)
    status_color = (0, 255, 0) if anomaly_n == 0 else (0, 0, 255)

    cv2.putText(img, f"DETECTED: {total} | NORMAL: {normal_n} | ANOMALY: {anomaly_n} | EDGE: {edge_n}",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    cv2.putText(img, f"Image: {Path(result['image_path']).name}",
                (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    for det in result.get("detections", []):
        x1, y1, x2, y2 = det["bbox"]
        is_anomaly = det.get("is_anomaly")
        cls_name = det["class_name"]
        yolo_conf = det["yolo_conf"]
        anomaly_score = det.get("anomaly_score")
        is_edge_cropped = det.get("is_edge_cropped", False)
        edge_info = det.get("edge_info", "")

        if is_edge_cropped and is_anomaly is None:
            color = (255, 180, 0); thickness = 2; tag = f"EDGE({edge_info})"
        elif is_edge_cropped and is_anomaly:
            color = (255, 0, 255); thickness = 3; tag = f"EDGE+ANOM({edge_info})"
        elif is_edge_cropped and is_anomaly is False:
            color = (255, 180, 0); thickness = 2; tag = f"EDGE-OK({edge_info})"
        elif is_anomaly:
            color = (0, 0, 255); thickness = 3; tag = "ANOMALY"
        elif is_anomaly is False:
            color = (0, 220, 0); thickness = 2; tag = "OK"
        else:
            color = (200, 200, 0); thickness = 2; tag = "N/A"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        label = f"[{tag}] {cls_name} | YOLO:{yolo_conf:.2f}"
        if anomaly_score is not None:
            label += f" | AS:{anomaly_score:.3f}"
        if is_edge_cropped:
            label += f" | crop:{edge_info}"

        font_scale = 0.45
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        label_y = y1 - th - 6 if y1 - th - 6 > 10 else y2 + th + 6
        cv2.rectangle(img, (x1, label_y - th - 2), (x1 + tw + 6, label_y + baseline + 2), color, -1)
        cv2.putText(img, label, (x1 + 3, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)

    return img


# ============================================================
# HTML 报告生成
# ============================================================
def generate_html_report(all_results: list, output_path: str):
    """生成可直接用浏览器打开的可视化报告"""
    rows_html = ""
    anomaly_count = 0
    total_count = 0
    edge_total = 0

    for r in all_results:
        if "error" in r:
            continue
        img_name = Path(r["image_path"]).stem

        vis_path = OUTPUT_ROOT / f"{img_name}_result.jpg"
        vis_img = draw_detailed_result(r)
        cv2.imwrite(str(vis_path), vis_img)

        s = r.get("summary", {})
        total_count += s.get("total_detections", 0)
        n_anomaly = s.get("anomaly_count", 0)
        n_edge = s.get("edge_cropped_count", 0)
        anomaly_count += n_anomaly
        edge_total += n_edge

        if n_anomaly > 0:
            row_color = "#ffebee"
        elif n_edge > 0:
            row_color = "#fff8e1"
        else:
            row_color = "#e8f5e9"

        if n_anomaly > 0:
            status_text = f"<span style='color:red;font-weight:bold'>⚠ {n_anomaly} 异常</span>"
        elif n_edge > 0:
            status_text = f"<span style='color:#e67e00'>✂ {n_edge} 边缘截断</span>"
        else:
            status_text = "<span style='color:green'>✓ 全部正常</span>"

        det_rows = ""
        for d in r.get("detections", []):
            is_anom = d.get("is_anomaly")
            is_edge = d.get("is_edge_cropped", False)
            edge_info = d.get("edge_info", "")

            if is_edge and is_anom is None:
                det_color = "#e67e00"; det_tag = f"✂边缘({edge_info})"
            elif is_edge and is_anom:
                det_color = "#c0392b"; det_tag = f"✂边缘+异常({edge_info})"
            elif is_edge and is_anom is False:
                det_color = "#f39c12"; det_tag = f"✂边缘→正常({edge_info})"
            elif is_anom:
                det_color = "#ff5252"; det_tag = "异常!"
            elif is_anom is False:
                det_color = "#4caf50"; det_tag = "正常"
            else:
                det_color = "#ffc107"; det_tag = "N/A"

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
            <a href="{img_name}_result.jpg" target="_blank">
              <img src="{img_name}_result.jpg" width="120" style="border:1px solid #ccc;border-radius:4px">
            </a>
          </td>
        </tr>
        <tr style="background:{row_color}">
          <td colspan="5" style="padding:0 0 10px 30px">
            <table style="font-size:12px;width:95%">
              <tr style="color:#666"><th>状态</th><th>类别</th><th>位置</th><th>YOLO</th><th>异常分数</th></tr>
              {det_rows}
            </table>
          </td>
        </tr>"""

    overall_status = "❌ 发现异常!" if anomaly_count > 0 else ("✂ 含边缘截断" if edge_total > 0 else "✅ 全部正常")
    overall_color = "#c62828" if anomaly_count > 0 else ("#e67e00" if edge_total > 0 else "#2e7d32")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Anomalib PatchCore 检测报告</title>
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
  <h1>🔍 Anomalib PatchCore 缺陷检测报告</h1>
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
          sleeper={DEFAULT_CONFIG['anomaly_thresholds']['sleeper']:.3f}
  </div>
</div>

<table>
<tr><th>图像</th><th>状态</th><th>目标数</th><th>异常数</th><th>预览</th></tr>
{rows_html}
</table>

<div class="footer">YOLO + Anomalib PatchCore 联合推理 | 自动生成</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return output_path


# ============================================================
class VisualTester:
    def __init__(self):
        thresholds = load_thresholds()
        print(f"📊 阈值: fastener={thresholds['fastener']:.3f}, sleeper={thresholds['sleeper']:.3f}")
        self.detector = YOLOPatchCoreDetector(
            yolo_weights=DEFAULT_CONFIG["yolo_weights"],
            patchcore_models={
                "fastener": DEFAULT_CONFIG["patchcore_fastener"],
                "sleeper": DEFAULT_CONFIG["patchcore_sleeper"],
            },
            conf_threshold=DEFAULT_CONFIG["conf"],
            anomaly_thresholds=thresholds,
            device="cuda",
            image_size=DEFAULT_CONFIG["image_size"],
            edge_margin=DEFAULT_CONFIG.get("edge_margin", 5),
            skip_edge_detections=DEFAULT_CONFIG.get("skip_edge_detections", True),
        )

    def test_single(self, image_path: str, show: bool = True):
        """单张图推理 + 可视化"""
        if not os.path.exists(image_path):
            print(f"❌ 图片不存在: {image_path}")
            return None

        print(f"\n🔍 检测: {image_path}")
        result = self.detector.detect_single(image_path)

        print(f"\n{'─'*60}")
        print(f"  检测到 {result['summary']['total_detections']} 个目标")
        print(f"{'─'*60}")
        for det in result["detections"]:
            is_anom = det.get("is_anomaly")
            status = "⚠ 异常!" if is_anom else ("✓ 正常" if is_anom is False else "? 未知")
            as_str = f"{det.get('anomaly_score', 0):.3f}" if det.get('anomaly_score') is not None else "N/A"
            print(f"  {status:10s} | {det['class_name']:10s} | "
                  f"YOLO:{det['yolo_conf']:.2f} | AS:{as_str} | {det['bbox']}")

        s = result["summary"]
        print(f"\n{'─'*60}")
        print(f"  正常: {s['normal_count']}  |  异常: {s['anomaly_count']}  |  "
              f"边缘截断: {s.get('edge_cropped_count', 0)}  |  "
              f"异常率: {s['anomaly_count']/max(1,s['total_detections'])*100:.1f}%")

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        vis_path = OUTPUT_ROOT / f"{Path(image_path).stem}_result.jpg"
        vis_img = draw_detailed_result(result)
        cv2.imwrite(str(vis_path), vis_img)
        print(f"\n💾 可视化保存: {vis_path}")

        json_path = OUTPUT_ROOT / f"{Path(image_path).stem}_report.json"
        generate_report([result], str(json_path))

        if show:
            os.startfile(str(vis_path))

        return result

    def test_directory(self, dir_path: str, max_images: int = 200, open_html: bool = True):
        """批量推理 → HTML 报告"""
        image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images = [p for p in Path(dir_path).rglob("*")
                  if p.suffix.lower() in image_exts][:max_images]

        if not images:
            print(f"❌ 目录中没有图片: {dir_path}")
            return

        print(f"\n🔍 批量检测 {len(images)} 张图片...")
        results = self.detector.detect_batch([str(p) for p in images])

        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        html_path = OUTPUT_ROOT / "report.html"
        generate_html_report(results, str(html_path))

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


def interactive_mode():
    """交互式测试"""
    print("=" * 60)
    print("  🔍 YOLO + Anomalib PatchCore 可视化测试工具")
    print("=" * 60)

    tester = VisualTester()

    while True:
        print(f"\n{'─'*60}")
        print("  1. 测试单张图片")
        print("  2. 测试整个目录 → HTML 报告")
        print("  3. 修改异常阈值")
        print("  0. 退出")
        print(f"{'─'*60}")

        try:
            choice = input("选择 [0-3]: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "1":
            path = input("图片路径: ").strip().strip('"')
            if path and os.path.exists(path):
                tester.test_single(path)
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
            for cls in ["fastener", "sleeper"]:
                cur = DEFAULT_CONFIG["anomaly_thresholds"][cls]
                try:
                    val = input(f"  {cls} 阈值 (当前={cur:.3f}): ").strip()
                    if val:
                        DEFAULT_CONFIG["anomaly_thresholds"][cls] = float(val)
                except (EOFError, KeyboardInterrupt):
                    break
            print(f"  阈值已更新: {DEFAULT_CONFIG['anomaly_thresholds']}")

        elif choice == "0":
            print("再见 👋")
            break
        else:
            print("❌ 无效选择")


def main():
    parser = argparse.ArgumentParser(description="Anomalib PatchCore 可视化测试工具")
    parser.add_argument("-i", "--image", type=str, default=None, help="单张图片路径")
    parser.add_argument("-d", "--dir", type=str, default=None, help="图片目录路径（批量）")
    parser.add_argument("--max", type=int, default=200, help="目录模式最大图片数")
    parser.add_argument("--html", action="store_true", help="生成并打开 HTML 报告")
    parser.add_argument("--no-open", action="store_true", help="不自动打开结果")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO 置信度阈值")

    args = parser.parse_args()

    if args.image or args.dir:
        if args.conf != 0.25:
            DEFAULT_CONFIG["conf"] = args.conf

        tester = VisualTester()

        if args.image:
            tester.test_single(args.image, show=not args.no_open)
        elif args.dir:
            tester.test_directory(args.dir, max_images=args.max, open_html=not args.no_open or args.html)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()

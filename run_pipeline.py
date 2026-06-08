"""
YOLO + Anomalib PatchCore 完整 Pipeline

用法:
  python run_pipeline.py --mode train --normal-list /path/to/train.txt
  python run_pipeline.py --mode full   --normal-list /path/to/train.txt
  python run_pipeline.py --mode inference --image /path/to/test.jpg

配置文件 patchcore_yolo.txt: 在里面放 train.txt 的路径，交互菜单会自动读取
环境变量: 参见 config.py 中的 SFA_* 变量
"""
import os
import sys
import argparse
import json
from pathlib import Path

import torch

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(SCRIPT_DIR))

import config
from train_anomalib import train_from_yolo_extraction, train_patchcore_for_class
from calibrate_threshold import calibrate_threshold
from inference_pipeline import YOLOPatchCoreDetector, visualize_result, generate_report


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    print("[警告] CUDA 不可用，回退到 CPU")
    return "cpu"


# ============================================================
# 模式 1: train
# ============================================================
def mode_train(args):
    device = get_device()
    print(f"[设备] {device}")

    if args.normal_dir:
        output_path = os.path.join(config.OUTPUT_DIR, f"patchcore_{args.class_name}.pt")
        train_patchcore_for_class(
            normal_roi_dir=args.normal_dir,
            output_path=output_path,
            class_name=args.class_name,
            image_size=config.IMAGE_SIZE,
            batch_size=config.BATCH_SIZE,
            coreset_ratio=config.CORESET_RATIO,
            max_samples=config.MAX_TRAIN_SAMPLES,
            device=device,
        )
    elif args.normal_list:
        class_filter = getattr(args, 'class_name', None)
        train_from_yolo_extraction(
            normal_image_list=args.normal_list,
            yolo_weights=config.YOLO_WEIGHTS,
            output_dir=config.OUTPUT_DIR,
            image_size=config.IMAGE_SIZE,
            coreset_ratio=config.CORESET_RATIO,
            roi_margin=config.ROI_MARGIN,
            device=device,
            class_filter=class_filter,
        )
    else:
        print("请指定 --normal-list 或 --normal-dir")
        print("示例: python run_pipeline.py --mode train --normal-list /path/to/train.txt")
        return

    print(f"\n[训练完成] PatchCore 模型保存在: {config.OUTPUT_DIR}")


# ============================================================
# 模式 2: calibrate
# ============================================================
def mode_calibrate(args):
    device = getattr(args, 'device', None) or get_device()

    classes = ["fastener", "sleeper"]
    new_thresholds = {}

    for cls_name in classes:
        model_path = os.path.join(config.OUTPUT_DIR, f"patchcore_{cls_name}.pt")
        roi_dir = os.path.join(config.OUTPUT_DIR, "normal_rois", cls_name)

        if not os.path.exists(model_path):
            print(f"[跳过] {cls_name}: 模型不存在 {model_path}")
            continue
        if not os.path.exists(roi_dir):
            print(f"[跳过] {cls_name}: ROI 目录不存在 {roi_dir}")
            continue

        print(f"\n{'='*50}")
        print(f"  校准 [{cls_name}] 阈值")
        print(f"{'='*50}")

        threshold = calibrate_threshold(
            model_path=model_path,
            normal_dir=roi_dir,
            k_sigma=3.0,
            image_size=config.IMAGE_SIZE,
            batch_size=config.BATCH_SIZE,
            device=device,
            output_dir=os.path.join(config.OUTPUT_DIR, "calibration", cls_name),
        )
        new_thresholds[cls_name] = threshold
        config.ANOMALY_THRESHOLDS[cls_name] = float(threshold)

    threshold_json = os.path.join(config.OUTPUT_DIR, "anomaly_thresholds.json")
    with open(threshold_json, "w") as f:
        json.dump(new_thresholds, f, indent=2)
    print(f"\n[阈值已保存] {threshold_json}")
    for k, v in new_thresholds.items():
        print(f"  {k}: {v:.4f}")


# ============================================================
# 模式 3: inference
# ============================================================
def mode_inference(args):
    device = get_device()
    print(f"[设备] {device}")

    if os.path.exists(config.THRESHOLD_JSON):
        with open(config.THRESHOLD_JSON, "r") as f:
            config.ANOMALY_THRESHOLDS.update(json.load(f))
        print(f"[阈值] 使用校准值: {config.ANOMALY_THRESHOLDS}")

    detector = YOLOPatchCoreDetector(
        yolo_weights=config.YOLO_WEIGHTS,
        patchcore_models={
            "fastener": config.PATCHCORE_FASTENER_MODEL,
            "sleeper": config.PATCHCORE_SLEEPER_MODEL,
        },
        conf_threshold=args.conf,
        anomaly_thresholds=config.ANOMALY_THRESHOLDS,
        device=device,
        image_size=config.IMAGE_SIZE,
        skip_edge_detections=False,
    )

    output_dir = Path(config.RESULTS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.image:
        print(f"\n检测: {args.image}")
        result = detector.detect_single(args.image)

        for det in result["detections"]:
            status = "异常!" if det.get("is_anomaly") else ("正常" if det.get("is_anomaly") is False else "无PatchCore")
            print(f"  [{status}] {det['class_name']} @ {det['bbox']} "
                  f"YOLO置信度:{det['yolo_conf']:.2f} 异常分数:{det.get('anomaly_score', 'N/A')}")

        print(f"\n汇总: 共{result['summary']['total_detections']}个目标, "
              f"异常{result['summary']['anomaly_count']}个")

        if not args.report_only:
            vis_path = output_dir / f"{Path(args.image).stem}_result.jpg"
            visualize_result(result, str(vis_path))

        if not args.no_json:
            json_path = output_dir / f"{Path(args.image).stem}_report.json"
            generate_report([result], str(json_path))

    elif args.image_list:
        with open(args.image_list, "r") as f:
            image_paths = [line.strip() for line in f if line.strip()]
        print(f"\n批量检测 {len(image_paths)} 张图像...")

        results = detector.detect_batch(image_paths)

        json_path = output_dir / "detection_report.json"
        generate_report(results, str(json_path))

        vis_dir = output_dir / "visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        for r in results:
            if "error" not in r:
                img_name = Path(r["image_path"]).stem
                visualize_result(r, str(vis_dir / f"{img_name}_result.jpg"))
        print(f"[完成] 可视化结果保存在: {vis_dir}")

    else:
        print("请指定 --image 或 --image-list")


# ============================================================
# 模式 full: 训练 → 校准 → 推理
# ============================================================
def mode_full(args):
    print("=" * 60)
    print("  YOLO + Anomalib PatchCore 完整 Pipeline")
    print("=" * 60)

    if not args.normal_list and not args.normal_dir:
        print("请指定 --normal-list 或 --normal-dir")
        return

    print("\n" + "=" * 50)
    print("  [1/3] YOLO提取ROI + 训练 Anomalib PatchCore")
    print("=" * 50)
    mode_train(args)

    print("\n" + "=" * 50)
    print("  [2/3] 校准异常阈值")
    print("=" * 50)
    mode_calibrate(args)

    if args.image or args.image_list:
        print("\n" + "=" * 50)
        print("  [3/3] 联合推理")
        print("=" * 50)
        mode_inference(args)

    print("\n" + "=" * 60)
    print(f"  Pipeline 完成！结果在 {config.OUTPUT_DIR}/")
    print("=" * 60)


# ============================================================
def show_menu():
    """交互式菜单"""
    print("=" * 40)
    print("  YOLO + Anomalib PatchCore 缺陷检测 Pipeline")
    print("=" * 40)
    print("  1. 训练 PatchCore (fastener 扣件)")
    print("  2. 训练 PatchCore (sleeper 轨枕)")
    print("  3. 训练 PatchCore (两个都练)")
    print("  4. 校准异常阈值")
    print("  5. 联合推理 (单张图像)")
    print("  6. 联合推理 (批量)")
    print("  0. 退出")
    print("=" * 40)

    try:
        choice = input("请选择 [1-6]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n[自动] 检测到非交互终端，默认执行: 训练两个类")
        choice = "3"

    args = argparse.Namespace(
        normal_list=None, normal_dir=None, class_name="fastener",
        image=None, image_list=None, conf=0.25,
        report_only=False, no_json=False,
    )

    if choice == "1":
        args.mode = "train"
        args.normal_list = config.load_patchcore_yolo_config()
        args.class_name = "fastener"
    elif choice == "2":
        args.mode = "train"
        args.normal_list = config.load_patchcore_yolo_config()
        args.class_name = "sleeper"
    elif choice == "3":
        args.mode = "train"
        args.normal_list = config.load_patchcore_yolo_config()
        args.class_name = None
    elif choice == "4":
        args.mode = "calibrate"
        dev = input("设备 (cuda/cpu, 默认cuda): ").strip().lower()
        args.device = dev if dev in ("cuda", "cpu") else "cuda"
    elif choice == "5":
        args.mode = "inference"
        path = input("图像路径: ").strip().strip('"')
        args.image = path if path else None
    elif choice == "6":
        args.mode = "inference"
        path = input("图像列表文件路径: ").strip().strip('"')
        args.image_list = path if path else None
    else:
        print("已退出")
        return

    modes = {
        "train": mode_train,
        "calibrate": mode_calibrate,
        "inference": mode_inference,
        "full": mode_full,
    }
    modes[args.mode](args)


def main():
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(
            description="YOLO + Anomalib PatchCore 缺陷检测 Pipeline",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
示例:
  python run_pipeline.py --mode train --normal-list /path/to/train.txt
  python run_pipeline.py --mode inference --image /path/to/test.jpg
            """,
        )
        parser.add_argument("--mode", type=str, required=True,
                            choices=["train", "calibrate", "inference", "full"],
                            help="运行模式")
        parser.add_argument("--normal-list", type=str,
                            default=config.load_patchcore_yolo_config(),
                            help="正常图像列表文件")
        parser.add_argument("--normal-dir", type=str, default=None)
        parser.add_argument("--class-name", type=str, default="fastener")
        parser.add_argument("--image", type=str, default=None)
        parser.add_argument("--image-list", type=str, default=None)
        parser.add_argument("--conf", type=float, default=0.25)
        parser.add_argument("--report-only", action="store_true")
        parser.add_argument("--no-json", action="store_true")

        args = parser.parse_args()
        modes = {
            "train": mode_train,
            "calibrate": mode_calibrate,
            "inference": mode_inference,
            "full": mode_full,
        }
        modes[args.mode](args)
    else:
        show_menu()


if __name__ == "__main__":
    main()

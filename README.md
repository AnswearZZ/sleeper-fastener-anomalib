# YOLO + Anomalib PatchCore 缺陷检测 Pipeline

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Anomalib](https://img.shields.io/badge/Anomalib-1.x-00a98f.svg)](https://github.com/open-edge-platform/anomalib)

基于 [Anomalib](https://github.com/open-edge-platform/anomalib) (Intel) 的铁路扣件/轨枕异常检测系统。使用 **YOLO 目标检测 + PatchCore 无监督异常检测** 的两阶段方案，实现对铁路关键部件的自动化缺陷筛查。

## ✨ 项目亮点

- **两阶段检测架构**：YOLO 精确定位扣件/轨枕 → PatchCore 逐 ROI 判断异常
- **基于 Intel Anomalib**：使用工业级异常检测库，支持 .pt / ONNX / OpenVINO 多格式导出
- **统计阈值校准**：μ+kσ 自动阈值选择，附带分布可视化
- **丰富的可视化**：检测框标注、异常热力图叠加、三列对比图、自包含 HTML 报告
- **完整 Pipeline**：训练 → 校准 → 推理一站式，支持交互菜单和命令行两种模式
- **内存优化**：PatchCore 大型模型加载速度优化（370MB 模型加载从 3 次降至 1 次）

## 技术栈

| 层级 | 技术 |
|------|------|
| 目标检测 | YOLO (Ultralytics) |
| 异常检测 | PatchCore (Anomalib, backbone: Wide-ResNet-50-2) |
| 深度学习框架 | PyTorch 2.x + PyTorch Lightning |
| 图像处理 | OpenCV, NumPy |
| 可视化 | Matplotlib, 自包含 HTML/CSS |
| 训练加速 | CUDA, 混合精度 |

## 架构

```
输入图像
    ↓
YOLO 目标检测 (ultralytics)
    ↓ 定位 fastener / sleeper + 置信度
裁剪 ROI
    ↓ 224×224 Resize + 归一化
Anomalib PatchCore 异常检测
    ↓ 像素级 anomaly_map + 图像级 anomaly_score
阈值判定 (μ+kσ 校准)
    ↓
可视化 + JSON 报告 + 热力图
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `anomalib_core.py` | Anomalib PatchCore 封装层（训练/推理/保存/加载），含 torchvision 兼容补丁 |
| `train_anomalib.py` | 训练脚本（YOLO 提取 ROI + PatchCore 训练） |
| `inference_pipeline.py` | 联合推理管线（YOLO + PatchCore），支持图像/视频/批量 |
| `calibrate_threshold.py` | 异常阈值校准（μ+kσ + 百分位法 + 分布图） |
| `run_pipeline.py` | Pipeline 主入口（train / calibrate / inference / full 四种模式） |
| `visual_test.py` | 可视化测试工具（交互模式 + HTML 报告） |
| `heatmap_visualizer.py` | 异常热力图可视化（多种 colormap + 三列对比） |
| `config.py` | 统一配置模块（支持环境变量覆盖） |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置路径

所有路径通过 `config.py` 管理，支持环境变量覆盖：

```bash
# 设置 YOLO 权重路径
export SFA_YOLO_WEIGHTS=/path/to/yolo_best.pt

# 设置输出目录
export SFA_OUTPUT_DIR=./output

# （可选）国内用户设置 HuggingFace 镜像
export SFA_HF_ENDPOINT=https://hf-mirror.com
```

也可以创建 `patchcore_yolo.txt` 文件，写入训练图像列表路径（会被交互菜单自动读取）：

```
/path/to/normal_images.txt
```

### 3. 训练

```bash
# 完整流程：YOLO 提取 ROI + 训练两个类别的 PatchCore
python run_pipeline.py --mode train --normal-list /path/to/normal_images.txt

# 只训练指定类别
python run_pipeline.py --mode train --normal-list normal.txt --class-name fastener

# 直接训练已有 ROI
python run_pipeline.py --mode train --normal-dir /path/to/rois/fastener/ --class-name fastener
```

### 4. 校准阈值

```bash
python run_pipeline.py --mode calibrate
```

### 5. 推理

```bash
# 单张图像
python run_pipeline.py --mode inference --image /path/to/test.jpg

# 批量检测
python run_pipeline.py --mode inference --image-list images.txt

# 可视化测试（含 HTML 报告）
python visual_test.py -i /path/to/test.jpg
python visual_test.py -d /path/to/images/   # 批量 + HTML 报告

# 热力图可视化
python heatmap_visualizer.py -i /path/to/test.jpg
python heatmap_visualizer.py -i /path/to/test.jpg --side-by-side  # 三列对比
```

### 6. 完整 Pipeline

```bash
python run_pipeline.py --mode full --normal-list normal_images.txt
```

## 交互模式

直接运行 `python run_pipeline.py`（无参数）会进入交互菜单：

```
========================================
  YOLO + Anomalib PatchCore 缺陷检测 Pipeline
========================================
  1. 训练 PatchCore (fastener 扣件)
  2. 训练 PatchCore (sleeper 轨枕)
  3. 训练 PatchCore (两个都练)
  4. 校准异常阈值
  5. 联合推理 (单张图像)
  6. 联合推理 (批量)
  0. 退出
========================================
```

## 环境变量参考

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `SFA_YOLO_WEIGHTS` | `models/yolo_best.pt` | YOLO 模型权重路径 |
| `SFA_OUTPUT_DIR` | `./output` | 输出根目录 |
| `SFA_IMAGE_SIZE` | `256` | PatchCore 输入尺寸 |
| `SFA_BATCH_SIZE` | `16` | 批大小 |
| `SFA_HF_ENDPOINT` | (空) | HuggingFace 镜像（国内设 `https://hf-mirror.com`） |
| `SFA_ANOMALY_THRESH_FASTENER` | `0.5` | 扣件异常阈值 |
| `SFA_ANOMALY_THRESH_SLEEPER` | `0.5` | 轨枕异常阈值 |
| `SFA_MAX_TRAIN_SAMPLES` | `5000` | 每类最大训练样本数 |

## 与旧版（手写 PatchCore）比较

| | 旧版 (patchcore_core.py) | 新版 (anomalib_core.py) |
|---|---|---|
| 代码行数 | ~565 行 | ~230 行 |
| PatchCore 实现 | 手写 | Intel Anomalib 官方 |
| 测试覆盖 | 无 | Anomalib 自带 |
| 特征提取 | 手动 hook | 自动化 |
| 模型导出 | 自定义格式 | .pt / ONNX / OpenVINO |

## 注意事项

1. **异常分数量纲不同**：Anomalib 的异常分数范围与自定义实现不同，阈值需通过 `calibrate` 模式重新校准
2. **Windows 兼容**：`num_workers` 设为 0，避免多进程问题
3. **单 GPU**：PatchCore 在多 GPU 下有已知 bug，请使用单 GPU
4. **模型权重不入库**：`.pt` 文件已在 `.gitignore` 中排除，训练后自动生成到 `output/` 目录
5. **边缘目标处理**：默认不跳过边缘截断目标，避免异物遮挡被误判为边缘截断

## License

MIT License — 详见 [LICENSE](LICENSE) 文件。

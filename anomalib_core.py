"""
Anomalib 封装层 —— 对 Anomalib PatchCore 的薄封装，提供与旧版 patchcore_core.py 兼容的接口。

核心流程:
  1. 训练: YOLO ROI → 临时目录 → Folder datamodule → Engine.fit() → export .pt
  2. 推理: TorchInferencer 加载 .pt → predict(numpy_array) → anomaly_map + score
  3. 持久化: Engine.export(ExportType.TORCH) → .pt 文件（含权重+记忆库+metadata）
"""

import os
import tempfile
import shutil
from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader


# ============================================================
# 0. 图像预处理工具 —— 保持宽高比的 resize（与旧版完全一致）
# ============================================================
def resize_with_padding(
    img: np.ndarray,
    target_size: int = 256,
    pad_color: tuple = (0, 0, 0),
) -> np.ndarray:
    """
    保持宽高比缩放到 target_size，短边用 pad_color 填充。
    """
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left

    padded = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=pad_color,
    )
    return padded


# ============================================================
# 0.5 torchvision 版本兼容工具
# ============================================================
def _patch_transform_compat(inference_model: torch.nn.Module) -> None:
    """
    修复旧版 anomalib 导出的模型在 torchvision >= 0.17 上的兼容性问题。

    旧版 torchvision 的 Transform 子类覆盖 _transform() 方法；
    新版 torchvision 调用 transform() 方法。
    anomalib 的 ExportableCenterCrop 只实现了 _transform()，需要补上 transform()。
    """
    from torchvision.transforms.v2 import Transform as _BaseTransform

    def _fix_one(transform: torch.nn.Module) -> None:
        if not isinstance(transform, _BaseTransform):
            return
        # 如果 transform() 还是基类的 NotImplementedError 版本，
        # 但 _transform() 已被子类覆盖，则添加 transform() 别名
        if (hasattr(transform, '_transform')
                and type(transform).transform is _BaseTransform.transform):
            transform.transform = (
                lambda inpt, params, t=transform: t._transform(inpt, params)
            )
        # 递归处理 Compose 内部的子 transforms
        if hasattr(transform, 'transforms'):
            for t in transform.transforms:
                _fix_one(t)

    if hasattr(inference_model, 'transform'):
        _fix_one(inference_model.transform)


# ============================================================
# 1. AnomalibPatchCore —— 封装类
# ============================================================
class AnomalibPatchCore:
    """
    Anomalib PatchCore 异常检测模型封装。

    用法:
        # 训练
        model = AnomalibPatchCore(backbone="wide_resnet50_2", device="cuda")
        model.fit(dataloader, output_path="patchcore_fastener.pt")

        # 推理
        model = AnomalibPatchCore.load("patchcore_fastener.pt", device="cuda")
        anomaly_map, anomaly_score = model.detect(image_tensor)
    """

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: tuple = ("layer2", "layer3"),
        coreset_ratio: float = 0.1,
        device: str = "cuda",
        image_size: int = 256,
        num_neighbors: int = 9,
    ):
        """
        Args:
            backbone: 骨干网络名称
            layers: 特征提取层
            coreset_ratio: Coreset 降采样比例
            device: 计算设备
            image_size: 输入图像尺寸
            num_neighbors: k-NN 最近邻数量
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.image_size = image_size
        self.backbone = backbone
        self.layers = layers
        self.coreset_ratio = coreset_ratio
        self.num_neighbors = num_neighbors

        # 延迟初始化 —— 训练或加载时才创建模型
        self._model = None       # Anomalib Patchcore LightningModule
        self._engine = None      # Anomalib Engine
        self._inferencer = None  # Anomalib TorchInferencer
        self._model_path = None  # 导出后的 .pt 模型路径
        self._fitted = False

        # 如果设备是 cuda，验证可用
        if self.device == "cuda" and not torch.cuda.is_available():
            print("[警告] CUDA 不可用，回退到 CPU")
            self.device = "cpu"

    # ----------------------------------------------------------
    # 训练
    # ----------------------------------------------------------
    def fit(
        self,
        dataloader: DataLoader,
        output_path: Optional[str] = None,
        verbose: bool = True,
    ):
        """
        训练 PatchCore：用正常样本构建记忆库。

        Args:
            dataloader: 只包含正常图像的 DataLoader
            output_path: 模型保存路径（.pt 文件），None 则自动生成临时路径
            verbose: 是否打印进度
        """
        from anomalib.models import Patchcore
        from anomalib.engine import Engine
        from anomalib.data import Folder
        from anomalib import TaskType

        if verbose:
            print("[AnomalibPatchCore] 开始训练...")
            print(f"  骨干网络: {self.backbone}")
            print(f"  特征层:   {self.layers}")
            print(f"  Coreset:  {self.coreset_ratio}")
            print(f"  图像尺寸: {self.image_size}")

        # 1. 将 DataLoader 中的 ROI 写入临时目录
        tmp_dir = tempfile.mkdtemp(prefix="anomalib_train_")
        normal_dir = os.path.join(tmp_dir, "good")
        os.makedirs(normal_dir, exist_ok=True)

        total_images = len(dataloader.dataset)
        if verbose:
            from tqdm import tqdm
            pbar = tqdm(total=total_images, desc="  写入临时文件", unit="img")
        else:
            pbar = None

        idx = 0
        try:
            for batch in dataloader:
                if isinstance(batch, (list, tuple)):
                    images = batch[0]
                else:
                    images = batch

                for i in range(images.shape[0]):
                    img_tensor = images[i]  # (C, H, W), float [0,1]
                    img_np = (img_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(normal_dir, f"{idx:08d}.jpg"), img_np)
                    idx += 1
                    if pbar:
                        pbar.update(1)
        except KeyboardInterrupt:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError("训练被用户中断。")

        if pbar:
            pbar.close()

        if verbose:
            print(f"  已写入 {idx} 张图像到 {tmp_dir}")

        # 2. 创建 Folder datamodule（只用正常样本训练）
        try:
            datamodule = Folder(
                name="patchcore_train",
                root=tmp_dir,
                normal_dir="good",
                task=TaskType.CLASSIFICATION,
                image_size=(self.image_size, self.image_size),
                train_batch_size=2,
                eval_batch_size=2,
                num_workers=0,           # Windows 兼容
                test_split_mode="none",  # 不需要测试集
                val_split_mode="none",   # 不需要验证集
            )
            datamodule.setup()
            # 当 val/test split_mode="none" 时，手动设置空 dataset 避免 crash
            import pandas as pd
            if not hasattr(datamodule, "val_data") or datamodule.val_data is None:
                from anomalib.data.base.dataset import AnomalibDataset
                ds = AnomalibDataset(task=TaskType.CLASSIFICATION)
                ds.samples = pd.DataFrame(columns=["image_path", "label", "label_index", "mask_path", "split"])
                datamodule.val_data = ds
            if not hasattr(datamodule, "test_data") or datamodule.test_data is None:
                from anomalib.data.base.dataset import AnomalibDataset
                ds = AnomalibDataset(task=TaskType.CLASSIFICATION)
                ds.samples = pd.DataFrame(columns=["image_path", "label", "label_index", "mask_path", "split"])
                datamodule.test_data = ds

            # 3. 创建 PatchCore 模型
            self._model = Patchcore(
                backbone=self.backbone,
                layers=list(self.layers),
                pre_trained=True,
                coreset_sampling_ratio=self.coreset_ratio,
                num_neighbors=self.num_neighbors,
            )

            # 4. 创建 Engine 并训练
            engine_dir = tempfile.mkdtemp(prefix="anomalib_engine_")
            self._engine = Engine(
                max_epochs=1,
                accelerator="gpu" if self.device == "cuda" else "cpu",
                devices=1,
                num_sanity_val_steps=0,
                logger=False,
                enable_progress_bar=False,  # 避免 rich 在 GBK 终端崩溃
                default_root_dir=engine_dir,  # 避免 Windows symlink 权限问题
            )

            if verbose:
                print("  正在提取特征并构建记忆库...")

            self._engine.fit(datamodule=datamodule, model=self._model)

            # 5. 导出 Torch 模型
            export_root = os.path.dirname(output_path) if output_path else tempfile.mkdtemp(prefix="anomalib_export_")
            os.makedirs(export_root, exist_ok=True)

            if verbose:
                print("  导出模型...")

            exported_path = self._engine.export(
                model=self._model,
                export_type="torch",
                export_root=export_root,
            )

            # 6. 移动/重命名导出的模型
            if output_path:
                if exported_path and os.path.exists(str(exported_path)):
                    # 找到导出的 .pt 文件
                    if os.path.isdir(str(exported_path)):
                        for f in os.listdir(str(exported_path)):
                            if f.endswith(".pt"):
                                src = os.path.join(str(exported_path), f)
                                shutil.move(src, output_path)
                                break
                    else:
                        shutil.move(str(exported_path), output_path)
                self._model_path = output_path
            else:
                self._model_path = str(exported_path) if exported_path else None

            self._fitted = True

            # 7. 创建 TorchInferencer 用于后续推理
            from anomalib.deploy import TorchInferencer
            checkpoint = torch.load(self._model_path, map_location=self.device, weights_only=False)
            _orig_load_checkpoint = TorchInferencer._load_checkpoint
            TorchInferencer._load_checkpoint = lambda self, p: checkpoint
            try:
                self._inferencer = TorchInferencer(path=self._model_path, device=self.device)
            finally:
                TorchInferencer._load_checkpoint = _orig_load_checkpoint

            if verbose:
                print(f"[AnomalibPatchCore] 训练完成！模型保存到: {self._model_path}")

        finally:
            # 清理临时目录
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ----------------------------------------------------------
    # 推理
    # ----------------------------------------------------------
    def detect(
        self,
        x: torch.Tensor,
        return_map: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        检测单张 ROI 图像的异常。

        Args:
            x: (1, 3, H, W) 或 (3, H, W) 图像 tensor，范围 [0, 1]
            return_map: 是否返回像素级异常热力图

        Returns:
            anomaly_map: (H, W) 像素级异常分数图 (如果 return_map=True)
            anomaly_score: float 图像级异常分数
        """
        if not self._fitted or self._inferencer is None:
            raise RuntimeError("模型尚未训练或加载，请先调用 fit() 或 load()")

        if x.dim() == 3:
            x = x.unsqueeze(0)

        # predict() 要求 CPU tensor 或 numpy：内部既会调 .numpy()（需 CPU）
        # 又会调 .unsqueeze()（需 tensor），所以 CUDA tensor 和纯 numpy 都会炸。
        # 正确做法：移到 CPU，保持为 tensor。
        img = x.squeeze(0)                         # (1,3,H,W) → (3,H,W)
        if isinstance(img, torch.Tensor):
            img = img.cpu()                         # CUDA→CPU，保持 tensor
        result = self._inferencer.predict(image=img)

        anomaly_score = float(result.pred_score)

        if return_map:
            anomaly_map = result.anomaly_map
            if isinstance(anomaly_map, np.ndarray):
                anomaly_map = torch.from_numpy(anomaly_map).to(self.device)
            return anomaly_map, torch.tensor(anomaly_score, device=self.device)

        return torch.tensor(anomaly_score, device=self.device), torch.tensor(anomaly_score, device=self.device)

    # ----------------------------------------------------------
    # 保存 / 加载
    # ----------------------------------------------------------
    def save(self, path: str):
        """保存模型（其实就是 export 后的 .pt 文件，或复制已有 .pt）"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        if self._model_path and os.path.exists(self._model_path):
            if os.path.abspath(self._model_path) != os.path.abspath(path):
                shutil.copy2(self._model_path, path)
            self._model_path = path
            print(f"[AnomalibPatchCore] 模型已保存到 {path}")
        else:
            raise RuntimeError(
                "没有可保存的模型。请先调用 fit() 训练模型。"
            )

    @classmethod
    def load(cls, path: str, device: str = "cuda", **kwargs):
        """加载训练好的模型。

        Args:
            path: .pt 模型文件路径
            device: 计算设备
        """
        from anomalib.deploy import TorchInferencer

        if not os.path.exists(path):
            raise FileNotFoundError(f"模型文件不存在: {path}")

        if device != "cpu" and not torch.cuda.is_available():
            device = "cpu"

        # 创建实例
        model = cls.__new__(cls)
        model.device = device
        model._model = None
        model._engine = None
        model._model_path = path
        model._fitted = True

        # 手动加载 checkpoint（一次性），避免 TorchInferencer 内部重复加载:
        #   TorchInferencer.__init__ 会调用 _load_checkpoint 3 次
        #   (checkpoint + load_model + _load_metadata)，每个模型 ~370MB，
        #   重复加载浪费大量 I/O。
        #   同时兼容 PyTorch 2.6+ 的 weights_only=True 默认值问题。
        checkpoint = torch.load(path, map_location=device, weights_only=False)

        # 缓存 checkpoint，让 TorchInferencer 内部的 3 次 _load_checkpoint
        # 调用都直接返回已加载的 dict，不再重复读取文件
        _orig_load_checkpoint = TorchInferencer._load_checkpoint
        TorchInferencer._load_checkpoint = lambda self, p: checkpoint

        try:
            model._inferencer = TorchInferencer(path=path, device=device)
        finally:
            TorchInferencer._load_checkpoint = _orig_load_checkpoint

        # torchvision 版本兼容: 旧版 anomalib 的 ExportableCenterCrop 只实现
        # _transform() (torchvision < 0.17 的旧约定), 但新版 torchvision >= 0.17
        # Transform.forward() 调用的是 transform()。为缺失 transform() 的类补上别名。
        _patch_transform_compat(model._inferencer.model)

        model.image_size = model._inferencer.metadata.get("image_size", [256, 256])
        if isinstance(model.image_size, (list, tuple)):
            model.image_size = model.image_size[0]

        # 从 metadata 恢复配置
        model.backbone = model._inferencer.metadata.get("backbone", "wide_resnet50_2")
        model.layers = model._inferencer.metadata.get("layers", ("layer2", "layer3"))
        model.coreset_ratio = model._inferencer.metadata.get("coreset_sampling_ratio", 0.1)
        model.num_neighbors = model._inferencer.metadata.get("num_neighbors", 9)

        print(f"[AnomalibPatchCore] 模型已加载: {path}")
        return model


# ============================================================
# 2. 测试入口
# ============================================================
if __name__ == "__main__":
    print("=== Anomalib PatchCore 封装测试 ===")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    # 测试: 用 dummy 数据训练 + 推理
    from torch.utils.data import TensorDataset, DataLoader

    # 创建 10 张 dummy 正常图像
    dummy_images = torch.rand(10, 3, 256, 256)
    dataloader = DataLoader(TensorDataset(dummy_images), batch_size=4)

    model = AnomalibPatchCore(device=device, coreset_ratio=0.5, num_neighbors=3)
    model.fit(dataloader, output_path=os.path.join(tempfile.gettempdir(), "anomalib_test_model.pt"))

    # 推理
    test_img = torch.rand(1, 3, 256, 256, device=device)
    anomaly_map, score = model.detect(test_img)
    print(f"正常样本异常分数: {score.item():.4f}")

    # 测试加载
    model2 = AnomalibPatchCore.load(
        os.path.join(tempfile.gettempdir(), "anomalib_test_model.pt"), device=device
    )
    _, score2 = model2.detect(test_img)
    print(f"重新加载后异常分数: {score2.item():.4f}")

    print("Anomalib PatchCore 封装就绪 ✓")

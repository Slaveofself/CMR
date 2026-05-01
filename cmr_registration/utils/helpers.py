"""
工具函数模块
提供设备检测、张量与NumPy数组转换等通用功能。
"""

import torch
import numpy as np


def get_device() -> torch.device:
    """
    自动检测可用设备：优先使用CUDA GPU，其次MPS(Apple Silicon)，最后CPU。
    医学图像配准中，GPU可显著加速深度学习配准的训练和推理。
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def numpy_to_tensor(array: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    """
    将NumPy数组转换为PyTorch张量，并自动添加 batch 和 channel 维度。
    输入形状: (D, H, W) 或 (H, W)
    输出形状: (1, 1, D, H, W) 或 (1, 1, H, W)
    5D张量是MONAI/PyTorch 3D医学图像处理的标准格式。
    """
    if device is None:
        device = get_device()
    tensor = torch.from_numpy(array.astype(np.float32)).to(device)
    # 确保至少3维，然后添加 batch(1) 和 channel(1) 维度
    while tensor.ndim < 3:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
    return tensor


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    将PyTorch张量转换为NumPy数组，自动去除batch和channel维度。
    将张量移到CPU并分离计算图，便于后续处理和可视化。
    """
    return tensor.detach().cpu().squeeze().numpy()

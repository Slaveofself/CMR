"""
图像归一化模块

医学图像配准中，归一化是关键预处理步骤。不同采集设备、协议和患者
产生的图像强度范围差异很大。不进行归一化会严重退化配准质量。
"""

import numpy as np


def zscore_normalize(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """
    Z-score强度归一化：(x - μ) / σ

    将图像强度标准化为零均值、单位方差。这在基于梯度的优化方法中
    尤为重要(如深度学习配准)，因为它使损失景观更加各向同性，
    有助于优化器更快收敛。

    对于CMR图像，建议使用前景掩码(mask>0)计算均值和标准差，
    避免受大面积背景区域影响导致归一化偏差。

    Args:
        image: 输入图像，任意维度
        mask: 二值前景掩码，若为None则使用全部体素
        epsilon: 防止除零的小常数

    Returns:
        归一化后的图像，与输入形状相同
    """
    if mask is not None:
        # 仅使用前景体素计算统计量
        foreground = image[mask > 0]
        if len(foreground) == 0:
            # 若无前景，回退到全局统计
            foreground = image.ravel()
        mean = foreground.mean()
        std = foreground.std()
    else:
        mean = image.mean()
        std = image.std()

    std = max(std, epsilon)  # 防止静默图像除零

    return (image - mean) / std


def minmax_normalize(
    image: np.ndarray,
    min_val: float | None = None,
    max_val: float | None = None,
) -> np.ndarray:
    """
    Min-Max归一化：将图像强度线性映射到[0, 1]区间。

    用于传统配准方法(如互信息配准)前的预处理，
    确保移动图像和固定图像具有可比较的强度范围。

    Args:
        image: 输入图像
        min_val: 最小值裁剪阈值，None时使用图像最小值
        max_val: 最大值裁剪阈值，None时使用图像最大值

    Returns:
        归一化到[0, 1]的图像
    """
    img_min = np.percentile(image, 1.0) if min_val is None else min_val
    img_max = np.percentile(image, 99.0) if max_val is None else max_val

    denom = img_max - img_min
    if denom < 1e-8:
        return np.zeros_like(image)

    normalized = (image - img_min) / denom
    return np.clip(normalized, 0.0, 1.0)

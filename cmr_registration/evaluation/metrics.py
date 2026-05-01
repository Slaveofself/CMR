"""
配准质量评估指标模块

医学图像配准的定量评估是配准算法开发和验证的核心环节。
本模块实现了两个最常用的分割重叠度量指标:

1. Dice相似系数 (Dice Similarity Coefficient, DSC):
   衡量两幅分割图像的空间重叠程度。
   DSC范围[0, 1]，1表示完美重叠，0表示无重叠。
   临床解释: DSC > 0.85 通常被认为是"良好"的配准结果。

2. 95% Hausdorff距离 (95th Percentile Hausdorff Distance):
   衡量两个分割边界之间的距离。
   使用95分位数而非最大值，排除极端离群点。
   该指标对分割边界的小范围错位特别敏感。
"""

import numpy as np
from scipy.ndimage import distance_transform_edt


def dice_coefficient(
    pred: np.ndarray, gt: np.ndarray, label: int = 1
) -> float:
    """
    计算指定标签的Dice相似系数。

    DSC = 2 × |A ∩ B| / (|A| + |B|)

    其中A和B分别为预测和真实分割中标签为label的体素集合。

    实际计算中，使用体素计数而非集合操作:
    intersection = sum((pred==label) & (gt==label))
    dice = 2 * intersection / (num_pred_label + num_gt_label)

    Args:
        pred: 预测分割标签图
        gt: 真实分割标签图（ground truth）
        label: 目标标签值（如1=LV血池, 2=心肌）

    Returns:
        Dice系数 [0, 1]
    """
    pred_mask = (pred == label).astype(np.float32)
    gt_mask = (gt == label).astype(np.float32)

    intersection = (pred_mask * gt_mask).sum()
    denominator = pred_mask.sum() + gt_mask.sum()

    if denominator < 1e-8:
        # 两个掩码都为空：完美一致（但临床上无意义）
        return 1.0
    return float(2.0 * intersection / denominator)


def hausdorff_95(
    pred: np.ndarray, gt: np.ndarray, label: int = 1, spacing: tuple[float, ...] = (1.0, 1.0, 1.0),
) -> float:
    """
    计算95分位数Hausdorff距离。

    标准Hausdorff距离:
    H(A,B) = max(h(A,B), h(B,A))
    其中 h(A,B) = max_{a∈A} min_{b∈B} ||a - b||

    95%版本: 使用表面距离的95分位数代替最大值，
    排除5%的最极端离群值（通常由分割边界噪声引起）。

    实现使用距离变换加速计算:
    1. 提取分割A和B的边界
    2. 计算每个边界点到另一个边界的最短距离(via EDT)
    3. 取所有最短距离的95分位数

    Args:
        pred: 预测分割
        gt: 真实分割
        label: 目标标签值
        spacing: 体素间距 (dz, dy, dx)，用于物理距离计算

    Returns:
        95% Hausdorff距离（mm）
    """
    pred_mask = (pred == label)
    gt_mask = (gt == label)

    if pred_mask.sum() == 0 or gt_mask.sum() == 0:
        return float("inf")

    # 提取表面点（内部体素至少有一个邻居不属于该掩码）
    pred_surface = _extract_surface(pred_mask)
    gt_surface = _extract_surface(gt_mask)

    if pred_surface.sum() == 0 or gt_surface.sum() == 0:
        return 0.0

    # 距离变换: 计算每个体素到gt表面的最短距离
    gt_distance = distance_transform_edt(~gt_surface, sampling=spacing)

    # 计算pred表面上所有点的距离
    pred_distances = gt_distance[pred_surface > 0]

    # 反向: gt表面到pred表面的距离
    pred_distance = distance_transform_edt(~pred_surface, sampling=spacing)
    gt_distances = pred_distance[gt_surface > 0]

    # 95分位数
    all_distances = np.concatenate([pred_distances, gt_distances])
    return float(np.percentile(all_distances, 95))


def _extract_surface(mask: np.ndarray) -> np.ndarray:
    """
    提取二值掩码的表面体素。

    表面体素定义：值为1且至少有一个6-邻邻居值为0的体素。
    使用形态学腐蚀实现，效率高于逐体素检查。
    """
    from scipy.ndimage import binary_erosion
    # 表面 = 原始掩码 - 腐蚀后的掩码
    interior = binary_erosion(mask, iterations=1)
    return mask & (~interior)


def compute_all_metrics(
    fixed_seg: np.ndarray,
    warped_seg: np.ndarray,
    labels: list[int] = [1, 2],
    label_names: list[str] = ["LV血池", "心肌"],
    spacing: tuple[float, ...] = (1.0, 1.0, 1.0),
) -> dict[str, float]:
    """
    计算所有配准评估指标的便捷函数。

    Args:
        fixed_seg: 固定分割标签
        warped_seg: 变形后的分割标签
        labels: 需要评估的标签列表
        label_names: 标签名称
        spacing: 体素间距

    Returns:
        指标字典，键为"指标名_标签名"
    """
    metrics = {}
    for label, name in zip(labels, label_names):
        dice = dice_coefficient(warped_seg, fixed_seg, label)
        hd95 = hausdorff_95(warped_seg, fixed_seg, label, spacing)
        metrics[f"Dice_{name}"] = dice
        metrics[f"HD95_{name}"] = hd95
    return metrics

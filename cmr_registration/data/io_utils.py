"""
数据IO模块
提供NIfTI格式医学图像的读写功能，基于nibabel库。
NIfTI是医学图像配准中最常用的文件格式，支持3D/4D数据。
"""

import nibabel as nib
import numpy as np
from pathlib import Path


def load_nifti(filepath: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    加载NIfTI文件，返回图像数据和仿射矩阵。

    NIfTI文件的仿射矩阵(affine)将体素坐标映射到世界坐标(通常是RAS+坐标系)。
    在配准过程中，保留仿射矩阵对于保持空间定位信息至关重要。

    Returns:
        image_data: (D, H, W) 或 (H, W) 的NumPy数组
        affine: 4x4 仿射变换矩阵
    """
    img = nib.load(str(filepath))
    data = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine.copy()
    return data, affine


def save_nifti(
    data: np.ndarray, affine: np.ndarray, filepath: str | Path
) -> None:
    """
    将NumPy数组保存为NIfTI文件。

    Args:
        data: 图像数据数组
        affine: 4x4仿射变换矩阵，定义体素到世界坐标的映射
        filepath: 保存路径（建议使用.nii.gz扩展名以压缩存储）
    """
    img = nib.Nifti1Image(data.astype(np.float32), affine)
    nib.save(img, str(filepath))

"""
图像重采样模块

CMR短轴图像通常具有非各向同性的体素间距（面内分辨率1-2mm，
层间距5-10mm）。重采样到各向同性间距有助于配准算法
在三个维度上均匀处理图像。

基于SimpleITK实现，支持线性插值、最近邻插值和B-spline插值。
"""

import SimpleITK as sitk
import numpy as np


def numpy_to_sitk(image: np.ndarray, spacing: tuple[float, ...] | None = None) -> sitk.Image:
    """
    将NumPy数组转换为SimpleITK Image对象。

    SimpleITK图像有原点(origin)、间距(spacing)和方向(direction)等
    空间元数据，这对保持配准的空间一致性至关重要。

    Args:
        image: NumPy数组 (D, H, W)
        spacing: 体素间距 (dz, dy, dx)，None时默认为(1.0, 1.0, 1.0)

    Returns:
        SimpleITK Image对象
    """
    if spacing is None:
        spacing = (1.0,) * image.ndim

    sitk_img = sitk.GetImageFromArray(image.astype(np.float32))
    sitk_img.SetSpacing(spacing[::-1])  # SITK使用(x,y,z)顺序，NumPy使用(z,y,x)
    return sitk_img


def sitk_to_numpy(sitk_img: sitk.Image) -> np.ndarray:
    """将SimpleITK Image转换为NumPy数组"""
    return sitk.GetArrayFromImage(sitk_img)


def resample_isotropic(
    image: sitk.Image,
    target_spacing: tuple[float, float, float] = (1.5, 1.5, 1.5),
    interpolator: int = sitk.sitkLinear,
    default_value: float = 0.0,
) -> sitk.Image:
    """
    将图像重采样到各向同性体素间距。

    在CMR配准中，将层间距(通常5-8mm)重采样到与面内分辨率相似的
    间距(如1.5mm×1.5mm×1.5mm)，确保3D配准算法在三个维度上
    受到同等对待。

    使用线性插值保留图像强度值的连续性，这对后续的互信息计算
    和深度学习配准都很重要。

    Args:
        image: 输入SimpleITK图像
        target_spacing: 目标体素间距 (x, y, z) 单位mm
        interpolator: SITK插值器类型 (线性/最近邻/B-spline)
        default_value: 超出边界的填充值

    Returns:
        重采样后的SimpleITK图像
    """
    original_spacing = np.array(image.GetSpacing())
    original_size = np.array(image.GetSize())

    # 计算新图像尺寸，保持FOV不变
    new_size = np.round(
        original_size * original_spacing / np.array(target_spacing)
    ).astype(int)

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size.tolist())
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(default_value)

    return resampler.Execute(image)


def resample_to_reference(
    moving: sitk.Image,
    reference: sitk.Image,
    interpolator: int = sitk.sitkLinear,
    default_value: float = 0.0,
) -> sitk.Image:
    """
    将移动图像重采样到参考图像的空间坐标系。

    这是配准前的关键步骤——确保两幅图像处于相同的体素网格中，
    具有相同的尺寸、间距和方向。

    Args:
        moving: 需要重采样的移动图像
        reference: 参考图像（提供目标网格定义）
        interpolator: 插值器类型
        default_value: 边界外填充值

    Returns:
        重采样后的图像
    """
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(default_value)
    return resampler.Execute(moving)

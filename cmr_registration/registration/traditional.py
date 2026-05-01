"""
传统图像配准模块

实现基于SimpleITK的两阶段CMR短轴图像配准:
1. 仿射配准 (Affine): 全局刚性+线性变换，校正平移、旋转和缩放
2. B-spline配准 (FFD): 自由形变，校正局部非刚性形变

采用多分辨率金字塔策略，从粗到细逐步优化，
这是医学图像配准的经典方法，鲁棒性强且不需要训练数据。

为什么选择互信息(Mutual Information)作为相似性度量？
- CMR图像虽然是同模态配准，但由于不同的采集设置和对比度差异，
  简单的均方误差不够鲁棒
- 互信息衡量两幅图像的统计依赖性，不假设线性强度关系
- 对于存在局部强度变化的CMR图像尤为有效
"""

import SimpleITK as sitk
import numpy as np


def _run_registration(
    fixed: sitk.Image,
    moving: sitk.Image,
    transform_type: str = "affine",
    shrink_factors: list[int] | None = None,
    smoothing_sigmas: list[float] | None = None,
    num_iterations: int = 200,
    learning_rate: float = 1.0,
    num_histogram_bins: int = 50,
    gradient_tolerance: float = 1e-6,
    grid_size: tuple[int, int, int] | None = None,
) -> sitk.Transform:
    """
    运行多分辨率配准。

    金字塔策略原理:
    - 对图像进行下采样(shrink)，在粗尺度上配准大范围错位
    - 逐步细化到原始分辨率，校正精细结构
    - 每一级的结果作为下一级的初始变换

    Args:
        fixed: 固定参考图像
        moving: 待配准的移动图像
        transform_type: "affine" 或 "bspline"
        shrink_factors: 多分辨率收缩因子
        smoothing_sigmas: 多分辨率平滑sigma
        num_iterations: 每级最大迭代次数
        learning_rate: 梯度下降学习率
        num_histogram_bins: 互信息直方图bin数
        gradient_tolerance: 梯度收敛容差
        grid_size: B-spline控制点网格（仅bspline模式）

    Returns:
        优化后的变换
    """
    if shrink_factors is None:
        shrink_factors = [4, 2, 1]
    if smoothing_sigmas is None:
        smoothing_sigmas = [3.0, 1.5, 0.0]

    reg = sitk.ImageRegistrationMethod()

    # 相似性度量: Mattes互信息
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=num_histogram_bins)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.01)

    # 优化器: 正则步长梯度下降
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=learning_rate,
        minStep=1e-5,
        numberOfIterations=num_iterations,
        gradientMagnitudeTolerance=gradient_tolerance,
    )
    reg.SetOptimizerScalesFromPhysicalShift()

    # 多分辨率金字塔
    reg.SetShrinkFactorsPerLevel(shrink_factors)
    reg.SetSmoothingSigmasPerLevel(smoothing_sigmas)

    # 初始变换
    if transform_type == "affine":
        # 使用质心对齐初始化仿射变换
        # GEOMETRY模式使用图像的二值化几何矩，对强度归一化不敏感
        initial = sitk.CenteredTransformInitializer(
            fixed, moving, sitk.AffineTransform(3),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
    elif transform_type == "bspline" and grid_size is not None:
        initial = sitk.BSplineTransformInitializer(fixed, grid_size[::-1])
    else:
        initial = sitk.AffineTransform(3)

    reg.SetInitialTransform(initial)

    return reg.Execute(fixed, moving)


class TraditionalRegistration:
    """
    传统医学图像配准器。

    使用SimpleITK实现多分辨率仿射+B-spline配准流水线。
    适用于同模态CMR短轴图像的帧间或患者间配准。
    """

    def __init__(
        self,
        num_iterations: int = 200,
        learning_rate: float = 1.0,
        num_histogram_bins: int = 50,
    ):
        self.num_iterations = num_iterations
        self.learning_rate = learning_rate
        self.num_histogram_bins = num_histogram_bins

    def register_affine(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
    ) -> sitk.AffineTransform:
        """
        仿射配准阶段。

        仿射变换包含12个自由度(3D):
        - 3个平移参数
        - 3个旋转参数
        - 3个缩放参数
        - 3个剪切参数

        使用图像矩(MOMENTS)初始化质心对齐，加速收敛。
        """
        print("  [传统配准] 阶段1: 仿射配准...")
        transform = _run_registration(
            fixed, moving,
            transform_type="affine",
            shrink_factors=[4, 2, 1],
            smoothing_sigmas=[3.0, 1.5, 0.0],
            num_iterations=self.num_iterations,
            learning_rate=self.learning_rate,
            num_histogram_bins=self.num_histogram_bins,
        )
        print(f"    仿射优化完成")
        return sitk.AffineTransform(transform)

    def register_bspline(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
        grid_size: tuple[int, int, int] = (8, 8, 8),
    ) -> sitk.BSplineTransform:
        """
        B-spline自由形变(FFD)配准阶段。

        B-spline变换在图像空间中放置控制点网格，
        通过移动这些控制点实现局部非刚性形变:
        T(x) = Σ B_i(x) · c_i
        其中B_i是B-spline基函数，c_i是控制点位移。

        Args:
            fixed: 固定参考图像
            moving: 移动图像（通常已经过仿射预对齐）
            grid_size: 控制点网格大小 (z, y, x)
        """
        print("  [传统配准] 阶段2: B-spline自由形变配准...")
        transform = _run_registration(
            fixed, moving,
            transform_type="bspline",
            grid_size=grid_size,
            shrink_factors=[2, 1],
            smoothing_sigmas=[2.0, 0.0],
            num_iterations=self.num_iterations,
            learning_rate=self.learning_rate,
            num_histogram_bins=self.num_histogram_bins,
        )
        print(f"    B-spline优化完成")
        return sitk.BSplineTransform(transform)

    def run_pipeline(
        self,
        fixed: sitk.Image,
        moving: sitk.Image,
        bspline_grid_size: tuple[int, int, int] = (8, 8, 8),
    ) -> tuple[sitk.Image, sitk.CompositeTransform]:
        """
        运行完整的传统配准流水线: 仿射 → B-spline。

        流水线设计:
        1. 仿射配准首先校正全局错位
        2. 对移动图像施加仿射变换
        3. B-spline在校正后的图像上进一步校正局部形变
        4. 组合两个变换形成最终结果

        Args:
            fixed: 固定参考图像
            moving: 待配准的移动图像
            bspline_grid_size: B-spline控制点网格尺寸

        Returns:
            warped_image: 变形后的图像
            final_transform: 复合变换(仿射+B-spline)
        """
        # 阶段1: 仿射配准
        affine_transform = self.register_affine(fixed, moving)

        # 施加仿射变换作为B-spline的预处理
        moving_affine = sitk.Resample(
            moving, fixed, affine_transform,
            sitk.sitkLinear, 0.0, moving.GetPixelID(),
        )

        # 阶段2: B-spline配准
        bspline_transform = self.register_bspline(
            fixed, moving_affine, grid_size=bspline_grid_size,
        )

        # 构建复合变换: 仿射 → B-spline
        final_composite = sitk.CompositeTransform(
            [affine_transform, bspline_transform]
        )

        # 应用复合变换得到最终配准结果
        warped_image = sitk.Resample(
            moving, fixed, final_composite,
            sitk.sitkLinear, 0.0, moving.GetPixelID(),
        )

        return warped_image, final_composite

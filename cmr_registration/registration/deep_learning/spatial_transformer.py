"""
空间变换网络 (Spatial Transformer Network, STN) 模块

STN是VoxelMorph等无监督配准方法的核心组件之一。
它使整个配准管道端到端可微分，从而可以使用基于梯度的优化。

工作原理:
1. 生成规则密集网格 (identity grid)
2. 将预测的位移场加到网格上，得到变形后的采样坐标
3. 使用双线性插值(F.grid_sample)从移动图像中采样变形后的值

通过这种方式，配准被转化为参数优化问题:
固定图像和变形后的移动图像之间的相似度被最大化。

关键点:
- 整个过程完全可微分，反向传播可直接更新网络权重
- 不需要真实变形场的标签（无监督学习）
- 双线性插值保证输出图像的平滑性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialTransformer(nn.Module):
    """
    可微分空间变换器。

    使用预测的位移场对移动图像进行变形(warping)，
    使其对齐到固定图像。该操作完全可微分，
    是无监督配准训练的基础。
    """

    def __init__(self, mode: str = "bilinear"):
        """
        Args:
            mode: 插值模式，'bilinear'用于图像，'nearest'用于分割标签
        """
        super().__init__()
        self.mode = mode

    def forward(
        self,
        src: torch.Tensor,
        flow: torch.Tensor,
    ) -> torch.Tensor:
        """
        使用位移场对源图像进行空间变形。

        Args:
            src: 源图像 (B, C, D, H, W)，C为通道数
            flow: 位移场 (B, 3, D, H, W)，3通道为(dz, dy, dx)

        Returns:
            变形后的图像 (B, C, D, H, W)

        数学原理:
        对于输出位置p_out，其对应的源图像位置为:
            p_src = p_out + flow(p_out)
        然后从src的p_src位置采样得到输出值:
            warped(p_out) = src(p_src) = src(p_out + flow(p_out))

        注意: F.grid_sample 期望的网格采用归一化坐标 [-1, 1]，
        其中-1对应左/上/前边界，1对应右/下/后边界。
        """
        # 1. 生成规则网格 (identity grid)
        B, _, D, H, W = src.shape
        grid = _generate_identity_grid(D, H, W, src.device, src.dtype)
        grid = grid.unsqueeze(0).expand(B, -1, -1, -1, -1)  # (B, D, H, W, 3)

        # 2. 将位移场加到网格上
        # flow形状: (B, 3, D, H, W) → (B, D, H, W, 3)
        flow_perm = flow.permute(0, 2, 3, 4, 1)

        # 位移场以体素为单位，需转换为归一化坐标
        # 1体素在归一化坐标中 = 2/size
        dz, dy, dx = flow_perm.chunk(3, dim=-1)
        new_z = grid[..., 0:1] + dz * (2.0 / (D - 1))
        new_y = grid[..., 1:2] + dy * (2.0 / (H - 1))
        new_x = grid[..., 2:3] + dx * (2.0 / (W - 1))
        warp_grid = torch.cat([new_x, new_y, new_z], dim=-1)

        # 3. 双线性采样
        warped = F.grid_sample(
            src, warp_grid, mode=self.mode, padding_mode="border", align_corners=True
        )

        return warped


def _generate_identity_grid(
    D: int, H: int, W: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """
    生成归一化坐标下的恒等变形网格。

    坐标范围为[-1, 1]，其中:
    - z方向: -1为第一层, 1为最后一层
    - y方向: -1为顶部, 1为底部
    - x方向: -1为左侧, 1为右侧

    Returns:
        网格张量 (D, H, W, 3)，最后一维为(x, y, z)归一化坐标
    """
    zz = torch.linspace(-1, 1, D, device=device, dtype=dtype)
    yy = torch.linspace(-1, 1, H, device=device, dtype=dtype)
    xx = torch.linspace(-1, 1, W, device=device, dtype=dtype)

    grid_z, grid_y, grid_x = torch.meshgrid(zz, yy, xx, indexing="ij")
    grid = torch.stack([grid_x, grid_y, grid_z], dim=-1)  # (D, H, W, 3)

    return grid


def warp_image(
    image: torch.Tensor, flow: torch.Tensor
) -> torch.Tensor:
    """
    使用位移场对图像进行变形的便捷函数。
    使用双线性插值，适合图像强度值。
    """
    transformer = SpatialTransformer(mode="bilinear")
    return transformer(image, flow)


def warp_segmentation(
    seg: torch.Tensor, flow: torch.Tensor
) -> torch.Tensor:
    """
    使用位移场对分割标签进行变形的便捷函数。
    使用最近邻插值，保持离散标签值不变。
    """
    transformer = SpatialTransformer(mode="nearest")
    return transformer(seg, flow)

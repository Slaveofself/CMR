"""
深度学习配准训练器模块

实现VoxelMorph风格的无监督配准训练:
- 相似性损失: 局部归一化互相关(NCC)，衡量变形后图像与固定图像的相似度
- 正则化损失: 位移场空间梯度的L2范数，鼓励平滑变形

无监督学习的优势:
- 不需要真实变形场标签（难以获取）
- 直接从图像相似度学习配准变换
- 端到端可微分训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


class NCCLoss(nn.Module):
    """
    局部归一化互相关 (Normalized Cross-Correlation) 损失。

    NCC衡量两幅图像局部块的线性相关程度，比均方误差(MSE)对
    强度偏移更鲁棒。其公式为:

    NCC(I, J) = Σ_p [ (Σ_{p∈w}(I_p - Ī_w)(J_p - J̄_w)) / (σ_Iw · σ_Jw + ε) ]

    其中w是以p为中心的局部窗口，Ī_w和σ_Iw是窗口内的均值和标准差。

    对于单模态CMR配准，NCC是优秀的相似性度量:
    - 对局部强度变化不敏感
    - 处理不同采集间的对比度差异
    - 比互信息计算更高效（适合深度学习）

    配准损失定义为: L_sim = 1 - NCC (最小化差异)
    """

    def __init__(self, window_size: int = 9):
        super().__init__()
        self.window_size = window_size
        self.window_volume = window_size ** 3

    def forward(
        self, warped: torch.Tensor, fixed: torch.Tensor
    ) -> torch.Tensor:
        """
        计算NCC损失。

        Args:
            warped: 变形后的移动图像 (B, 1, D, H, W)
            fixed: 固定参考图像 (B, 1, D, H, W)

        Returns:
            NCC损失标量: 1 - NCC，值越小配准越好
        """
        # 计算局部均值（通过平均池化实现）
        kernel = torch.ones(
            1, 1, self.window_size, self.window_size, self.window_size,
            device=fixed.device, dtype=fixed.dtype,
        ) / self.window_volume

        # 局部均值
        fixed_mean = F.conv3d(fixed, kernel, padding=self.window_size // 2)
        warped_mean = F.conv3d(warped, kernel, padding=self.window_size // 2)

        # 局部去均值
        fixed_demean = fixed - fixed_mean
        warped_demean = warped - warped_mean

        # 局部方差和协方差
        fixed_var = F.conv3d(
            fixed_demean ** 2, kernel, padding=self.window_size // 2
        )
        warped_var = F.conv3d(
            warped_demean ** 2, kernel, padding=self.window_size // 2
        )
        cov = F.conv3d(
            fixed_demean * warped_demean, kernel, padding=self.window_size // 2
        )

        # NCC = cov / sqrt(var_fixed * var_warped)
        # 分母加小常数防止除零
        ncc = cov / (torch.sqrt(fixed_var * warped_var) + 1e-8)

        # 损失 = 1 - NCC平均值（最小化差异）
        return 1.0 - ncc.mean()


class DiffusionRegularizer(nn.Module):
    """
    位移场扩散正则化损失。

    计算位移场空间梯度的L2范数，惩罚不光滑的变形:

    L_smooth = ||∇u||² = Σ (∂u/∂x)² + (∂u/∂y)² + (∂u/∂z)²

    这确保:
    1. 变形场是平滑的，避免网格折叠
    2. 相邻体素有相似的位移，符合物理约束
    3. 防止过拟合到噪声

    λ参数控制平滑程度:
    - λ太大: 变形不足，配准不充分
    - λ太小: 变形过度，可能产生不合理的折叠
    """

    def __init__(self):
        super().__init__()

    def forward(self, flow: torch.Tensor) -> torch.Tensor:
        """
        计算位移场的扩散正则化。

        Args:
            flow: 位移场 (B, 3, D, H, W)

        Returns:
            正则化损失标量
        """
        # 计算各方向的梯度
        dz = torch.abs(flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :])
        dy = torch.abs(flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :])
        dx = torch.abs(flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1])

        return dz.mean() + dy.mean() + dx.mean()


def train(
    model: nn.Module,
    fixed: torch.Tensor,
    moving: torch.Tensor,
    num_epochs: int = 200,
    learning_rate: float = 1e-3,
    lambda_smooth: float = 1.0,
    verbose: bool = True,
) -> list[float]:
    """
    对单对图像进行VoxelMorph无监督配准训练。

    由于医学图像配准通常针对特定图像对，
    这里使用单对训练模式（实际应用中可使用多对批量训练）。

    训练目标:
    L_total = L_NCC(warped_moving, fixed) + λ * L_smooth(flow)

    其中:
    - L_NCC驱使变形后的移动图像与固定图像相似
    - L_smooth确保变形场平滑合理
    - λ平衡配准精度与变形平滑性

    Args:
        model: VoxelMorph网络
        fixed: 固定图像 (1, 1, D, H, W)
        moving: 移动图像 (1, 1, D, H, W)
        num_epochs: 训练轮数（单对图像通常200-500轮）
        learning_rate: 学习率
        lambda_smooth: 平滑正则化权重
            减小此值可获得更精细的变形但可能产生不连续
            增大此值可获得更平滑但可能欠配准
        verbose: 是否显示进度条

    Returns:
        损失历史列表，用于绘制损失曲线
    """
    device = fixed.device
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    sim_loss_fn = NCCLoss(window_size=7)
    smooth_loss_fn = DiffusionRegularizer()

    # 空间变换器用于变形移动图像
    from .spatial_transformer import warp_image
    transformer = warp_image

    loss_history = []

    iterator = tqdm(range(num_epochs), desc="  [DL训练]", disable=not verbose)
    for epoch in iterator:
        optimizer.zero_grad()

        # 前向传播: 预测位移场
        flow = model(fixed, moving)

        # 变形移动图像
        warped_moving = transformer(moving, flow)

        # 相似性损失
        sim_loss = sim_loss_fn(warped_moving, fixed)

        # 平滑正则化
        smooth_loss = smooth_loss_fn(flow)

        # 总损失
        total_loss = sim_loss + lambda_smooth * smooth_loss

        # 反向传播
        total_loss.backward()
        optimizer.step()

        loss_history.append(total_loss.item())

        if verbose and (epoch % 40 == 0 or epoch == num_epochs - 1):
            iterator.set_postfix_str(
                f"总损失: {total_loss.item():.4f} | "
                f"NCC: {sim_loss.item():.4f} | "
                f"平滑: {smooth_loss.item():.4f}"
            )

    return loss_history


def validate(
    model: nn.Module,
    fixed: torch.Tensor,
    moving: torch.Tensor,
    fixed_seg: torch.Tensor,
    moving_seg: torch.Tensor,
) -> dict[str, float]:
    """
    在分割标签上验证配准质量。

    配准后的移动分割标签与固定分割标签的Dice系数
    是衡量配准质量的黄金标准。

    Args:
        model: 训练好的VoxelMorph网络
        fixed: 固定图像
        moving: 移动图像
        fixed_seg: 固定分割标签
        moving_seg: 移动分割标签

    Returns:
        包含各项评估指标的字典
    """
    from .spatial_transformer import warp_segmentation

    model.eval()
    with torch.no_grad():
        flow = model(fixed, moving)
        warped_seg = warp_segmentation(moving_seg, flow)

    # 计算Dice系数（简化版，完整版在evaluation/metrics.py）
    fixed_np = fixed_seg.squeeze().cpu().numpy()
    warped_np = warped_seg.squeeze().cpu().numpy()

    metrics = {}
    for cls_idx, cls_name in [(1, "LV血池"), (2, "心肌")]:
        fg = (fixed_np == cls_idx).astype(np.float32)
        wg = (warped_np == cls_idx).astype(np.float32)
        intersection = (fg * wg).sum()
        dice = 2.0 * intersection / (fg.sum() + wg.sum() + 1e-8)
        metrics[f"Dice_{cls_name}"] = float(dice)

    # 初始Dice（配准前）
    moving_np = moving_seg.squeeze().cpu().numpy()
    for cls_idx, cls_name in [(1, "LV血池"), (2, "心肌")]:
        fg = (fixed_np == cls_idx).astype(np.float32)
        mg = (moving_np == cls_idx).astype(np.float32)
        intersection = (fg * mg).sum()
        dice_before = 2.0 * intersection / (fg.sum() + mg.sum() + 1e-8)
        metrics[f"Dice_before_{cls_name}"] = float(dice_before)

    return metrics

"""
配准结果可视化模块

提供多种可视化方法来直观评估图像配准质量:

1. 并列对比图: 固定/移动/变形后图像并排显示
2. 彩色覆盖图: 固定图像（红色通道）+ 变形后图像（绿色通道）
   配准良好时呈现均匀的黄色（红+绿=黄）
   错位区域呈现红/绿条纹
3. 棋盘格图: 交替显示固定和变形后的图像块
   边界连续性反映配准精度
4. 变形场可视化: 矢量图和Jacobian行列式图
   检测非物理变形（折叠/撕裂）
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec


def plot_registration_result(
    fixed: np.ndarray,
    moving: np.ndarray,
    warped: np.ndarray,
    slice_idx: int | None = None,
    titles: list[str] | None = None,
    figsize: tuple[int, int] = (14, 5),
) -> Figure:
    """
    并列对比显示配准结果。

    三列布局: 固定图像 | 移动图像(配准前) | 变形后图像(配准后)
    理想情况下，第三列应与第一列高度相似。

    Args:
        fixed: 固定参考图像 (D, H, W)
        moving: 移动图像(配准前) (D, H, W)
        warped: 变形后的移动图像 (D, H, W)
        slice_idx: 显示的切片索引，None时取中间切片
        titles: 三个子图的标题
        figsize: 图像尺寸

    Returns:
        matplotlib Figure对象
    """
    if slice_idx is None:
        slice_idx = fixed.shape[0] // 2

    if titles is None:
        titles = ["固定图像 (Fixed)", "移动图像 (Moving)", "配准结果 (Warped)"]

    slice_fixed = fixed[slice_idx]
    slice_moving = moving[slice_idx]
    slice_warped = warped[slice_idx]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for ax, img, title in zip(axes, [slice_fixed, slice_moving, slice_warped], titles):
        im = ax.imshow(img, cmap="gray", origin="lower")
        ax.set_title(title, fontsize=12)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig


def plot_overlay(
    fixed: np.ndarray,
    warped: np.ndarray,
    slice_idx: int | None = None,
    alpha: float = 0.5,
    figsize: tuple[int, int] = (8, 8),
) -> Figure:
    """
    彩色覆盖图可视化。

    固定图像 → 红色通道
    变形后图像 → 绿色通道

    颜色解读:
    - 黄色: 两幅图像重合良好（配准成功区域）
    - 红色: 仅有固定图像的结构（错位区域）
    - 绿色: 仅有变形后图像的结构（错位区域）

    这是临床中常用的定性配准评估方法。
    """
    if slice_idx is None:
        slice_idx = fixed.shape[0] // 2

    slice_fixed = fixed[slice_idx]
    slice_warped = warped[slice_idx]

    # 归一化到[0, 1]便于彩色显示
    slice_fixed = _normalize_for_display(slice_fixed)
    slice_warped = _normalize_for_display(slice_warped)

    overlay = np.zeros((*slice_fixed.shape, 3), dtype=np.float32)
    overlay[..., 0] = slice_fixed * (1 - alpha / 2)   # 红色: 固定图像
    overlay[..., 1] = slice_warped * (1 - alpha / 2)  # 绿色: 变形后图像

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(overlay, origin="lower")
    ax.set_title("彩色覆盖图 (红: Fixed, 绿: Warped, 黄: 重合)", fontsize=12)
    ax.axis("off")

    fig.tight_layout()
    return fig


def plot_checkerboard(
    fixed: np.ndarray,
    warped: np.ndarray,
    slice_idx: int | None = None,
    grid_size: int = 8,
    figsize: tuple[int, int] = (8, 8),
) -> Figure:
    """
    棋盘格可视化。

    将图像分割为grid_size×grid_size的棋盘格，
    交替显示固定图像和变形后图像的像素。

    配准良好时，解剖结构在棋盘格边界处连续过渡；
    配准不良时，边界处出现明显的不连续/断裂。
    """
    if slice_idx is None:
        slice_idx = fixed.shape[0] // 2

    h, w = fixed.shape[1], fixed.shape[2]
    slice_fixed = fixed[slice_idx]
    slice_warped = warped[slice_idx]

    slice_fixed = _normalize_for_display(slice_fixed)
    slice_warped = _normalize_for_display(slice_warped)

    # 生成棋盘掩码
    checkerboard = np.zeros((h, w), dtype=bool)
    block_h = h // grid_size
    block_w = w // grid_size
    for i in range(grid_size):
        for j in range(grid_size):
            if (i + j) % 2 == 0:
                r_start, r_end = i * block_h, min((i + 1) * block_h, h)
                c_start, c_end = j * block_w, min((j + 1) * block_w, w)
                checkerboard[r_start:r_end, c_start:c_end] = True

    # 棋盘格混叠
    combined = np.where(checkerboard, slice_fixed, slice_warped)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(combined, cmap="gray", origin="lower")
    ax.set_title(
        f"棋盘格图 ({grid_size}×{grid_size} 网格, 交替显示Fixed/Warped)", fontsize=12
    )
    ax.axis("off")

    fig.tight_layout()
    return fig


def plot_deformation_field(
    flow: np.ndarray,
    slice_idx: int | None = None,
    grid_spacing: int = 8,
    figsize: tuple[int, int] = (12, 5),
) -> Figure:
    """
    位移场可视化。

    左图: 位移矢量场（箭头图）
    - 箭头方向表示位移方向
    - 箭头长度表示位移大小

    右图: Jacobian行列式图
    - J > 1: 局部膨胀
    - J < 1: 局部收缩
    - J < 0: 非物理折叠（应避免！）

    Jacobian行列式J = det(∇φ) 衡量局部体积变化。
    在合理的医学配准中，J应始终为正（保持拓扑结构）。
    """
    if slice_idx is None:
        slice_idx = flow.shape[1] // 2

    if flow.shape[0] != 3:
        raise ValueError(f"位移场第一维应为3(dz,dy,dx)，实际为{flow.shape[0]}")

    d, h, w = flow.shape[1:]
    flow_slice = flow[:, slice_idx, :, :]  # (3, H, W)
    dy = flow_slice[1]  # y方向位移
    dx = flow_slice[2]  # x方向位移

    # 计算Jacobian行列式
    jacobian = _compute_jacobian_determinant(flow)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # 位移矢量场
    ax = axes[0]
    yy, xx = np.mgrid[0:h:grid_spacing, 0:w:grid_spacing]
    dy_sub = dy[::grid_spacing, ::grid_spacing]
    dx_sub = dx[::grid_spacing, ::grid_spacing]
    ax.quiver(xx, yy, dx_sub, dy_sub, angles="xy", scale_units="xy", scale=0.5)
    ax.set_title(f"位移矢量场 (切片 {slice_idx})", fontsize=12)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.invert_yaxis()
    ax.set_aspect("equal")

    # Jacobian行列式
    ax = axes[1]
    jac_slice = jacobian[slice_idx]
    im = ax.imshow(jac_slice, cmap="RdBu_r", origin="lower", vmin=0.5, vmax=1.5)
    ax.set_title(f"Jacobian行列式 (切片 {slice_idx})\n红:膨胀 蓝:收缩", fontsize=12)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig


def plot_loss_curve(
    loss_history: list[float],
    figsize: tuple[int, int] = (8, 4),
) -> Figure:
    """绘制配准训练的损失曲线。"""
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(loss_history, color="steelblue", linewidth=1.5)
    ax.set_xlabel("迭代次数", fontsize=11)
    ax.set_ylabel("总损失", fontsize=11)
    ax.set_title("DL配准训练损失曲线", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, len(loss_history) - 1)
    fig.tight_layout()
    return fig


def _normalize_for_display(image: np.ndarray) -> np.ndarray:
    """将图像归一化到[0,1]用于显示。"""
    img = image.astype(np.float32)
    p1, p99 = np.percentile(img, 1.0), np.percentile(img, 99.0)
    denom = p99 - p1
    if denom < 1e-8:
        return np.zeros_like(img)
    return np.clip((img - p1) / denom, 0.0, 1.0)


def _compute_jacobian_determinant(flow: np.ndarray) -> np.ndarray:
    """
    计算位移场的Jacobian行列式。

    J(p) = det(I + ∇φ(p))

    其中∇φ(p)是位移场φ在点p的Jacobian矩阵。
    J > 0: 变换保持拓扑（正向体积变化）
    J = 1: 无体积变化
    J < 0: 非物理折叠（配准失败标志）

    Args:
        flow: 位移场 (3, D, H, W)

    Returns:
        Jacobian行列式体 (D, H, W)
    """
    flow = flow.astype(np.float64)
    d, h, w = flow.shape[1:]

    # 计算位移场的空间梯度（中心差法）
    grad = np.zeros((3, 3, d, h, w), dtype=np.float64)  # (∂φ_i/∂x_j)

    for i in range(3):  # 位移分量 dz, dy, dx
        # z方向梯度
        if d >= 3:
            grad[i, 0, 1:-1, :, :] = (flow[i, 2:, :, :] - flow[i, :-2, :, :]) / 2.0
        else:
            grad[i, 0, :, :, :] = 0
        # y方向梯度
        if h >= 3:
            grad[i, 1, :, 1:-1, :] = (flow[i, :, 2:, :] - flow[i, :, :-2, :]) / 2.0
        # x方向梯度
        if w >= 3:
            grad[i, 2, :, :, 1:-1] = (flow[i, :, :, 2:] - flow[i, :, :, :-2]) / 2.0

    # J = det(I + J_φ)，对于每个体素
    # J_φ = [∂φ_z/∂z, ∂φ_z/∂y, ∂φ_z/∂x;
    #        ∂φ_y/∂z, ∂φ_y/∂y, ∂φ_y/∂x;
    #        ∂φ_x/∂z, ∂φ_x/∂y, ∂φ_x/∂x]
    jacobian = np.ones((d, h, w), dtype=np.float64)
    for z in range(d):
        for y in range(h):
            for x in range(w):
                J_phi = grad[:, :, z, y, x]  # 3x3
                J_total = np.eye(3) + J_phi
                jacobian[z, y, x] = np.linalg.det(J_total)

    return jacobian.astype(np.float32)

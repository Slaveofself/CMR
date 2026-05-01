"""
CMR 短轴心脏磁共振图像配准 - 主程序入口

本程序演示完整的CMR图像配准流程，包含:

1. 合成CMR数据生成
   - 模拟心脏短轴切片的左心室(LV)和右心室(RV)解剖结构
   - 生成固定图像(fixed)和移动图像(moving)配准对
   - 施加已知的仿射+TPS变形，产生真实位移场（仅供合成数据评估）

2. 预处理
   - Z-score强度归一化: 消除图像间的强度差异
   - 各向同性重采样: 统一层间距与面内分辨率

3. 传统配准 (SimpleITK)
   - 阶段1: 仿射配准（互信息度量 + 多分辨率金字塔）
   - 阶段2: B-spline自由形变配准（局部非刚性对齐）

4. 深度学习配准 (简化VoxelMorph)
   - UNet架构输出密集位移场
   - 空间变换网络(STN)实现可微分变形
   - 无监督训练（NCC损失 + 平滑正则化）

5. 定量评估
   - Dice相似系数（衡量分割重叠）
   - 95% Hausdorff距离（衡量边界精度）

6. 可视化
   - 并列对比图（固定/移动/配准结果）
   - 彩色覆盖图（红/绿融合）
   - 棋盘格图（结构连续性检查）
   - 位移场可视化（矢量和Jacobian行列式）

临床背景:
CMR短轴图像是心脏功能评估的金标准。由于不同的屏气采集，
图像间存在运动伪影和空间错位。精确的图像配准是实现
心功能定量分析(射血分数、室壁运动)的关键预处理步骤。
"""

import sys
import os

# 将项目根目录添加到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import SimpleITK as sitk
import matplotlib.pyplot as plt

from cmr_registration.data.synthetic import generate_fixed_volume, apply_random_deformation
from cmr_registration.preprocessing.normalizer import zscore_normalize, minmax_normalize
from cmr_registration.preprocessing.resampler import numpy_to_sitk, sitk_to_numpy
from cmr_registration.registration.traditional import TraditionalRegistration
from cmr_registration.registration.deep_learning.network import VoxelMorphSimplified
from cmr_registration.registration.deep_learning.spatial_transformer import warp_image, warp_segmentation
from cmr_registration.registration.deep_learning.trainer import train, validate
from cmr_registration.evaluation.metrics import compute_all_metrics, dice_coefficient
from cmr_registration.evaluation.visualizer import (
    plot_registration_result, plot_overlay, plot_checkerboard,
    plot_deformation_field, plot_loss_curve,
)
from cmr_registration.utils.helpers import get_device, numpy_to_tensor, tensor_to_numpy


def main():
    print("=" * 70)
    print("  CMR 短轴心脏磁共振图像配准系统")
    print("  Cardiac MR Short-Axis Image Registration")
    print("=" * 70)

    # 检测设备
    device = get_device()
    print(f"\n[设备] 使用: {device}")

    # ====================================================================
    # 第一部分: 合成CMR数据生成
    # ====================================================================
    print("\n" + "-" * 50)
    print("[步骤1] 合成CMR短轴数据生成")
    print("-" * 50)

    print("  生成12层短轴切片(128×128)模拟CMR堆栈...")
    print("  解剖模拟: LV血池(高信号 ~200) + 心肌(中信号 ~150) + RV血池(~120)")

    # 生成固定图像（参考模板）
    fixed_vol, fixed_seg = generate_fixed_volume(
        num_slices=12, in_plane_shape=(128, 128)
    )
    print(f"  固定图像形状: {fixed_vol.shape}, 强度范围: [{fixed_vol.min():.1f}, {fixed_vol.max():.1f}]")
    print(f"  固定分割形状: {fixed_seg.shape}, 标签: {np.unique(fixed_seg)}")

    # 施加随机变形，生成移动图像
    print("\n  对固定图像施加随机仿射+TPS变形生成移动图像...")
    print("  (模拟不同屏气采集间的空间错位)")
    moving_vol, moving_seg, affine_mat, tps_field, gt_warp = apply_random_deformation(
        fixed_vol, fixed_seg,
        max_translation=6.0,
        max_rotation_deg=8.0,
        max_scale=0.10,
        tps_displacement=3.0,
    )
    print(f"  移动图像形状: {moving_vol.shape}, 强度范围: [{moving_vol.min():.1f}, {moving_vol.max():.1f}]")
    print(f"  真实位移场范围: dz [{gt_warp[0].min():.1f}, {gt_warp[0].max():.1f}], "
          f"dy [{gt_warp[1].min():.1f}, {gt_warp[1].max():.1f}], "
          f"dx [{gt_warp[2].min():.1f}, {gt_warp[2].max():.1f}]")

    # 配准前Dice（基线）
    dice_before_lv = dice_coefficient(moving_seg, fixed_seg, label=1)
    dice_before_myo = dice_coefficient(moving_seg, fixed_seg, label=2)
    print(f"  配准前基线 Dice (LV血池): {dice_before_lv:.4f}")
    print(f"  配准前基线 Dice (心肌):    {dice_before_myo:.4f}")

    # ====================================================================
    # 第二部分: 预处理
    # ====================================================================
    print("\n" + "-" * 50)
    print("[步骤2] 图像预处理")
    print("-" * 50)

    # Z-score归一化（用于深度学习）
    print("  Z-score强度归一化...")
    fixed_norm = zscore_normalize(fixed_vol)
    moving_norm = zscore_normalize(moving_vol)
    print(f"  归一化后 Fixed: 均值={fixed_norm.mean():.3f}, 标准差={fixed_norm.std():.3f}")
    print(f"  归一化后 Moving: 均值={moving_norm.mean():.3f}, 标准差={moving_norm.std():.3f}")

    # MinMax归一化到[0,1]（用于传统配准，SimpleITK互信息需要正值）
    print("  MinMax归一化 [0,1]（用于传统配准）...")
    fixed_mm = minmax_normalize(fixed_vol)
    moving_mm = minmax_normalize(moving_vol)

    # 转换为SimpleITK格式（用于传统配准）
    fixed_sitk = numpy_to_sitk(fixed_mm, spacing=(5.0, 1.5, 1.5))  # CMR典型间距
    moving_sitk = numpy_to_sitk(moving_mm, spacing=(5.0, 1.5, 1.5))

    print(f"  体素间距: (z=5.0mm, y=1.5mm, x=1.5mm) — 典型CMR短轴参数")

    # ====================================================================
    # 第三部分: 传统配准
    # ====================================================================
    print("\n" + "-" * 50)
    print("[步骤3] 传统配准 (SimpleITK 仿射 + B-spline)")
    print("-" * 50)

    reg = TraditionalRegistration(
        num_histogram_bins=50,
        learning_rate=1.0,
        num_iterations=200,
    )

    warped_sitk, composite_transform = reg.run_pipeline(
        fixed_sitk, moving_sitk,
        bspline_grid_size=(8, 8, 8),
    )

    # 变形移动分割标签用于评估
    # 将分割标签放到与fixed_sitk相同的空间参考系中
    moving_seg_sitk = numpy_to_sitk(moving_seg.astype(np.float32))
    moving_seg_sitk.CopyInformation(fixed_sitk)

    # 应用复合变换(最近邻插值保持标签类别)
    warped_seg_traditional_sitk = sitk.Resample(
        moving_seg_sitk, composite_transform,
        sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8,
    )
    warped_seg_traditional = sitk_to_numpy(warped_seg_traditional_sitk).astype(np.int32)

    # 变形图像
    warped_traditional = sitk_to_numpy(warped_sitk)

    # 评估传统配准
    metrics_traditional = compute_all_metrics(
        fixed_seg, warped_seg_traditional,
        spacing=(5.0, 1.5, 1.5),
    )
    print(f"\n  传统配准结果:")
    print(f"    Dice (LV血池): {metrics_traditional['Dice_LV血池']:.4f}")
    print(f"    Dice (心肌):    {metrics_traditional['Dice_心肌']:.4f}")
    print(f"    HD95 (LV血池): {metrics_traditional['HD95_LV血池']:.2f} mm")
    print(f"    HD95 (心肌):    {metrics_traditional['HD95_心肌']:.2f} mm")

    # ====================================================================
    # 第四部分: 深度学习配准 (简化VoxelMorph)
    # ====================================================================
    print("\n" + "-" * 50)
    print("[步骤4] 深度学习配准 (简化VoxelMorph)")
    print("-" * 50)

    # 转换数据为PyTorch张量
    fixed_tensor = numpy_to_tensor(fixed_norm, device)
    moving_tensor = numpy_to_tensor(moving_norm, device)
    fixed_seg_tensor = numpy_to_tensor(fixed_seg.astype(np.float32), device)
    moving_seg_tensor = numpy_to_tensor(moving_seg.astype(np.float32), device)

    print(f"  固定张量形状: {tuple(fixed_tensor.shape)} (B,C,D,H,W)")
    print(f"  移动张量形状: {tuple(moving_tensor.shape)} (B,C,D,H,W)")

    # 创建VoxelMorph网络
    model = VoxelMorphSimplified(init_channels=16, flow_multiplier=10.0)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  网络参数量: {total_params:,}")

    # 训练
    print(f"\n  开始无监督配准训练 ({200} 轮)...")
    print(f"  相似性损失: 局部归一化互相关(NCC)")
    print(f"  正则化损失: 位移场扩散正则化(λ=1.0)")

    loss_history = train(
        model, fixed_tensor, moving_tensor,
        num_epochs=200,
        learning_rate=1e-3,
        lambda_smooth=1.0,
        verbose=True,
    )

    # 验证
    print("\n  DL配准验证...")
    metrics_dl = validate(
        model, fixed_tensor, moving_tensor,
        fixed_seg_tensor, moving_seg_tensor,
    )
    print(f"    Dice (LV血池, 配准前): {metrics_dl['Dice_before_LV血池']:.4f}")
    print(f"    Dice (LV血池, 配准后): {metrics_dl['Dice_LV血池']:.4f}")
    print(f"    Dice (心肌, 配准前):    {metrics_dl['Dice_before_心肌']:.4f}")
    print(f"    Dice (心肌, 配准后):    {metrics_dl['Dice_心肌']:.4f}")

    # 生成DL变形结果
    model.eval()
    with torch.no_grad():
        flow_dl = model(fixed_tensor, moving_tensor)
        warped_dl_tensor = warp_image(moving_tensor, flow_dl)
        warped_seg_dl_tensor = warp_segmentation(moving_seg_tensor, flow_dl)

    warped_dl = tensor_to_numpy(warped_dl_tensor)
    warped_seg_dl = tensor_to_numpy(warped_seg_dl_tensor).astype(np.int32)
    flow_dl_np = tensor_to_numpy(flow_dl)  # (3, D, H, W)

    print(f"  DL位移场范围: dz [{flow_dl_np[0].min():.2f}, {flow_dl_np[0].max():.2f}], "
          f"dy [{flow_dl_np[1].min():.2f}, {flow_dl_np[1].max():.2f}], "
          f"dx [{flow_dl_np[2].min():.2f}, {flow_dl_np[2].max():.2f}]")

    # ====================================================================
    # 第五部分: 结果汇总
    # ====================================================================
    print("\n" + "=" * 70)
    print("  配准结果汇总")
    print("=" * 70)

    print(f"\n{'指标':<25} {'配准前':>10} {'传统配准':>10} {'DL配准':>10}")
    print("-" * 57)
    print(f"{'Dice LV血池':<25} {dice_before_lv:>10.4f} {metrics_traditional['Dice_LV血池']:>10.4f} {metrics_dl['Dice_LV血池']:>10.4f}")
    print(f"{'Dice 心肌':<25} {dice_before_myo:>10.4f} {metrics_traditional['Dice_心肌']:>10.4f} {metrics_dl['Dice_心肌']:>10.4f}")
    print(f"{'HD95 LV血池 (mm)':<25} {'---':>10} {metrics_traditional['HD95_LV血池']:>10.2f} {'---':>10}")
    print(f"{'HD95 心肌 (mm)':<25} {'---':>10} {metrics_traditional['HD95_心肌']:>10.2f} {'---':>10}")

    # Dice改善
    dl_improve_lv = (metrics_dl['Dice_LV血池'] - dice_before_lv) * 100
    trad_improve_lv = (metrics_traditional['Dice_LV血池'] - dice_before_lv) * 100
    print(f"\n  LV血池Dice提升: 传统 {trad_improve_lv:+.1f}%, DL {dl_improve_lv:+.1f}%")

    # ====================================================================
    # 第六部分: 可视化
    # ====================================================================
    print("\n" + "-" * 50)
    print("[步骤5] 结果可视化")
    print("-" * 50)

    slice_idx = fixed_norm.shape[0] // 2  # 中间切片

    # 1. 传统配准结果
    print("  生成: 传统配准对比图...")
    fig1 = plot_registration_result(
        fixed_norm, moving_norm, warped_traditional,
        slice_idx=slice_idx,
        titles=["Fixed (参考)", "Moving (配准前)", "传统配准结果"],
    )
    fig1.savefig("registration_traditional.png", dpi=150, bbox_inches="tight")

    # 2. DL配准结果
    print("  生成: DL配准对比图...")
    fig2 = plot_registration_result(
        fixed_norm, moving_norm, warped_dl,
        slice_idx=slice_idx,
        titles=["Fixed (参考)", "Moving (配准前)", "DL配准结果"],
    )
    fig2.savefig("registration_dl.png", dpi=150, bbox_inches="tight")

    # 3. 彩色覆盖图
    print("  生成: 彩色覆盖对比图...")
    fig3 = plot_overlay(fixed_norm, warped_traditional, slice_idx=slice_idx)
    fig3.suptitle("传统配准 - 彩色覆盖", fontsize=14)

    fig4 = plot_overlay(fixed_norm, warped_dl, slice_idx=slice_idx)
    fig4.suptitle("DL配准 - 彩色覆盖", fontsize=14)

    # 4. 棋盘格图
    print("  生成: 棋盘格对比图...")
    fig5 = plot_checkerboard(fixed_norm, warped_traditional, slice_idx=slice_idx)
    fig5.suptitle("传统配准 - 棋盘格", fontsize=14)

    fig6 = plot_checkerboard(fixed_norm, warped_dl, slice_idx=slice_idx)
    fig6.suptitle("DL配准 - 棋盘格", fontsize=14)

    # 5. DL位移场
    print("  生成: DL位移场可视化...")
    fig7 = plot_deformation_field(flow_dl_np, slice_idx=slice_idx)

    # 6. 损失曲线
    print("  生成: DL训练损失曲线...")
    fig8 = plot_loss_curve(loss_history)

    # 保存所有图像
    print("\n  保存可视化结果...")
    for i, (fig, name) in enumerate([
        (fig1, "registration_traditional"),
        (fig3, "overlay_traditional"),
        (fig4, "overlay_dl"),
        (fig5, "checkerboard_traditional"),
        (fig6, "checkerboard_dl"),
        (fig7, "deformation_field_dl"),
        (fig8, "loss_curve"),
    ]):
        fname = f"{name}.png"
        # 某些图已保存，跳过
        if fname not in ["registration_traditional.png"]:
            fig.savefig(fname, dpi=150, bbox_inches="tight")

    print("  可视化结果已保存为PNG文件")

    print("\n" + "=" * 70)
    print("  配准流程完成!")
    print("=" * 70)

    # 不阻塞，但显示图形窗口（交互环境）
    plt.show(block=False)
    input("\n按Enter键退出...")


if __name__ == "__main__":
    main()

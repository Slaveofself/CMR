"""
合成CMR短轴数据生成模块

由于真实的CMR DICOM数据受伦理和隐私限制不易获取，本模块生成具有
真实心脏短轴图像特征的合成数据用于配准算法的开发和验证。

合成图像模拟以下解剖结构:
- 左心室血池（LV Blood Pool）：图像中央的明亮圆形区域，强度约200
- 左心室心肌（Myocardium）：血池外围的灰色环形区域，强度约150
- 背景组织：低强度区域，包含肺部空气(暗)和胸壁组织(中等)，强度5-50

同时还生成对应的分割标签(血池=1, 心肌=2, 背景=0)用于配准质量评估。

配准场景:
- 固定图像(fixed): 参考模板
- 移动图像(moving): 经过随机形变的图像，需配准到fixed
- 真实位移场: 用于定量评估配准精度（合成数据的独特优势）
"""

import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter


def _create_cmr_slice(
    shape: tuple[int, int] = (128, 128),
    lv_center: tuple[float, float] | None = None,
    lv_radius: float = 20.0,
    myo_thickness: float = 8.0,
    rv_center: tuple[float, float] | None = None,
    rv_radius: float = 15.0,
) -> np.ndarray:
    """
    生成单层CMR短轴切片的合成图像。

    模拟左心室(LV)和右心室(RV)的解剖结构:
    - LV: 中心圆形血池(高信号) + 环形心肌(中等信号)
    - RV: 新月形血池(中等信号) + 薄心肌壁
    背景模拟肺组织和胸壁的不均匀信号。

    心脏磁共振中，血池在亮血序列(如bSSFP)中呈高信号，
    心肌呈中等信号，肺部空气呈低信号。
    """
    h, w = shape
    y_grid, x_grid = np.mgrid[0:h, 0:w]

    if lv_center is None:
        lv_center = (h / 2 + np.random.uniform(-3, 3), w / 2 + np.random.uniform(-3, 3))

    # 左心室
    lv_dist = np.sqrt((x_grid - lv_center[1]) ** 2 + (y_grid - lv_center[0]) ** 2)
    lv_blood = (lv_dist <= lv_radius).astype(np.float32)  # 血池掩码
    lv_myo_outer = lv_radius + myo_thickness
    lv_myo = ((lv_dist > lv_radius) & (lv_dist <= lv_myo_outer)).astype(np.float32)  # 心肌掩码

    # 右心室（位于LV左上方，呈新月形）
    if rv_center is None:
        rv_center = (lv_center[0] - lv_radius - rv_radius * 0.5, lv_center[1])
    rv_dist = np.sqrt((x_grid - rv_center[1]) ** 2 + (y_grid - rv_center[0]) ** 2)
    rv_blood = (rv_dist <= rv_radius).astype(np.float32)

    # 背景组织：模拟肺部和胸壁
    bg_noise = np.random.normal(10, 5, (h, w)).astype(np.float32)
    bg_noise = gaussian_filter(bg_noise, sigma=2.0)  # 平滑背景噪声
    bg_noise = np.clip(bg_noise, 0, None)

    # 背景中模拟胸壁组织信号
    chest_wall = np.exp(-0.5 * ((x_grid - w / 2) / (w * 0.6)) ** 2) * 15
    chest_wall += np.exp(-0.5 * ((y_grid - h / 2) / (h * 0.6)) ** 2) * 15

    # 合成最终图像
    # 血池信号最高(~200)，心肌中等(~150)，背景低(~5-30)
    image = np.zeros((h, w), dtype=np.float32)
    image += bg_noise + chest_wall
    image[rv_blood > 0] = 120  # RV血池信号低于LV
    image[lv_myo > 0] = 150     # 心肌
    image[lv_blood > 0] = 200   # LV血池

    # 添加高斯噪声模拟MRI噪声
    image += np.random.normal(0, 3.0, (h, w))

    # 生成分割标签: 0=背景, 1=LV血池, 2=心肌
    seg = np.zeros((h, w), dtype=np.int32)
    seg[lv_blood > 0] = 1
    seg[lv_myo > 0] = 2

    return image.astype(np.float32), seg


def generate_fixed_volume(
    num_slices: int = 12,
    in_plane_shape: tuple[int, int] = (128, 128),
) -> tuple[np.ndarray, np.ndarray]:
    """
    生成固定参考CMR短轴3D图像。

    模拟从心尖到心底的12层短轴切片，LV半径随切片位置变化，
    心尖部LV较小，心底(二尖瓣水平)LV较大。

    Returns:
        volume: (num_slices, H, W) 的3D图像
        segmentation: (num_slices, H, W) 的分割标签
    """
    h, w = in_plane_shape
    volume = np.zeros((num_slices, h, w), dtype=np.float32)
    segmentation = np.zeros((num_slices, h, w), dtype=np.int32)

    center_x, center_y = w / 2, h / 2

    for z in range(num_slices):
        # 心尖→心底方向，LV半径递增
        fraction = z / (num_slices - 1)  # 0(心尖) → 1(心底)
        lv_radius = 14.0 + fraction * 12.0  # 半径从14mm增至26mm
        myo_thickness = 6.0 + fraction * 4.0  # 心肌厚度也递增

        # 切片间的微小偏移模拟呼吸运动
        offset_x = np.random.uniform(-1.5, 1.5)
        offset_y = np.random.uniform(-1.5, 1.5)

        slice_img, slice_seg = _create_cmr_slice(
            shape=in_plane_shape,
            lv_center=(center_y + offset_y, center_x + offset_x),
            lv_radius=lv_radius,
            myo_thickness=myo_thickness,
        )
        volume[z] = slice_img
        segmentation[z] = slice_seg

    return volume, segmentation


def _create_affine_transform(
    shape: tuple[int, int, int],
    max_translation: float = 8.0,
    max_rotation_deg: float = 8.0,
    max_scale: float = 0.12,
) -> np.ndarray:
    """
    创建随机仿射变换矩阵，用于模拟患者间或不同时间点采集的生理差异。
    仿射变换包括：平移、旋转、缩放。
    """
    d, h, w = shape
    center = np.array([d / 2, h / 2, w / 2])

    # 随机平移 (mm)
    translation = np.random.uniform(-max_translation, max_translation, 3)

    # 随机旋转 (弧度)
    angles = np.random.uniform(-max_rotation_deg, max_rotation_deg, 3)
    angles_rad = np.deg2rad(angles)

    # 随机缩放
    scale = np.random.uniform(1 - max_scale, 1 + max_scale, 3)

    # 构建齐次坐标的仿射矩阵: T * R * S * (-T)
    # 围绕图像中心旋转和缩放
    cos_a, sin_a = np.cos(angles_rad[0]), np.sin(angles_rad[0])
    cos_b, sin_b = np.cos(angles_rad[1]), np.sin(angles_rad[1])
    cos_c, sin_c = np.cos(angles_rad[2]), np.sin(angles_rad[2])

    # 3D旋转矩阵 (Z * Y * X欧拉角)
    rot_x = np.array([[1, 0, 0], [0, cos_a, -sin_a], [0, sin_a, cos_a]])
    rot_y = np.array([[cos_b, 0, sin_b], [0, 1, 0], [-sin_b, 0, cos_b]])
    rot_z = np.array([[cos_c, -sin_c, 0], [sin_c, cos_c, 0], [0, 0, 1]])
    rotation = rot_z @ rot_y @ rot_x

    # 缩放矩阵
    scaling = np.diag(scale)

    # 组合: T_center * R * S * T_neg_center
    affine = np.eye(4, dtype=np.float32)
    affine[:3, :3] = scaling @ rotation

    # 围绕中心的变换
    offset = -center + translation
    offset_rot = affine[:3, :3] @ center
    affine[:3, 3] = offset + offset_rot

    return affine


def _create_tps_deformation(
    shape: tuple[int, int, int],
    num_control_points: tuple[int, int, int] = (4, 4, 3),
    max_displacement: float = 5.0,
) -> np.ndarray:
    """
    创建薄板样条(TPS)变形场，模拟非刚性生理形变。

    TPS是一种径向基函数插值方法，通过控制点的位移来生成平滑的
    非线性变形场。在医学图像配准中，TPS常用于表示器官的生理形变，
    如呼吸运动、心脏搏动等引起的局部形变。

    控制点在图像空间中均匀分布，每个控制点有随机的3D位移向量，
    TPS插值确保生成的变形场是平滑且无折叠的。

    Returns:
        displacement_field: (3, D, H, W) 的位移场
    """
    d, h, w = shape
    cp_d, cp_h, cp_w = num_control_points

    # 控制点均匀分布
    cp_z = np.linspace(0, d - 1, cp_d)
    cp_y = np.linspace(0, h - 1, cp_h)
    cp_x = np.linspace(0, w - 1, cp_w)
    cp_zz, cp_yy, cp_xx = np.meshgrid(cp_z, cp_y, cp_x, indexing="ij")

    # 为每个控制点生成随机位移
    cp_displacements = np.random.uniform(
        -max_displacement, max_displacement, (3, cp_d, cp_h, cp_w)
    )
    # 边界控制点位移量减半，保持图像边界稳定
    cp_displacements[:, 0, :, :] *= 0.3
    cp_displacements[:, -1, :, :] *= 0.3
    cp_displacements[:, :, 0, :] *= 0.3
    cp_displacements[:, :, -1, :] *= 0.3
    cp_displacements[:, :, :, 0] *= 0.3
    cp_displacements[:, :, :, -1] *= 0.3

    # 样条插值到全分辨率
    zz, yy, xx = np.mgrid[0:d, 0:h, 0:w]
    displacement_field = np.zeros((3, d, h, w), dtype=np.float32)

    for axis in range(3):
        displacement_field[axis] = _tps_interpolate_3d(
            cp_zz, cp_yy, cp_xx,
            cp_displacements[axis],
            zz, yy, xx,
        )

    # 高斯平滑，抑制局部极端变形
    displacement_field = gaussian_filter(displacement_field, sigma=(0, 1.0, 1.0, 1.0))

    return displacement_field


def _tps_interpolate_3d(
    src_z: np.ndarray,
    src_y: np.ndarray,
    src_x: np.ndarray,
    src_vals: np.ndarray,
    dst_z: np.ndarray,
    dst_y: np.ndarray,
    dst_x: np.ndarray,
    reg: float = 1e-6,
) -> np.ndarray:
    """
    薄板样条3D插值核心实现。

    TPS的径向基函数 φ(r) = r² * log(r)（3D版本），通过求解线性系统
    K*w + P*a = v 得到插值系数，其中K是RBF矩阵，P是多项式项。

    添加正则化参数reg保证数值稳定性（防止K矩阵奇异）。
    """
    src_points = np.stack([src_z.ravel(), src_y.ravel(), src_x.ravel()], axis=1)
    dst_points = np.stack([dst_z.ravel(), dst_y.ravel(), dst_x.ravel()], axis=1)
    vals = src_vals.ravel()
    n_src = src_points.shape[0]

    # 构建RBF矩阵 K_ij = φ(||p_i - p_j||)
    diff_src = src_points[:, None, :] - src_points[None, :, :]
    r_src = np.sqrt(np.sum(diff_src ** 2, axis=2))
    # φ(r) = r² * log(r)，r=0时定义为0
    with np.errstate(divide="ignore", invalid="ignore"):
        K = np.where(r_src > 0, r_src ** 2 * np.log(r_src), 0)

    # 添加正则化项保证稳定性
    K += reg * np.eye(n_src)

    # 多项式项 (3D: 1 + x + y + z)
    P = np.ones((n_src, 4), dtype=np.float32)
    P[:, 1] = src_points[:, 0]  # z
    P[:, 2] = src_points[:, 1]  # y
    P[:, 3] = src_points[:, 2]  # x

    # 构建增广系统: [K, P; P^T, 0] * [w; a] = [v; 0]
    L = np.zeros((n_src + 4, n_src + 4), dtype=np.float32)
    L[:n_src, :n_src] = K
    L[:n_src, n_src:] = P
    L[n_src:, :n_src] = P.T

    rhs = np.zeros(n_src + 4, dtype=np.float32)
    rhs[:n_src] = vals

    # 求解线性系统
    coeffs = np.linalg.solve(L, rhs)
    w = coeffs[:n_src]
    a = coeffs[n_src:]

    # 在目标点评估
    n_dst = dst_points.shape[0]
    diff_dst = dst_points[:, None, :] - src_points[None, :, :]
    r_dst = np.sqrt(np.sum(diff_dst ** 2, axis=2))
    with np.errstate(divide="ignore", invalid="ignore"):
        K_dst = np.where(r_dst > 0, r_dst ** 2 * np.log(r_dst), 0)

    dst_vals = K_dst @ w + a[0] + a[1] * dst_points[:, 0] + a[2] * dst_points[:, 1] + a[3] * dst_points[:, 2]

    return dst_vals.reshape(dst_z.shape).astype(np.float32)


def apply_random_deformation(
    fixed_vol: np.ndarray,
    fixed_seg: np.ndarray,
    max_translation: float = 8.0,
    max_rotation_deg: float = 8.0,
    max_scale: float = 0.12,
    tps_displacement: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    对固定图像施加随机仿射+TPS变形，生成"移动"图像。

    此函数模拟两幅CMR图像之间的真实配准场景：
    - 固定图像(fixed): 参考图像，假设无变形
    - 移动图像(moving): 固定图像经过仿射变换和TPS变形后的版本
    - 真实位移场: 合成数据的独特优势——我们知道精确的像素级对应关系

    变形流程:
    1. 先施加仿射变换(全局刚性+线性变形)
    2. 再施加TPS变形(局部非线性变形)
    3. 组合两种变换产生最终位移场

    Returns:
        moving_vol: 变形后的图像
        moving_seg: 变形后的分割标签（最近邻插值）
        affine_matrix: 4x4仿射变换矩阵
        displacement_field: (3, D, H, W) TPS位移场
        total_warp_field: (3, D, H, W) 总位移场（仿射+TPS，监督学习真值）
    """
    d, h, w = fixed_vol.shape

    # 1. 仿射变换
    affine = _create_affine_transform(
        (d, h, w), max_translation, max_rotation_deg, max_scale
    )

    # 2. TPS变形
    tps_field = _create_tps_deformation((d, h, w), max_displacement=tps_displacement)

    # 3. 生成总位移场
    zz, yy, xx = np.mgrid[0:d, 0:h, 0:w]
    coords_homo = np.stack([zz.ravel(), yy.ravel(), xx.ravel(),
                             np.ones(zz.size, dtype=np.float32)], axis=0)

    # 仿射变换后的坐标（相对于原坐标的位移）
    warped_coords = affine @ coords_homo
    affine_disp = np.zeros((3, d, h, w), dtype=np.float32)
    affine_disp[0] = (warped_coords[0] - coords_homo[0]).reshape(d, h, w)
    affine_disp[1] = (warped_coords[1] - coords_homo[1]).reshape(d, h, w)
    affine_disp[2] = (warped_coords[2] - coords_homo[2]).reshape(d, h, w)

    # 总位移场 = 仿射位移 + TPS位移
    total_field = affine_disp + tps_field

    # 4. 应用总位移场对图像进行变换
    # 新坐标 = 原坐标 + 位移
    new_zz = zz + total_field[0]
    new_yy = yy + total_field[1]
    new_xx = xx + total_field[2]

    # 双线性插值应用于图像
    moving_vol = map_coordinates(fixed_vol, [new_zz, new_yy, new_xx], order=1, mode="nearest")
    moving_vol = moving_vol.astype(np.float32)

    # 最近邻插值应用于分割标签（保持标签类别不变）
    moving_seg = map_coordinates(
        fixed_seg.astype(np.float32),
        [new_zz, new_yy, new_xx],
        order=0,
        mode="nearest",
    )
    moving_seg = moving_seg.astype(np.int32)

    return moving_vol, moving_seg, affine, tps_field, total_field

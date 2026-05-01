"""
VoxelMorph简化网络模块

VoxelMorph是医学图像配准领域最具影响力的深度学习方法之一
(Balakrishnan et al., CVPR 2018, IEEE TMI 2019)。

核心思想:
- 将配准建模为无监督学习问题，输入固定和移动图像对
- UNet架构输出密集变形场(每个体素一个3D位移向量)
- 空间变换网络(STN)使用该变形场对移动图像进行变形
- 训练时无需真实变形场标签（无监督学习）

本实现为简化版:
- 3层UNet编码器-解码器（适配12层短轴堆栈）
- 3x3x3卷积 + LeakyReLU激活
- 步长为2的卷积下采样替代池化
- 跳跃连接保留精细结构信息
- 输出3通道位移场(对应z, y, x方向位移)

网络参数量约25万，适合演示和CPU训练。
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    基础双卷积块：两层 (Conv3d → LeakyReLU) 组合。

    每层使用3x3x3卷积核，填充1保持空间尺寸不变。
    LeakyReLU避免ReLU的dying neuron问题，对微小梯度更友好。
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        return x


class EncoderBlock(nn.Module):
    """
    编码器块：双卷积 → 步长为2的下采样。

    步长为2的卷积替代传统的池化层（MaxPool）:
    - 卷积下采样是可学习的，保留更多有用信息
    - 减少棋盘伪影，有助于生成平滑的变形场
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv_block = ConvBlock(in_channels, out_channels)
        self.downsample = nn.Conv3d(
            out_channels, out_channels, kernel_size=2, stride=2
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.conv_block(x)
        downsampled = self.downsample(features)
        return downsampled, features  # 返回下采样结果和跳跃连接特征


class DecoderBlock(nn.Module):
    """
    解码器块：上采样 → 跳跃连接拼接 → 双卷积。

    使用三线性插值上采样（而非转置卷积），
    避免转置卷积产生的棋盘伪影，
    这对生成平滑的变形场至关重要。
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.conv_block = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        # 将skip裁剪到与上采样结果相同的空间尺寸
        # （处理奇数维度导致的尺寸不匹配）
        if x.shape[2:] != skip.shape[2:]:
            skip = _crop_to_match(skip, x.shape[2:])
        x = torch.cat([x, skip], dim=1)
        x = self.conv_block(x)
        return x


def _crop_to_match(tensor: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """裁剪张量的空间维度以匹配目标形状。"""
    slices = [slice(None), slice(None)]
    for dim, (cur, tgt) in enumerate(zip(tensor.shape[2:], target_shape)):
        if cur > tgt:
            start = (cur - tgt) // 2
            slices.append(slice(start, start + tgt))
        else:
            slices.append(slice(None))
    return tensor[tuple(slices)]


class VoxelMorphSimplified(nn.Module):
    """
    简化版VoxelMorph配准网络。

    架构（3层UNet，适配12层CMR短轴堆栈）:
    Encoder: 输入(2ch) → 16 → 32 → 64 → 128 (bottleneck)
    Decoder: 128 → 64 → 32 → 16 → 3 (位移场)

    输入: 固定图像和移动图像的拼接 (B, 2, D, H, W)
    输出: 密集变形场 (B, 3, D, H, W)

    网络直接将位移场缩放控制在小范围内（约±5体素），
    从近似恒等变换开始优化，保证训练稳定性。
    """

    def __init__(
        self,
        init_channels: int = 16,
        flow_multiplier: float = 10.0,
    ):
        """
        Args:
            init_channels: 第一层通道数
            flow_multiplier: 位移场缩放因子，限制最大位移范围
        """
        super().__init__()
        self.flow_multiplier = flow_multiplier

        # 通道规划: 输入2ch → 16 → 32 → 64 → 128 → (bottleneck) → 64 → 32 → 16 → 3
        enc_ch = [init_channels, init_channels * 2, init_channels * 4, init_channels * 8]
        # enc_ch = [16, 32, 64, 128]

        # 输入预处理: 2通道(固定+移动) → init_channels
        self.input_conv = nn.Conv3d(2, enc_ch[0], kernel_size=3, padding=1)

        # 编码器路径: 3层
        self.encoder1 = EncoderBlock(enc_ch[0], enc_ch[1])  # 16→32, 空间减半
        self.encoder2 = EncoderBlock(enc_ch[1], enc_ch[2])  # 32→64, 空间再减半
        self.encoder3 = EncoderBlock(enc_ch[2], enc_ch[3])  # 64→128, 空间再减半

        # 瓶颈层: 通道不变，仅做进一步特征处理
        self.bottleneck = ConvBlock(enc_ch[3], enc_ch[3])

        # 解码器路径: skip通道数=对应编码器输出通道数
        self.decoder1 = DecoderBlock(enc_ch[3], enc_ch[3], enc_ch[2])  # 128+128→64
        self.decoder2 = DecoderBlock(enc_ch[2], enc_ch[2], enc_ch[1])  # 64+64→32
        self.decoder3 = DecoderBlock(enc_ch[1], enc_ch[1], enc_ch[0])  # 32+32→16

        # 输出层: 16 → 3通道位移场(dz, dy, dx)
        self.output_flow = nn.Conv3d(enc_ch[0], 3, kernel_size=3, padding=1)

        # 权重初始化为小值，确保起始时近似恒等变换
        nn.init.normal_(self.output_flow.weight, mean=0.0, std=1e-5)
        nn.init.constant_(self.output_flow.bias, 0.0)

    def forward(
        self, fixed: torch.Tensor, moving: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播: 输入固定和移动图像，输出位移场。

        Args:
            fixed: 固定图像 (B, 1, D, H, W)
            moving: 移动图像 (B, 1, D, H, W)

        Returns:
            位移场 (B, 3, D, H, W)，channel维度为(dz, dy, dx)
        """
        # 拼接固定和移动图像作为网络输入
        x = torch.cat([fixed, moving], dim=1)  # (B, 2, D, H, W)
        x = self.input_conv(x)

        # 编码器: 逐层下采样，保存跳跃连接
        x, skip1 = self.encoder1(x)  # 16→32, /2
        x, skip2 = self.encoder2(x)  # 32→64, /4
        x, skip3 = self.encoder3(x)  # 64→128, /8

        # 瓶颈
        x = self.bottleneck(x)

        # 解码器: 逐层上采样，拼接跳跃连接
        x = self.decoder1(x, skip3)  # 128+64→64, *2
        x = self.decoder2(x, skip2)  # 64+32→32, *4
        x = self.decoder3(x, skip1)  # 32+16→16, *8

        # 输出位移场，sigmoid将值限制在[0,1]，再缩放
        flow = self.output_flow(x)
        flow = torch.sigmoid(flow) * self.flow_multiplier - (self.flow_multiplier / 2)
        # 现在flow范围在[-flow_multiplier/2, flow_multiplier/2]

        # 插值恢复原始空间尺寸（UNet下采样可能导致输出尺寸与输入不同）
        if flow.shape[2:] != fixed.shape[2:]:
            flow = torch.nn.functional.interpolate(
                flow, size=fixed.shape[2:], mode="trilinear", align_corners=True
            )

        return flow

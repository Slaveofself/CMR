# CMR 短轴心脏磁共振图像配准项目

## 项目简介

本项目实现了心脏磁共振（CMR）短轴图像的医学图像配准，包含**传统方法**和**深度学习方法**两种方案。

### 配准方法

1. **传统配准**：基于 SimpleITK 的仿射变换 + B-spline 自由形变配准，使用互信息（Mutual Information）作为相似性度量，多分辨率金字塔策略。
2. **深度配准**：简化版 VoxelMorph 网络——基于 UNet 的无监督配准，使用归一化互相关（NCC）损失 + 位移场平滑正则化。

### 项目结构

```
cmr_registration/
├── data/               # 数据合成与IO
│   ├── synthetic.py    # 合成CMR短轴图像
│   └── io_utils.py     # NIfTI读写
├── preprocessing/      # 预处理
│   ├── normalizer.py   # Z-score归一化
│   └── resampler.py    # 各向同性重采样
├── registration/       # 配准算法
│   ├── traditional.py  # 传统配准(仿射+B-spline)
│   └── deep_learning/  # 深度学习配准
│       ├── network.py              # VoxelMorph网络
│       ├── spatial_transformer.py  # 空间变换器
│       └── trainer.py             # 训练器
├── evaluation/         # 评估与可视化
│   ├── metrics.py      # Dice/Hausdorff
│   └── visualizer.py   # 结果可视化
└── utils/              # 工具函数
    └── helpers.py
```

### 安装与运行

```bash
pip install -r requirements.txt
python main.py
```

### 评估指标

- **Dice系数**：衡量分割标签的重叠程度，>0.85表示良好配准
- **95% Hausdorff距离**：衡量边界配准精度，排除极端离群值

### 临床背景

CMR短轴图像是心脏功能评估的金标准。由于不同呼吸屏气期间的切片采集，图像间存在运动伪影和错位。图像配准是实现精确心功能定量分析（如射血分数、室壁运动分析）的关键预处理步骤。

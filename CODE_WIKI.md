# GoalFlow Code Wiki

> **GoalFlow: Goal-Driven Flow Matching for Multimodal Trajectories Generation in End-to-End Autonomous Driving** (CVPR 2025)

---

## 目录

1. [项目概述](#1-项目概述)
2. [项目整体架构](#2-项目整体架构)
3. [目录结构](#3-目录结构)
4. [主要模块职责](#4-主要模块职责)
   - 4.1 [GoalFlow Agent 模块](#41-goalflow-agent-模块)
   - 4.2 [Planning 模块](#42-planning-模块)
   - 4.3 [Common 数据模块](#43-common-数据模块)
   - 4.4 [Visualization 可视化模块](#44-visualization-可视化模块)
   - 4.5 [VoVNet 骨干网络模块](#45-vovnet-骨干网络模块)
5. [关键类与函数说明](#5-关键类与函数说明)
   - 5.1 [核心模型类](#51-核心模型类)
   - 5.2 [特征与目标构建器](#52-特征与目标构建器)
   - 5.3 [损失函数](#53-损失函数)
   - 5.4 [骨干网络类](#54-骨干网络类)
   - 5.5 [数据加载与缓存](#55-数据加载与缓存)
   - 5.6 [评估与评分](#56-评估与评分)
6. [依赖关系](#6-依赖关系)
   - 6.1 [模块间依赖](#61-模块间依赖)
   - 6.2 [外部依赖清单](#62-外部依赖清单)
7. [硬件配置与环境需求](#7-硬件配置与环境需求)
   - 7.1 [硬件配置清单](#71-硬件配置清单)
   - 7.2 [软件环境清单](#72-软件环境清单)
   - 7.3 [数据集存储需求](#73-数据集存储需求)
8. [项目运行方式](#8-项目运行方式)
   - 8.1 [环境安装](#81-环境安装)
   - 8.2 [数据准备](#82-数据准备)
   - 8.3 [缓存生成](#83-缓存生成)
   - 8.4 [模型训练](#84-模型训练)
   - 8.5 [模型评估](#85-模型评估)
9. [数据流与推理管线](#9-数据流与推理管线)
10. [配置系统](#10-配置系统)

---

## 1. 项目概述

GoalFlow 是一个面向端到端自动驾驶的多模态轨迹生成框架，发表于 CVPR 2025。其核心思想是：

- **目标点驱动 (Goal-Driven)**：通过 Goal Point Construction Module 评估并选择最优目标点，引导轨迹规划
- **Flow Matching**：使用 Flow Matching（扩散模型的高效变体）生成轨迹，仅需 **1步去噪** 即可获得优异性能
- **无地图评估 (Map-free Evaluation)**：不依赖高精地图即可完成轨迹评估
- **PDM Score 90.3**：在 NAVSIM Test 基准上达到 SOTA，显著超越其他基线方法

项目基于 NAVSIM 仿真平台构建，使用 nuPlan 开发工具包进行地图和场景管理。

---

## 2. 项目整体架构

```
┌──────────────────────────────────────────────────────────────────────┐
│                         GoalFlow 系统架构                             │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌─────────────┐    ┌──────────────────────┐    ┌────────────────┐  │
│  │  Sensor Data │───▶│  Perception Module   │───▶│  BEV Feature   │  │
│  │ (Camera+LiDAR)│   │  (V299Backbone+GPT)  │    │  + Status Enc  │  │
│  └─────────────┘    └──────────────────────┘    └───────┬────────┘  │
│                                                           │          │
│                              ┌────────────────────────────┤          │
│                              │                            │          │
│                              ▼                            ▼          │
│                  ┌─────────────────────┐    ┌──────────────────────┐│
│                  │ Goal Point Constr.  │    │  Trajectory Decoder  ││
│                  │  Module (NaviModel) │    │  (Flow Matching)     ││
│                  │  - IM Score         │    │  - Diffusion ES      ││
│                  │  - DAC Score        │    │  - Parallel Attn     ││
│                  │  - Cluster Vocab    │    │  - Traj Sampling     ││
│                  └──────────┬──────────┘    └──────────┬───────────┘│
│                             │                           │            │
│                             └───────────┬───────────────┘            │
│                                         ▼                            │
│                              ┌─────────────────────┐                │
│                              │   Trajectory Output  │                │
│                              │   (Multimodal Trajs) │                │
│                              └──────────┬──────────┘                │
│                                         ▼                            │
│                              ┌─────────────────────┐                │
│                              │   PDM Scoring        │                │
│                              │   (Evaluation)       │                │
│                              └─────────────────────┘                │
└──────────────────────────────────────────────────────────────────────┘
```

**三阶段训练流程**：

1. **Step 1 - 感知模块训练**：训练 V299Backbone + Transformer Decoder + Agent Head + BEV Semantic Head
2. **Step 2 - 轨迹规划模块训练**：冻结/微调感知模块，训练 Flow Matching 轨迹解码器
3. **Step 3 - 目标点构建模块训练（可选）**：冻结/微调感知模块，训练目标点评分网络

---

## 3. 目录结构

```
GoalFlow/
├── navsim/                          # 核心代码包
│   ├── agents/                      # 代理（Agent）模块
│   │   ├── abstract_agent.py        # 抽象代理基类
│   │   ├── constant_velocity_agent.py
│   │   ├── ego_status_mlp_agent.py
│   │   ├── human_agent.py
│   │   └── goalflow/                # GoalFlow 核心实现
│   │       ├── goalflow_agent_traj.py   # 轨迹代理
│   │       ├── goalflow_agent_navi.py   # 导航目标点代理
│   │       ├── goalflow_config.py       # 配置数据类
│   │       ├── goalflow_features.py     # 特征与目标构建器
│   │       ├── goalflow_loss.py         # 损失函数
│   │       ├── goalflow_model_traj.py   # 轨迹生成模型
│   │       ├── goalflow_model_navi.py   # 目标点构建模型
│   │       ├── goalflow_callback.py     # 训练回调
│   │       ├── diffusion_es.py          # Flow Matching / 扩散模块
│   │       ├── multihead_custom_attention.py  # 自定义多头注意力
│   │       ├── positional_embeddings.py  # 位置编码
│   │       ├── resnet_backbone.py        # ResNet 骨干网络
│   │       ├── v99_backbone.py           # V299 骨干网络（核心）
│   │       └── utils.py                  # 工具函数
│   ├── common/                      # 公共数据结构
│   │   ├── dataclasses.py           # 核心数据类定义
│   │   ├── dataloader.py            # 数据加载器
│   │   └── enums.py                 # 枚举类型
│   ├── evaluate/                    # 评估模块
│   │   └── pdm_score.py             # PDM 评分实现
│   ├── planning/                    # 规划模块
│   │   ├── metric_caching/          # 度量缓存
│   │   ├── scenario_builder/        # 场景构建
│   │   ├── script/                  # 运行脚本入口
│   │   │   ├── run_training.py      # 训练入口
│   │   │   ├── run_pdm_score.py     # PDM 评分入口
│   │   │   ├── run_metric_caching.py # 度量缓存入口
│   │   │   ├── run_dataset_caching.py # 数据集缓存入口
│   │   │   ├── run_generate_trajs.py  # 轨迹生成入口
│   │   │   ├── run_dac_score.py       # DAC 评分入口
│   │   │   ├── run_create_submission_pickle.py
│   │   │   ├── run_pdm_score_trajs.py
│   │   │   ├── config/              # Hydra 配置文件
│   │   │   │   ├── common/          # 通用配置
│   │   │   │   │   ├── agent/       # 代理配置
│   │   │   │   │   ├── scene_filter/ # 场景过滤配置
│   │   │   │   │   └── worker/      # 工作进程配置
│   │   │   │   ├── metric_caching/  # 度量缓存配置
│   │   │   │   ├── pdm_scoring/     # PDM 评分配置
│   │   │   │   └── training/        # 训练配置
│   │   │   └── builders/            # 构建器
│   │   ├── simulation/              # 仿真模块
│   │   │   └── planner/
│   │   │       └── pdm_planner/     # PDM 规划器
│   │   │           ├── observation/  # 观测管理
│   │   │           ├── proposal/     # 轨迹提案生成
│   │   │           ├── scoring/      # 轨迹评分
│   │   │           ├── simulation/   # 运动学仿真
│   │   │           └── utils/        # 工具函数
│   │   ├── training/                # 训练模块
│   │   │   ├── agent_lightning_module.py  # Lightning 训练模块
│   │   │   ├── dataset.py           # 数据集类
│   │   │   ├── abstract_feature_target_builder.py  # 特征/目标构建器基类
│   │   │   └── callbacks/           # 训练回调
│   │   └── utils/                   # 工具函数
│   └── visualization/               # 可视化模块
│       ├── bev.py                   # BEV 可视化
│       ├── camera.py                # 相机可视化
│       ├── config.py                # 可视化配置
│       ├── lidar.py                 # LiDAR 可视化
│       └── plots.py                 # 绘图函数
├── vovnet/                          # VoVNet 骨干网络实现
│   ├── vovnet.py                    # VoVNet 网络定义
│   ├── backbones/                   # 骨干网络组件
│   │   ├── backbone.py              # 骨干基类
│   │   ├── fpn.py                   # FPN 特征金字塔
│   │   ├── build.py                 # 构建函数
│   │   └── act.py, norm.py, ops.py  # 辅助模块
│   ├── layers/                      # 网络层
│   └── configs/                     # 网络配置
├── scripts/                         # 运行脚本
│   ├── training/                    # 训练脚本
│   ├── evaluation/                  # 评估脚本
│   ├── generate/                    # 生成脚本
│   └── cahce/                       # 缓存脚本
├── download/                        # 数据下载脚本
├── assets/                          # 资源文件（图片等）
├── docs/                            # 文档
├── requirements.txt                 # Python 依赖
├── setup.py                         # 安装配置
└── README.md                        # 项目说明
```

---

## 4. 主要模块职责

### 4.1 GoalFlow Agent 模块

**路径**: `navsim/agents/goalflow/`

GoalFlow 的核心实现，包含三个子模块：

| 子模块 | 文件 | 职责 |
|--------|------|------|
| 感知模块 | `v99_backbone.py`, `goalflow_model_traj.py` (perception 部分) | 多模态（Camera + LiDAR）特征提取与融合，BEV 语义分割，代理检测 |
| 轨迹规划模块 | `goalflow_model_traj.py` (flow 部分), `diffusion_es.py` | 基于 Flow Matching 的多模态轨迹生成，单步去噪 |
| 目标点构建模块 | `goalflow_model_navi.py` | 目标点评分（IM Score + DAC Score），从聚类词汇表中选择最优目标点 |

**代理类层次**：
```
AbstractAgent (抽象基类)
├── GoalFlowTrajAgent   (轨迹规划代理 - goalflow_agent_traj.py)
├── GoalFlowNaviAgent   (目标点构建代理 - goalflow_agent_navi.py)
├── ConstantVelocityAgent
├── EgoStatusMLPAgent
└── HumanAgent
```

### 4.2 Planning 模块

**路径**: `navsim/planning/`

负责训练管线、评估管线和仿真系统的编排：

| 子模块 | 职责 |
|--------|------|
| `script/` | 各类运行入口脚本（训练、评估、缓存、轨迹生成等） |
| `script/config/` | Hydra 配置文件，定义所有超参数和运行配置 |
| `script/builders/` | 构建器模式，组装观测、规划器、仿真器和工作池 |
| `training/` | PyTorch Lightning 训练模块，数据集定义 |
| `simulation/pdm_planner/` | PDM 规划器实现，包含轨迹提案、评分和仿真 |
| `metric_caching/` | 度量缓存系统，预计算评分所需指标 |
| `scenario_builder/` | 场景构建，从 NAVSIM 数据加载场景 |

### 4.3 Common 数据模块

**路径**: `navsim/common/`

定义核心数据结构和数据加载逻辑：

| 文件 | 职责 |
|------|------|
| `dataclasses.py` | 定义 `Scene`、`AgentInput`、`SensorConfig`、`Trajectory`、`PDMResults` 等核心数据类 |
| `dataloader.py` | `SceneLoader`（场景加载与过滤）和 `MetricCacheLoader`（度量缓存加载） |
| `enums.py` | 枚举类型定义（`StateSE2Index`、`BoundingBoxIndex`、`LidarIndex` 等） |

### 4.4 Visualization 可视化模块

**路径**: `navsim/visualization/`

提供 BEV 鸟瞰图、相机视图和 LiDAR 点云的可视化功能，用于调试和结果展示。

### 4.5 VoVNet 骨干网络模块

**路径**: `vovnet/`

实现 VoVNet-V99 骨干网络及 FPN 特征金字塔，用于图像特征提取：

| 文件 | 职责 |
|------|------|
| `vovnet.py` | VoVNet 网络定义，`build_fcos_vovnet_fpn_backbone_p6` 构建函数 |
| `backbones/backbone.py` | 骨干网络抽象基类 |
| `backbones/fpn.py` | FPN 特征金字塔网络实现 |
| `backbones/build.py` | 骨干网络构建与注册 |
| `config.py` | VoVNet 配置参数 |
| `registry.py` | 构建器和骨干网络的注册机制 |

---

## 5. 关键类与函数说明

### 5.1 核心模型类

#### `GoalFlowTrajModel` (`goalflow_model_traj.py`)

轨迹生成主模型，包含完整的感知 + 轨迹生成管线。

```python
class GoalFlowTrajModel(nn.Module):
    def __init__(self, config: GoalFlowConfig)
    def forward(self, features, targets) -> Dict[str, torch.Tensor]
    def denoise(self, ego_trajectory, sigma, state_features, force_dropout=False, navi_dropout=False)
    def encode_scene_features(self, ego_agent_features)
    def encode_navi_features(self, ego_agent_features)
    def normalize_xy_rotation(self, trajectory, N=8, times=10)
    def denormalize_xy_rotation(self, trajectory, N=8, times=10)
    def freeze_layers(self, layer)
```

**关键组件**：
- `_backbone` (V299Backbone)：多模态特征提取
- `_tf_decoder` (TransformerDecoder)：BEV 特征解码
- `_agent_head` (AgentHead)：代理检测头
- `_bev_semantic_head`：BEV 语义分割头
- `sigma_encoder`：Flow Matching 时间步编码
- `trajectory_encoder`：轨迹特征编码
- `global_attention_layers`：8层并行注意力层（Flow Matching 核心）
- `decoder_mlp`：轨迹解码 MLP

**前向传播流程**：
1. Camera + LiDAR 特征经 V299Backbone 提取 BEV 特征
2. BEV 特征 + 状态编码经 Transformer Decoder 解码
3. 若仅训练感知模块，直接输出 BEV 语义图和代理检测结果
4. 若训练/推理轨迹，进入 Flow Matching 流程：
   - 训练时：构造 (z0, z1) 训练对，计算去噪目标
   - 推理时：从噪声出发，经多步/单步去噪生成轨迹
5. 轨迹评分器选择最优轨迹

#### `GoalFlowNaviModel` (`goalflow_model_navi.py`)

目标点构建模型，预测每个候选目标点的 IM Score 和 DAC Score。

```python
class GoalFlowNaviModel(nn.Module):
    def __init__(self, config: GoalFlowConfig)
    def forward(self, features, targets) -> Dict[str, torch.Tensor]
```

**关键组件**：
- `_backbone` (V299Backbone)：共享感知骨干
- `_voc_decoder` (TransformerDecoder)：目标点词汇表解码器
- `_tf_decoder2` (TransformerDecoder)：BEV 特征交叉注意力解码器
- `_im_mlp`：IM Score 预测头
- `_dac_mlp`：DAC Score 预测头

**前向传播流程**：
1. 感知模块提取 BEV 特征
2. 聚类点词汇表（8192个候选点）经位置编码后作为 Query
3. Query 与 BEV 特征交叉注意力解码
4. 输出每个候选点的 IM Score 和 DAC Score

#### `AgentHead` (`goalflow_model_traj.py`)

代理检测头，预测代理的 2D 边界框和类别。

```python
class AgentHead(nn.Module):
    def __init__(self, num_agents, d_ffn, d_model)
    def forward(self, agent_queries) -> Dict[str, torch.Tensor]
    # 输出: agent_states (边界框), agent_labels (类别概率)
```

#### `TrajectoryHead` / `NaviHead` (`goalflow_model_traj.py`)

轨迹头和导航点的辅助预测头。

### 5.2 特征与目标构建器

#### `GoalFlowFeatureBuilder` (`goalflow_features.py`)

从原始传感器数据构建模型输入特征：

```python
class GoalFlowFeatureBuilder(AbstractFeatureBuilder):
    def compute_features(self, agent_input, scene) -> Dict[str, torch.Tensor]
    def _get_camera_feature(self, agent_input) -> torch.Tensor  # 拼接 l0+f0+r0 相机图像
    def _get_lidar_feature(self, agent_input) -> torch.Tensor    # LiDAR 2D 直方图
```

**输出特征**：
- `camera_feature`: 拼接的三视图相机图像 (3, 512, 2048)
- `lidar_feature`: LiDAR BEV 直方图 (1/2, 256, 256)
- `status_feature`: 驾驶命令 + 速度 + 加速度 (8,)
- `gt_trajs`: 真值轨迹

#### `GoalFlowTargetBuilder` (`goalflow_features.py`)

构建训练目标：

```python
class GoalFlowTargetBuilder(AbstractTargetBuilder):
    def compute_targets(self, scene) -> Dict[str, torch.Tensor]
    def _compute_agent_targets(self, annotations)      # 代理边界框目标
    def _compute_bev_semantic_map(self, annotations, map_api, ego_pose)  # BEV 语义地图
```

**输出目标**：
- `trajectory`: 真值轨迹
- `agent_states`: 代理边界框坐标
- `agent_labels`: 代理有效性标签
- `bev_semantic_map`: BEV 语义分割标签（7类）

#### `BoundingBox2DIndex` (`goalflow_features.py`)

2D 边界框索引枚举，定义 X, Y, HEADING, LENGTH, WIDTH 的位置。

### 5.3 损失函数

#### `goalflow_loss()` (`goalflow_loss.py`)

总损失函数，根据训练阶段组合不同损失：

```python
def goalflow_loss(targets, predictions, config: GoalFlowConfig) -> Dict[str, torch.Tensor]
```

| 训练阶段 | 损失组合 |
|----------|----------|
| 仅感知 | `agent_class_weight * CE + agent_box_weight * L1 + bev_semantic_weight * CE` |
| 轨迹规划 | `trajectory_weight * L1 + agent losses + bev_semantic_weight * CE` |
| 目标点构建 | `dac_score_weight * BCE + im_score_weight * CE + bev_semantic_weight * CE` |

#### `_agent_loss()` (`goalflow_loss.py`)

匈牙利匹配代理检测损失，使用 `scipy.optimize.linear_sum_assignment` 进行最优匹配。

#### `imitation_loss()` (`goalflow_model_navi.py`)

IM Score 模仿学习损失：基于距离的软标签 + 交叉熵。

#### `dac_loss()` (`goalflow_model_navi.py`)

DAC Score 二元交叉熵损失。

### 5.4 骨干网络类

#### `V299Backbone` (`v99_backbone.py`)

多模态融合骨干网络，融合 Camera 和 LiDAR 特征：

```python
class V299Backbone(nn.Module):
    def __init__(self, config)
    def forward(self, image, lidar) -> Tuple[features, fused_features, image_feature_grid]
    def fuse_features(self, image_features, lidar_features, layer_idx)
    def top_down(self, x)  # FPN 自顶向下融合
```

**架构**：
- 图像分支：VoVNet-V99 + FPN-P6
- LiDAR 分支：ResNet34 (timm)
- 融合：4 层 GPT Transformer 交叉注意力
- 输出：FPN 自顶向下融合的 BEV 特征图

#### `GPT` (`v99_backbone.py`)

Transformer 融合模块，将图像和 LiDAR 特征拼接后通过自注意力融合：

```python
class GPT(nn.Module):
    def __init__(self, n_embd, config, lidar_time_frames)
    def forward(self, image_tensor, lidar_tensor)
```

### 5.5 数据加载与缓存

#### `SceneLoader` (`dataloader.py`)

加载 NAVSIM 场景数据，支持按场景过滤器筛选：

```python
class SceneLoader:
    def __init__(self, navsim_log_path, sensor_blobs_path, scene_filter, ...)
```

#### `MetricCacheLoader` (`dataloader.py`)

加载预计算的度量缓存：

```python
class MetricCacheLoader:
    def __init__(self, cache_path, ...)
```

#### `Dataset` / `CacheOnlyDataset` (`dataset.py`)

PyTorch 数据集类，分别用于从原始场景加载和从缓存加载。

#### `AgentLightningModule` (`agent_lightning_module.py`)

PyTorch Lightning 训练模块，封装训练/验证/测试逻辑：

```python
class AgentLightningModule(pl.LightningModule):
    def forward(self, batch)
    def training_step(self, batch, batch_idx)
    def validation_step(self, batch, batch_idx)
    def test_step(self, batch, batch_idx)
```

### 5.6 评估与评分

#### `pdm_score()` (`evaluate/pdm_score.py`)

PDM 评分核心函数，评估轨迹质量：

```python
def pdm_score(metric_cache, model_trajectory, trajectory_sampling, simulator, scorer) -> PDMResults
```

#### `PDMClosedPlanner` (`pdm_closed_planner.py`)

PDM 闭环规划器，用于生成和评估候选轨迹。

#### `MetricCache` (`metric_cache.py`)

度量缓存数据结构，存储轨迹、初始状态、观测、中心线、路线和可行驶区域。

---

## 6. 依赖关系

### 6.1 模块间依赖

```
goalflow_agent_traj.py ──▶ goalflow_model_traj.py ──▶ v99_backbone.py ──▶ vovnet/
                          │                           │                   (VoVNet-V99+FPN)
                          │                           └──▶ diffusion_es.py
                          ├──▶ goalflow_features.py
                          ├──▶ goalflow_loss.py
                          └──▶ goalflow_config.py

goalflow_agent_navi.py ──▶ goalflow_model_navi.py ──▶ v99_backbone.py
                           ├──▶ goalflow_features.py
                           └──▶ goalflow_config.py

run_training.py ──▶ agent_lightning_module.py ──▶ goalflow_agent_traj/navi
                  ├──▶ dataset.py ──▶ goalflow_features.py
                  └──▶ builders/

run_pdm_score.py ──▶ pdm_score.py ──▶ pdm_planner/
                    ├──▶ dataloader.py
                    └──▶ goalflow_agent_traj

run_generate_trajs.py ──▶ goalflow_agent_traj ──▶ goalflow_model_traj
```

### 6.2 外部依赖清单

| 类别 | 依赖 | 版本 | 用途 |
|------|------|------|------|
| **深度学习框架** | PyTorch | 2.0.0+cu118 | 核心训练与推理 |
| | torchvision | 0.15.1+cu118 | 图像预处理 |
| | torchaudio | 2.0.0+cu118 | 音频（非核心） |
| | pytorch-lightning | 2.2.1 | 训练框架 |
| | torchmetrics | 0.7.2 | 指标计算 |
| **扩散模型** | diffusers | 0.21.2 | Flow Matching / 扩散模型 |
| **视觉模型** | timm | 0.6.12 | LiDAR ResNet 骨干 |
| | fvcore | 0.1.5 | VoVNet 配置 |
| | kornia | 0.7.3 | 可微计算机视觉 |
| **位置编码** | positional-encodings | 6.0.1 | 位置编码 |
| | einops | 0.8.0 | 张量操作 |
| **数据处理** | numpy | 1.22.4 | 数值计算 |
| | pandas | 1.5.3 | 数据处理 |
| | scipy | 1.10.1 | 匈牙利匹配 |
| | scikit-learn | 1.2.2 | 机器学习工具 |
| | opencv-python | 4.8.1.78 | 图像处理 |
| | Pillow | 9.4.0 | 图像读写 |
| **地图与几何** | shapely | 2.0.1 | 几何操作 |
| | pyquaternion | 0.9.9 | 四元数运算 |
| | Fiona | 1.9.1 | 地理数据读写 |
| | geopandas | 0.12.2 | 地理数据处理 |
| | rasterio | 1.3.6 | 栅格数据 |
| | rtree | 1.0.1 | 空间索引 |
| **仿真与控制** | casadi | 3.5.6rc2 | 最优控制 |
| | control | 0.9.1 | 控制系统 |
| **配置管理** | hydra-core | 1.3.2 | Hydra 配置框架 |
| | omegaconf | 2.3.0 | 配置管理 |
| | PyYAML | 6.0.2 | YAML 解析 |
| | pydantic | 1.10.13 | 数据验证 |
| **分布式** | ray | 2.3.0 | 分布式计算 |
| **可视化** | matplotlib | 3.7.1 | 绘图 |
| | bokeh | 2.4.3 | 交互式可视化 |
| | tensorboard | 2.16.2 | 训练日志 |
| **云存储** | boto3 | 1.34.131 | AWS S3 |
| | aioboto3 | 13.1.1 | 异步 AWS |
| **其他** | tqdm | 4.65.0 | 进度条 |
| | joblib | 1.2.0 | 并行计算 |
| | pyarrow | 11.0.0 | 列式存储 |
| | openai | 0.28.1 | LLM API（非核心） |
| | dspy-ai | 2.0.4 | LLM 框架（非核心） |

---

## 7. 硬件配置与环境需求

### 7.1 硬件配置清单

#### 推荐配置（论文实验环境）

| 硬件 | 配置 | 说明 |
|------|------|------|
| **GPU** | 4 台机器 × 8 × NVIDIA RTX 4090 (24GB VRAM) | 论文实验使用的完整训练配置，共 32 张 GPU |
| **CPU** | 多核 CPU（建议 32 核+） | 数据加载与预处理 |
| **内存** | 256 GB+ | 大规模数据集加载 |
| **存储** | 2 TB+ SSD | 数据集 + 缓存 + 模型权重 |

#### 最低配置（单机训练）

| 硬件 | 配置 | 说明 |
|------|------|------|
| **GPU** | 1 × NVIDIA RTX 4090 (24GB VRAM) 或同等显卡 | 需冻结感知模块，batch_size=2 |
| **CPU** | 16 核+ | 数据加载 |
| **内存** | 128 GB+ | 场景数据加载 |
| **存储** | 1 TB+ SSD | 数据集存储 |

#### 仅评估配置

| 硬件 | 配置 | 说明 |
|------|------|------|
| **GPU** | 1 × NVIDIA GPU (16GB+ VRAM) | 推理仅需单卡 |
| **CPU** | 8 核+ | |
| **内存** | 64 GB+ | |
| **存储** | 500 GB+ | 测试数据集 + 模型权重 |

#### 关键 GPU 显存需求分析

| 训练阶段 | batch_size | tf_d_model | 估计显存需求/GPU | 说明 |
|----------|-----------|------------|-----------------|------|
| Step 1 感知训练 | 2 | 1024 | ~20 GB | V299Backbone 较大 |
| Step 2 轨迹训练 | 2 | 1024 | ~20 GB | 冻结感知时显存降低 |
| Step 3 目标点训练 | 2 | 1024 | ~20 GB | 冻结感知时显存降低 |
| 推理/评估 | 4 | 1024 | ~16 GB | anchor_size=384 时显存需求较高 |

> **注意**：训练脚本中 `dataloader.params.batch_size=2`，`tf_d_model=1024`。若 GPU 显存不足，可减小 `tf_d_model` 或 `batch_size`。若 GPU 资源充足（如单机 8×RTX 4090），可设置 `FREEZE_PERCEPTION=True` 以在 Step 2/3 中冻结感知模块，减少显存占用并加速训练。

### 7.2 软件环境清单

| 软件 | 版本要求 | 说明 |
|------|----------|------|
| **操作系统** | Linux (推荐 Ubuntu 20.04+) | 项目依赖 CUDA |
| **Python** | >= 3.9 (推荐 3.10) | `setup.py` 要求 >= 3.9 |
| **CUDA** | 11.8 | PyTorch 2.0.0+cu118 |
| **Conda** | 最新版 | 环境管理 |
| **Git** | 最新版 | 代码获取 |

#### Python 环境安装步骤

```bash
conda create -n goalflow python=3.10
conda activate goalflow
pip install -r requirements.txt
pip install -e nuplan-devkit   # nuPlan 开发工具包
pip install -e .               # 安装 navsim 包
```

#### 关键环境变量

| 变量 | 说明 |
|------|------|
| `NAVSIM_DEVKIT_ROOT` | GoalFlow 项目根目录 |
| `NAVSIM_EXP_ROOT` | 实验输出根目录（缓存、日志等） |
| `CUDA_VISIBLE_DEVICES` | 指定可见 GPU |

### 7.3 数据集存储需求

| 数据集 | 分片数 | 估计大小 | 说明 |
|--------|--------|----------|------|
| TrainVal 元数据 | 1 | ~数 GB | `openscene_metadata_trainval.tgz` |
| TrainVal 相机数据 | 200 | ~数百 GB | `openscene_sensor_trainval_camera_{0..199}.tgz` |
| TrainVal LiDAR 数据 | 200 | ~数百 GB | `openscene_sensor_trainval_lidar_{0..199}.tgz` |
| Test 元数据 | 1 | ~数 GB | `openscene_metadata_test.tgz` |
| Test 相机数据 | 32 | ~数十 GB | `openscene_sensor_test_camera_{0..31}.tgz` |
| Test LiDAR 数据 | 32 | ~数十 GB | `openscene_sensor_test_lidar_{0..31}.tgz` |
| 特征缓存 | - | ~数十 GB | 由 `run_dataset_caching` 生成 |
| 度量缓存 | - | ~数十 GB | 由 `run_metric_caching` 生成 |
| DAC 标签 | - | ~数 GB | 由 `run_dac_score` 生成 |
| 模型权重 | - | ~数 GB | V99 预训练 + GoalFlow 权重 |

> **总存储需求估计**：完整 TrainVal + Test 数据集约 **1-2 TB**，加上缓存和权重约需 **2-3 TB** 存储空间。仅评估模式只需 Test 数据集，约 **100-200 GB**。

---

## 8. 项目运行方式

### 8.1 环境安装

```bash
# 1. 克隆仓库
git clone https://github.com/YvanYin/GoalFlow.git
cd GoalFlow
mkdir data

# 2. 创建 Conda 环境
conda create -n goalflow python=3.10
conda activate goalflow

# 3. 安装依赖
pip install -r requirements.txt
pip install -e nuplan-devkit
pip install -e .

# 4. 配置数据路径
# 确保 default_evaluation.yaml 和 default_metric_caching.yaml 中的
# navsim_log_path 和 sensor_blobs_path 匹配你的数据集路径
```

### 8.2 数据准备

```bash
# 下载 TrainVal 数据集（训练用）
sh download/download_trainval.sh

# 下载 Test 数据集（评估用）
sh download/download_test.sh

# 下载地图数据
sh download/download_maps.sh

# 下载 Mini 数据集（调试用）
sh download/download_mini.sh
```

### 8.3 缓存生成

```bash
# Step 1: 缓存特征（训练和生成轨迹需要）
sh scripts/cahce/run_dataset_cache_test.sh       # 仅评估时只需此步
sh scripts/cahce/run_dataset_cache_tranval.sh     # 训练时需要

# Step 2: 缓存度量（评估轨迹需要）
sh scripts/cahce/run_metric_caching_test.sh       # 仅评估时只需此步
sh scripts/cahce/run_metric_caching_trainval.sh   # 训练时需要

# Step 3: 缓存 DAC 标签（可选，用于训练目标点模块）
# 需指定 METRIC_PATH（来自 run_metric_caching_trainval.sh 的输出）
sh scripts/generate/run_generate_dac_label.sh
# 也可直接下载预计算的 DAC 标签
```

### 8.4 模型训练

#### Step 1: 训练感知模块

```bash
# 下载 V99 预训练权重到 data/ 目录
sh scripts/training/run_goalflow_training_perception.sh
```

关键参数：
- `ONLY_PERCEPTION=True`
- `V99_PRETRAINED_PATH`：V99 预训练权重路径
- `tf_d_model=1024`
- `batch_size=2`

#### Step 2: 训练轨迹规划模块

```bash
sh scripts/training/run_goalflow_training_traj.sh
```

关键参数：
- `ONLY_PERCEPTION=False`
- `FREEZE_PERCEPTION=True`（推荐，减少训练时间）
- `CHECKPOINT_PATH`：Step 1 输出的感知模块权重
- `FEATURE_PATH`：特征缓存路径
- `trajectory_weight=50.0`

#### Step 3: 训练目标点构建模块（可选）

```bash
sh scripts/training/run_goalflow_training_navi.sh
```

关键参数：
- `FREEZE_PERCEPTION=True`
- `CHECKPOINT_PATH`：Step 2 输出的模型权重
- `dac_score_weight=0.005`
- `im_score_weight=1.0`

### 8.5 模型评估

#### 准备评估文件

从 [Google Drive](https://drive.google.com/drive/folders/1iWsPwpqM4WaUVVRZU3xIMPdOaJVB2Kub) 下载以下文件到 `data/` 目录：

- `goalflow_traj_epoch=54-step=18260.ckpt`（感知模块 + 轨迹解码器）
- `goal_point_scores.gz`（目标点评分）
- `cluster_points_8192_.npy`（目标点词汇表）
- `goalflow_navi_epoch=99-step=132500.ckpt`（可选，感知模块 + 目标点构建模块）

#### 评估流程

```bash
# 1. 生成轨迹
sh scripts/generate/run_generate_trajs.sh

# 2. 评估轨迹
sh scripts/evaluation/run_goalflow_trajs.sh
```

#### 生成目标点评分（可选）

```bash
sh scripts/generate/run_generate_navi.sh
```

---

## 9. 数据流与推理管线

```
输入数据流:
┌─────────────────────────────────────────────────────────────┐
│ AgentInput                                                  │
│ ├── cameras[-1]                                             │
│ │   ├── cam_l0.image (1024, 1088, 3)  ──┐                  │
│ │   ├── cam_f0.image (1024, 1920, 3)  ──┼─ 拼接 → (3,512,2048) │
│ │   └── cam_r0.image (1024, 1088, 3)  ──┘                  │
│ ├── lidars[-1]                                              │
│ │   └── lidar_pc → 2D直方图 → (1, 256, 256)               │
│ └── ego_statuses[-1]                                        │
│     ├── driving_command (2,)                                │
│     ├── ego_velocity (2,)                                   │
│     └── ego_acceleration (2,)                               │
└─────────────────────────────────────────────────────────────┘

推理管线:
Camera (3,512,2048) ──┐
                      ├─▶ V299Backbone ──▶ BEV Feature (B,512,8,8)
LiDAR  (1,256,256) ───┘         │
                                ▼
                    BEV Downscale → (B,64,256)
                                │
                    Status Encoding → (B,1,256)
                                │
                    Concat + KeyVal Embedding
                                │
                    Transformer Decoder
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
            Trajectory Query          Agent Query
            (B,1,256)                (B,30,256)
                    │                       │
                    ▼                       ▼
            Scene Feature             Agent Head
            Encoding                  → agent_states
                    │                 → agent_labels
                    ▼
        ┌─── has_navi? ───┐
        │                  │
        ▼                  ▼
   Navi Feature      No Navi Feature
   Encoding               │
        │                  │
        └──────┬───────────┘
               ▼
        Flow Matching Denoiser
        (8× Parallel Attention)
               │
               ▼
        Trajectory Decoder MLP
               │
               ▼
        Denormalize → Multimodal Trajectories
        (B, anchor_size, 8, 3)
               │
               ▼
        Trajectory Scorer
        (nearest to goal / mean)
               │
               ▼
        Final Trajectory (B, 8, 3)
```

---

## 10. 配置系统

项目使用 **Hydra** 配置框架，配置文件位于 `navsim/planning/script/config/`。

### 配置层次结构

```
goalflow_training.yaml (主配置)
├── default_common.yaml (通用配置)
├── default_evaluation.yaml (评估配置)
├── default_train_val_test_log_split.yaml (数据集划分)
└── agent: goalflow_agent_traj.yaml (代理配置)
    └── config: GoalFlowConfig (模型配置)
```

### 关键配置参数

#### GoalFlowConfig 核心参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `topk` | 1 | 目标点选择 Top-K |
| `generate` | 'trajectory' | 生成类型 |
| `alpha` | 3.0 | 采样调度参数 |
| `fusion` | False | 是否融合有/无导航轨迹 |
| `beta` | 0.0 | 融合权重 |
| `cond_threshold` | 0.0 | 条件阈值 |
| `theta` | 3.0 | DAC Score 权重系数 |
| `infer_steps` | 100 | 推理去噪步数（评估时设为 5） |
| `anchor_size` | 10 | 采样轨迹数量（评估时设为 384） |
| `tf_d_model` | 256 | Transformer 隐藏维度（训练时设为 1024） |
| `train_scale` | 0.1 | 训练噪声缩放 |
| `test_scale` | 0.1 | 测试噪声缩放 |
| `freeze_perception` | True | 是否冻结感知模块 |
| `only_perception` | False | 是否仅训练感知模块 |
| `has_navi` | False | 是否使用 GT 导航点 |
| `has_student_navi` | False | 是否使用学习到的导航点 |
| `start` | True | 是否包含起始点 |
| `cur_sampling` | False | 是否使用 CUR 采样调度 |
| `use_nearest` | False | 是否使用最近目标点选择 |
| `voc_path` | '' | 聚类词汇表路径 |
| `v99_pretrained_path` | '' | V99 预训练权重路径 |

#### 损失权重参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `trajectory_weight` | 10.0 | 轨迹损失权重 |
| `agent_class_weight` | 10.0 | 代理分类损失权重 |
| `agent_box_weight` | 1.0 | 代理框损失权重 |
| `bev_semantic_weight` | 10.0 | BEV 语义损失权重 |
| `dac_score_weight` | 10.0 | DAC 评分损失权重 |
| `im_score_weight` | 10.0 | IM 评分损失权重 |

#### BEV 地图参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `bev_pixel_width` | 256 | BEV 地图像素宽度 |
| `bev_pixel_height` | 128 | BEV 地图像素高度 |
| `bev_pixel_size` | 0.25 | 每像素对应米数 |
| `num_bev_classes` | 7 | BEV 语义类别数 |
| `lidar_min/max_x/y` | ±32 | LiDAR BEV 范围 |
| `pixels_per_meter` | 4.0 | 每米像素数 |

#### 传感器参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `camera_width` | 1024 | 相机图像宽度 |
| `camera_height` | 256 | 相机图像高度 |
| `lidar_resolution_width` | 256 | LiDAR 分辨率宽度 |
| `lidar_resolution_height` | 256 | LiDAR 分辨率高度 |
| `trajectory_sampling` | 5.5s / 0.5s | 轨迹采样：5.5秒，0.5秒间隔 |

---

## 附录：项目关键设计决策

1. **Flow Matching 替代扩散模型**：使用 Flow Matching 实现轨迹生成，推理时仅需 1-5 步去噪，大幅提升效率
2. **目标点词汇表**：预定义 8192 个候选目标点（通过聚类生成），避免连续空间搜索
3. **多旋转增强**：轨迹编码时使用 10 次旋转变换（`normalize_xy_rotation`），增强旋转不变性
4. **感知模块冻结策略**：在 Step 2/3 中可冻结感知模块，在单机配置下实现接近多机训练的性能
5. **条件/无条件融合**：评估时支持融合有导航条件和无导航条件的轨迹生成结果（`fusion=True`）
6. **PDM 评分体系**：使用 NAVSIM 的 PDM Score 作为评估指标，包含 NC、DAC、TTC、CF、EP 五个子指标

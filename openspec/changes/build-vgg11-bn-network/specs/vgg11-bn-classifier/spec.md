## ADDED Requirements

### Requirement: 系统必须构建经典 VGG11-BN 特征提取器

系统 SHALL 提供 VGG11-BN 模型，其特征提取器 MUST 按 `64-M-128-M-256-256-M-512-512-M-512-512-M` 配置包含八个 3×3 卷积层和五个最大池化层。每个卷积层后 MUST 依次包含 Batch Normalization 与 ReLU 激活。

#### Scenario: 检查网络层序列

- **WHEN** 测试代码遍历构建完成的特征提取器
- **THEN** 卷积通道、最大池化位置以及每个卷积后的 Batch Normalization 和 ReLU 顺序与经典 VGG11-BN 配置一致

### Requirement: 模型必须提供可配置的分类构建接口

系统 SHALL 通过稳定的 `vgg11_bn` 模型标识和构建函数创建模型。构建接口 MUST 接收类别数、权重来源和分类头类型，并 MUST 默认产生八分类模型。

#### Scenario: 使用项目默认配置构建模型

- **WHEN** 调用方以默认类别数构建 `vgg11_bn`
- **THEN** 系统返回可接收三通道图像并产生八个类别 logits 的模型

#### Scenario: 使用不同类别数构建模型

- **WHEN** 调用方传入一个大于零的 `num_classes`
- **THEN** 最终线性层的输出维度等于该类别数

#### Scenario: 类别数无效

- **WHEN** 调用方传入零或负数类别数
- **THEN** 构建接口以明确错误拒绝该配置

### Requirement: 模型必须支持标准头和 GAP 紧凑头

系统 MUST 支持 `standard` 与 `gap` 两种分类头。`standard` 头 SHALL 使用 7×7 自适应池化并仅将最终分类层替换为目标类别数；`gap` 头 SHALL 使用 1×1 全局自适应池化、Dropout 和从 512 个特征到目标类别数的线性层。所选头部类型 MUST 可从配置和检查点元数据中识别。

#### Scenario: 构建预训练标准头

- **WHEN** 调用方选择 ImageNet 权重和 `standard` 头
- **THEN** 系统加载兼容的 VGG11-BN 权重并将最终输出层替换为目标类别数

#### Scenario: 构建从零训练 GAP 头

- **WHEN** 调用方不加载预训练权重并选择 `gap` 头
- **THEN** 系统构建全局平均池化与 512 维输入的紧凑分类头

#### Scenario: 头部类型未知

- **WHEN** 调用方传入非 `standard`、非 `gap` 的头部类型
- **THEN** 构建接口以明确错误拒绝该配置

### Requirement: VGG11-BN 必须独立输出分类 logits

模型 SHALL 接收形状为 `N×3×224×224` 的浮点图像 batch，并 MUST 直接返回形状为 `N×num_classes` 的有限值 logits。该前向路径 MUST NOT 调用 ResNet18、YOLO 或其他分类器，也 MUST NOT 在模型内部应用 softmax 或计算损失。

#### Scenario: 执行八分类前向传播

- **WHEN** VGG11-BN 接收一个 `N×3×224×224` 的有效 batch
- **THEN** 模型仅依靠自身参数返回形状为 `N×8` 且不含 NaN 或 Inf 的 logits

#### Scenario: 验证模型独立性

- **WHEN** 测试在不提供 ResNet18、YOLO 或其他模型实例的环境中运行 VGG11-BN
- **THEN** 构建与前向传播均成功完成

### Requirement: 模型必须通过最小训练冒烟测试

系统 SHALL 提供可重复的单 batch 冒烟测试。测试 MUST 使用固定随机种子执行前向传播、交叉熵计算、反向传播和一次优化器更新，并 MUST 验证至少一个可训练参数获得有限梯度且更新后发生变化。

#### Scenario: 单 batch 训练步骤成功

- **WHEN** 冒烟测试使用合法合成图像和标签运行一次训练步骤
- **THEN** 损失为有限值、可训练参数获得有限梯度且至少一个参数在优化器步骤后改变

### Requirement: 检查点必须能够严格往返恢复

系统 SHALL 保存包含模型状态与重建元数据的检查点。元数据 MUST 至少包含模型标识、类别数、权重来源、分类头类型和输入尺寸；加载过程 MUST 使用严格状态字典匹配。

#### Scenario: 保存并加载同构模型

- **WHEN** 测试保存模型、依据检查点元数据重建同构模型并严格加载状态字典
- **THEN** 两个模型在 eval 模式对同一输入产生数值一致的 logits

#### Scenario: 加载不兼容检查点

- **WHEN** 检查点的结构元数据或状态字典与目标模型不兼容
- **THEN** 加载过程明确失败且不返回部分加载的模型

### Requirement: 冒烟验证必须生成可审计记录

系统 SHALL 为每次冒烟验证记录运行设备、PyTorch 与 torchvision 版本、随机种子、模型配置、输入输出形状、参数量、成功 batch size 和峰值 GPU 显存。GPU 不可用时，系统 MUST 明确记录显存与 GPU batch 探测未执行。

#### Scenario: GPU 冒烟验证完成

- **WHEN** 在 CUDA 设备上完成模型冒烟测试和 batch 探测
- **THEN** 记录包含最后成功的 batch size 与对应峰值 GPU 显存

#### Scenario: 仅 CPU 环境可用

- **WHEN** 冒烟测试运行时 CUDA 不可用
- **THEN** 功能测试仍然完成且记录明确标记 GPU 数据未测而非填入推测值

### **项目名称：DNA突变对基因表达的效应预测**

版本: 1.0

负责人: cheyenne

日期: 2025.10.11

#### **1. 项目概述 (Project Overview)**

- **核心科学/工程问题**: `<根据给定的突变前后（ref/alt）的DNA序列，构建模型预测突变对基因表达的效应z>`
- **预期目标与产出**: `<定义项目的成功标准和最终交付物。构建一个预测z值MSE低、Pearson>0.9的模型，并产出一个可执行的推理脚本和一份详细的实验报告。>`
- **技术栈**: Python, PyTorch, ResNet, Pandas，tensorflow

#### **2. 环境与系统要求 (Environment & System Requirements)**

- **操作系统平台**: `<Linux (推荐)>`
- **Python 版本**: `3.12`
- **核心依赖库与版本**:
  - `torch == 2.7.0` (为确保Flash Attention等优化可用)
  - `pandas >= 2.0.0`
  - `tensorflow==2.16.1`
  - `numpy==1.26.4`
- **硬件配置**:
  - **DGPU**: `<RTX 5090>`
  - **CPU** :`25核，内存：90G`
  - **显存 (VRAM)**: `> 32 GB`
- **训练模式**:
  - **计算精度 (`PRECISION`)**: `'fp16'`  / `'bf16'` (推荐，适用于Ampere及更新架构)/ `'fp32'`
  - **分布式策略 (`DIST_STRATEGY`)**: `'single_card'` / `'ddp'` (DistributedDataParallel) / `'dp'` (DataParallel)

#### **3. 数据流管道设计 (`dataset.py`)**

- **原始数据源**:

  - **来源**: `<CSV文件>`
  - **路径**: `<定义在 config.py 中的数据根目录>`

- **预处理流程 (Preprocessing)**: `<描述从原始数据到模型可用输入的步骤，例如：标准化数值特征、将DNA序列转换为One-hot编码、图像尺寸归一化等。>`

- **数据增强策略 (Augmentation)**: `<(可选) 描述在训练期间使用的数据增强技术，例如：对DNA序列进行随机反向互补、对图像进行随机旋转和裁剪。>`

- **最终输出接口 (`__getitem__`)**:

  - **返回类型**: `dict`

  - **标准化字典结构**:

    ```
    {
        "input_modality_A": torch.Tensor, # 例如：处理后的序列数据
        "input_modality_B": torch.Tensor, # 例如：处理后的数值特征
        "target": torch.Tensor,           # 目标标签
        "metadata_id": str                # 样本ID，用于推理
    }
    ```

#### **4. 中央配置设计 (`config.py`)**

- **文件结构**:
  - **1. 实验与模型选择器**:
    - `EXPERIMENT_NAME`: `<字符串，用于命名本次实验,"ResNet_Task1_Run_n"表示第n次的模型>`
    - `MODEL_TYPE`: `<'ResNet'>`
  - **2. 路径管理**:
    - `BASE_DATA_DIR`: 原始数据根目录，"/root/autodl-tmp/converted_data"
    - `OUTPUT_DIR`: **基于 `EXPERIMENT_NAME` 和 `MODEL_TYPE` 动态生成**，确保每次实验结果完全隔离。
  - **3. 硬件与环境配置**:
    - `DEVICE`, `PRECISION`, `DIST_STRATEGY`, `NUM_WORKERS`
  - **4. 通用模型超参数**:
    - `D_MODEL`, `DROPOUT`
  - **5. 模型专属超参数 (分区域)**:
    - `CNN_PARAMS`: `<一个字典或类，包含CNN专属参数，如 kernel_sizes, out_channels>`
    - `BERT_PARAMS`: `<一个字典或类，包含BERT专属参数，如 N_LAYERS, N_HEAD>`
    - `MAMBA_PARAMS`: `<一个字典或类，包含Mamba专属参数，如 D_STATE, EXPAND>`
  - **6. 训练策略参数**:
    - `OPTIMIZER_PARAMS`: `<学习率、权重衰减、betas等>`
    - `SCHEDULER_PARAMS`: `<调度器类型、T_max、eta_min等>`
    - `TRAINING_PARAMS`: `<EPOCHS, BATCH_SIZE, GRAD_CLIP_THRESH>`
    - `EARLY_STOPPING_PARAMS`: `<patience, monitor_metric>`

#### **5. 可插拔模型架构设计 (`model/`)**

- **基类接口 (可选)**: `<可以定义一个抽象基类 AbstractModel(nn.Module)，强制所有模型实现 forward 方法和必要的属性。>`
- **模型内部结构**:
  - **模态编码器 (Encoders)**: 每个模型内部包含针对不同输入模态的独立编码器模块。
    - `self.sequence_encoder`: `<例如：CNN Tower, Mamba Stack, Transformer Encoder>`
    - `self.numerical_encoder`: `<例如：MLP>`
  - **信息融合模块 (Fusion Module)**:
    - **策略**: `<定义融合策略，例如：简单的拼接 (Concatenation)、交叉注意力 (Cross-Attention)、门控融合 (Gated Fusion)>`
  - **任务头 (Task Head)**:
    - **结构**: `<一个或多个线性层，用于将融合后的特征映射到最终的输出维度。>`

#### **6. 训练引擎设计 (`train.py`)**

- **动态实例化**: 根据 `config.py` 中的 `MODEL_TYPE` 和 `XXX_PARAMS` 动态创建模型实例。
- **高级训练策略**:
  - **优化器与调度器**: 根据 `config.py` 中的 `OPTIMIZER_PARAMS` 和 `SCHEDULER_PARAMS` 动态构建优化器和学习率调度器。
  - **梯度累积 (Gradient Accumulation)**: 实现梯度累积逻辑，以在显存有限的情况下模拟更大的批处理大小。
- **检查点策略 (Checkpointing)**:
  - **保存内容**: 同时保存模型权重、优化器状态、调度器状态、当前epoch、全局步数、最佳分数等。
  - **保存时机**:
    - `latest_checkpoint.pth`: 每个epoch结束时都保存，用于断点续训。
    - `best_model.pth`: 仅在验证集指标创下新高时保存，用于最终推理。
    - `(可选)` 按固定间隔（如每N个epoch）保存一个永久检查点。
- **实验追踪与日志**:
  - **本地日志**: 详细的CSV日志，记录每个epoch的所有指标。
  - **远程追踪 (可选)**: 集成 `TensorBoard` 或 `Weights & Biases`，用于实时监控训练曲线、模型梯度和计算图。

#### **7. 推理引擎设计 (`inference.py`)**

- **模型加载**: 严格加载 `best_model.pth` 以确保使用性能最佳的模型进行评估。
- **数据处理**: 使用与验证集完全相同的预处理流程，但禁用任何数据增强。
- **输出格式**:
  - **控制台输出**: 清晰地打印在测试集上的最终评估指标。
  - **文件输出**: 生成一个包含以下列的CSV文件：
    - `sample_id`: 样本的唯一标识符。
    - `true_label`: 真实标签。
    - `prediction_probability_class_0`, `prediction_probability_class_1`, ...: (对于分类任务) 模型输出的原始概率。
    - `prediction_value`: (对于回归任务) 模型输出的预测值。

#### **8. 项目目录结构 (Directory Structure)**

```
[项目根目录]/
│
├── train_and_infer/
│   ├── config.py             # 中央配置文件
│   ├── dataset.py            # 数据加载与预处理
│   ├── train.py              # 训练引擎
│   ├── inference.py          # 推理引擎
│   ├── model/                # 模型库存放目录
│   │   ├── __init__.py
│   │   ├── cnn_model.py
│   │   ├── mamba_model.py
│   │   └── bert_model.py
│   └── utils/                # (可选) 存放通用工具函数，如日志记录器、指标计算等
│
├── data/                     # (Git忽略) 存放原始数据
│   └── converted_data		  #存放npz格式，每个原始数据文件对应一个npz格式文件
│	│	└── train
│   │		└── chr1.npz    
│   │ 	    └── chr2.npz      
│   │		└── ...       
│   │		└── chr19.npz 						  
│	│	└── test
│   │		└── chr20.npz        
│   │		└── ...       
│   │		└── chr22.npz 	
│	└── dataset
│		└── tfrecords		  #原始训练数据
│			└── train
│			└── test
│		└── script			  #数据读取脚本
│		└── annotation
│
├── outputs/                  # (Git忽略) 所有实验结果的输出根目录
│   └── [EXPERIMENT_NAME]/      # 每次实验的独立文件夹
│       ├── saved_models/
│       ├── logs/
│       └── results/
│
├── requirements.txt          # 项目依赖
└── README.md                 # 项目说明文档
```
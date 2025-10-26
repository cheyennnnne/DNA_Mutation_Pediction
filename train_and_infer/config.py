# config.py: 中央配置文件 

import torch

# 1. 实验与模型选择器
EXPERIMENT_NAME = "Task1"
MODEL_TYPE = "LinearTransformer"  # 修改为新架构；原为"ResNet"

# 2. 路径管理
BASE_DATA_DIR = "/root/autodl-tmp"  # 从文档<定义在 config.py 中的数据根目录>，调整为本地
OUTPUT_DIR = f"/root/outputs/{EXPERIMENT_NAME}_{MODEL_TYPE}/1"  # 动态生成，确保隔离

# 3. 硬件与环境配置（匹配RTX 4090D，bf16精度）
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
PRECISION = "bf16"  # 优化：混合精度，内存减半，RTX 4090D支持
DIST_STRATEGY = "single_card"  # 'single_card' / 'ddp' / 'dp'
NUM_WORKERS = 4  # DataLoader workers，16核CPU支持

# 4. 通用模型超参数
D_MODEL = 512
DROPOUT = 0.2  # 优化：增到0.2，防过拟合和小数据集梯度消失

# 5. 模型专属超参数
CNN_PARAMS = {
    "ref_channels": 4,  # ref输入通道
    "diff_channels": 5,  # diff4 + mask1
    "out_channels": [256, 512, 768],  # 下采样通道渐增，到Transformer d_model
    "kernel_sizes": [15, 5, 5],  # 与stride匹配，下采样到~320
    "strides": [4, 4, 4]
}
TRANSFORMER_PARAMS = {  # 新增：Linear Transformer参数
    "d_model": 768,  # 嵌入维度，与CNN输出匹配
    "num_layers": 4,  # 层数4-6，避免过深
    "num_heads": 8,  # 多头
    "ffn_hidden": 3072,  # 4*d_model
    "dropout": 0.1,
    "rff_dim": 64,  # 线性注意力随机特征维度，平衡速度/精度
}

# 6. 训练策略参数
OPTIMIZER_PARAMS = {
    "lr": 5e-4,  # 优化：减到5e-4，避免爆炸/消失
    "weight_decay": 1e-6,  # 优化：减小，避免过度正则导致消失
    "betas": (0.9, 0.999)
}
SCHEDULER_PARAMS = {
    "type": "plateau",
    "mode": "max",  # 针对 val_pearson 最大化
    "factor": 0.1,
    "patience": 3
}
TRAINING_PARAMS = {
    'BATCH_SIZE': 32,  
    'EPOCHS': 50,
    'LEARNING_RATE': 5e-4,
    'GRAD_CLIP_THRESH': 5.0,  # 优化：中等clip，防爆炸后消失
}
EARLY_STOPPING_PARAMS = {
    "patience": 10,
    "monitor_metric": "val_pearson"
}
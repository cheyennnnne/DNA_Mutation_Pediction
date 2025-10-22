# config.py: 中央配置文件 

import torch

# 1. 实验与模型选择器
EXPERIMENT_NAME = "Task1"
MODEL_TYPE = "ResNet"  # 或 'Mamba', 'BERT'

# 2. 路径管理
BASE_DATA_DIR = "/root/autodl-tmp"  # 从文档<定义在 config.py 中的数据根目录>，调整为本地
OUTPUT_DIR = f"outputs/{EXPERIMENT_NAME}_{MODEL_TYPE}/1"  # 动态生成，确保隔离

# 3. 硬件与环境配置
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
PRECISION = "fp32"  # 修改为 fp32，避免 BF16 溢出
DIST_STRATEGY = "single_card"  # 'single_card' / 'ddp' / 'dp'
NUM_WORKERS = 8  # DataLoader workers

# 4. 通用模型超参数
D_MODEL = 512
DROPOUT = 0.1

# 5. 模型专属超参数
CNN_PARAMS = {
    "in_channels": 12,  # 修改为12，因为添加diff通道
    "num_blocks": 18,  # ResNet18-like，文档中<CNN_PARAMS: kernel_sizes, out_channels>，这里简化
    "kernel_sizes": [3, 3],
    "out_channels": [64, 64 , 64]
}
# BERT_PARAMS 和 MAMBA_PARAMS 类似，文档中定义为字典，此处省略（可选扩展）

# 6. 训练策略参数
OPTIMIZER_PARAMS = {
    "lr": 1e-4,  # 修改为1e-5，降低学习率
    "weight_decay": 1e-5,
    "betas": (0.9, 0.999)
}
SCHEDULER_PARAMS = {
    "type": "plateau",  # 修改为plateau
    "mode": "min",  # 针对val_loss最小化
    "factor": 0.1,
    "patience": 3
}
TRAINING_PARAMS = {
    'BATCH_SIZE': 32,  
    'EPOCHS': 50,
    'LEARNING_RATE': 1e-4,
    'GRAD_CLIP_THRESH': 1.0,
}
EARLY_STOPPING_PARAMS = {
    "patience": 10,
    "monitor_metric": "val_pearson"
}
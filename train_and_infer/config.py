# config.py: 中央配置文件 

import torch

EXPERIMENT_NAME = "ResNet_Task1"
MODEL_TYPE = "ResNet"

BASE_DATA_DIR = "/root/autodl-tmp"
OUTPUT_DIR = f"outputs/{EXPERIMENT_NAME}_{MODEL_TYPE}"

DEVICE = 0 if torch.cuda.is_available() else 'cpu'
PRECISION = "fp32"
DIST_STRATEGY = "single_card"
NUM_WORKERS = 8

D_MODEL = 512
DROPOUT = 0.1

CNN_PARAMS = {
    "in_channels": 12,
    "num_blocks": 1,  # 保持1
    "kernel_sizes": [3, 3],
    "out_channels": [64, 64, 64]
}

OPTIMIZER_PARAMS = {
    "lr": 1e-10,  # 进一步降低
    "weight_decay": 1e-5,
    "betas": (0.9, 0.999)
}
SCHEDULER_PARAMS = {
    "type": "plateau",
    "mode": "min",
    "factor": 0.1,
    "patience": 3
}
TRAINING_PARAMS = {
    'BATCH_SIZE': 32,
    'EPOCHS': 50,
    'LEARNING_RATE': 1e-4,
    'GRAD_CLIP_THRESH': 0.0001,  # 加强裁剪
}
EARLY_STOPPING_PARAMS = {
    "patience": 5,
    "monitor_metric": "val_pearson"
}

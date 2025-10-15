# train.py: 训练引擎

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast
from torch import amp as torch_amp
from torch.nn.functional import mse_loss
import numpy as np
from config import *
from dataset import DNADataset
from model.cnn_model import ResNetDNA
from utils.utils import save_checkpoint, log_metrics

# 动态实例化模型
if MODEL_TYPE == "ResNet":
    model = ResNetDNA(CNN_PARAMS)
    print("------------Load Model Successed-----------------")
else:
    raise ValueError("Unsupported model type")

model.to(DEVICE)
optimizer = optim.Adam(model.parameters(), **OPTIMIZER_PARAMS)
# 选择并构建学习率调度器，忽略配置中的 'type' 传入
_sched_params = dict(SCHEDULER_PARAMS)
_sched_type = _sched_params.pop('type', 'cosine').lower()
if _sched_type == 'cosine':
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, **_sched_params)
elif _sched_type == 'plateau':
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, **_sched_params)
else:
    raise ValueError(f"Unsupported scheduler type: {_sched_type}")
scaler = torch_amp.GradScaler('cuda')
print("------------Load Configuration Successed-----------------")



# 数据加载
print("------------Start reading datas-----------------")
train_dataset = DNADataset(mode='train', augmentation=True)
val_dataset = DNADataset(mode='test', augmentation=False)  # 用test作为val
if len(train_dataset) == 0:
    raise RuntimeError("Empty training dataset. Please check BASE_DATA_DIR and TFRecord files.")
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=TRAINING_PARAMS['BATCH_SIZE'],
                                           num_workers=NUM_WORKERS)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=TRAINING_PARAMS['BATCH_SIZE'], num_workers=NUM_WORKERS)
print("------------Load Data Successed-----------------")

# GPU 启动提示
if torch.cuda.is_available() and DEVICE == 'cuda':
    print(f"[GPU READY] Using CUDA device: {torch.cuda.get_device_name(torch.cuda.current_device())}")
else:
    print("[GPU NOT USED] Training on CPU.")


print("------------Start Training Model-----------------")
best_pearson = -float('inf')
patience_counter = 0

for epoch in range(TRAINING_PARAMS['EPOCHS']):
    model.train()
    train_loss = 0
    for batch in train_loader:
        with autocast(enabled=PRECISION in ['bf16', 'fp16']):
            inputs = batch['input_modality_A'].to(DEVICE)  # 忽略B示例
            targets = batch['target'].to(DEVICE)
            preds = model(inputs)
            loss = mse_loss(preds.squeeze(), targets)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_PARAMS['GRAD_CLIP_THRESH'])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        train_loss += loss.item()

    # 验证
    model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            inputs = batch['input_modality_A'].to(DEVICE)
            preds = model(inputs)
            val_preds.extend(preds.squeeze().cpu().numpy())
            val_targets.extend(batch['target'].cpu().numpy())
    val_mse = mse_loss(torch.tensor(val_preds), torch.tensor(val_targets)).item()
    val_pearson = float(np.corrcoef(val_preds, val_targets)[0, 1])

    # 日志和早停
    log_metrics(epoch, train_loss / len(train_loader), val_mse, val_pearson)  # 如果有utils
    if val_pearson > best_pearson:
        best_pearson = val_pearson
        save_checkpoint(model, optimizer, scheduler, epoch, best_pearson, f"{OUTPUT_DIR}/{epoch}/saved_models/best_model.pth")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOPPING_PARAMS['patience']:
            break

    # 保存latest
    save_checkpoint(model, optimizer, scheduler, epoch, best_pearson,
                    f"{OUTPUT_DIR}/saved_models/latest_checkpoint.pth")
    # 根据调度器类型调用正确的 step
    if _sched_type == 'plateau':
        scheduler.step(val_mse)
    else:
        scheduler.step()
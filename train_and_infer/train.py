# train.py: 训练引擎

import torch
import torch.nn as nn
import torch.optim as optim
from torch import amp as torch_amp
from torch.cuda.amp import GradScaler, autocast
from torch.nn.functional import mse_loss
from torch.utils.data import IterableDataset, DataLoader
import numpy as np
import os
from config import *
from dataset import DNADataset
from model.cnn_model import ResNetDNA
from utils.utils import save_checkpoint, log_metrics, plot_losses  # 导入 utils 函数（新增 plot_losses）

import matplotlib.pyplot as plt  # 添加导入用于散点图

if MODEL_TYPE == "ResNet":
    model = ResNetDNA(CNN_PARAMS)
    print("------------Load Model Successed-----------------", flush=True)
else:
    raise ValueError("Unsupported model type")

model.to(DEVICE)
optimizer = optim.RMSprop(model.parameters(), lr=OPTIMIZER_PARAMS["lr"], weight_decay=OPTIMIZER_PARAMS["weight_decay"], momentum=0.95, alpha=0.999)
_sched_params = dict(SCHEDULER_PARAMS)
_sched_type = _sched_params.pop('type', 'cosine').lower()
if _sched_type == 'cosine':
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, **_sched_params)
elif _sched_type == 'plateau':
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, **_sched_params)
else:
    raise ValueError(f"Unsupported scheduler type: {_sched_type}")
scaler = GradScaler()
print("------------Load Configuration Successed-----------------", flush=True)

print("------------Start reading datas-----------------", flush=True)
train_dataset = DNADataset(mode='train', augmentation=True, use_npz=True)
val_dataset = DNADataset(mode='test', augmentation=False, use_npz=True)
if len(train_dataset.discovered) == 0:
    raise RuntimeError("Empty training dataset. Please check BASE_DATA_DIR and files.")
train_loader = DataLoader(train_dataset, batch_size=TRAINING_PARAMS['BATCH_SIZE'], num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=TRAINING_PARAMS['BATCH_SIZE'], num_workers=0, drop_last=True)
print("------------Load Data Successed-----------------", flush=True)

if torch.cuda.is_available() and DEVICE == 'cuda':
    print(f"[GPU READY] Using CUDA device: {torch.cuda.get_device_name(torch.cuda.current_device())}")
else:
    print("[GPU NOT USED] Training on CPU.")

os.makedirs(f"{OUTPUT_DIR}/saved_models", exist_ok=True)
print("------------Start Training Model-----------------", flush=True)
train_losses = []
val_losses = []
best_pearson = -float('inf')
best_epoch = -1
patience_counter = 0

for epoch in range(TRAINING_PARAMS['EPOCHS']):
    print(f"Epoch {epoch}:")
    model.train()
    train_loss = 0.0
    num_train_samples = 0

    all_train_z = []
    for batch in train_loader:
        inputs = batch['input_modality_A'].to(DEVICE)
        num_inputs = batch['input_modality_B'].to(DEVICE)
        targets = batch['target'].to(DEVICE)
        # 新增: 归一化 z 值 (Z-Score)
        targets = (targets - targets.mean()) / (targets.std() + 1e-8)
        preds = model(inputs, x_num=num_inputs).squeeze()
        loss = mse_loss(preds, targets)  # 保持 MSE 损失

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_PARAMS['GRAD_CLIP_THRESH'])
        print(f"Gradient norm: {grad_norm}")
        optimizer.step()
        optimizer.zero_grad()

        train_loss += loss.item() * targets.size(0)
        num_train_samples += targets.size(0)
        print(f"Batch input shape: {inputs.shape}, min: {inputs.min()}, max: {inputs.max()}")

    avg_train_loss = train_loss / num_train_samples
    train_losses.append(avg_train_loss)
    print(f"Train z mean: {np.mean(all_train_z):.4f}, var: {np.var(all_train_z):.4f}")

    model.eval()
    val_loss = 0.0
    num_val_samples = 0
    val_preds_list = []
    val_targets_list = []

    with torch.no_grad():
        for batch in val_loader:
            inputs = batch['input_modality_A'].to(DEVICE)
            num_inputs = batch['input_modality_B'].to(DEVICE)
            targets = batch['target'].to(DEVICE)
            # 新增: 归一化 z 值 (Z-Score)
            targets = (targets - targets.mean()) / (targets.std() + 1e-8)
            preds = model(inputs, x_num=num_inputs).squeeze()
            val_loss += mse_loss(preds, targets, reduction='sum').item()
            num_val_samples += targets.size(0)
            val_preds_list.append(preds.cpu().numpy())
            val_targets_list.append(targets.cpu().numpy())

    avg_val_loss = val_loss / num_val_samples
    val_losses.append(avg_val_loss)

    if num_val_samples > 1:
        try:
            val_preds = np.concatenate(val_preds_list)
            val_targets = np.concatenate(val_targets_list)
            val_pearson = np.corrcoef(val_preds, val_targets)[0, 1]
            if np.isnan(val_pearson):
                print("警告：val_pearson 为 NaN，设为 0.0")
                val_pearson = 0.0
        except Exception as e:
            print(f"警告：计算 val_pearson 失败 ({str(e)})，设为 0.0")
            val_pearson = 0.0
    else:
        print("警告：验证集样本不足，val_pearson 设为 0.0")
        val_pearson = 0.0

    # 添加z统计（验证集）
    all_val_z = np.concatenate(val_targets_list)
    print(f"Val z mean: {np.mean(all_val_z):.4f}, var: {np.var(all_val_z):.4f}", flush=True)

    # 新增: 打印 preds min/max
    print(f"Val preds min: {val_preds.min()}, max: {val_preds.max()}", flush=True)

    # 调试：检查 val_preds_list 和 val_pearson
    print(f"调试：val_preds_list 长度: {len(val_preds_list)}, 样本形状: {[x.shape for x in val_preds_list[:5]]}", flush=True)
    print(f"调试：val_pearson 类型: {type(val_pearson)}, 值: {val_pearson}", flush=True)

    print(f"Epoch {epoch}: Train loss {avg_train_loss:.4f}, Val MSE {avg_val_loss:.4f}, Val Pearson {val_pearson:.4f}")
    print(f"Best Pearson: {best_pearson:.4f} at epoch {best_epoch}")

    log_metrics(epoch, avg_train_loss, avg_val_loss, val_pearson)

    if val_pearson > best_pearson:
        best_pearson = val_pearson
        best_epoch = epoch
        save_checkpoint(model, optimizer, scheduler, epoch, best_pearson, f"{OUTPUT_DIR}/saved_models/best_model_epoch_{epoch}.pth")
        print(f"Saved best model at epoch {epoch}")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOPPING_PARAMS['patience']:
            print(f"Early stopping at epoch {epoch}")
            break

    save_checkpoint(model, optimizer, scheduler, epoch, best_pearson, f"{OUTPUT_DIR}/saved_models/latest_checkpoint.pth")
    print(f"Saved latest checkpoint at epoch {epoch}")

    if _sched_type == 'plateau':
        scheduler.step(avg_val_loss)
    else:
        scheduler.step()

plot_losses(train_losses, val_losses)

# 添加散点图（在验证后）
plt.figure()
plt.scatter(val_targets, val_preds)
plt.xlabel('True Targets')
plt.ylabel('Predicted Values')
plt.title(f'Preds vs Targets at Epoch {epoch}')
plt.savefig(f"{OUTPUT_DIR}/scatter_epoch_{epoch}.png")
plt.close()

print("------------Training Completed-----------------")

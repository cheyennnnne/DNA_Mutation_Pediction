# train.py: 训练引擎

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.nn.functional import mse_loss
from torch.utils.data import IterableDataset, DataLoader
import numpy as np
import os
from config import *
from dataset import DNADataset
from model.linear_transformer_model import PureLinearTransformerDNA  # 修改：导入新模型
from utils.utils import save_checkpoint, log_metrics, plot_losses, register_gradient_hooks  

import matplotlib.pyplot as plt  # 画图

# 添加导入用于梯度记录
import torch.nn.utils as nn_utils

# 清空缓存
torch.cuda.empty_cache()

# 动态实例化模型（修改：支持PureLinearTransformer）
if MODEL_TYPE == "PureLinearTransformer":
    model = PureLinearTransformerDNA(TRANSFORMER_PARAMS, PATCH_PARAMS)  # 新模型，传入PATCH_PARAMS
    print("------------Load Model Successed-----------------", flush=True)
else:
    raise ValueError("Unsupported model type")

model.to(DEVICE)
optimizer = optim.Adam(model.parameters(), **OPTIMIZER_PARAMS)
# 调度器
_sched_params = dict(SCHEDULER_PARAMS)
_sched_type = _sched_params.pop('type', 'cosine').lower()
if _sched_type == 'cosine':
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, **_sched_params)
elif _sched_type == 'plateau':
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, **_sched_params)
else:
    raise ValueError(f"Unsupported scheduler type: {_sched_type}")
scaler = GradScaler(enabled=(PRECISION in ("fp16", "bf16") and torch.cuda.is_available()))
print("------------Load Configuration Successed-----------------", flush=True)

# 数据加载（保留NPZ）
print("------------Start reading datas-----------------", flush=True)
train_dataset = DNADataset(mode='train', augmentation=True, use_npz=True)
val_dataset = DNADataset(mode='test', augmentation=False, use_npz=True)
if len(train_dataset.discovered) == 0:
    raise RuntimeError("Empty training dataset.")

# Z-Score标准化（保留）
print("Calculating Z-Score statistics from training set...")
all_train_z = np.array([s['z'] for s in train_dataset.ds])
z_mean = np.mean(all_train_z)
z_std = np.std(all_train_z)
print(f"Computed z-stats: mean={z_mean:.4f}, std={z_std:.4f}", flush=True)
train_dataset.set_z_stats(z_mean, z_std)
val_dataset.set_z_stats(z_mean, z_std)

train_loader = DataLoader(train_dataset, batch_size=TRAINING_PARAMS['BATCH_SIZE'], num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=TRAINING_PARAMS['BATCH_SIZE'], num_workers=NUM_WORKERS)
print("------------Load Data Successed-----------------", flush=True)

# GPU提示（匹配RTX 4090D）
if torch.cuda.is_available() and DEVICE == 0:
    print(f"[GPU READY] Using CUDA device: {torch.cuda.get_device_name(DEVICE)}")
else:
    print("[GPU NOT USED] Training on CPU.")

os.makedirs(f"{OUTPUT_DIR}/saved_models", exist_ok=True)

# 训练（保留梯度钩子、早停、画图等）
print("------------Start Training Model-----------------", flush=True)
amp_dtype = torch.bfloat16 if PRECISION == "bf16" else torch.float16 if PRECISION == "fp16" else torch.float32
use_amp = PRECISION in ("fp16", "bf16") and torch.cuda.is_available()

train_losses, val_losses = [], []
best_pearson = -1.0
best_epoch = 0
patience_counter = 0
gradient_stats = {}
gradient_logs = []
hooks = register_gradient_hooks(model, gradient_stats)  # 保留梯度钩子

for epoch in range(1, TRAINING_PARAMS['EPOCHS'] + 1):
    print(f'Epoch {epoch}:')  # 修正拼写
    model.train()
    train_loss = 0.0
    num_train_samples = 0
    
    for batch in train_loader:
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):  # 现代化autocast
            ref_inputs = batch['input_ref'].to(DEVICE)
            diff_inputs = batch['input_diff'].to(DEVICE)
            num_inputs = batch['input_modality_B'].to(DEVICE)
            targets = batch['target'].to(DEVICE)
            preds = model(ref_inputs, diff_inputs, num_inputs)
            loss = mse_loss(preds.squeeze(), targets)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        train_loss += loss.item() * targets.size(0)
        num_train_samples += targets.size(0)
    
    avg_train_loss = train_loss / num_train_samples
    train_losses.append(avg_train_loss)
    
    # 验证（保留Pearson计算）
    model.eval()
    val_loss = 0.0
    num_val_samples = 0
    val_preds_list, val_targets_list = [], []
    
    with torch.no_grad():
        for batch in val_loader:
            with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                ref_inputs = batch['input_ref'].to(DEVICE)
                diff_inputs = batch['input_diff'].to(DEVICE)
                num_inputs = batch['input_modality_B'].to(DEVICE)
                targets = batch['target'].to(DEVICE)
                preds = model(ref_inputs, diff_inputs, num_inputs)
                loss = mse_loss(preds.squeeze(), targets)
            
            val_loss += loss.item() * targets.size(0)
            num_val_samples += targets.size(0)
            # 转换为 float32 再转 NumPy，避免 bfloat16 错误
            val_preds_list.append(preds.float().cpu().numpy())
            val_targets_list.append(targets.float().cpu().numpy())
    
    avg_val_loss = val_loss / num_val_samples
    val_losses.append(avg_val_loss)
    
    # Pearson（生物：评估预测z与真实z的相关性，>0.9表示高准确）
    val_preds = np.concatenate(val_preds_list).flatten()
    val_targets = np.concatenate(val_targets_list).flatten()
    if np.std(val_preds) > 1e-8 and np.std(val_targets) > 1e-8:
        val_pearson = np.corrcoef(val_preds, val_targets)[0, 1]
    else:
        val_pearson = 0.0
    
    print(f"Epoch {epoch}: Train loss {avg_train_loss:.4f}, Val MSE {avg_val_loss:.4f}, Val Pearson {val_pearson:.4f}", flush=True)
    
    log_metrics(epoch, avg_train_loss, avg_val_loss, val_pearson)
    
    # 梯度日志（保留）
    gradient_logs.append({
        'epoch': epoch,
        'gradient_stats': {layer: stats.copy() for layer, stats in gradient_stats.items()}
    })
    gradient_stats.clear()
    
    # 早停（保留）
    if val_pearson > best_pearson + 0.001:
        best_pearson = val_pearson
        best_epoch = epoch
        save_checkpoint(model, optimizer, scheduler, epoch, best_pearson, f"{OUTPUT_DIR}/saved_models/best_model_epoch_{epoch}.pth")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOPPING_PARAMS['patience']:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break
    
    # 保存最新
    save_checkpoint(model, optimizer, scheduler, epoch, best_pearson, f"{OUTPUT_DIR}/saved_models/latest_checkpoint.pth")
    
    # 调度器
    if _sched_type == 'plateau':
        scheduler.step(-val_pearson)
    else:
        scheduler.step()

# 移除钩子并保存梯度txt（保留）
for h in hooks:
    h.remove()
with open(f"{OUTPUT_DIR}/gradient_changes.txt", 'w') as f:
    f.write("Epoch\tLayer\tNorm\tMean\tStd\tMax\tMin\n")
    for log in gradient_logs:
        epoch = log['epoch']
        for layer, stats in log['gradient_stats'].items():
            f.write(f"{epoch}\t{layer}\t{stats.get('norm', 0.0):.4f}\t{stats.get('mean', 0.0):.4f}\t{stats.get('std', 0.0):.4f}\t{stats.get('max', 0.0):.4f}\t{stats.get('min', 0.0):.4f}\n")

# 绘制损失曲线（保留）
plot_losses(train_losses, val_losses)

# 散点图（保留）
plt.figure()
plt.scatter(val_targets, val_preds)
plt.xlabel('True Targets')
plt.ylabel('Predicted Values')
plt.title(f'Preds vs Targets at Epoch {epoch}')
plt.savefig(f"{OUTPUT_DIR}/scatter_epoch_{epoch}.png")
plt.close()

print("------------Training Completed-----------------", flush=True)
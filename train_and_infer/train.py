# train.py: 训练引擎

import torch
import torch.nn as nn
import torch.optim as optim
from torch import amp as torch_amp
from torch.nn.functional import mse_loss
import numpy as np
import matplotlib.pyplot as plt  # 添加 matplotlib 导入
from config import *
from dataset import DNADataset
from model.cnn_model import ResNetDNA
# from utils.utils import save_checkpoint, log_metrics  # 如果存在

# 动态实例化模型
if MODEL_TYPE == "ResNet":
    model = ResNetDNA(CNN_PARAMS)
    print("------------Load Model Successed-----------------")
else:
    raise ValueError("Unsupported model type")

model.to(DEVICE)
optimizer = optim.Adam(model.parameters(), **OPTIMIZER_PARAMS)
# 选择并构建学习率调度器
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

# 数据加载（支持NPZ，默认use_npz=True）
print("------------Start reading datas-----------------")
train_dataset = DNADataset(mode='train', augmentation=True, use_npz=True)
val_dataset = DNADataset(mode='test', augmentation=False, use_npz=True)
if len(train_dataset.discovered) == 0:  # 粗略检查（IterableDataset 无len）
    raise RuntimeError("Empty training dataset. Please check BASE_DATA_DIR and files.")
train_loader = DataLoader(train_dataset, batch_size=TRAINING_PARAMS['BATCH_SIZE'], num_workers=NUM_WORKERS)  
val_loader = DataLoader(val_dataset, batch_size=TRAINING_PARAMS['BATCH_SIZE'], num_workers=NUM_WORKERS)
print("------------Load Data Successed-----------------")

# GPU 启动提示
if torch.cuda.is_available() and DEVICE == 'cuda':
    print(f"[GPU READY] Using CUDA device: {torch.cuda.get_device_name(torch.cuda.current_device())}")
else:
    print("[GPU NOT USED] Training on CPU.")


# 初始化损失记录
train_losses = []
val_losses = []

print("------------Start Training Model-----------------")
best_pearson = -float('inf')
patience_counter = 0

for epoch in range(TRAINING_PARAMS['EPOCHS']):
    model.train()
    train_loss = 0
    batch_count = 0
    for batch in train_loader:
        with torch_amp.autocast(device_type='cuda', enabled=PRECISION in ['bf16', 'fp16'], dtype=torch.float16 if PRECISION=='fp16' else torch.bfloat16 if PRECISION=='bf16' else torch.float32):
            inputs = batch['input_modality_A'].to(DEVICE)
            num_inputs = batch['input_modality_B'].to(DEVICE)  # 传入数值特征
            targets = batch['target'].to(DEVICE)
            preds = model(inputs, x_num=num_inputs)  # 修改调用
            loss = mse_loss(preds.squeeze(), targets)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_PARAMS['GRAD_CLIP_THRESH'])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        train_loss += loss.item()
        batch_count += 1

    # 计算平均训练损失
    avg_train_loss = train_loss / batch_count if batch_count > 0 else 0
    train_losses.append(avg_train_loss)

    # 验证
    model.eval()
    val_preds, val_targets = [], []
    val_loss = 0
    val_batch_count = 0
    with torch.no_grad():
        for batch in val_loader:
            inputs = batch['input_modality_A'].to(DEVICE)
            num_inputs = batch['input_modality_B'].to(DEVICE)
            targets = batch['target'].to(DEVICE)
            preds = model(inputs, x_num=num_inputs)
            val_loss += mse_loss(preds.squeeze(), targets).item()
            # 修改为 append 以处理标量情况
            val_preds.append(preds.squeeze().cpu().numpy())
            val_targets.append(targets.cpu().numpy())
            val_batch_count += 1

    # 展平列表（因为 append 后是 list of arrays，可能标量 array）
    val_preds = np.concatenate(val_preds).flatten()
    val_targets = np.concatenate(val_targets).flatten()

    avg_val_loss = val_loss / val_batch_count if val_batch_count > 0 else 0
    val_losses.append(avg_val_loss)
    val_pearson = float(np.corrcoef(val_preds, val_targets)[0, 1]) if val_preds.size > 1 else 0  # 避免单样本 corrcoef 错误

    # 日志
    print(f"Epoch {epoch}: Train loss {avg_train_loss}, Val MSE {avg_val_loss}, Val Pearson {val_pearson}")

    # 早停
    if val_pearson > best_pearson:
        best_pearson = val_pearson
        # save_checkpoint(model, optimizer, scheduler, epoch, best_pearson, f"{OUTPUT_DIR}/{epoch}/saved_models/best_model.pth")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOPPING_PARAMS['patience']:
            print(f"Early stopping at epoch {epoch}")
            break

    # 保存latest
    # save_checkpoint(model, optimizer, scheduler, epoch, best_pearson, f"{OUTPUT_DIR}/saved_models/latest_checkpoint.pth")

    # 根据调度器类型调用 step
    if _sched_type == 'plateau':
        scheduler.step(avg_val_loss)
    else:
        scheduler.step()

# 绘制损失曲线
plt.figure(figsize=(10, 5))
plt.plot(range(len(train_losses)), train_losses, label='Train Loss', color='blue')
plt.plot(range(len(val_losses)), val_losses, label='Validation Loss', color='orange')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True)
plt.savefig(f"{OUTPUT_DIR}/loss_plot.png")
plt.close()
print(f"Loss plot saved to {OUTPUT_DIR}/loss_plot.png")

print("------------Training Completed-----------------")
# train.py: 训练引擎，支持测试和完整训练

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.nn.functional import mse_loss
import numpy as np
from scipy.stats import pearsonr
import os
import argparse
from config import *
from dataset import DNADataset
from model.cnn_model import ResNetDNA
from utils.utils import save_checkpoint, log_metrics

# 命令行参数
parser = argparse.ArgumentParser(description="Train ResNetDNA model")
parser.add_argument('--test-run', action='store_true', help="Run with small dataset for testing")
args = parser.parse_args()

# 设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据集
if args.test_run:
    # 测试模式：只用 chr1.tfr
    train_files = ["/root/autodl-tmp/dataset/tfrecords/train/chr1.tfr"]
    test_dataset = DNADataset(mode='train', augmentation=False, files=train_files)  # 用 train 的 chr1 测试
    train_dataset = test_dataset  # 测试时 train 和 test 相同
    print(f"Test run: Using {train_files}, {len(train_dataset)} samples")
else:
    # 完整训练：所有文件或 NPZ
    train_dataset = DNADataset(mode='train', augmentation=True, npz_dir='converted_data')
    test_dataset = DNADataset(mode='test', augmentation=False, npz_dir='converted_data')
    print(f"Full training: Train {len(train_dataset)} samples, Test {len(test_dataset)} samples")

# DataLoader
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=TRAINING_PARAMS['BATCH_SIZE'],
    num_workers=NUM_WORKERS,
    pin_memory=True,
    prefetch_factor=4,
    shuffle=True
)
test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=TRAINING_PARAMS['BATCH_SIZE'],
    num_workers=NUM_WORKERS,
    pin_memory=True,
    prefetch_factor=4
)

# 模型
model = ResNetDNA(CNN_PARAMS).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=TRAINING_PARAMS['LEARNING_RATE'])
scaler = GradScaler(enabled=PRECISION in ['bf16', 'fp16'])

# 训练循环
def train_epoch(model, loader, optimizer, scaler):
    model.train()
    total_loss = 0
    for batch in loader:
        inputs = batch['input_modality_A'].to(DEVICE)  # [batch, 20480, 8]
        targets = batch['target'].to(DEVICE)  # [batch]
        with autocast('cuda', enabled=PRECISION in ['bf16', 'fp16'], dtype=torch.bfloat16 if PRECISION == 'bf16' else torch.float16):
            preds = model(inputs)  # [batch, 1]
            loss = mse_loss(preds.squeeze(), targets)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_PARAMS['GRAD_CLIP_THRESH'])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(loader)

# 验证
def validate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            inputs = batch['input_modality_A'].to(DEVICE)
            target = batch['target'].to(DEVICE)
            with autocast('cuda', enabled=PRECISION in ['bf16', 'fp16'], dtype=torch.bfloat16 if PRECISION == 'bf16' else torch.float16):
                pred = model(inputs).squeeze()
            preds.append(pred.cpu().numpy())
            targets.append(target.cpu().numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    mse = mse_loss(torch.tensor(preds), torch.tensor(targets)).item()
    pcc = pearsonr(preds, targets)[0]
    return mse, pcc

# 主循环
epochs = 2 if args.test_run else TRAINING_PARAMS['EPOCHS']
for epoch in range(epochs):
    train_loss = train_epoch(model, train_loader, optimizer, scaler)
    val_mse, val_pcc = validate(model, test_loader)
    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val MSE: {val_mse:.4f}, Val PCC: {val_pcc:.4f}")
    
    if not args.test_run:
        save_checkpoint(model, optimizer, epoch, train_loss, val_mse, val_pcc)

print("Training completed")
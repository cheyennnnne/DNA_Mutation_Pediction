# inference.py: 模型推理（NPZ 格式）

import torch
import numpy as np
from torch.amp import autocast
from torch.nn.functional import mse_loss
from scipy.stats import pearsonr
import os
import glob
import pandas as pd
from config import *
from dataset import DNADataset
from model.cnn_model import ResNetDNA

# 设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据集
test_dataset = DNADataset(mode='test', augmentation=False)
test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=TRAINING_PARAMS['BATCH_SIZE'],
    num_workers=NUM_WORKERS,
    pin_memory=True,
    prefetch_factor=4
)
print(f"Inference: Test {len(test_dataset)} samples")

# 模型
model = ResNetDNA(CNN_PARAMS).to(DEVICE)
checkpoint = torch.load("checkpoint.pt")  # 假设检查点路径
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 推理
def infer(model, loader):
    val_preds_list, val_targets_list, metadata = [], [], []
    with torch.no_grad():
        for batch in loader:
            inputs = batch['input_modality_A'].to(DEVICE)
            target = batch['target'].to(DEVICE)
            metadata_id = batch['metadata_id']
            with autocast('cuda', enabled=PRECISION in ['bf16', 'fp16'], dtype=torch.bfloat16 if PRECISION == 'bf16' else torch.float16):
                pred = model(inputs).squeeze()
            # 追加列表，确保即使单值也为 list
            val_preds_list.append(np.atleast_1d(pred.cpu().numpy()))
            val_targets_list.append(np.atleast_1d(target.cpu().numpy()))
            metadata.extend(metadata_id)
    val_preds = np.concatenate(val_preds_list)
    val_targets = np.concatenate(val_targets_list)
    mse = mse_loss(torch.tensor(val_preds), torch.tensor(val_targets)).item()
    pcc = pearsonr(val_preds, val_targets)[0] if len(val_preds) > 1 else 0.0
    return val_preds, val_targets, metadata, mse, pcc

# 运行推理
preds, targets, metadata, mse, pcc = infer(model, test_loader)
print(f"Test MSE: {mse:.4f}, Test PCC: {pcc:.4f}")

# 保存结果
results = pd.DataFrame({
    'gene_id': metadata,
    'pred': preds,
    'target': targets
})
results.to_csv("inference_results.csv", index=False)
print("Results saved to inference_results.csv")
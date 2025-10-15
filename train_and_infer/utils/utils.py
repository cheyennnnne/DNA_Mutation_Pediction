# utils.py: 通用工具

import torch
import pandas as pd
from ..config import OUTPUT_DIR

def save_checkpoint(model, optimizer, scheduler, epoch, score, path):
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'epoch': epoch,
        'best_score': score
    }, path)

def log_metrics(epoch, train_loss, val_mse, val_pearson):
    df = pd.DataFrame({
        'epoch': [epoch],
        'train_loss': [train_loss],
        'val_mse': [val_mse],
        'val_pearson': [val_pearson]
    })
    df.to_csv(f"{OUTPUT_DIR}/logs/training_log.csv", mode='a', index=False)
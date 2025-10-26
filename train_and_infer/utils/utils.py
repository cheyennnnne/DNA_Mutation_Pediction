# utils.py: 通用工具

import torch
import torch.nn as nn
import csv  # 新增导入 csv
import os
from config import OUTPUT_DIR
import numpy as np  # 用于类型检查

# 新增：强制使用Agg backend，避免服务器环境渲染问题
import matplotlib
matplotlib.use('Agg')  # 在import pyplot前设置
import matplotlib.pyplot as plt

def save_checkpoint(model, optimizer, scheduler, epoch, score, path):
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'epoch': epoch,
        'best_score': score
    }, path)

def log_metrics(epoch, train_loss, val_mse, val_pearson):
    # 强制转为纯 Python 类型
    epoch = int(epoch) if epoch is not None else 0
    train_loss = float(train_loss) if train_loss is not None else 0.0
    val_mse = float(val_mse) if val_mse is not None else 0.0
    val_pearson = float(val_pearson) if val_pearson is not None else 0.0
    
    # 如果是 numpy 类型，额外处理
    if isinstance(train_loss, np.number):
        train_loss = train_loss.item()
    if isinstance(val_mse, np.number):
        val_mse = val_mse.item()
    if isinstance(val_pearson, np.number):
        val_pearson = val_pearson.item()
    
    # 调试打印（运行后可注释）
    print(f"调试 log_metrics: epoch 类型={type(epoch)}, 值={epoch}")
    print(f"调试 log_metrics: train_loss 类型={type(train_loss)}, 值={train_loss}")
    print(f"调试 log_metrics: val_mse 类型={type(val_mse)}, 值={val_mse}")
    print(f"调试 log_metrics: val_pearson 类型={type(val_pearson)}, 值={val_pearson}")
    
    # 确保日志目录存在
    os.makedirs(f"{OUTPUT_DIR}/logs", exist_ok=True)
    log_path = f"{OUTPUT_DIR}/logs/training_log.csv"
    
    # 用 csv 模块直接写入（避免 pandas bug）
    header = ['epoch', 'train_loss', 'val_mse', 'val_pearson']
    row = [epoch, train_loss, val_mse, val_pearson]
    if not os.path.exists(log_path):
        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
    with open(log_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row)

def plot_losses(train_losses, val_losses, output_dir=OUTPUT_DIR):
    """
    绘制并保存训练和验证损失曲线。
    :param train_losses: 训练损失列表
    :param val_losses: 验证损失列表
    :param output_dir: 输出目录（默认从 config 导入）
    """
    if len(train_losses) == 0:
        print("警告：损失列表为空，无法绘制曲线。", flush=True)
        return

    plt.figure(figsize=(10, 5))
    plt.plot(np.arange(len(train_losses)), np.array(train_losses), label='Train Loss', color='blue')
    plt.plot(np.arange(len(val_losses)), np.array(val_losses), label='Validation Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    save_path = f"{output_dir}/loss_plot.png"
    plt.savefig(save_path)
    plt.close()
    print(f"Loss plot saved to {save_path}", flush=True)

def print_preds (val_targets, val_preds, epoch):
    # 添加散点图（在验证后）
    plt.figure()
    plt.scatter(val_targets, val_preds)
    plt.xlabel('True Targets')
    plt.ylabel('Predicted Values')
    plt.title(f'Preds vs Targets at Epoch {epoch}')
    plt.savefig(f"{OUTPUT_DIR}/scatter_epoch_{epoch}.png")
    plt.close()

# 新增并修正：注册梯度钩子函数（用于监控梯度统计）
def register_gradient_hooks(model, gradient_stats):
    """
    为模型的每个模块注册完整的 backward 钩子，统计梯度（grad_output）。
    :param model: 要监控的模型
    :param gradient_stats: dict，用于存储每个层的梯度统计（key: 层名）
    :return: list of hooks（用于后续移除）
    """
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Linear, nn.LayerNorm)):  # 只监控常见层，可扩展
            def hook_fn(module, grad_input, grad_output):
                if name not in gradient_stats:
                    gradient_stats[name] = {'norm': [], 'mean': [], 'std': [], 'max': [], 'min': []}
                
                # 通常统计 grad_output[0]（如果有多个，取第一个）
                if grad_output and grad_output[0] is not None:
                    grad = grad_output[0].detach().cpu()
                    stats = gradient_stats[name]
                    stats['norm'].append(grad.norm().item())
                    stats['mean'].append(grad.mean().item())
                    stats['std'].append(grad.std().item())
                    stats['max'].append(grad.max().item())
                    stats['min'].append(grad.min().item())
            
            # 使用 register_full_backward_hook 以避免警告
            hook = module.register_full_backward_hook(hook_fn)
            hooks.append(hook)
    
    return hooks
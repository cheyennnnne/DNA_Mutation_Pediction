# cnn_model.py: ResNet模型

import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        out = nn.functional.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return nn.functional.relu(out + self.shortcut(x))

class ResNetDNA(nn.Module):
    def __init__(self, params):
        super().__init__()
        # 序列编码器: CNN Tower
        self.sequence_encoder = nn.Sequential(
            nn.Conv1d(params['in_channels'], 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            *[BasicBlock(64 if i == 0 else params['out_channels'][i % len(params['out_channels'])], 
                        params['out_channels'][i % len(params['out_channels'])]) 
              for i in range(params['num_blocks'])]  # 使用num_blocks=18，重复out_channels
        )
        # 数值编码器: MLP
        self.numerical_encoder = nn.Linear(1, 64)  # 如 tss_dist

        # 融合模块: Concatenation
        self.fusion = nn.Linear(64 + 64, 128)  # 假设 pool 后 64 维

        # 任务头: 线性层
        self.task_head = nn.Linear(128, 1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x_seq, x_num=None):
        # x_seq: (batch, length=20480, channels=12)  # 修改为12，因为添加diff
        x_seq = x_seq.permute(0, 2, 1)  # 转置为 (batch, channels=12, length=20480)
        out_seq = self.sequence_encoder(x_seq)
        out_seq = self.pool(out_seq).squeeze(-1)  # (batch, 64)

        if x_num is not None:
            out_num = self.numerical_encoder(x_num)  # (batch, 64)
            fused = torch.cat([out_seq, out_num], dim=1)
        else:
            fused = out_seq

        fused = self.dropout(self.fusion(fused))
        return self.task_head(fused)
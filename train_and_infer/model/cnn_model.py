# cnn_model.py: ResNet模型

import torch
import torch.nn as nn

class ResNetDNA(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.sequence_encoder = nn.Sequential(
            nn.Conv1d(params['in_channels'], 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.01),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.01),
            nn.LayerNorm([64, 1280])  # 调整为stride=2后长度
        )
        self.numerical_encoder = nn.Linear(1, 64)
        self.fusion = nn.Linear(64 + 64, 128)
        self.task_head = nn.Linear(128, 1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x_seq, x_num=None):
        x_seq = x_seq.permute(0, 2, 1)
        out_seq = self.sequence_encoder(x_seq)
        out_seq = self.pool(out_seq).squeeze(-1)
        if x_num is not None:
            out_num = self.numerical_encoder(x_num)
            fused = torch.cat([out_seq, out_num], dim=1)
        else:
            fused = out_seq
        fused = self.dropout(self.fusion(fused))
        return self.task_head(fused)

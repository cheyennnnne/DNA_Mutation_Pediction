# linear_transformer_model.py: CNN + Linear Transformer模型

import torch
import torch.nn as nn
import torch.nn.init as init

class LinearAttention(nn.Module):
    """线性注意力（Performer-style，随机特征映射）"""
    def __init__(self, d_model, num_heads, rff_dim):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.rff_dim = rff_dim  # 注意：这里用 rff_dim 而非 rff (代码中是 rff_dim)
        self.scale = self.d_head ** -0.5
        
        # 查询、键、值投影
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        
        # 输出投影
        self.out_proj = nn.Linear(d_model, d_model)
        
        # 随机特征矩阵（正交化）
        self.phi = nn.Parameter(torch.randn(num_heads, self.d_head, self.rff_dim) / (self.d_head ** 0.5))
        init.orthogonal_(self.phi)  # 正交初始化

    def forward(self, x):
        B, L, D = x.shape
        qkv = self.qkv_proj(x).reshape(B, L, 3, self.num_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 每个形状：(B, num_heads, L, d_head)
        
        # 计算 q_prime 和 k_prime（移除 transpose）
        q_prime = torch.exp(q * self.scale) @ self.phi  # (B, heads, L, d_head) @ (heads, d_head, rff_dim) -> (B, heads, L, rff_dim)
        k_prime = torch.exp(k * self.scale) @ self.phi  # 同上：(B, heads, L, rff_dim)
        
        # 计算 kv = phi(K)^T @ v（高效线性版本）
        kv = k_prime.transpose(-2, -1) @ v  # (B, heads, rff_dim, L) @ (B, heads, L, d_head) -> (B, heads, rff_dim, d_head)
        
        # 计算 numerator = q_prime @ kv
        numerator = q_prime @ kv  # (B, heads, L, rff_dim) @ (B, heads, rff_dim, d_head) -> (B, heads, L, d_head)
        
        # 计算 sum_k = phi(K)^T @ ones（用于 denom）
        ones = torch.ones(B, self.num_heads, L, 1, device=q.device)  # (B, heads, L, 1)
        sum_k = k_prime.transpose(-2, -1) @ ones  # (B, heads, rff_dim, L) @ (B, heads, L, 1) -> (B, heads, rff_dim, 1)
        
        # 计算 denom = q_prime @ sum_k + eps
        denom = q_prime @ sum_k + 1e-8  # (B, heads, L, rff_dim) @ (B, heads, rff_dim, 1) -> (B, heads, L, 1)
        
        # 计算 attn = numerator / denom
        attn = numerator / denom  # (B, heads, L, d_head) / (B, heads, L, 1) -> (B, heads, L, d_head)
        
        # 重塑为 (B, L, D)
        attn = attn.permute(0, 2, 1, 3).reshape(B, L, D)  # 先 permute 到 (B, L, heads, d_head)，然后 reshape
        return self.out_proj(attn)

class LinearTransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, ffn_hidden, dropout, rff_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = LinearAttention(d_model, num_heads, rff_dim)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.GELU(),
            nn.Linear(ffn_hidden, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class PositionalEncoding(nn.Module):
    """SinCos位置编码"""
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class LinearTransformerDNA(nn.Module):
    def __init__(self, cnn_params, transformer_params):
        super().__init__()
        ref_ch = cnn_params['ref_channels']  # 4
        diff_ch = cnn_params['diff_channels']  # 5
        out_chs = cnn_params['out_channels']  # [256,512,768]
        ks = cnn_params['kernel_sizes']
        strides = cnn_params['strides']
        
        # ref分支CNN：提取上下文特征
        self.ref_encoder = nn.Sequential(
            nn.Conv1d(ref_ch, out_chs[0], kernel_size=ks[0], stride=strides[0], padding=ks[0]//2),
            nn.BatchNorm1d(out_chs[0]),
            nn.GELU(),
            nn.Conv1d(out_chs[0], out_chs[1], kernel_size=ks[1], stride=strides[1], padding=ks[1]//2),
            nn.BatchNorm1d(out_chs[1]),
            nn.GELU(),
            nn.Conv1d(out_chs[1], out_chs[2]//2, kernel_size=ks[2], stride=strides[2], padding=ks[2]//2),
            nn.BatchNorm1d(out_chs[2]//2),
            nn.GELU()
        )
        
        # diff分支CNN：提取差异信号
        self.diff_encoder = nn.Sequential(
            nn.Conv1d(diff_ch, out_chs[0], kernel_size=ks[0], stride=strides[0], padding=ks[0]//2),
            nn.BatchNorm1d(out_chs[0]),
            nn.GELU(),
            nn.Conv1d(out_chs[0], out_chs[1], kernel_size=ks[1], stride=strides[1], padding=ks[1]//2),
            nn.BatchNorm1d(out_chs[1]),
            nn.GELU(),
            nn.Conv1d(out_chs[1], out_chs[2]//2, kernel_size=ks[2], stride=strides[2], padding=ks[2]//2),
            nn.BatchNorm1d(out_chs[2]//2),
            nn.GELU()
        )
        
        d_model = transformer_params['d_model']  # 768
        self.pos_embed = PositionalEncoding(d_model)
        
        self.transformer_blocks = nn.ModuleList([
            LinearTransformerBlock(
                d_model, 
                transformer_params['num_heads'], 
                transformer_params['ffn_hidden'], 
                transformer_params['dropout'], 
                transformer_params['rff_dim']
            ) for _ in range(transformer_params['num_layers'])
        ])
        
        self.numerical_encoder = nn.Linear(1, 64)
        
        # 融合：avg + max + num（强调差异：cat ref和diff）
        fusion_dim = 2 * d_model + 64
        self.fusion = nn.Linear(fusion_dim, 512)
        self.task_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 1)
        )
        
        # 初始化（临时修复：用relu增益，兼容当前环境）
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')  # 修改为relu
                if m.bias is not None:
                    init.constant_(m.bias, 0.1)

    def forward(self, x_ref, x_diff, x_num=None):
        x_ref = x_ref.permute(0, 2, 1)  # (B,4,20480)
        out_ref = self.ref_encoder(x_ref)  # (B,384,~320) d_model//2=384
        
        x_diff = x_diff.permute(0, 2, 1)  # (B,5,20480)

        out_diff = self.diff_encoder(x_diff)  # (B,384,~320)
        
        # 融合分支：cat ref和diff (B,768,~320)
        out = torch.cat([out_ref, out_diff], dim=1)  # 通道cat，强调差异
        out = out.permute(0, 2, 1)  # (B,L,768)
        out = self.pos_embed(out)
        
        for block in self.transformer_blocks:
            out = block(out)
        
        out_avg = out.mean(dim=1)  # (B,768)
        out_max = out.max(dim=1)[0]  # (B,768)
        out_seq = torch.cat([out_avg, out_max], dim=1)  # (B,1536)
        
        out_num = self.numerical_encoder(x_num) if x_num is not None else torch.zeros_like(out_seq[:, :64])
        fused = torch.cat([out_seq, out_num], dim=1)  # (B,1600)
        fused = nn.GELU()(self.fusion(fused))
        return self.task_head(fused)
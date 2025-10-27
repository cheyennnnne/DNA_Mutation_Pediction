# linear_transformer_model.py: Pure Linear Transformer模型（去除CNN）

import torch
import torch.nn as nn
import torch.nn.init as init

class LinearAttention(nn.Module):
    """线性注意力（Performer-style，随机特征映射）"""
    def __init__(self, d_model, num_heads, rff_dim):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.rff_dim = rff_dim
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
    """标准SinCos位置编码"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class PureLinearTransformerDNA(nn.Module):
    def __init__(self, transformer_params, patch_params):
        super().__init__()
        self.patch_size = patch_params['patch_size']
        self.ref_in_dim = patch_params['ref_in_dim']  # 4
        self.diff_in_dim = patch_params['diff_in_dim']  # 5
        
        d_model = transformer_params['d_model']  # 768
        
        # Patch Embedding for ref and diff
        self.ref_patch_embed = nn.Linear(self.ref_in_dim * self.patch_size, d_model)
        self.diff_patch_embed = nn.Linear(self.diff_in_dim * self.patch_size, d_model)
        
        self.pos_embed = PositionalEncoding(2 * d_model)  # 修改：匹配cat后的2*d_model=1536
        
        self.transformer_blocks = nn.ModuleList([
            LinearTransformerBlock(
                2 * d_model,  # 因为 cat ref and diff embed -> 2*d_model
                transformer_params['num_heads'], 
                transformer_params['ffn_hidden'], 
                transformer_params['dropout'], 
                transformer_params['rff_dim']
            ) for _ in range(transformer_params['num_layers'])
        ])
        
        self.numerical_encoder = nn.Linear(1, 64)
        
        # 融合：avg + max + num（cat ref和diff后维度为2*d_model，pool后4*d_model + 64）
        fusion_dim = 4 * d_model + 64
        self.fusion = nn.Linear(fusion_dim, 512)
        self.task_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 1)
        )
        
        # 初始化（用relu增益，兼容当前环境）
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')  # 修改为relu
                if m.bias is not None:
                    init.constant_(m.bias, 0.1)

    def forward(self, x_ref, x_diff, x_num=None):
        B, L, _ = x_ref.shape  # (B, 20480, 4)
        assert L % self.patch_size == 0, "Sequence length must be divisible by patch_size"
        N = L // self.patch_size  # e.g., 20480 / 64 = 320
        
        # Patch embedding for ref
        x_ref = x_ref.view(B, N, self.patch_size * self.ref_in_dim)  # (B, N, patch_size*4)
        ref_embed = self.ref_patch_embed(x_ref)  # (B, N, d_model)
        
        # Patch embedding for diff
        x_diff = x_diff.view(B, N, self.patch_size * self.diff_in_dim)  # (B, N, patch_size*5)
        diff_embed = self.diff_patch_embed(x_diff)  # (B, N, d_model)
        
        # 融合分支：cat ref和diff (B, N, 2*d_model)
        out = torch.cat([ref_embed, diff_embed], dim=-1)  # 强调差异
        out = self.pos_embed(out)
        
        for block in self.transformer_blocks:
            out = block(out)
        
        out_avg = out.mean(dim=1)  # (B, 2*d_model)
        out_max = out.max(dim=1)[0]  # (B, 2*d_model)
        out_seq = torch.cat([out_avg, out_max], dim=1)  # (B, 4*d_model)
        
        out_num = self.numerical_encoder(x_num) if x_num is not None else torch.zeros_like(out_seq[:, :64])
        fused = torch.cat([out_seq, out_num], dim=1)  # (B, 4*d_model + 64)
        fused = nn.GELU()(self.fusion(fused))
        return self.task_head(fused)
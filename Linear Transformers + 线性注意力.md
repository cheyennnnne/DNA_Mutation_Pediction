# Linear Transformers + 线性注意力

以下是针对用户需求的新模型结构设计文档，使用 Markdown 格式。设计基于项目提供的文件（如 linear_transformer_model.py、config.py、cnn+linear transformer+线性注意力.md），去除 CNN 部分，只保留 Linear Transformer + 线性注意力机制。原模型中 CNN 用于下采样序列（从 20480 长度降到 ~320），去除后序列过长（20480），标准 Transformer 会导致内存爆炸，但 Linear Transformer 的线性复杂度（O(N)）使其可行。不过，为效率考虑，我引入 Patch Embedding（类似于 ViT 视觉 Transformer）来缩短序列长度（例如，通过 patch_size=64，下采样到 ~320 长度），这避免了直接处理长序列的计算开销，同时保持端到端 Transformer 结构。

这个设计是可行的意见：它简化了模型，减少参数，但可能需要更大 batch_size 或更长训练时间来收敛（因为丢失了 CNN 的局部特征提取）。如果效果仍差，可进一步调整 patch_size 或 num_layers。如果有不清楚的地方（如具体超参），请告诉我。

#### **设计原则**

- **去除 CNN**：不再使用卷积编码器，直接处理原始序列。
- **Patch Embedding**：将长序列分成 patch（小块），嵌入到 d_model 维度，并下采样长度。这类似于图像 Transformer（ViT），适用于 DNA 序列（生物补充：DNA 序列是线性的一维数据，像碱基链条，patch 可以捕获局部 motif，如启动子序列模式）。
- **Linear Attention**：保留原文件的 Performer-style 线性注意力，避免 O(N^2) 复杂度。
- **输入融合**：ref 和 diff 分支嵌入后 cat，强调差异（生物补充：diff 突出 SNV 突变位，mask 强调中心位置，帮助模型预测表达变化 z 值；z 值反映基因表达上/下调，与调控元件如增强子相关）。
- **位置编码**：使用 SinCos 或 RoPE，确保序列位置信息。
- **任务头**：融合序列特征（avg + max pool）和数值特征（tss_dist），回归 z 值。
- **初始化**：Kaiming for Linear，orthogonal for phi。
- **超参**：从 config.py 的 TRANSFORMER_PARAMS 读取，新增 PATCH_PARAMS 用于 patch embedding。
- **潜在风险**：序列长，内存使用高；建议在 RTX 4090D 上测试，如果 OOM，增大 patch_size。
- **生物补充**（针对你的计算机背景）：DNA 序列如代码字符串（A/C/G/T），one-hot 编码像二进制表示。突变（SNV）如代码 bug，影响“程序”输出（基因表达 z 值）。Transformer 如 NLP 模型，捕获序列依赖（如增强子远距离调控启动子）。

#### **模型结构图（伪代码表示）**

text

```
Input: x_ref (B, L=20480, 4), x_diff (B, L, 5), x_num (B, 1)

[Patch Embedding for ref]: Linear(4*patch_size -> d_model) + PosEmbed -> (B, L/patch_size, d_model)
[Patch Embedding for diff]: Linear(5*patch_size -> d_model) + PosEmbed -> (B, L/patch_size, d_model)

Fusion: cat(ref_embed, diff_embed) along dim=2 -> (B, N=L/patch_size, 2*d_model)  # 强调差异

Linear Transformer Blocks (num_layers=4):
  - LayerNorm
  - LinearAttention (multi-head, rff_dim=64)
  - Residual
  - LayerNorm
  - FFN (d_model -> 4*d_model -> d_model, GELU, Dropout)
  - Residual

Global Pool: avg_pool (dim=1) + max_pool (dim=1) -> (B, 2*d_model * 2)  # cat avg and max for seq

Numerical Embed: Linear(1 -> 64) for x_num

Final Fusion: cat(seq_pool, num_embed) -> Linear(4*d_model + 64 -> 512) + GELU

Task Head: Dropout(0.1) + Linear(512 -> 256) + GELU + Linear(256 -> 1)  # 输出 z
```

#### **详细模块定义**

- **类名**：PureLinearTransformerDNA(nn.Module)（新类，避免覆盖原模型）。

- 初始化 (**init**)

  ：

  - 从 config.py 读取 TRANSFORMER_PARAMS（d_model=768, num_layers=4, num_heads=8, ffn_hidden=3072, dropout=0.1, rff_dim=64）。
  - 新增 PATCH_PARAMS（建议添加到 config.py）：{"patch_size": 64, "ref_in_dim": 4, "diff_in_dim": 5}（patch_size=64 将 20480 -> 320）。
  - self.ref_patch_embed: nn.Linear(ref_in_dim * patch_size, d_model)
  - self.diff_patch_embed: nn.Linear(diff_in_dim * patch_size, d_model)
  - self.pos_embed: PositionalEncoding(d_model)  # SinCos 或 RoPE
  - self.transformer_blocks: nn.ModuleList([LinearTransformerBlock(...) for _ in range(num_layers)])
  - self.numerical_encoder: nn.Linear(1, 64)
  - self.fusion: nn.Linear(4 * d_model + 64, 512)  # 因为 cat(avg + max for seq) 是 4*d_model + 64
  - self.task_head: nn.Sequential(Dropout(0.1), Linear(512, 256), GELU(), Linear(256, 1))
  - 初始化：for m in modules, if Linear/Conv: kaiming_normal_(nonlinearity='relu'); bias=0.1 if not None.

- 前向传播 (forward)

  ：

  - def forward(self, x_ref, x_diff, x_num=None):
  - 重塑 x_ref 到 (B, N=patch_num, patch_size*4)，N=20480//patch_size
  - ref_embed = self.ref_patch_embed(x_ref.view(B, N, -1)) + self.pos_embed
  - 同理 diff_embed
  - out = torch.cat([ref_embed, diff_embed], dim=-1)  # (B, N, 2*d_model)
  - for block in self.transformer_blocks: out = block(out)
  - out_avg = out.mean(dim=1)  # (B, 2*d_model)
  - out_max = out.max(dim=1)[0]  # (B, 2*d_model)
  - out_seq = torch.cat([out_avg, out_max], dim=1)  # (B, 4*d_model)
  - out_num = self.numerical_encoder(x_num) if x_num else zeros
  - fused = torch.cat([out_seq, out_num], dim=1)
  - fused = GELU()(self.fusion(fused))
  - return self.task_head(fused)

- **LinearAttention 和 LinearTransformerBlock**：保留原文件实现（已修复的版本）。

- **参数量估计**：约 10-20M（取决于 num_layers），比原模型少（去掉 CNN）。

- **训练建议**：lr=1e-4, batch=16（长序列内存高），监控梯度以防消失。

#### **实现注意**

- 在 linear_transformer_model.py 中添加新类。
- 更新 config.py：添加 PATCH_PARAMS。
- 如果 patch_size 导致长度不整除，添加 padding。
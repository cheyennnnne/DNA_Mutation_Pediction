# dataset.py: 数据加载与预处理

import torch
import pandas as pd
import numpy as np  # 显式导入 numpy
from torch.utils.data import Dataset
from config import BASE_DATA_DIR, NUM_WORKERS
import os
import glob
import warnings
from tqdm import tqdm  # 用于进度显示

# 检查 NumPy 版本，警告可能的兼容性问题（匹配numpy==1.24.4）
if not np.__version__.startswith('1.24'):
    warnings.warn(f"NumPy version {np.__version__} detected. Expected 1.24.4 for compatibility.")

class DNADataset(Dataset):  # 支持 len
    def __init__(self, mode='train', augmentation=False, use_npz=True, npz_dir='/root/autodl-tmp/converted_data'):
        assert mode in ("train", "test"), f"Unsupported mode: {mode}"
        search_dir = os.path.join(npz_dir, mode) if use_npz else os.path.join(BASE_DATA_DIR, "tfrecords", mode)
        self.discovered = sorted(glob.glob(os.path.join(search_dir, "*.npz"))) if use_npz else sorted(glob.glob(os.path.join(search_dir, "*.tfr")))
        if not self.discovered:
            raise FileNotFoundError(f"No files found under: {search_dir}.")
        self.use_npz = use_npz
        self.augmentation = augmentation
        self.ds = []  # list 支持 len
        # z-stats占位符
        self.z_mean = 0.0
        self.z_std = 1.0
        
        for file_path in tqdm(self.discovered, desc="Loading NPZ files"):
            if self.use_npz:
                loaded = np.load(file_path, allow_pickle=True)
                self.ds.extend(loaded['data'])  # NPZ 中'data' 为样本列表
            else:
                # TFRecord 逻辑（保留，默认不使用）
                for sample in SNVTFRecordDatasetTF([file_path]):
                    self.ds.append(sample)
                    
    def set_z_stats(self, mean, std):
        """设置用于标准化的均值和标准差"""
        self.z_mean = float(mean)
        self.z_std = float(std) if std > 1e-8 else 1.0
        
    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        x_ref = torch.tensor(sample['x_ref'], dtype=torch.float32)  # (20480,4)
        x_alt = torch.tensor(sample['x_alt'], dtype=torch.float32)  # (20480,4)
        # 原始 z 值（生物：z反映表达变化，正/负表示上/下调）
        target = torch.tensor(float(sample['z']), dtype=torch.float32)
        # Z-Score标准化
        target = (target - self.z_mean) / (self.z_std + 1e-8)
        
        # 预处理: center-1偏移（生物：突变位居中-1，帮助模型对齐SNV）
        x_ref = torch.roll(x_ref, shifts=1, dims=0)
        x_alt = torch.roll(x_alt, shifts=1, dims=0)

        # diff通道（生物：突出突变差异）
        diff = x_alt - x_ref  # (20480, 4)

        # position mask（生物：焦点中心突变位，融合到diff以强调）
        L = x_ref.shape[0]  # 20480
        mask = torch.zeros(L, 1, dtype=torch.float32)
        center = L // 2 - 1
        mask[center] = 1.0
        input_diff = torch.cat([diff, mask], dim=1)  # (20480,5)，融合mask到diff

        # 数据增强（生物：随机反向互补，模拟DNA双链；同步ref和diff）
        if self.augmentation and torch.rand(1) > 0.5:  
            x_ref = torch.flip(x_ref, dims=[0])
            x_ref[:, [0, 3, 1, 2]] = x_ref[:, [3, 0, 2, 1]]  # A<->T, C<->G
            input_diff = torch.flip(input_diff, dims=[0])
            input_diff[:, [0, 3, 1, 2, 4]] = input_diff[:, [3, 0, 2, 1, 4]]  # diff同调整，mask不变

        # 归一化 tss_dist（生物：距转录起始位点距离，影响调控强度）
        tss_dist = float(sample['tss_dist'])
        tss_dist_norm = (tss_dist + 500.0) / 1000.0  # [0,1]
        input_modality_B = torch.tensor([tss_dist_norm], dtype=torch.float32)

        return {
            "input_ref": x_ref,  # (20480,4)
            "input_diff": input_diff,  # (20480,5)
            "input_modality_B": input_modality_B,
            "target": target,
            "metadata_id": str(sample['gene_id'])
        }

# 辅助函数（保留）
def load_gene_info():
    return pd.read_csv(f"{BASE_DATA_DIR}/annotation/gene_info.tsv", sep="\t", dtype=str)

def load_variant_info():
    return pd.read_csv(f"{BASE_DATA_DIR}/annotation/variant_info.tsv", sep="\t")
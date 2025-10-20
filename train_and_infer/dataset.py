# dataset.py: 数据加载与预处理

import torch
import pandas as pd
import numpy as np  # 显式导入 numpy
from torch.utils.data import Dataset, DataLoader, IterableDataset
from config import BASE_DATA_DIR, NUM_WORKERS
import os
import glob
import warnings
from tqdm import tqdm  # 用于进度显示

# 检查 NumPy 版本，警告可能的兼容性问题
if not (np.__version__.startswith('1.26') or np.__version__.startswith('1.23')):
    warnings.warn(f"NumPy version {np.__version__} detected. PyTorch 2.1.0 and TensorFlow 2.16.1 recommend NumPy 1.26.x or 1.23.x for compatibility.")

class DNADataset(Dataset):  # 改为 Dataset，支持 len
    def __init__(self, mode='train', augmentation=False, use_npz=True, npz_dir='/root/autodl-tmp/converted_data'):
        assert mode in ("train", "test"), f"Unsupported mode: {mode}"
        search_dir = os.path.join(npz_dir, mode) if use_npz else os.path.join(BASE_DATA_DIR, "tfrecords", mode)
        self.discovered = sorted(glob.glob(os.path.join(search_dir, "*.npz"))) if use_npz else sorted(glob.glob(os.path.join(search_dir, "*.tfr")))
        if not self.discovered:
            raise FileNotFoundError(f"No files found under: {search_dir}.")
        self.use_npz = use_npz
        self.augmentation = augmentation
        self.ds = []  # 转为 list 支持 len
        for file_path in tqdm(self.discovered, desc="Loading NPZ files"):  # 使用 tqdm 替换 print 调试
            if self.use_npz:
                loaded = np.load(file_path, allow_pickle=True)
                self.ds.extend(loaded['data'])  # 假设 NPZ 中有 'data' 键为样本列表
            else:
                # TFRecord 逻辑（保留但默认不使用）
                for sample in SNVTFRecordDatasetTF([file_path]):
                    self.ds.append(sample)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        x_ref = torch.tensor(sample['x_ref'], dtype=torch.float32)
        x_alt = torch.tensor(sample['x_alt'], dtype=torch.float32)
        target = torch.tensor(float(sample['z']), dtype=torch.float32)

        # 预处理: 处理center-1偏移
        x_ref = torch.roll(x_ref, shifts=1, dims=0)
        x_alt = torch.roll(x_alt, shifts=1, dims=0)

        # 融合: concat成 (20480, 8)
        input_modality = torch.cat([x_ref, x_alt], dim=1)

        # 数据增强
        if self.augmentation and torch.rand(1) > 0.5:
            input_modality = torch.flip(input_modality, dims=[0])
            input_modality[:, [0, 3, 1, 2]] = input_modality[:, [3, 0, 2, 1]]  # A<->T, C<->G

        return {
            "input_modality_A": input_modality,
            "input_modality_B": torch.tensor([float(sample['tss_dist'])], dtype=torch.float32),
            "target": target,
            "metadata_id": str(sample['gene_id'])
        }

# 辅助函数
def load_gene_info():
    return pd.read_csv(f"{BASE_DATA_DIR}/annotation/gene_info.tsv", sep="\t", dtype=str)

def load_variant_info():
    return pd.read_csv(f"{BASE_DATA_DIR}/annotation/variant_info.tsv", sep="\t")
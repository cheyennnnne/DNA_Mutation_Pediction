# dataset.py: 数据加载与预处理

import torch
import tensorflow as tf
import pandas as pd
import numpy as np  # 显式导入 numpy
from torch.utils.data import Dataset, DataLoader, IterableDataset
from config import BASE_DATA_DIR, NUM_WORKERS
import os
import glob
import warnings

# 检查 NumPy 版本，警告可能的兼容性问题
if not (np.__version__.startswith('1.26') or np.__version__.startswith('1.23')):
    warnings.warn(f"NumPy version {np.__version__} detected. PyTorch 2.1.0 and TensorFlow 2.16.1 recommend NumPy 1.26.x or 1.23.x for compatibility.")

# 从 parse_dataset.py 复制的解析逻辑，固定 ZLIB 压缩
def parse(rec):
    spec = {
        "x_ref": tf.io.FixedLenFeature([], tf.string),
        "x_alt": tf.io.FixedLenFeature([], tf.string),
        "gene_id": tf.io.FixedLenFeature([], tf.string),
        "transcript_id": tf.io.FixedLenFeature([], tf.string),
        "chrom": tf.io.FixedLenFeature([], tf.string),
        "mutation_pos": tf.io.FixedLenFeature([], tf.int64),
        "strand": tf.io.FixedLenFeature([], tf.string),
        "tss_dist": tf.io.FixedLenFeature([], tf.int64),
        "z": tf.io.FixedLenFeature([], tf.float32),
    }
    ex = tf.io.parse_single_example(rec, spec)
    x_ref = tf.io.parse_tensor(ex["x_ref"], out_type=tf.float32)  # [L,4]
    x_alt = tf.io.parse_tensor(ex["x_alt"], out_type=tf.float32)  # [L,4]
    return (x_ref, x_alt), (ex["z"], ex["gene_id"], ex["transcript_id"], ex["tss_dist"], ex["strand"], ex["chrom"], ex["mutation_pos"])

def _tfds(files):
    return tf.data.TFRecordDataset(files, compression_type="ZLIB").map(parse)

class SNVTFRecordDatasetTF(IterableDataset):
    def __init__(self, files, expect_len=20480):
        self.files = files if isinstance(files, (list, tuple)) else [files]
        self.expect_len = expect_len

    def __iter__(self):
        for file_path in self.files:
            print(f'reading data from : {file_path}')
            try:
                for (x_ref, x_alt), (z, gene_id, transcript_id, tss_dist, strand, chrom, mutation_pos) in _tfds([file_path]):
                    # 转换为 NumPy 数组
                    x_ref_np = x_ref.numpy()
                    x_alt_np = x_alt.numpy()
                    # 检查类型
                    if not isinstance(x_ref_np, np.ndarray) or not isinstance(x_alt_np, np.ndarray):
                        raise TypeError(f"Expected np.ndarray, got {type(x_ref_np)} for x_ref and {type(x_alt_np)} for x_alt in {file_path}")
                    # 显式转换为标准 np.array，确保兼容
                    x_ref_np = np.array(x_ref_np, dtype=np.float32)
                    x_alt_np = np.array(x_alt_np, dtype=np.float32)
                    # 使用 torch.tensor 替代 torch.from_numpy，避免类型检查问题
                    x_ref_torch = torch.tensor(x_ref_np, dtype=torch.float32)
                    x_alt_torch = torch.tensor(x_alt_np, dtype=torch.float32)
                    yield {
                        "x_ref": x_ref_torch,  # [20480,4]
                        "x_alt": x_alt_torch,  # [20480,4]
                        "z": float(z.numpy()),
                        "gene_id": gene_id.numpy().decode(),
                        "transcript_id": transcript_id.numpy().decode(),
                        "chrom": chrom.numpy().decode(),
                        "strand": {'1': '+', '+1': '+', '+': '+', '-1': '-', '-': '-'}.get(
                            strand.numpy().decode(), strand.numpy().decode()),
                        "tss_dist": int(tss_dist.numpy()),
                        "mutation_pos": int(mutation_pos.numpy()),
                    }
            except tf.errors.DataLossError as e:
                raise RuntimeError(f"Invalid TFRecord file: {file_path}. Ensure it is a valid ZLIB-compressed TFRecord.") from e
            except Exception as e:
                raise RuntimeError(f"Failed to process TFRecord file: {file_path}. Error in NumPy to PyTorch conversion: {str(e)}") from e

class DNADataset(Dataset):
    def __init__(self, mode='train', augmentation=False):
        # 自动发现 TFRecord 文件
        assert mode in ("train", "test"), f"Unsupported mode: {mode}"
        search_dir = os.path.join(BASE_DATA_DIR, "tfrecords", mode)
        discovered = sorted(glob.glob(os.path.join(search_dir, "*.tfr")))
        if not discovered:
            raise FileNotFoundError(f"No TFRecord files found under: {search_dir}. Please verify BASE_DATA_DIR and data layout.")
        self.files = discovered
        self.ds = list(SNVTFRecordDatasetTF(self.files))  # 转为list支持len
        self.augmentation = augmentation

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        x_ref = sample['x_ref']  # (20480, 4)
        x_alt = sample['x_alt']
        target = torch.tensor(sample['z'], dtype=torch.float32)

        # 预处理: 处理center-1偏移（从dataset_readme.md）
        x_ref = torch.roll(x_ref, shifts=1, dims=0)
        x_alt = torch.roll(x_alt, shifts=1, dims=0)

        # 融合: concat成 (20480, 8)
        input_modality = torch.cat([x_ref, x_alt], dim=1)

        # 数据增强 (可选，从DNAProjectPrompt.md<随机反向互补>)
        if self.augmentation and torch.rand(1) > 0.5:
            input_modality = torch.flip(input_modality, dims=[0])
            input_modality[:, [0, 3, 1, 2]] = input_modality[:, [3, 0, 2, 1]]  # A<->T, C<->G for both ref/alt

        return {
            "input_modality_A": input_modality,  # 序列数据
            "input_modality_B": torch.tensor([sample['tss_dist']]),  # 示例数值特征
            "target": target,
            "metadata_id": sample['gene_id']
        }

# 辅助函数，从dataset_readme.md
def load_gene_info():
    return pd.read_csv(f"{BASE_DATA_DIR}/annotation/gene_info.tsv", sep="\t", dtype=str)

def load_variant_info():
    return pd.read_csv(f"{BASE_DATA_DIR}/annotation/variant_info.tsv", sep="\t")
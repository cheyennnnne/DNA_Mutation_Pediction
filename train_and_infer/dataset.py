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

# 从 parse_dataset.py 复制的解析逻辑，固定 ZLIB 压缩（保留TFRecord支持）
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
                    yield {
                        'x_ref': x_ref_np,
                        'x_alt': x_alt_np,
                        'z': float(z.numpy()),
                        'gene_id': str(gene_id.numpy()),
                        'transcript_id': str(transcript_id.numpy()),
                        'chrom': str(chrom.numpy()),
                        'strand': str(strand.numpy()),
                        'tss_dist': float(tss_dist.numpy()),
                        'mutation_pos': int(mutation_pos.numpy())
                    }
            except Exception as e:
                print(f"Error loading {file_path}: {e}")

class DNADataset(IterableDataset):
    def __init__(self, mode='train', augmentation=False, use_npz=True):
        assert mode in ("train", "test"), f"Unsupported mode: {mode}"
        # 添加 "data/" 到路径，以匹配目录结构
        search_dir = os.path.join(BASE_DATA_DIR, "converted_data" if use_npz else "tfrecords", mode)
        if use_npz:
            # NPZ 模式：递归搜索子文件夹中的 *.npz
            self.discovered = sorted(glob.glob(os.path.join(search_dir, "**/*.npz"), recursive=True))
            if not self.discovered:
                raise FileNotFoundError(f"No NPZ files found under: {search_dir} (recursive search).")
            self.use_npz = True
        else:
            # TFRecord 模式：直接搜索 *.tfr（假设在 mode/ 下或子文件夹）
            self.discovered = sorted(glob.glob(os.path.join(search_dir, "**/*.tfr"), recursive=True))
            if not self.discovered:
                raise FileNotFoundError(f"No TFRecord files found under: {search_dir} (recursive search).")
            self.use_npz = False
        self.augmentation = augmentation

    def __iter__(self):
        for file_path in self.discovered:
            print(f"Loading file: {file_path}")  # 调试
            if self.use_npz:
                loaded = np.load(file_path, allow_pickle=True)
                sample = {k: loaded[k] for k in loaded}
            else:
                # TFRecord 逻辑
                for sample in SNVTFRecordDatasetTF([file_path]):
                    sample = sample  # 已转为 dict
            # 检查键
            required_keys = ['x_ref', 'x_alt', 'z', 'gene_id', 'tss_dist']
            missing = [k for k in required_keys if k not in sample]
            if missing:
                raise KeyError(f"File {file_path} missing keys: {missing}.")
            print(f"Sample type: {type(sample)}, Keys: {list(sample.keys())}")  # 调试
            yield self.process_sample(sample)

    def process_sample(self, sample):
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
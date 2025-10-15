# convert_tfr.py
#原数据读取脚本时间过长，将原数据换为 NPZ 格式（NumPy 压缩数组），避免每次训练都解析 TFRecord

import tensorflow as tf
import numpy as np
import os
import glob
from tqdm import tqdm

BASE_DATA_DIR = "/root/autodl-tmp/dataset"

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
    x_ref = tf.io.parse_tensor(ex["x_ref"], out_type=tf.float32)  # [20480,4]
    x_alt = tf.io.parse_tensor(ex["x_alt"], out_type=tf.float32)  # [20480,4]
    return (x_ref, x_alt), (ex["z"], ex["gene_id"], ex["transcript_id"], ex["tss_dist"], ex["strand"], ex["chrom"], ex["mutation_pos"])

def convert_tfr_to_npz(mode='train', output_dir='converted_data'):
    search_dir = os.path.join(BASE_DATA_DIR, "tfrecords", mode)
    files = sorted(glob.glob(os.path.join(search_dir, "*.tfr")))
    if not files:
        raise FileNotFoundError(f"No TFRecord files in {search_dir}")
    
    os.makedirs(os.path.join(output_dir, mode), exist_ok=True)
    
    for file_path in tqdm(files, desc=f"Converting {mode} files"):
        ds = tf.data.TFRecordDataset([file_path], compression_type="ZLIB", buffer_size=100 * 1024 * 1024)  # 100MB buffer
        ds = ds.map(parse, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        
        base_name = os.path.basename(file_path).replace('.tfr', '')
        output_subdir = os.path.join(output_dir, mode, base_name)
        os.makedirs(output_subdir, exist_ok=True)
        
        for i, ((x_ref, x_alt), (z, gene_id, transcript_id, tss_dist, strand, chrom, mutation_pos)) in enumerate(ds):
            try:
                data = {
                    "x_ref": x_ref.numpy(),
                    "x_alt": x_alt.numpy(),
                    "z": z.numpy(),
                    "gene_id": gene_id.numpy().decode(),
                    "transcript_id": transcript_id.numpy().decode(),
                    "chrom": chrom.numpy().decode(),
                    "strand": strand.numpy().decode(),
                    "tss_dist": tss_dist.numpy(),
                    "mutation_pos": mutation_pos.numpy(),
                }
                output_path = os.path.join(output_subdir, f"sample_{i}.npz")
                np.savez_compressed(output_path, **data)
            except Exception as e:
                print(f"Error processing sample {i} in {file_path}: {str(e)}")
                continue
        print(f"Saved {output_subdir} with {i+1} samples")

if __name__ == "__main__":
    convert_tfr_to_npz(mode='train', output_dir='converted_data')
    convert_tfr_to_npz(mode='test', output_dir='converted_data')
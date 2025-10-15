# check_tfr_tf.py
from pprint import pprint
import numpy as np
from train_and_infer.dataset import SNVTFRecordDatasetTF

FILES = ["/root/autodl-tmp/dataset/tfrecords/train/chr1.tfr"]  # 先用 chr1.tfr 测试
L = 20480
ds = SNVTFRecordDatasetTF(FILES, expect_len=L)

print("------------------ds------------------------")

def find_diffs(xr, xa):  # [L,4] vs [L,4]
    xr_np = np.array(xr.numpy(), dtype=np.float32)
    xa_np = np.array(xa.numpy(), dtype=np.float32)
    return np.where(np.any(xr_np != xa_np, axis=1))[0]

for i, s in enumerate(ds):
    xr, xa = s["x_ref"], s["x_alt"]
    center = L // 2
    diffs = find_diffs(xr, xa)
    if diffs.size:
        nearest = int(diffs[np.argmin(np.abs(diffs - center))])
        rec = {
            "shape": tuple(xr.shape),
            "z": s["z"],
            "gene_id": s["gene_id"],
            "transcript_id": s["transcript_id"],
            "chrom": s["chrom"],
            "strand": {'1':'+','+1':'+','+':'+','-1':'-','-':'-'}.get(s["strand"], s["strand"]),
            "tss_dist": s["tss_dist"],
            "mutation_pos": s["mutation_pos"],
            "nearest_diff_idx": nearest,
            "nearest_diff_is_center": nearest == center,
            "nearest_diff_is_center-1": nearest == center-1,
            "genome_pos@nearest": s["mutation_pos"] + (nearest - center),
        }
    else:
        rec = {"shape": tuple(xr.shape), "note": "no diff found", **{k:s[k] for k in ["z","gene_id","transcript_id","chrom","strand","tss_dist","mutation_pos"]}}
    print(f"--- sample {i} ---"); pprint(rec)
    if i >= 4: break
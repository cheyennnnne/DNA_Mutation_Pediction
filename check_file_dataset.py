import tensorflow as tf
from train_and_infer.config import BASE_DATA_DIR, NUM_WORKERS
p = f'{BASE_DATA_DIR}/tfrecords/test/chr21.tfr'  # 替换为真实文件
for comp in ["GZIP", "ZLIB", None]:
    try:
        ds = tf.data.TFRecordDataset([p], compression_type=comp)
        for _ in ds.take(1):
            print("OK with", comp)
        break
    except Exception as e:
        print("Fail with", comp, e)       
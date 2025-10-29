
### **NPZ 数据文件接口文档**

本文档详细说明了由 `convert_tfr.py` 脚本 生成的 `.npz` 文件的物理和逻辑结构，以及如何使用 `numpy` 库直接访问这些数据。

#### 1\. 文件结构 (File Structure)

  * **格式**: 压缩的 NumPy 归档文件 (`.npz`)。
  * **逻辑**: 每个 `.npz` 文件（例如 `chr1.npz`）是其对应的 `.tfr` 文件的**一对一转换**。
  * **键**: 每个 `.npz` 文件**只包含一个顶层键 (Key)**，固定为：`'data'`。

#### 2\. 数据结构 (Data Structure)

与 `'data'` 键关联的值 (Value) 是一个 **NumPy 数组**。

  * **数组类型**: `dtype=object`。
  * **数组内容**: 这个数组的**每一个元素**都是一个**标准的 Python 字典 (`dict`)**。
  * **层级**: `NPZ 文件` -\> 键 `'data'` -\> `NumPy 数组 (dtype=object)` -\> `[字典1, 字典2, ..., 字典N]`。

#### 3\. 样本字典结构 (Sample Dictionary Structure)

数组中的每一个字典代表一个独立的生物学样本。根据 `convert_tfr.py` 脚本（第 34-45 行），每个字典包含以下键值对：

| 键 (Key) | 数据类型 (在 NPZ 中) | 描述 |
| :--- | :--- | :--- |
| `x_ref` | `np.ndarray` (float32) | 参考序列 (One-hot 编码)，形状 (20480, 4) |
| `x_alt` | `np.ndarray` (float32) | 突变序列 (One-hot 编码)，形状 (20480, 4) |
| `z` | `np.float32` (标量) | 突变效应 z 值 |
| `gene_id` | `str` | 基因 ID (已从 `bytes` 解码) |
| `transcript_id` | `str` | 转录本 ID (已从 `bytes` 解码) |
| `chrom` | `str` | 染色体 (已从 `bytes` 解码) |
| `strand` | `str` | 链信息 (+/-) (已从 `bytes` 解码) |
| `tss_dist` | `np.int64` (标量) | 到 TSS 的距离 (bp) |
| `mutation_pos` | `np.int64` (标量) | 突变位点 |

#### 4\. 数据量 (Data Volume)

  * 单个 `.npz` 文件（如 `chr1.npz`）包含了其来源 `.tfr` 文件（`chr1.tfr`）中的**所有样本**。
  * 因此，`'data'` 键对应的 NumPy 数组的长度 (e.g., `len(archive['data'])`) 等于该文件包含的样本总数。

#### 5\. 如何调用 (Access Interface)

**警告**: 由于数据被存储为 `object` (Python 字典)，加载时**必须**使用 `allow_pickle=True`。

##### 示例代码 (使用 NumPy)

```python
import numpy as np

# 假设 NPZ 文件路径
npz_file_path = "/root/autodl-tmp/converted_data/train/chr1.npz"

# 1. 加载归档文件
# 必须设置 allow_pickle=True 才能加载包含 Python 对象的数组
archive = np.load(npz_file_path, allow_pickle=True)

# 2. 检查内部的键 (只会有一个 'data')
print(f"文件中的键: {archive.files}")

# 3. 提取样本数组 (dtype=object)
# 'sample_array' 是一个 NumPy 数组，其元素是 dict
sample_array = archive['data']

# 4. 获取文件中的样本总数
print(f"文件 {npz_file_path} 中的样本总数: {len(sample_array)}")

# 5. 访问第一个样本 (这是一个 Python 字典)
if len(sample_array) > 0:
    first_sample = sample_array[0]
    
    print("\n--- 第一个样本的键 ---")
    print(first_sample.keys())
    
    # 6. 访问特定数据
    z_value = first_sample['z']
    x_ref_data = first_sample['x_ref']
    
    print(f"\n样本 'z' 值: {z_value}")
    print(f"样本 'x_ref' 形状: {x_ref_data.shape}")
    print(f"样本 'gene_id': {first_sample['gene_id']}")

# 7. (重要) 关闭文件
archive.close()
```
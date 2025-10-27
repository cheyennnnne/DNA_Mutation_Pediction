# DNA突变对基因表达的效应预测项目

## 项目概述

核心问题：根据突变前后DNA序列预测效应z值。
目标：构建MSE低、Pearson>0.9的模型，输出推理脚本和报告。

## 安装

pip install -r requirements.txt

## 数据

下载自http://aisccc.cn/database/data-details?id=203，放置在data/。

## 运行
conda activate DNAProject  #虚拟环境<br>
python train_and_infer/train.py  # 训练<br>
python train_and_infer/inference.py  # 推理<br>

## 目录结构

```
[项目根目录]/
│
├── train_and_infer/
│   ├── config.py             # 中央配置文件
│   ├── dataset.py            # 数据加载与预处理
│   ├── train.py              # 训练引擎
│   ├── inference.py          # 推理引擎
│   ├── model/                # 模型库存放目录
│   │   ├── __init__.py
│   │   ├── cnn_model.py
│   │   ├── mamba_model.py
│   │   └── bert_model.py
│   └── utils/                # (可选) 存放通用工具函数，如日志记录器、指标计算等
│
├── data/                     # (Git忽略) 存放原始数据
│   └── converted_data		  #存放npz格式，每个原始数据文件对应一个文件夹，文件夹内为原文件│       └── train						  的多个切片npz格式文件
│		└── test
│	└── dataset
│		└── tfrecords		  #原始训练数据
│			└── train
│			└── test
│		└── script			  #数据读取脚本
│		└── annotation
│
├── outputs/                  # (Git忽略) 所有实验结果的输出根目录
│   └── [EXPERIMENT_NAME]/      # 每次实验的独立文件夹
│       ├── saved_models/
│       ├── logs/
│       └── results/
│
├── requirements.txt          # 项目依赖
└── README.md                 # 项目说明文档
```



## 文件解释

###  train_and_infer/config.py

基于DNAProjectPrompt.md的中央配置设计，动态生成路径，使用ResNet作为默认。

### train_and_infer/dataset.py

整合DNAProjectPrompt.md的预处理流程和dataset_readme.md的TFRecord读取实现。使用文档中的SNVTFRecordDatasetTF类，添加预处理（如roll偏移）和增强。

### train_and_infer/train.py

基于DNAProjectPrompt.md的训练引擎设计，包括动态实例化、梯度累积、检查点。

### train_and_infer/inference.py

基于DNAProjectPrompt.md的推理引擎设计，输出CSV。

### train_and_infer/model/cnn_model.py

基于DNAProjectPrompt.md的模型架构，焦点ResNet。包括编码器、融合、任务头。

### train_and_infer/utils/utils.py (可选)

基于DNAProjectPrompt.md的<utils/>，提供通用函数。

### data/scripts/check_tfr_tf.py

从dataset_readme.md复制的最小核查脚本，用于验证。

### convert_tfr.py

将数据从tft格式转为npz格式，每个tfr文件转换后对应一个文件夹，每个文件夹内有多个npz文件

## 注意

基于ResNet的CNN模型实现。数据读取使用TensorFlow解析TFRecord，转为PyTorch张量。

# DNA突变对基因表达的效应预测项目

## 项目概述
核心问题：根据突变前后DNA序列预测效应z值。
目标：构建MSE低、Pearson>0.9的模型，输出推理脚本和报告。

## 安装
pip install -r requirements.txt

## 数据
下载自http://aisccc.cn/database/data-details?id=203，放置在data/。

## 运行
python train_and_infer/train.py  # 训练
python train_and_infer/inference.py  # 推理

## 目录结构
```
[项目根目录]/
│
├── train_and_infer/
│   ├── config.py             # 中央配置文件，定义实验名称、模型类型、路径、硬件配置、超参数等
│   ├── dataset.py            # 数据加载与预处理，整合TFRecord读取逻辑、预处理流程和数据增强
│   ├── train.py              # 训练引擎，实现模型实例化、优化器、训练循环、检查点保存和日志记录
│   ├── inference.py          # 推理引擎，加载最佳模型、在测试集上预测并输出CSV结果
│   ├── model/                # 模型库存放目录
│   │   ├── init.py       # 空文件，用于模块初始化
│   │   ├── cnn_model.py      # ResNet或其他CNN模型实现（针对序列编码器）
│   └── utils/                # (可选) 通用工具函数，如日志记录、指标计算、早停逻辑
│       └── utils.py          # 工具函数实现
├── data/                     # (Git忽略) 存放原始数据，包括tfrecords/、annotation/等
│   ├── tfrecords/
│   │   ├── train/
│   │   │   ├── chr1.tfr
│   │   │   └── ... (其他染色体文件)
│   │   └── test/
│   │       ├── chr20.tfr
│   │       ├── chr21.tfr
│   │       └── chr22.tfr
│   ├── annotation/
│   │   ├── variant_info.tsv
│   │   └── gene_info.tsv
│   └── scripts/              # (可选，从dataset_readme.md整合) 数据检查脚本
│       └── check_tfr_tf.py   # 最小核查脚本，用于验证TFRecord样本
│
├── requirements.txt          # 项目依赖列表
└── README.md                 # 项目说明文档，概述项目、安装、运行步骤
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



## 注意
基于ResNet的CNN模型实现。数据读取使用TensorFlow解析TFRecord，转为PyTorch张量。
# inference.py: 推理引擎

import torch
import pandas as pd
from torch.nn.functional import mse_loss
import numpy as np
from config import OUTPUT_DIR, DEVICE,TRAINING_PARAMS,CNN_PARAMS,NUM_WORKERS
from dataset import DNADataset
from model.cnn_model import ResNetDNA

# 加载模型
model = ResNetDNA(CNN_PARAMS)
checkpoint = torch.load(f"{OUTPUT_DIR}/saved_models/best_model.pth")
model.load_state_dict(checkpoint['model'])
model.to(DEVICE)
model.eval()

# 数据加载 (禁用增强)
test_dataset = DNADataset(mode='test', augmentation=False)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=TRAINING_PARAMS['BATCH_SIZE'], num_workers=NUM_WORKERS)

preds, trues, ids = [], [], []
with torch.no_grad():
    for batch in test_loader:
        inputs = batch['input_modality_A'].to(DEVICE)
        pred = model(inputs).squeeze().cpu().numpy()
        preds.extend(pred)
        trues.extend(batch['target'].cpu().numpy())
        ids.extend(batch['metadata_id'])

# 评估
mse = mse_loss(torch.tensor(preds), torch.tensor(trues)).item()
pearson = float(np.corrcoef(preds, trues)[0, 1])
print(f"Test MSE: {mse}, Pearson: {pearson}")

# 输出CSV，从DNAProjectPrompt.md<sample_id, true_label, prediction_value>
df = pd.DataFrame({
    "sample_id": ids,
    "true_label": trues,
    "prediction_value": preds
})
df.to_csv(f"{OUTPUT_DIR}/results/predictions.csv", index=False)
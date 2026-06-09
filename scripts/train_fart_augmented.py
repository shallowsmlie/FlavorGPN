# -*- coding: utf-8 -*-
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import pandas as pd
import torch
import numpy as np
from skmultilearn.model_selection import iterative_train_test_split
from torch.utils.data import Dataset
from src.flavorgpn.data.smiles_to_graph import smiles_to_graph
import torch.nn as nn
from torch_geometric.loader import DataLoader  # 使用 torch_geometric ?DataLoader
from src.flavorgpn.losses.focal_loss import FocalLoss
from src.flavorgpn.models.classifier import FlavorClassifier
from src.flavorgpn.models.graphmvp import GNNGraphPred
from src.flavorgpn.augmentation.ml_ros_reinvent import ml_ros
from sklearn.metrics import f1_score, hamming_loss, roc_auc_score, accuracy_score, precision_score, recall_score
from src.flavorgpn.paths import CHECKPOINT_DIR

# 读取数据
FlavorDatabase_path1 = os.path.join('data', 'processed', 'fart', 'processed_fart_train.csv')
data_train = pd.read_csv(FlavorDatabase_path1)

FlavorDatabase_path2 = os.path.join('data', 'processed', 'fart', 'processed_fart_val.csv')
data_val = pd.read_csv(FlavorDatabase_path2)

FlavorDatabase_path3 = os.path.join('data', 'processed', 'fart', 'processed_fart_test.csv')
data_test = pd.read_csv(FlavorDatabase_path3)


# 提取SMILES和标?
train_smiles = data_train['Canonicalized SMILES'].values
train_labels = data_train[['bitter', 'sour', 'sweet', 'umami']].values


val_smiles = data_val['Canonicalized SMILES'].values
val_labels = data_val[['bitter', 'sour', 'sweet', 'umami']].values

test_smiles = data_test['Canonicalized SMILES'].values
test_labels = data_test[['bitter', 'sour', 'sweet', 'umami']].values

train_labels = torch.tensor(train_labels , dtype=torch.float)
val_labels = torch.tensor(val_labels, dtype=torch.float)
test_labels = torch.tensor(test_labels, dtype=torch.float)
#数据增强部分
# 验证原始训练集标签分?
label_names = ['bitter', 'sour', 'sweet', 'umami']
print("Original training set label distribution:", np.sum(train_labels.numpy(), axis=0))


train_smiles = train_smiles.tolist()
# 调用 ML-ROS 进行过采?
percentage = 0.1 # 过采?
train_smiles_resampled, train_labels_resampled = ml_ros(train_smiles, train_labels, percentage=percentage,k= -0.5)  #-0.3 -0.5

# 验证重采样后的标签分?
print("Resampled training set label distribution:", np.sum(train_labels_resampled.numpy(), axis=0))
# 验证重采样后的标签分布并打印每个标签的总数
resampled_distribution = np.sum(train_labels_resampled.numpy(), axis=0)

print("Resampled training set label counts:")
print(len(train_labels_resampled))


#将smiles格式处理为图数据datalist
# 转换为图数据
train_data = []
for smiles in train_smiles_resampled:
    data = smiles_to_graph(smiles)
    if data is not None:
        train_data.append(data)

val_data = []
for smiles in val_smiles:
    data = smiles_to_graph(smiles)
    if data is not None:
        val_data.append(data)

test_data = []
for smiles in test_smiles:
    data = smiles_to_graph(smiles)
    if data is not None:
        test_data.append(data)

print(f"训练集大? {len(train_data)}")
print(f"标签大小: {len(train_labels)}")
print(f"验证集大? {len(val_data)}")
print(f"标签大小: {len(val_labels)}")
print(f"测试集大? {len(test_data)}")
print(f"标签大小: {len(val_labels)}")

#创建数据?
class MoleculeDataset(Dataset):
    def __init__(self, data_list, labels):
        self.data_list = data_list
        self.labels = labels

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        # 将标签转换为 PyTorch 张量
        return self.data_list[idx], self.labels[idx]

#将数据集封装为Dataset ?DataLoader
batch_size = 10
train_dataset = MoleculeDataset(train_data, train_labels_resampled)
val_dataset = MoleculeDataset(val_data, val_labels)
test_dataset = MoleculeDataset(test_data, test_labels)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


#定义网络GM + 分类?
# 初始化分子特征提取模?
model = GNNGraphPred(
    num_layer=5,
    emb_dim=300,
    JK="last",
    drop_ratio=0.1,
    graph_pooling="mean",
    gnn_type="gin"
)

# 加载预训练权?
pretrained_weights_path =os.path.join('artifacts', 'checkpoints', 'pretraining', 'pretrained_msp_F100.pth')
try:
    model = model.from_pretrained(pretrained_weights_path)
    print("Pretrained weights loaded successfully.")
except Exception as e:
    print("Failed to load pretrained weights:", e)

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print("模型已移动到设备:", device)


# 初始化完整模?
num_classes = 4
classifier_model = FlavorClassifier(model, num_classes=num_classes)
classifier_model = classifier_model.to(device)

#定义损失函数，优化器
# 定义 BCE Loss
criterion = nn.BCEWithLogitsLoss(reduction='mean').to(device)
# 优化?
optimizer = torch.optim.Adam([
   {'params': classifier_model.gnn.parameters(), 'lr': 0.0001},  # 预训练部分使用较小的学习?
   {'params': classifier_model.classifier.parameters(), 'lr': 0.001}  # 分类头使用较大学习率
])


# 训练和验证函?
# 训练循环
num_epochs = 30
best_val_loss = float('inf')
best_model_path = CHECKPOINT_DIR / "fart_augmented_best_flavor_classifier.pth"
best_model_path.parent.mkdir(parents=True, exist_ok=True)

for epoch in range(num_epochs):
    classifier_model.train()
    total_loss = 0
    for batch_data, batch_labels in train_loader:
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)
        optimizer.zero_grad()
        out = classifier_model(batch_data)
        loss = criterion(out, batch_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {avg_loss:.4f}")

    # 验证部分
    classifier_model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch_data, batch_labels in val_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)
            out = classifier_model(batch_data)
            val_loss += criterion(out, batch_labels).item()
    avg_val_loss = val_loss / len(val_loader)
    print(f"Val Loss: {avg_val_loss:.4f}")

    # 保存最低验证损失的模型
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(classifier_model.state_dict(), best_model_path)
        print(f"New best model saved with Val Loss: {best_val_loss:.4f}")

# 加载最佳模型进行测?
classifier_model.load_state_dict(torch.load(best_model_path))
print(f"Loaded best model from {best_model_path} with Val Loss: {best_val_loss:.4f}")

# 测试部分
classifier_model.eval()
all_preds = []
all_probs = []
all_labels = []
with torch.no_grad():
    for batch_data, batch_labels in test_loader:
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)
        out = classifier_model(batch_data)
        probs = torch.sigmoid(out).cpu().numpy()
        preds = (probs > 0.5).astype(np.int32)
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(batch_labels.cpu().numpy())

all_preds = np.vstack(all_preds)
all_probs = np.vstack(all_probs)
all_labels = np.vstack(all_labels)

# 计算指标
label_names = ['bitter', 'sour', 'sweet', 'umami']
micro_f1 = f1_score(all_labels, all_preds, average="micro")
macro_f1 = f1_score(all_labels, all_preds, average="macro")
weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
hamming = hamming_loss(all_labels, all_preds)
roc_auc_micro = roc_auc_score(all_labels, all_probs, average="micro")
roc_auc_macro = roc_auc_score(all_labels, all_probs, average="macro")
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average="micro", zero_division=0)
recall = recall_score(all_labels, all_preds, average="micro", zero_division=0)

# 每个标签的指?
per_label_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
per_label_accuracy = []
per_label_auroc = []

for i in range(num_classes):
    # 准确?
    acc = accuracy_score(all_labels[:, i], all_preds[:, i])
    per_label_accuracy.append(acc)

    # AUROC
    try:
        auroc = roc_auc_score(all_labels[:, i], all_probs[:, i])
    except ValueError:
        # 如果某个标签的样本全为正或全为负，AUROC 无法计算，设?0
        auroc = 0.0
    per_label_auroc.append(auroc)

# 打印测试结果
print("\nTest Results:")
print("\n每个标签的评估指标：")
print(f"{'Label':<15} {'Accuracy':<10} {'F1 Score':<10} {'AUROC':<10}")
print("-" * 45)
for label, acc, f1, auroc in zip(label_names, per_label_accuracy, per_label_f1, per_label_auroc):
    print(f"{label:<15} {acc:<10.4f} {f1:<10.4f} {auroc:<10.4f}")

# 验证 macro F1 ?macro AUROC
print(f"\n验证 Macro F1: {np.mean(per_label_f1):.4f} (应接?{macro_f1:.4f})")
print(f"验证 Macro AUROC: {np.mean(per_label_auroc):.4f} (应接?{roc_auc_macro:.4f})")

# 打印总体指标
print("\nOverall metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"Micro F1: {micro_f1:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")
print(f"Hamming Loss: {hamming:.4f}")
print(f"ROC-AUC Micro: {roc_auc_micro:.4f}")
print(f"ROC-AUC Macro: {roc_auc_macro:.4f}")

print(f"\nBest model saved to {best_model_path}")

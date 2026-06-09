# -*- coding: utf-8 -*-
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, hamming_loss, roc_auc_score
from src.flavorgpn.models.graphmvp import GNNGraphPred
import numpy as np
from skmultilearn.model_selection import iterative_train_test_split
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader  # 使用 torch_geometric ?DataLoader
from src.flavorgpn.losses.focal_loss import FocalLoss
from src.flavorgpn.models.classifier import FlavorClassifier
from src.flavorgpn.models.classifier import FlavorClassifier_KAN
from src.flavorgpn.paths import FLAVORMINER_BEST_CHECKPOINT

# 读取数据
data = pd.read_excel('data/raw/flavorminer/LabelDataBase.xlsx')

# 提取SMILES和标?
smiles = data['Isomeric Smiles'].values  # SMILES?Isomeric SMILES'?
labels = data[['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']].values


#读取分子的二维图数据结构
path = 'data/processed/flavorminer/data_list.pt'
data_list = torch.load(path)

#加载图神经网络模型并且读入预训练参数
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
pretrained_weights_path = 'artifacts/checkpoints/pretraining/pretrained_msp_label_flavor.pth'
try:
    model = model.from_pretrained(pretrained_weights_path)
    print("Pretrained weights loaded successfully.")
except Exception as e:
    print("Failed to load pretrained weights:", e)

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print("模型已移动到设备:", device)


num_classes = 7


# 初始化完整模?
classifier_model = FlavorClassifier_KAN(model, num_classes=num_classes)
classifier_model = classifier_model.to(device)

# 分割训练集和测试集（使用迭代分层分割?
# 执行 80-20 分层分割
train_idx, _, test_idx, _ = iterative_train_test_split(
    np.arange(len(labels)).reshape(-1, 1),  # 创建假特征矩?
    labels,
    test_size=0.2
)

# 注意iterative_train_test_split返回的是索引数组
train_data = [data_list[i] for i in train_idx.ravel()]
test_data = [data_list[i] for i in test_idx.ravel()]
train_labels = torch.tensor(labels[train_idx.ravel()], dtype=torch.float)
test_labels = torch.tensor(labels[test_idx.ravel()], dtype=torch.float)

# 验证标签分布
print("Training set label distribution:", np.sum(train_labels.numpy(), axis=0))
print("Test set label distribution:", np.sum(test_labels.numpy(), axis=0))



#创建数据?
class MoleculeDataset(Dataset):
    def __init__(self, data_list, labels):
        self.data_list = data_list
        self.labels = labels

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx], self.labels[idx]

# 创建 Dataset
train_dataset = MoleculeDataset(train_data, train_labels)
test_dataset = MoleculeDataset(test_data, test_labels)

# 创建 DataLoader
batch_size = 10
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 定义 BCE Loss
criterion = nn.BCEWithLogitsLoss(reduction='mean').to(device)
# 优化?
# 优化?
optimizer = torch.optim.Adam([
    {'params': classifier_model.gnn.parameters(), 'lr': 0.0001},  # 预训练部分使用较小的学习?
    {'params': classifier_model.classifier.parameters(), 'lr': 0.001}  # GCN使用较大学习?
])

# 训练模型并保存最低测试损失的模型
num_epochs = 50
best_test_loss = float('inf')
best_model_path = FLAVORMINER_BEST_CHECKPOINT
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
    test_loss = 0
    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)
            out = classifier_model(batch_data)
            test_loss += criterion(out, batch_labels).item()
    avg_test_loss = test_loss / len(test_loader)
    print(f"Test Loss: {avg_test_loss:.4f}")

    # 保存最低测试损失的模型
    if avg_test_loss < best_test_loss:
        best_test_loss = avg_test_loss
        torch.save(classifier_model.state_dict(), best_model_path)
        print(f"New best model saved with Test Loss: {best_test_loss:.4f}")

# 加载最佳模型进行评?
classifier_model.load_state_dict(torch.load(best_model_path))
print(f"Loaded best model from {best_model_path} with Test Loss: {best_test_loss:.4f}")

from sklearn.metrics import accuracy_score

# 评估模型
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
from sklearn.metrics import f1_score, hamming_loss, roc_auc_score, accuracy_score, precision_score, recall_score
# 计算指标
micro_f1 = f1_score(all_labels, all_preds, average="micro")
macro_f1 = f1_score(all_labels, all_preds, average="macro")
weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
hamming = hamming_loss(all_labels, all_preds)
roc_auc_micro = roc_auc_score(all_labels, all_probs, average="micro")
roc_auc_macro = roc_auc_score(all_labels, all_probs, average="macro")
# 新增 Accuracy、Precision ?Recall

precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)  # 普通精确率，平均?
recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)  # 普通召回率，平均?
accuracy = accuracy_score(all_labels, all_preds)  # 普通准确率，严格匹?

# 每个标签的指?
label_names = ['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']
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
        # 如果某个标签的样本全为正或全为负，AUROC 无法计算，设?0 或其他默认?
        auroc = 0.0
    per_label_auroc.append(auroc)

# 打印每个标签的指?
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
print(f"Micro F1 Score: {micro_f1:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")
print(f"Weighted F1 Score: {weighted_f1:.4f}")
print(f"Hamming Loss: {hamming:.4f}")
print(f"Micro ROC AUC: {roc_auc_micro:.4f}")
print(f"Macro ROC AUC: {roc_auc_macro:.4f}")
print(f"precision: {precision:.4f}")
print(f"recall: {recall:.4f}")
print(f"accuracy: {accuracy:.4f}")
print(f"\nBest model saved to {best_model_path}")

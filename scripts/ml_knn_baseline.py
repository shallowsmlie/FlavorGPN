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
from skmultilearn.adapt import MLkNN
import numpy as np
from skmultilearn.model_selection import iterative_train_test_split
from torch_geometric.loader import DataLoader
from src.flavorgpn.models.graphmvp import GNNGraphPred

# 读取数据
data = pd.read_excel('data/raw/flavorminer/LabelDataBase.xlsx')

# 提取SMILES和标?
smiles = data['Isomeric Smiles'].values
labels = data[['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']].values

# 读取分子的二维图数据结构
path = 'data/processed/flavorminer/data_list.pt'
data_list = torch.load(path)

# 加载图神经网络模型并读入预训练参?
model = GNNGraphPred(
    num_layer=5,
    emb_dim=300,
    JK="last",
    drop_ratio=0.0,
    graph_pooling="mean",
    gnn_type="gin"
)

# 加载预训练权?
pretrained_weights_path = 'artifacts/checkpoints/pretraining/pretraining_model.pth'
try:
    model = model.from_pretrained(pretrained_weights_path)
    print("Pretrained weights loaded successfully.")
except Exception as e:
    print("Failed to load pretrained weights:", e)

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print("模型已移动到设备:", device)

# 提取特征
def extract_features(data_list, model, device):
    model.eval()
    features = []
    with torch.no_grad():
        for data in data_list:
            data = data.to(device)
            feat = model(data).cpu().numpy()  # 提取 GNN 的特征，形状?(1, emb_dim)
            features.append(feat)
    return np.vstack(features)

# 提取所有数据的特征
features = extract_features(data_list, model, device)
print("特征提取完成，特征矩阵形?", features.shape)

# 分割训练集和测试集（使用迭代分层分割?
train_idx, _, test_idx, _ = iterative_train_test_split(
    np.arange(len(labels)).reshape(-1, 1),
    labels,
    test_size=0.2
)

# 获取训练和测试集的特征和标签
train_features = features[train_idx.ravel()]
test_features = features[test_idx.ravel()]
train_labels = labels[train_idx.ravel()]
test_labels = labels[test_idx.ravel()]

# 验证标签分布
print("Training set label distribution:", np.sum(train_labels, axis=0))
print("Test set label distribution:", np.sum(test_labels, axis=0))

# 初始?ML-KNN 模型
k = 10  # 设置 k 值，可根据数据调?
mlknn = MLkNN(k=k)

# 训练 ML-KNN 模型
mlknn.fit(train_features, train_labels)
print("ML-KNN training completed.")

# 预测
predictions = mlknn.predict(test_features)
probs = mlknn.predict_proba(test_features)

# 将稀疏矩阵转换为密集矩阵
all_preds = predictions.toarray()
# 修正 all_probs 的形?
all_probs = np.array([prob.toarray().T for prob in probs])  # 转置以匹?(n_samples, n_classes)
all_probs = all_probs.squeeze()  # 去除多余维度，如果有的话

# 确保类型一?
all_preds = all_preds.astype(int)
test_labels = test_labels.astype(int)

from sklearn.metrics import f1_score, hamming_loss, roc_auc_score, accuracy_score, precision_score, recall_score


# 计算指标
micro_f1 = f1_score(test_labels, all_preds, average="micro")
macro_f1 = f1_score(test_labels, all_preds, average="macro")
weighted_f1 = f1_score(test_labels, all_preds, average="weighted")
hamming = hamming_loss(test_labels, all_preds)
roc_auc_micro = roc_auc_score(test_labels, all_probs, average="micro")
roc_auc_macro = roc_auc_score(test_labels, all_probs, average="macro")

# 新增 Accuracy、Precision ?Recall
accuracy = accuracy_score(test_labels, all_preds)  # 严格匹配的准确率
micro_precision = precision_score(test_labels, all_preds, average="micro")
macro_precision = precision_score(test_labels, all_preds, average="macro")
weighted_precision = precision_score(test_labels, all_preds, average="weighted")
micro_recall = recall_score(test_labels, all_preds, average="micro")
macro_recall = recall_score(test_labels, all_preds, average="macro")
weighted_recall = recall_score(test_labels, all_preds, average="weighted")

# 打印所有指?
print(f"Micro F1 Score: {micro_f1:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")
print(f"Weighted F1 Score: {weighted_f1:.4f}")
print(f"Hamming Loss: {hamming:.4f}")
print(f"Micro ROC AUC: {roc_auc_micro:.4f}")
print(f"Macro ROC AUC: {roc_auc_macro:.4f}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Micro Precision: {micro_precision:.4f}")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Weighted Precision: {weighted_precision:.4f}")
print(f"Micro Recall: {micro_recall:.4f}")
print(f"Macro Recall: {macro_recall:.4f}")
print(f"Weighted Recall: {weighted_recall:.4f}")

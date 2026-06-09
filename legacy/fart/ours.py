# import os
# import pandas as pd
# import torch
# import numpy as np
# from skmultilearn.model_selection import iterative_train_test_split
# from torch.utils.data import Dataset
# from FlavorMinerWork.SmilesToGraph import smiles_to_graph
# import torch.nn as nn
# from torch_geometric.loader import DataLoader  # 使用 torch_geometric 的 DataLoader
# from Loss.FocalLoss import FocalLoss
# from Model.FlavorClassifier_MLP import FlavorClassifier
# from Model.GraphMVP import GNNGraphPred
# from MutiLabel.ww import ml_ros
# from sklearn.metrics import f1_score, hamming_loss, roc_auc_score, accuracy_score, precision_score, recall_score
#
# # 读取数据
# # 读取数据
# FlavorDatabase_path1 = os.path.join('..', 'Data', 'processed_fart_train.csv')
# data_train = pd.read_csv(FlavorDatabase_path1)
#
# FlavorDatabase_path2 = os.path.join('..', 'Data', 'processed_fart_val.csv')
# data_val = pd.read_csv(FlavorDatabase_path2)
#
# FlavorDatabase_path3 = os.path.join('..', 'Data', 'processed_fart_test.csv')
# data_test = pd.read_csv(FlavorDatabase_path3)
#
#
# # 提取SMILES和标签
# train_smiles = data_train['Canonicalized SMILES'].values
# train_labels = data_train[['bitter', 'sour', 'sweet', 'umami', 'undefined']].values
#
#
# val_smiles = data_val['Canonicalized SMILES'].values
# val_labels = data_val[['bitter', 'sour', 'sweet', 'umami', 'undefined']].values
#
# test_smiles = data_test['Canonicalized SMILES'].values
# test_labels = data_test[['bitter', 'sour', 'sweet', 'umami', 'undefined']].values
# #数据增强部分
#
#
#
#
# #将smiles格式处理为图数据datalist
# # 转换为图数据
# train_data = []
# for smiles in train_smiles:
#     data = smiles_to_graph(smiles)
#     if data is not None:
#         train_data.append(data)
#
# val_data = []
# for smiles in val_smiles:
#     data = smiles_to_graph(smiles)
#     if data is not None:
#         val_data.append(data)
#
# test_data = []
# for smiles in test_smiles:
#     data = smiles_to_graph(smiles)
#     if data is not None:
#         test_data.append(data)
#
# print(f"训练集大小: {len(train_data)}")
# print(f"标签大小: {len(train_labels)}")
# print(f"验证集大小: {len(val_data)}")
# print(f"标签大小: {len(val_labels)}")
# print(f"测试集大小: {len(test_data)}")
# print(f"标签大小: {len(val_labels)}")
#
# #创建数据集
# class MoleculeDataset(Dataset):
#     def __init__(self, data_list, labels):
#         self.data_list = data_list
#         self.labels = labels
#
#     def __len__(self):
#         return len(self.data_list)
#
#     def __getitem__(self, idx):
#         # 将标签转换为 PyTorch 张量
#         return self.data_list[idx], torch.tensor(self.labels[idx], dtype=torch.float)
#
# #将数据集封装为Dataset 和 DataLoader
# batch_size = 10
# train_dataset = MoleculeDataset(train_data, train_labels)
# val_dataset = MoleculeDataset(val_data, val_labels)
# test_dataset = MoleculeDataset(test_data, test_labels)
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
# val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
# test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
#
#
# #定义网络GM + 分类头
# # 初始化分子特征提取模型
# model = GNNGraphPred(
#     num_layer=5,
#     emb_dim=300,
#     JK="last",
#     drop_ratio=0.0,
#     graph_pooling="mean",
#     gnn_type="gin"
# )
#
# # 加载预训练权重
# pretrained_weights_path =os.path.join('..', 'Data', 'pretraining_model.pth')
# try:
#     model = model.from_pretrained(pretrained_weights_path)
#     print("模型权重加载成功！")
# except Exception as e:
#     print("加载权重失败，错误信息:", e)
#
# # 设置设备
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = model.to(device)
# print("模型已移动到设备:", device)
#
#
# # 初始化完整模型
# num_classes = 5
# classifier_model = FlavorClassifier(model, num_classes=num_classes)
# classifier_model = classifier_model.to(device)
#
# #定义损失函数，优化器
# # 定义 BCE Loss
# criterion = nn.BCEWithLogitsLoss(reduction='mean').to(device)
# # 优化器
# optimizer = torch.optim.Adam([
#    {'params': classifier_model.gnn.parameters(), 'lr': 0.0001},  # 预训练部分使用较小的学习率
#    {'params': classifier_model.classifier.parameters(), 'lr': 0.001}  # 分类头使用较大学习率
# ])
#
#
# # 训练和验证函数
# # 训练循环
# num_epochs = 20
# best_val_loss = float('inf')
# best_model_path = "best_flavor_classifier.pth"
#
# for epoch in range(num_epochs):
#     classifier_model.train()
#     total_loss = 0
#     for batch_data, batch_labels in train_loader:
#         batch_data = batch_data.to(device)
#         batch_labels = batch_labels.to(device)
#         optimizer.zero_grad()
#         out = classifier_model(batch_data)
#         loss = criterion(out, batch_labels)
#         loss.backward()
#         optimizer.step()
#         total_loss += loss.item()
#
#     avg_loss = total_loss / len(train_loader)
#     print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {avg_loss:.4f}")
#
#     # 验证部分
#     classifier_model.eval()
#     val_loss = 0
#     with torch.no_grad():
#         for batch_data, batch_labels in val_loader:
#             batch_data = batch_data.to(device)
#             batch_labels = batch_labels.to(device)
#             out = classifier_model(batch_data)
#             val_loss += criterion(out, batch_labels).item()
#     avg_val_loss = val_loss / len(val_loader)
#     print(f"Val Loss: {avg_val_loss:.4f}")
#
#     # 保存最低验证损失的模型
#     if avg_val_loss < best_val_loss:
#         best_val_loss = avg_val_loss
#         torch.save(classifier_model.state_dict(), best_model_path)
#         print(f"New best model saved with Val Loss: {best_val_loss:.4f}")
#
# # 加载最佳模型进行测试
# classifier_model.load_state_dict(torch.load(best_model_path))
# print(f"Loaded best model from {best_model_path} with Val Loss: {best_val_loss:.4f}")
#
# # 测试部分
# classifier_model.eval()
# all_preds = []
# all_probs = []
# all_labels = []
# with torch.no_grad():
#     for batch_data, batch_labels in test_loader:
#         batch_data = batch_data.to(device)
#         batch_labels = batch_labels.to(device)
#         out = classifier_model(batch_data)
#         probs = torch.sigmoid(out).cpu().numpy()
#         preds = (probs > 0.5).astype(np.int32)
#         all_probs.append(probs)
#         all_preds.append(preds)
#         all_labels.append(batch_labels.cpu().numpy())
#
# all_preds = np.vstack(all_preds)
# all_probs = np.vstack(all_probs)
# all_labels = np.vstack(all_labels)
#
# # 计算指标
# label_names = ['bitter', 'sour', 'sweet', 'umami', 'undefined']
# micro_f1 = f1_score(all_labels, all_preds, average="micro")
# macro_f1 = f1_score(all_labels, all_preds, average="macro")
# weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
# hamming = hamming_loss(all_labels, all_preds)
# roc_auc_micro = roc_auc_score(all_labels, all_probs, average="micro")
# roc_auc_macro = roc_auc_score(all_labels, all_probs, average="macro")
# accuracy = accuracy_score(all_labels, all_preds)
# precision = precision_score(all_labels, all_preds, average="micro", zero_division=0)
# recall = recall_score(all_labels, all_preds, average="micro", zero_division=0)
#
# # 每个标签的指标
# per_label_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
# per_label_accuracy = []
# per_label_auroc = []
#
# for i in range(num_classes):
#     # 准确率
#     acc = accuracy_score(all_labels[:, i], all_preds[:, i])
#     per_label_accuracy.append(acc)
#
#     # AUROC
#     try:
#         auroc = roc_auc_score(all_labels[:, i], all_probs[:, i])
#     except ValueError:
#         # 如果某个标签的样本全为正或全为负，AUROC 无法计算，设为 0
#         auroc = 0.0
#     per_label_auroc.append(auroc)
#
# # 打印测试结果
# print("\nTest Results:")
# print("\n每个标签的评估指标：")
# print(f"{'Label':<15} {'Accuracy':<10} {'F1 Score':<10} {'AUROC':<10}")
# print("-" * 45)
# for label, acc, f1, auroc in zip(label_names, per_label_accuracy, per_label_f1, per_label_auroc):
#     print(f"{label:<15} {acc:<10.4f} {f1:<10.4f} {auroc:<10.4f}")
#
# # 验证 macro F1 和 macro AUROC
# print(f"\n验证 Macro F1: {np.mean(per_label_f1):.4f} (应接近 {macro_f1:.4f})")
# print(f"验证 Macro AUROC: {np.mean(per_label_auroc):.4f} (应接近 {roc_auc_macro:.4f})")
#
# # 打印总体指标
# print(f"\n总体指标：")
# print(f"Accuracy: {accuracy:.4f}")
# print(f"Precision: {precision:.4f}")
# print(f"Recall: {recall:.4f}")
# print(f"Micro F1: {micro_f1:.4f}")
# print(f"Macro F1: {macro_f1:.4f}")
# print(f"Weighted F1: {weighted_f1:.4f}")
# print(f"Hamming Loss: {hamming:.4f}")
# print(f"ROC-AUC Micro: {roc_auc_micro:.4f}")
# print(f"ROC-AUC Macro: {roc_auc_macro:.4f}")
#
# print(f"\nBest model saved to {best_model_path}")


# train_flavor_classifier.py  (修正版)
# FART/ours.py  (training script, stable collate_fn)

import os
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")  # 调试下更易定位（训练完稳定后可删）

import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from FlavorMinerWork.SmilesToGraph import smiles_to_graph
from Model.FlavorClassifier_MLP import FlavorClassifier
from Model.GraphMVP import EnhancedGNNGraphPred
import torch.nn as nn
from sklearn.metrics import f1_score, hamming_loss, roc_auc_score, accuracy_score, precision_score, recall_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ====== 数据路径 ======
FlavorDatabase_path1 = os.path.join('..', 'Data', 'processed_fart_train.csv')
FlavorDatabase_path2 = os.path.join('..', 'Data', 'processed_fart_val.csv')
FlavorDatabase_path3 = os.path.join('..', 'Data', 'processed_fart_test.csv')

data_train = pd.read_csv(FlavorDatabase_path1)
data_val   = pd.read_csv(FlavorDatabase_path2)
data_test  = pd.read_csv(FlavorDatabase_path3)

train_smiles = data_train['Canonicalized SMILES'].values
train_labels = data_train[['bitter', 'sour', 'sweet', 'umami']].values

val_smiles = data_val['Canonicalized SMILES'].values
val_labels = data_val[['bitter', 'sour', 'sweet', 'umami']].values

test_smiles = data_test['Canonicalized SMILES'].values
test_labels = data_test[['bitter', 'sour', 'sweet', 'umami']].values

def smiles_list_to_graphs(smiles_list):
    outs = []
    for smi in smiles_list:
        d = smiles_to_graph(smi)
        if d is not None:
            outs.append(d)
    return outs

train_data = smiles_list_to_graphs(train_smiles)
val_data   = smiles_list_to_graphs(val_smiles)
test_data  = smiles_list_to_graphs(test_smiles)

print(f"训练集大小: {len(train_data)} / 标签大小: {len(train_labels)}")
print(f"验证集大小: {len(val_data)} / 标签大小: {len(val_labels)}")
print(f"测试集大小: {len(test_data)} / 标签大小: {len(test_labels)}")

class MoleculeDataset(Dataset):
    def __init__(self, data_list, labels):
        self.data_list = data_list
        self.labels = labels

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx], torch.tensor(self.labels[idx], dtype=torch.float32)

# 稳定 collate（不在 DataLoader 进程里 .to(device)）
def collate_fn(batch):
    data_list = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch])  # [B, C]
    batch_data = Batch.from_data_list(data_list)       # 自动合并 num_motifs -> [B]，ptr -> [B+1]
    # 扁平化 motif_subgraphs：按图顺序串接
    batch_data.motif_subgraphs = [t for d in data_list for t in d.motif_subgraphs]
    return batch_data, labels

batch_size = 10
train_dataset = MoleculeDataset(train_data, train_labels)
val_dataset   = MoleculeDataset(val_data,   val_labels)
test_dataset  = MoleculeDataset(test_data,  test_labels)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  collate_fn=collate_fn)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

# ====== 模型 ======
emb_dim = 300
backbone = EnhancedGNNGraphPred(
    num_layer=5,
    emb_dim=emb_dim,
    JK="last",
    drop_ratio=0.1,
    gnn_type="gin"
)
backbone = backbone.to(device)

num_classes = 4
classifier_model = FlavorClassifier(backbone, num_classes=num_classes).to(device)

# （可选）加载预训练
pretrained_weights_path = os.path.join('..', 'Data', 'pretraining_model.pth')
if os.path.isfile(pretrained_weights_path):
    try:
        sd = torch.load(pretrained_weights_path, map_location='cpu')
        if isinstance(sd, dict) and 'state_dict' in sd:
            sd = sd['state_dict']
        from collections import OrderedDict
        new_sd = OrderedDict((k.replace('module.', ''), v) for k, v in sd.items())
        missing, unexpected = backbone.load_state_dict(new_sd, strict=False)
        print("预训练权重已加载。Missing:", missing, "Unexpected:", unexpected)
    except Exception as e:
        print("加载预训练失败，继续随机初始化。错误信息:", e)
else:
    print("未发现预训练权重，使用随机初始化。")

# ====== 训练配置 ======
criterion = nn.BCEWithLogitsLoss(reduction='mean').to(device)
optimizer = torch.optim.Adam([
    {'params': classifier_model.gnn.parameters(),        'lr': 1e-4},
    {'params': classifier_model.classifier.parameters(), 'lr': 1e-3}
])
num_epochs = 50
best_val_loss = float('inf')
best_model_path = "best_flavor_classifier.pth"

# ====== 训练/验证 ======
for epoch in range(num_epochs):
    classifier_model.train()
    total_loss = 0.0
    for batch_data, batch_labels in train_loader:
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)
        optimizer.zero_grad()
        out = classifier_model(batch_data)
        loss = criterion(out, batch_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / max(1, len(train_loader))
    print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {avg_loss:.4f}")

    classifier_model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_data, batch_labels in val_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)
            out = classifier_model(batch_data)
            val_loss += criterion(out, batch_labels).item()
    avg_val_loss = val_loss / max(1, len(val_loader))
    print(f"Val Loss: {avg_val_loss:.4f}")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(classifier_model.state_dict(), best_model_path)
        print(f"New best model saved with Val Loss: {best_val_loss:.4f}")

# ====== 测试 ======
classifier_model.load_state_dict(torch.load(best_model_path, map_location=device))
print(f"Loaded best model from {best_model_path} with Val Loss: {best_val_loss:.4f}")

classifier_model.eval()
all_preds, all_probs, all_labels = [], [], []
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

all_preds  = np.vstack(all_preds)
all_probs  = np.vstack(all_probs)
all_labels = np.vstack(all_labels)

label_names = ['bitter', 'sour', 'sweet', 'umami']
micro_f1      = f1_score(all_labels, all_preds, average="micro")
macro_f1      = f1_score(all_labels, all_preds, average="macro")
weighted_f1   = f1_score(all_labels, all_preds, average="weighted")
hamming       = hamming_loss(all_labels, all_preds)
roc_auc_micro = roc_auc_score(all_labels, all_probs, average="micro")
roc_auc_macro = roc_auc_score(all_labels, all_probs, average="macro")
accuracy      = accuracy_score(all_labels, all_preds)
precision     = precision_score(all_labels, all_preds, average="micro", zero_division=0)
recall        = recall_score(all_labels, all_preds, average="micro", zero_division=0)

per_label_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
per_label_accuracy = []
per_label_auroc = []
for i in range(num_classes):
    acc = accuracy_score(all_labels[:, i], all_preds[:, i])
    per_label_accuracy.append(acc)
    try:
        auroc = roc_auc_score(all_labels[:, i], all_probs[:, i])
    except ValueError:
        auroc = 0.0
    per_label_auroc.append(auroc)

print("\nTest Results:")
print("\n每个标签的评估指标：")
print(f"{'Label':<15} {'Accuracy':<10} {'F1 Score':<10} {'AUROC':<10}")
print("-" * 45)
for label, acc, f1, auroc in zip(label_names, per_label_accuracy, per_label_f1, per_label_auroc):
    print(f"{label:<15} {acc:<10.4f} {f1:<10.4f} {auroc:<10.4f}")

print(f"\n验证 Macro F1: {np.mean(per_label_f1):.4f} (应接近 {macro_f1:.4f})")
print(f"验证 Macro AUROC: {np.mean(per_label_auroc):.4f} (应接近 {roc_auc_macro:.4f})")

print(f"\n总体指标：")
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

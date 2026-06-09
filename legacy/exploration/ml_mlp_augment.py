from Ml_ROS_Improved import ml_ros
import os
import pandas as pd
import torch
import numpy as np
from skmultilearn.model_selection import iterative_train_test_split
from torch.utils.data import Dataset
from FlavorMinerWork.SmilesToGraph import smiles_to_graph
import torch.nn as nn
from torch_geometric.loader import DataLoader  # 使用 torch_geometric 的 DataLoader
from Model.FlavorClassifier_MLP import FlavorClassifier
from Model.GraphMVP import GNNGraphPred


# 读取数据
FlavorDatabase_path = os.path.join('..', 'Data', 'LabelDataBase.xlsx')
data = pd.read_excel(FlavorDatabase_path)

# 提取SMILES和标签
smiles = data['Isomeric Smiles'].values  # SMILES在'Isomeric SmILES'列
labels = data[['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']].values


# 分割训练集和测试集（使用迭代分层分割）
# 执行 80-20 分层分割
train_idx, _, test_idx, _ = iterative_train_test_split(
    np.arange(len(labels)).reshape(-1, 1),  # 创建假特征矩阵
    labels,
    test_size=0.2
)

# 注意iterative_train_test_split返回的是索引数组
train_smiles = [smiles[i] for i in train_idx.ravel()]
test_smiles = [smiles[i] for i in test_idx.ravel()]
train_labels = torch.tensor(labels[train_idx.ravel()], dtype=torch.float)
test_labels = torch.tensor(labels[test_idx.ravel()], dtype=torch.float)

# 验证原始训练集标签分布
label_names = ['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']
print("Original training set label distribution:", np.sum(train_labels.numpy(), axis=0))

# 先将训练和测试SMILES转换为图结构
data_list_train = []
for smi in train_smiles:
    data = smiles_to_graph(smi)
    if data is not None:
        data_list_train.append(data)

data_list_test = []
for smi in test_smiles:
    data = smiles_to_graph(smi)
    if data is not None:
        data_list_test.append(data)

print("Original training graph list length:", len(data_list_train))

# 调用 ML-ROS 进行过采样，现在针对图结构data_list_train
percentage = 0.1  # 过采样
k = -0.5 # 参数-0.3,0
data_list_train_resampled, train_labels_resampled = ml_ros(data_list_train, train_labels, percentage=percentage, k=k)

# 验证重采样后的标签分布
print("Resampled training set label distribution:", np.sum(train_labels_resampled.numpy(), axis=0))
# 验证重采样后的标签分布并打印每个标签的总数
resampled_distribution = np.sum(train_labels_resampled.numpy(), axis=0)

print("Resampled training set label counts:")
print(len(train_labels_resampled))

print("Resampled training graph list length:", len(data_list_train_resampled))

# 将重采样的训练图集用于后续（测试集不变）

# 创建数据集
class MoleculeDataset(Dataset):
    def __init__(self, data_list, labels):
        self.data_list = data_list
        self.labels = labels

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx], self.labels[idx]


# 创建重采样后的 Dataset 和 DataLoader
batch_size = 10
train_dataset = MoleculeDataset(data_list_train_resampled, train_labels_resampled)
test_dataset = MoleculeDataset(data_list_test, test_labels)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 加载图神经网络模型并且读入预训练参数
# 初始化分子特征提取模型
model = GNNGraphPred(
    num_layer=5,
    emb_dim=300,
    JK="last",
    drop_ratio=0.0,
    graph_pooling="mean",
    gnn_type="gin"
)

# 加载预训练权重
pretrained_weights_path = os.path.join('..', 'Data', 'pretraining_model.pth')
try:
    model = model.from_pretrained(pretrained_weights_path)
    print("模型权重加载成功！")
except Exception as e:
    print("加载权重失败，错误信息:", e)

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print("模型已移动到设备:", device)


# 初始化完整模型
num_classes = 7
classifier_model = FlavorClassifier(model, num_classes=num_classes)
classifier_model = classifier_model.to(device)

# 定义 BCE Loss
criterion = nn.BCEWithLogitsLoss(reduction='mean').to(device)
# 优化器
optimizer = torch.optim.Adam([
    {'params': classifier_model.gnn.parameters(), 'lr': 0.0001},  # 预训练部分使用较小的学习率
    {'params': classifier_model.classifier.parameters(), 'lr': 0.001}  # 分类头使用较大学习率
])

num_epochs = 30
best_test_loss = float('inf')
best_model_path = "best_flavor_classifier.pth"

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

# 加载最佳模型进行评估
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
# 新增 Accuracy、Precision 和 Recall

precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)  # 普通精确率，平均值
recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)  # 普通召回率，平均值
accuracy = accuracy_score(all_labels, all_preds)  # 普通准确率，严格匹配
# 每个标签的指标
label_names = ['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']
per_label_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
per_label_accuracy = []
per_label_auroc = []

for i in range(num_classes):
    # 准确率
    acc = accuracy_score(all_labels[:, i], all_preds[:, i])
    per_label_accuracy.append(acc)

    # AUROC
    try:
        auroc = roc_auc_score(all_labels[:, i], all_probs[:, i])
    except ValueError:
        # 如果某个标签的样本全为正或全为负，AUROC 无法计算，设为 0 或其他默认值
        auroc = 0.0
    per_label_auroc.append(auroc)

# 打印每个标签的指标
print("\n每个标签的评估指标：")
print(f"{'Label':<15} {'Accuracy':<10} {'F1 Score':<10} {'AUROC':<10}")
print("-" * 45)
for label, acc, f1, auroc in zip(label_names, per_label_accuracy, per_label_f1, per_label_auroc):
    print(f"{label:<15} {acc:<10.4f} {f1:<10.4f} {auroc:<10.4f}")

# 打印每个标签的 F1 分数
print("\n每个标签的 F1 分数：")
for label, f1 in zip(label_names, per_label_f1):
    print(f"{label}: {f1:.4f}")

# 验证 macro F1
print(f"\n验证 Macro F1: {np.mean(per_label_f1):.4f} (应接近 {macro_f1:.4f})")

print(f"Micro F1 Score: {micro_f1:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")
print(f"Weighted F1 Score: {weighted_f1:.4f}")
print(f"Hamming Loss: {hamming:.4f}")
print(f"Micro ROC AUC: {roc_auc_micro:.4f}")
print(f"Macro ROC AUC: {roc_auc_macro:.4f}")
print(f"precision: {precision:.4f}")
print(f"recall: {recall:.4f}")
print(f"accuracy: {accuracy:.4f}")
print(f"Best model saved to {best_model_path}")
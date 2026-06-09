import numpy as np
import pandas as pd
from torch_geometric.data import Data
import gensim.downloader as api
import seaborn as sns
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from Model.GraphMVP import GNNGraphPred
from skmultilearn.model_selection import iterative_train_test_split
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader  # 使用 torch_geometric 的 DataLoader
import math
import matplotlib.pyplot as plt
import torch
from Loss.FocalLoss import FocalLoss
import os
from ww import ml_ros
from FlavorMinerWork.SmilesToGraph import smiles_to_graph

def build_graph(file_path, flavor_columns, tau=0.2, p=0.1, embedding_dim=300, visualize=False):
    # 读取数据
    try:
        data = pd.read_excel(file_path)
    except FileNotFoundError:
        raise FileNotFoundError("Excel file not found. Please check the path.")

    labels = data[flavor_columns].values
    if not np.all(np.isin(labels, [0, 1])):
        raise ValueError("Labels must be binary (0 or 1).")

    num_classes = len(flavor_columns)

    # 高效计算共现矩阵
    cooccurrence_matrix = np.dot(labels.T, labels)

    # 计算条件概率矩阵
    label_counts = np.sum(labels, axis=0)
    conditional_prob_matrix = np.zeros((num_classes, num_classes))
    for i in range(num_classes):
        if label_counts[i] >= 5:  # 最小计数检查
            conditional_prob_matrix[i, :] = cooccurrence_matrix[i, :] / label_counts[i]

    # 可视化（可选）
    if visualize:
        plt.figure(figsize=(8, 6))
        sns.heatmap(conditional_prob_matrix, annot=True, xticklabels=flavor_columns, yticklabels=flavor_columns)
        plt.title("Conditional Probability Matrix")
        plt.show()

    # 二值化和加权
    binary_matrix = (conditional_prob_matrix >= tau).astype(int)
    reweighted_matrix = np.zeros((num_classes, num_classes))
    for i in range(num_classes):
        neighbor_sum = np.sum(binary_matrix[i, :])
        for j in range(num_classes):
            if i == j:
                reweighted_matrix[i, j] = 1 - p
            elif neighbor_sum > 0:
                reweighted_matrix[i, j] = p * binary_matrix[i, j] / neighbor_sum

    # 加载 GloVe 模型
    glove = api.load('glove-wiki-gigaword-300')

    def get_label_embedding(label):
        words = label.replace('_', ' ').split()
        embeddings = []
        for word in words:
            try:
                emb = glove[word.lower()]
                embeddings.append(emb)
            except KeyError:
                embeddings.append(np.random.normal(0, 0.1, embedding_dim))
        return np.mean(embeddings, axis=0) if embeddings else np.zeros(embedding_dim)

    # 节点特征
    node_features = torch.tensor([get_label_embedding(label) for label in flavor_columns], dtype=torch.float)

    # 边索引和权重
    edge_index = []
    edge_weight = []
    for i in range(num_classes):
        for j in range(num_classes):
            if reweighted_matrix[i, j] > 0 and i != j:
                edge_index.append([i, j])
                edge_weight.append(reweighted_matrix[i, j])

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weight, dtype=torch.float)

    if edge_index.shape[1] == 0:
        raise ValueError("No edges generated. Check tau or reweighted_matrix.")

    # 创建图数据对象
    graph_data = Data(x=node_features, edge_index=edge_index, edge_weight=edge_weight)
    print(f"Graph created with {num_classes} nodes and {edge_index.shape[1]} edges.")

    return graph_data

FlavorDatabase_path = os.path.join('..', 'Data', 'LabelDataBase.xlsx')
flavor_columns = ['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']
LabelGraph= build_graph(FlavorDatabase_path , flavor_columns, tau=0.2, p=0.1, visualize=False)



#构建两层GCN层，保持节点特征输出维度不变，进行图节点特征融合：
class TwoLayerGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.0, bias=True):
        super(TwoLayerGCN, self).__init__()
        # 第一层 GCN：in_channels -> hidden_channels
        self.conv1 = GCNConv(in_channels, hidden_channels, normalize=True, add_self_loops=False, bias=bias)
        # 第二层 GCN：hidden_channels -> out_channels
        self.conv2 = GCNConv(hidden_channels, out_channels, normalize=True, add_self_loops=False, bias=bias)
        self.dropout = dropout
        # 初始化参数
        self.reset_parameters()

    def reset_parameters(self):
        """
        初始化 GCN 层的权重和偏置
        """
        for conv in [self.conv1, self.conv2]:
            # 初始化权重
            stdv = 1. / math.sqrt(conv.out_channels)
            if hasattr(conv, 'weight') and conv.weight is not None:
                torch.nn.init.uniform_(conv.weight, -stdv, stdv)
            # 初始化偏置（如果存在）
            if hasattr(conv, 'bias') and conv.bias is not None:
                torch.nn.init.uniform_(conv.bias, -stdv, stdv)
    def forward(self, x, edge_index, edge_weight=None):
        # 第一层 GCN + ReLU + Dropout
        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # 第二层 GCN（无激活函数，保持线性输出）
        x = self.conv2(x, edge_index, edge_weight)

        return x


#以上代码是构建标签图以及构建两层GCN网络代码
# 确保设备一致（CPU 或 GPU）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LabelGraph = LabelGraph.to(device)

# 初始化模型
modelGCN = TwoLayerGCN(
     in_channels=300,
     hidden_channels=300,
     out_channels=300,
     dropout=0
).to(device)
#加载图神经网络模型并且读入预训练参数
# 初始化模型
modelGM = GNNGraphPred(
    num_layer=5,
    emb_dim=300,
    JK="last",
    drop_ratio=0.0,
    graph_pooling="mean",
    gnn_type="gin"
)

# 加载预训练权重
pretrained_weights_path =os.path.join('..', 'Data', 'pretraining_model.pth')
try:
    modelGM = modelGM.from_pretrained(pretrained_weights_path)
    print("模型权重加载成功！")
except Exception as e:
    print("加载权重失败，错误信息:", e)

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
modelGM = modelGM.to(device)
print("模型已移动到设备:", device)


#读入分子处理好的图数据，划分训练集测试集，训练集通过GM网络得到300维的特征向量，最后与通过GCN融合的七个风味特征进行点积。
# 读取数据
data = pd.read_excel(FlavorDatabase_path)

# 提取SMILES和标签
smiles = data['Isomeric Smiles'].values  # SMILES在'Isomeric SMILES'列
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

# 调用 ML-ROS 进行过采样
percentage = 0.1 # 过采样
train_smiles_resampled, train_labels_resampled = ml_ros(train_smiles, train_labels, percentage=percentage,k=-0.5)  #-0.3

# 验证重采样后的标签分布
print("Resampled training set label distribution:", np.sum(train_labels_resampled.numpy(), axis=0))
# 验证重采样后的标签分布并打印每个标签的总数
resampled_distribution = np.sum(train_labels_resampled.numpy(), axis=0)

print("Resampled training set label counts:")
print(len(train_labels_resampled))

#将重采样的训练smile集转化为datalist，测试集也转化一下，然后进行BCELOSS的实验，对比效果，最后调试FocalLoss看效果。
data_list_train = []
for smiles in train_smiles_resampled:
    data = smiles_to_graph(smiles)
    if data is not None:
        data_list_train.append(data)
data_list_test = []
for smiles in test_smiles:
    data = smiles_to_graph(smiles)
    if data is not None:
        data_list_test.append(data)

print(len(data_list_train))

#创建数据集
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
train_dataset = MoleculeDataset(data_list_train, train_labels_resampled)
test_dataset = MoleculeDataset(data_list_test, test_labels)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)



# 定义 BCE Loss
criterion = nn.BCEWithLogitsLoss(reduction='mean').to(device)

# 优化器
optimizer = torch.optim.Adam([
    {'params': modelGM.parameters(), 'lr': 0.0001},  # 预训练部分使用较小的学习率
    {'params': modelGCN.parameters(), 'lr': 0.001}  # GCN使用较大学习率
])

# 训练模型
num_epochs = 30



for epoch in range(num_epochs):
    modelGM.train()
    modelGCN.train()
    total_loss = 0
    for batch_idx, (batch_data, batch_labels) in enumerate(train_loader):
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)
        optimizer.zero_grad()
        out1 = modelGM(batch_data)
        # GCN 模型：标签图特征 [7, 300]
        out2 = modelGCN(
            LabelGraph.x,
            LabelGraph.edge_index,
            LabelGraph.edge_weight
        )
        out = torch.matmul(out1, out2.t())  #点积得出向量形状（batch，7）

        loss = criterion(out, batch_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {avg_loss:.4f}")

    # 验证部分
    modelGM.eval()
    modelGCN.eval()
    test_loss = 0
    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)
            out1 = modelGM(batch_data)
            # GCN 模型：标签图特征 [7, 300]
            out2 = modelGCN(
                LabelGraph.x,
                LabelGraph.edge_index,
                LabelGraph.edge_weight
            )
            out = torch.matmul(out1, out2.t())  # 点积得出向量形状（batch，7）

            test_loss += criterion(out, batch_labels).item()
    avg_test_loss = test_loss / len(test_loader)
    print(f"Test Loss: {avg_test_loss:.4f}")

from sklearn.metrics import f1_score, hamming_loss, roc_auc_score, precision_score, recall_score, accuracy_score

# 评估模型
modelGM.eval()
modelGCN.eval()
all_preds = []
all_probs = []
all_labels = []
with torch.no_grad():
    for batch_data, batch_labels in test_loader:  # 直接解包数据和标签
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)
        out1 = modelGM(batch_data)
        out2 = modelGCN(
            LabelGraph.x,
            LabelGraph.edge_index,
            LabelGraph.edge_weight
        )
        out = torch.matmul(out1, out2.t())  # 点积得出向量形状（batch，7）
        probs = torch.sigmoid(out).cpu().numpy()
        preds = (probs > 0.5).astype(np.int32)
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(batch_labels.cpu().numpy())

all_preds = np.vstack(all_preds)
all_probs = np.vstack(all_probs)
all_labels = np.vstack(all_labels)

# 计算指标
micro_f1 = f1_score(all_labels, all_preds, average="micro")
macro_f1 = f1_score(all_labels, all_preds, average="macro")
weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
hamming = hamming_loss(all_labels, all_preds)
roc_auc_micro = roc_auc_score(all_labels, all_probs, average="micro")
roc_auc_macro = roc_auc_score(all_labels, all_probs, average="macro")

# 新增普通指标
precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)  # 普通精确率，平均值
recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)  # 普通召回率，平均值
accuracy = accuracy_score(all_labels, all_preds)  # 普通准确率，严格匹配

# 打印所有指标
print(f"Micro F1 分数: {micro_f1:.4f}")
print(f"Macro F1 分数: {macro_f1:.4f}")
print(f"Weighted F1 分数: {weighted_f1:.4f}")
print(f"汉明损失: {hamming:.4f}")
print(f"Micro ROC AUC: {roc_auc_micro:.4f}")
print(f"Macro ROC AUC: {roc_auc_macro:.4f}")
print(f"精确率: {precision:.4f}")
print(f"召回率: {recall:.4f}")
print(f"准确率: {accuracy:.4f}")

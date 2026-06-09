import pandas as pd
import torch
import numpy as np
import os
from sklearn.metrics import roc_auc_score, recall_score, confusion_matrix, accuracy_score, precision_score,f1_score
from sklearn.model_selection import train_test_split
from SmilesToGraph import smiles_to_graph
from Model.GMforTwo import GNNGraphPred
from torch_geometric.loader import DataLoader
import torch.nn as nn
from rdkit import RDLogger

# 关闭 RDKit 的警告
RDLogger.DisableLog('rdApp.warning')


# 读取数据
FlavorDatabase_path = os.path.join('..', 'Data', 'LabelDataBase.xlsx')
data = pd.read_excel(FlavorDatabase_path)

# 提取SMILES和标签
smiles = data['Isomeric Smiles'].values  # 假设SMILES在'Isomeric SMILES'列
labels = data[['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']].values

# 7个风味标签
flavor_labels = ['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']


# 将数据集按8:2比例分割为训练集和测试集
train_smiles, test_smiles, train_labels, test_labels = train_test_split(
    smiles,
    labels,
    test_size=0.2,  # 测试集占20%
    train_size=0.8, # 训练集占80%
    random_state=42  # 设置随机种子以确保可重复性
)

# 转换为图数据
train_data = []
test_data = []
for idx, s in enumerate(train_smiles):
    graph = smiles_to_graph(s)
    if graph is not None:
        graph.y = torch.tensor([train_labels[idx]], dtype=torch.float32)
        train_data.append(graph)
for idx, s in enumerate(test_smiles):
    graph = smiles_to_graph(s)
    if graph is not None:
        graph.y = torch.tensor([test_labels[idx]], dtype=torch.float32)
        test_data.append(graph)

print(f"训练集大小: {len(train_data)}")
print(f"测试集大小: {len(test_data)}")


for data in train_data[:5]:
    print("data.y shape:", data.y.shape)  # 应为 [1, 7]

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 训练和评估每个风味的二分类器
for idx, label_name in enumerate(flavor_labels):
    print(f"\nProcessing {label_name} classifier...")

    # 创建数据加载器
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    # 初始化模型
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

    model = model.to(device)
    print("模型已移动到设备:", device)

    # 定义优化器和损失函数
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()

    # 训练模型
    num_epochs = 50
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)  # 前向传播
            # 从 batch.y 中提取当前风味的标签 (第 idx 列)
            current_labels = batch.y[:,idx].to(device)
            loss = criterion(logits.squeeze(), current_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {total_loss / len(train_loader):.4f}")

    # 评估模型
    model.eval()
    y_true = []
    y_pred = []
    y_prob = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits = model(batch)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(int)
            # 从 batch.y 中提取当前风味的标签 (第 idx 列)
            current_labels = batch.y[:, idx].cpu().numpy()
            y_true.extend(current_labels.flatten())
            y_pred.extend(preds.flatten())
            y_prob.extend(probs.flatten())

    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()


    # 计算评估指标
    precision = precision_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float('nan')

    # 打印结果
    print(f"{label_name} - Precision : {precision:.4f}, Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}, Recall: {recall:.4f}, Specificity: {specificity:.4f}, ROC AUC: {auc:.4f}")

print("\nAll classifiers trained and evaluated!")

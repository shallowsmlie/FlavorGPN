from Model.GraphMVP import GNNGraphPred
from Model.FlavorClassifier_two import FlavorClassifier
import pandas as pd
import torch
import numpy as np
import os
from SmilesToGraph import smiles_to_graph
from Model.GMforTwo import GNNGraphPred
from torch_geometric.loader import DataLoader
import torch.nn as nn
from rdkit import RDLogger
from molecule_augment import augment_molecule
from skmultilearn.model_selection import iterative_train_test_split
from sklearn.metrics import roc_auc_score, recall_score, confusion_matrix, accuracy_score, precision_score,f1_score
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
train_labels = labels[train_idx.ravel()]
test_labels = labels[test_idx.ravel()]
#转化为data数据
train_data = []
test_data = []
for idx, smiles in enumerate(train_smiles):
    graph = smiles_to_graph(smiles)
    if graph is not None:
        graph.y = torch.tensor(train_labels[idx], dtype=torch.float32)  # 直接赋值对应标签
        train_data.append(graph)
    else:
        print("训练集中有分子的smiles格式未被转化成功")
for idx, smiles in enumerate(test_smiles):
    graph = smiles_to_graph(smiles)
    if graph is not None:
        graph.y = torch.tensor([test_labels[idx]], dtype=torch.float32)   # 直接赋值对应标签
        test_data.append(graph)
    else:
        print("测试集中有分子的smiles格式未被转化成功")

#分好训练集测试集之后进对训练集数据进行增强
#1、找出训练集中的正样本
# 创建字典存储每种风味的标签
flavor_dict = {}                     #存储训练集风味标签
flavor_positive_smiles = {}              #存储训练集风味正样本
flavor_X_data = {}                  #存储训练集风味增强数据后的图结构
flavor_Labels = {}                   #存储训练集风味增强数据后的风味标签

beishu = {'Bitter': 10, 'Floral' : 10, 'Fruity' : 10, 'Off_flavor' : 8, 'Nutty' : 10, 'Sour' : 50, 'Sweet' : 0}

for idx, label_name in enumerate(flavor_labels):
    flavor_dict[label_name] = train_labels[:,idx]       # 训练集各个风味对应的标签列表 (0/1)用字典存储


    # 筛选7组正样本 (标签为 1)
    positive_indices = [i for i, label in enumerate(flavor_dict[label_name]) if label == 1]  #记下正样本的索引
    flavor_positive_smiles[label_name] = [train_smiles[i] for i in positive_indices]    #找出训练集中的所有正样本

    augmented_data = []               #过渡，存放所有正样本生成的数据的图结构列表
    #遍历训练集正样本开始增强数据
    for smi in flavor_positive_smiles[label_name]:
        new_smiles = augment_molecule(smi, num_variants=beishu[label_name])  # 每个正样本生成 beishu[label_name] 个变体Smiles格式
       # 将增强后的 SMILES 转换为data
        for new_smi in new_smiles:
            data = smiles_to_graph(new_smi) # featurize 返回一个列表，取第一个
            if data is not None:  # 确保转换成功
                augmented_data .append(data)      #将每个正样本所生成的数据转化为图之后存放到augmented_graphs列表中

    # 创建增强数据的全1标签，形状为 [len(augmented_data), 7]
    augmented_labels = np.ones((len(augmented_data), 7), dtype=np.float32)  # 每个增强样本的标签为 [1, 1, 1, 1, 1, 1, 1]

    flavor_X_data[label_name] = train_data + augmented_data                                                          #将原始数据与增强数据进行拼接
    # 将原始标签和增强标签拼接
    flavor_Labels[label_name] = np.concatenate((train_labels, augmented_labels), axis=0)

    print(f"原始正样本数: {len(flavor_positive_smiles[label_name])}, 增强的样本数: {len(augmented_data)}")
    print(f"总样本数: {len(flavor_X_data[label_name])}")

    #将data的特征与data的标签融合
    for i, data in enumerate(flavor_X_data[label_name]):
        if data is not None:
            data.y = torch.tensor([flavor_Labels[label_name][i]], dtype=torch.float32)


# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建模型保存目录
model_save_dir = os.path.join('..', 'Binary_Models_smote')
os.makedirs(model_save_dir, exist_ok=True)

# 训练和评估每个风味的二分类器
for idx, label_name in enumerate(flavor_labels):
    print(f"\nProcessing {label_name} classifier...")

    # 创建数据加载器
    train_loader = DataLoader(flavor_X_data[label_name], batch_size=32, shuffle=True,drop_last=True)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False,drop_last=True)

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
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)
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
    # 保存模型
    model_save_path = os.path.join(model_save_dir, f'model_{label_name.lower()}.pth')
    torch.save(model.state_dict(), model_save_path)
    print(f"{label_name} 模型已保存至: {model_save_path}")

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

print("\nAll classifiers trained, evaluated, and saved!")







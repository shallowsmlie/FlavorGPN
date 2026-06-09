from MutiLabel.ML_ROS import ml_ros
import os
import pandas as pd
import torch
import numpy as np
from skmultilearn.model_selection import iterative_train_test_split
from torch.utils.data import Dataset

# 读取数据
FlavorDatabase_path = os.path.join('..', 'Data', 'LabelDataBase.xlsx')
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
percentage = 0.1 # 过采样 10%
train_smiles_resampled, train_labels_resampled = ml_ros(train_smiles, train_labels, percentage=percentage)

# 验证重采样后的标签分布
print("Resampled training set label distribution:", np.sum(train_labels_resampled.numpy(), axis=0))

#将采样后的smiles转化为data_list_resampled:保存为增强后的数据

#创建数据集
class MoleculeDataset(Dataset):
    def __init__(self, data_list, labels):
        self.data_list = data_list
        self.labels = labels

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx], self.labels[idx]

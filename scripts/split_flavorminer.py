# -*- coding: utf-8 -*-
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
import pandas as pd
import os
from skmultilearn.model_selection import iterative_train_test_split

# 读取数据
data = pd.read_excel('data/raw/flavorminer/LabelDataBase.xlsx')

# 提取SMILES和标?
smiles = data['Isomeric Smiles'].values  # SMILES?Isomeric SMILES'?
labels = data[['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']].values

# 分割训练集和测试集（使用迭代分层分割?
# 执行 80-20 分层分割
train_idx, _, test_idx, _ = iterative_train_test_split(
    np.arange(len(labels)).reshape(-1, 1),  # 创建假特征矩?
    labels,
    test_size=0.2
)

# 注意iterative_train_test_split返回的是索引数组
train_indices = train_idx.ravel()
test_indices = test_idx.ravel()

# 创建训练集和测试集DataFrame
train_data = data.iloc[train_indices].copy()
test_data = data.iloc[test_indices].copy()

# 添加划分标识列（可选）
train_data['Split'] = 'Train'
test_data['Split'] = 'Test'

# 保存到文?
train_output_path = 'data/processed/flavorminer/LabelDataBase_Train.xlsx'
test_output_path = 'data/processed/flavorminer/LabelDataBase_Test.xlsx'

train_data.to_excel(train_output_path, index=False)
test_data.to_excel(test_output_path, index=False)

print(f"训练集已保存? {train_output_path}")
print(f"测试集已保存? {test_output_path}")
print(f"训练集样本数: {len(train_data)}")
print(f"测试集样本数: {len(test_data)}")

# 验证原始训练集标签分?
label_names = ['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']
train_labels = train_data[label_names].values
test_labels = test_data[label_names].values

print("训练集标签分?", np.sum(train_labels, axis=0))
print("测试集标签分?", np.sum(test_labels, axis=0))

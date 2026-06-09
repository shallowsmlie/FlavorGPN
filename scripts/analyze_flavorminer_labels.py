# -*- coding: utf-8 -*-
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 读取数据
data = pd.read_excel('data/raw/flavorminer/LabelDataBase.xlsx')
labels = data.iloc[:, 6:].values  # 假设标签从第7列开?
flavor_columns = data.columns[6:].tolist()  # 获取风味标签名称
num_classes = labels.shape[1]

# 计算每个类别的正例数量和比例
class_counts = labels.sum(axis=0)  # 每列?的总数
class_proportions = class_counts / len(labels)  # 每列1的比?

# 创建统计结果?DataFrame
stats_df = pd.DataFrame({
    'Flavor': flavor_columns,
    'Positive_Count': class_counts,
    'Positive_Proportion': class_proportions
})

# 打印统计结果
print("\n=== 风味标签统计 ===")
print(stats_df.to_string(index=False))

# 计算标签稀疏度
total_positive = labels.sum()  # 所?的总数
total_elements = labels.size  # 总元素数（样本数 * 类别数）
sparsity = 1 - (total_positive / total_elements)

print(f"\n=== 标签稀疏度 ===")
print(f"总正例数: {total_positive}")
print(f"总元素数: {total_elements}")
print(f"标签稀疏度: {sparsity:.4f}")

# 每个样本的正例数量统?
sample_positive_counts = labels.sum(axis=1)  # 每个样本?的数?
print("\n=== 每个样本正例数量的统?===")
print(pd.Series(sample_positive_counts).describe())

# 可视化：风味类别正例比例
plt.figure(figsize=(12, 6))
bars = plt.bar(flavor_columns, class_proportions, color='skyblue', edgecolor='black')
plt.xlabel("Flavor category", fontsize=12)
plt.ylabel("Positive proportion", fontsize=12)
plt.title(f"Label distribution ({sparsity:.4f})", fontsize=14)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 在柱子上方显示比?
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.3f}',
             ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('flavor_label_distribution.png')
plt.close()

# 可视化：样本正例数量分布
plt.figure(figsize=(10, 5))
plt.hist(sample_positive_counts, bins=range(int(sample_positive_counts.max()) + 2),
         color='lightgreen', edgecolor='black', align='left')
plt.xlabel("Positive labels per sample", fontsize=12)
plt.ylabel("Sample count", fontsize=12)
plt.title("样本正例数量分布", fontsize=14)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('sample_positive_distribution.png')
plt.close()

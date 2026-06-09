import numpy as np
import torch
from copy import deepcopy


def calculate_irlbl(labels):
    """计算每个标签的 IRLbl"""
    label_counts = np.sum(labels, axis=0)
    max_count = np.max(label_counts)
    return max_count / label_counts


def calculate_mean_ir(labels):
    """计算 MeanIR"""
    return np.mean(calculate_irlbl(labels))


def ml_ros(data_list, labels, percentage):
    """
    多标签随机过采样 (ML-ROS)

    参数:
        data_list: List[torch_geometric.data.Data], 分子图结构列表
        labels: torch.Tensor, 标签矩阵 [n_samples, n_labels]
        percentage: float, 过采样比例 (例如 0.1 表示 10%)

    返回:
        new_data_list: 过采样后的分子图列表
        new_labels: 过采样后的标签矩阵
    """
    # 转换为 numpy 便于索引操作
    labels_np = labels.numpy()
    n_samples = len(data_list)
    samples_to_clone = int(n_samples * percentage)

    # 计算 MeanIR 和 IRLbl
    mean_ir = calculate_mean_ir(labels_np)
    irlbl = calculate_irlbl(labels_np)


    # 找到少数类标签 (IRLbl > MeanIR)
    min_label_indices = np.where(irlbl > mean_ir)[0]
    if len(min_label_indices) == 0:
        print("No minority labels found.")
        return data_list, labels

    # 构建少数类样本集
    min_sets = []
    for label_idx in min_label_indices:
        # 包含该标签的样本索引
        sample_indices = np.where(labels_np[:, label_idx] == 1)[0]
        min_sets.append(sample_indices)
    new_data_list = data_list.copy()
    new_labels = labels.clone()

    # 克隆样本
    while samples_to_clone > 0:
        for sample_indices in min_sets:
            if len(sample_indices) == 0:
                continue
            # 随机选择一个样本
            idx = np.random.choice(sample_indices)
            # 克隆分子图和标签
            new_data_list.append(deepcopy(new_data_list[idx]))
            new_labels = torch.cat([new_labels, new_labels[idx].unsqueeze(0)], dim=0)
            # 更新 IRLbl
            labels_np = new_labels.numpy()
            irlbl = calculate_irlbl(labels_np)
            # 检查是否仍为少数类
            min_label_indices = np.where(irlbl > calculate_mean_ir(labels_np))[0]
            min_sets = [np.where(labels_np[:, idx] == 1)[0] for idx in min_label_indices]
            samples_to_clone -= 1
            if samples_to_clone <= 0:
                break

    return new_data_list, new_labels
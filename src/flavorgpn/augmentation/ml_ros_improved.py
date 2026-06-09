import numpy as np
import torch
from torch_geometric.data import Data
from src.flavorgpn.augmentation.mci_graph import two_k_connectivity_augmentation
from src.flavorgpn.augmentation.dropedge import dropedge_augmentation
from src.flavorgpn.augmentation.nodedrop import nodedrop_augmentation
from src.flavorgpn.augmentation.attributemask import attributemask_augmentation

def calculate_irlbl(labels):
    """计算每个标签的 IRLbl"""
    label_counts = np.sum(labels, axis=0)
    max_count = np.max(label_counts)
    return max_count / label_counts

def calculate_mean_ir(labels):
    """计算 MeanIR"""
    return np.mean(calculate_irlbl(labels))

def compute_graph_similarity(data1, data2):
    """计算两个图的相似度（基于节点特征的余弦相似度）"""
    try:
        # 使用节点特征的平均值作为图表示
        feat1 = data1.x.float().mean(dim=0)
        feat2 = data2.x.float().mean(dim=0)
        cos_sim = torch.nn.functional.cosine_similarity(feat1.unsqueeze(0), feat2.unsqueeze(0)).item()
        return max(0, min(1, cos_sim))  # 限制在 [0, 1]
    except Exception as e:
        print(f"Error in similarity calculation: {e}")
        return 0.0

def ml_ros(data_list, labels, percentage, k=1.0, similarity_threshold=0.6, max_retries=3):
    """
    多标签随机过采样 (ML-ROS)，基于分子图结构

    参数:
        data_list: 分子图列表 (list of torch_geometric.data.Data)
        labels: torch.Tensor, 标签矩阵 [n_samples, n_labels]
        percentage: float, 过采样比例 (例如 0.1 表示 10%)
        k: float, 动态阈值调整参数
        similarity_threshold: float, 相似度阈值 (0-1)，低于此值丢弃增强样本
        max_retries: int, 生成失败时最大重试次数

    返回:
        new_data_list: 过采样后的分子图列表
        new_labels: 过采样后的标签矩阵
    """
    # 转换为 numpy 便于索引操作
    labels_np = labels.numpy()
    n_samples = len(data_list)
    samples_to_clone = int(n_samples * percentage)

    # 计算 IRLbl
    irlbl = calculate_irlbl(labels_np)
    print(f"IRLbl: {irlbl}")
    # 计算动态阈值：MeanIR + k * 标准差
    mean_ir = np.mean(irlbl)
    std_ir = np.std(irlbl)
    print(f"MeanIR: {mean_ir:.4f}, StdIR: {std_ir:.4f}")
    threshold = mean_ir + k * std_ir
    print(f"Threshold: {threshold:.4f}")

    # 找到少数类标签 (IRLbl > 动态阈值)
    min_label_indices = np.where(irlbl > threshold)[0]
    # min_label_indices = np.array([0, 1, 3])
    if len(min_label_indices) == 0:
        print("No minority labels found.")
        return data_list, labels
    print(f"Minority label indices: {min_label_indices}")

    # 构建少数类样本集
    min_sets = []
    for label_idx in min_label_indices:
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
            original_data = new_data_list[idx]

            # 尝试生成增强图，并检查相似性
            success = False
            for retry in range(max_retries):
                try:
                    # 使用 two_k_connectivity_augmentation 进行图增强
                    #augmented_data = two_k_connectivity_augmentation(original_data, alpha=0.15)
                    augmented_data = dropedge_augmentation(original_data, drop_ratio=0.2, time_limit=60.0, max_attempts=5)
                    #augmented_data = nodedrop_augmentation(original_data, drop_ratio=0.2, time_limit=60.0, max_attempts=5)
                    # augmented_data = attributemask_augmentation(original_data, mask_ratio=0.2, time_limit=60.0,
                    #                                             max_attempts=5)
                    if augmented_data is original_data:  # 未发生有效增强
                        print("No valid augmentation performed")
                        # continue

                    # 计算相似性
                    similarity = compute_graph_similarity(original_data, augmented_data)
                    print(f"Generated graph, Similarity: {similarity:.4f}")

                    if similarity >= similarity_threshold:
                        # 相似度合格，追加
                        new_data_list.append(augmented_data)
                        new_labels = torch.cat([new_labels, new_labels[idx].unsqueeze(0)], dim=0)
                        success = True
                        break
                except Exception as e:
                    print(f"Error in graph augmentation: {e}")
                    continue

            if success:
                # 更新 IRLbl 和少数类集
                labels_np = new_labels.numpy()
                irlbl = calculate_irlbl(labels_np)
                mean_ir = np.mean(irlbl)
                std_ir = np.std(irlbl)
                threshold = mean_ir + k * std_ir
                min_label_indices = np.where(irlbl > threshold)[0]
                min_sets = [np.where(labels_np[:, idx] == 1)[0] for idx in min_label_indices]
                samples_to_clone -= 1
                if samples_to_clone <= 0:
                    break

    return new_data_list, new_labels

import torch
from torch_geometric.data import Data
import numpy as np
import time


def attributemask_augmentation(data, mask_ratio=0.2, time_limit=60.0, max_attempts=5):
    """
    随机掩码节点特征的分子图增强

    参数:
        data: torch_geometric.data.Data, 输入的分子图
        mask_ratio: float, 节点特征掩码比例 (0-1)
        time_limit: float, 单分子增强的最大时间（秒）
        max_attempts: int, 最大尝试次数以确保有效增强

    返回:
        augmented_data: torch_geometric.data.Data, 增强后的分子图
    """
    start_time = time.time()

    # 检查输入图有效性
    if data.x.shape[0] == 0 or data.edge_index.shape[1] == 0:
        print("Error: Invalid input graph")
        return data

    num_nodes = data.x.shape[0]
    num_mask = max(1, int(num_nodes * mask_ratio))  # 至少掩码 1 个节点

    # 支持的原子类型（基于你的 smles_to_graph 假设）
    valid_atomic_nums = [6, 7, 8, 9, 17]  # C, N, O, F, Cl

    # 尝试多次生成有效增强图
    for attempt in range(max_attempts):
        if time.time() - start_time > time_limit:
            print(f"Time limit ({time_limit}s) exceeded for graph augmentation")
            return data

        try:
            x = data.x.clone()
            mask_nodes = np.random.choice(num_nodes, size=num_mask, replace=False)

            # 掩码原子类型 (x[:, 0]) 和氢原子数 (x[:, 4])
            for node in mask_nodes:
                # 随机替换原子类型
                x[node, 0] = np.random.choice(valid_atomic_nums)  # 随机选择 C, N, O, F, Cl
                # 随机调整氢原子数 (0-4，基于常见化学规则)
                x[node, 4] = np.random.randint(0, 5)
                # 更新 total_degree (x[:, 3] = degree + num_h)
                x[node, 3] = x[node, 2] + x[node, 4]

            augmented_data = Data(
                x=x,
                edge_index=data.edge_index.clone(),
                edge_attr=data.edge_attr.clone() if data.edge_attr is not None else None
            )

            # 简单检查：确保特征变化
            if torch.allclose(data.x, augmented_data.x, atol=1e-6):
                print(f"Attempt {attempt + 1}/{max_attempts}: No feature changes")
                continue

            return augmented_data
        except Exception as e:
            print(f"Error in AttributeMask augmentation: {e}")
            continue

    print(f"No valid feature changes after {max_attempts} attempts")
    return data
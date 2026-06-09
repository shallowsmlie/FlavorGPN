import torch
from torch_geometric.data import Data
from torch_geometric.utils import dropout_edge, to_networkx
import networkx as nx
import numpy as np
import time


def dropedge_augmentation(data, drop_ratio=0.2, time_limit=60.0, max_attempts=5):
    """
    随机删除边的分子图增强，确保生成连通图

    参数:
        data: torch_geometric.data.Data, 输入的分子图
        drop_ratio: float, 边删除比例 (0-1)，动态调整
        time_limit: float, 单分子增强的最大时间（秒）
        max_attempts: int, 最大尝试次数以确保连通性

    返回:
        augmented_data: torch_geometric.data.Data, 增强后的分子图
    """
    start_time = time.time()

    # 检查输入图有效性
    if data.edge_index.shape[1] == 0 or data.x.shape[0] == 0:
        print("Error: Invalid input graph")
        return data

    # 动态调整 drop_ratio
    num_edges = data.edge_index.shape[1] // 2  # 无向图，边数除以 2
    adjusted_drop_ratio = min(drop_ratio, 0.5 / max(1, num_edges))  # 避免删边过多

    # 尝试多次生成连通图
    for attempt in range(max_attempts):
        if time.time() - start_time > time_limit:
            print(f"Time limit ({time_limit}s) exceeded for graph augmentation")
            return data

        try:
            # 随机删除边
            edge_index, edge_mask = dropout_edge(
                edge_index=data.edge_index,
                p=adjusted_drop_ratio,
                force_undirected=True
            )
            edge_attr = data.edge_attr[edge_mask] if data.edge_attr is not None else None
            augmented_data = Data(x=data.x.clone(), edge_index=edge_index, edge_attr=edge_attr)

            # 检查连通性
            G = to_networkx(augmented_data, to_undirected=True)
            if nx.is_connected(G):
                return augmented_data
            else:
                print(f"Attempt {attempt + 1}/{max_attempts}: Generated graph is not connected")
                adjusted_drop_ratio *= 0.8  # 降低删除比例重试
                continue
        except Exception as e:
            print(f"Error in DropEdge augmentation: {e}")
            return data

    print(f"No valid connected graph after {max_attempts} attempts")
    return data
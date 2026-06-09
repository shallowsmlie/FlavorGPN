import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx, subgraph
import networkx as nx
import numpy as np
import time


def nodedrop_augmentation(data, drop_ratio=0.2, time_limit=60.0, max_attempts=5):
    """
    随机删除节点的分子图增强，生成连通子图

    参数:
        data: torch_geometric.data.Data, 输入的分子图
        drop_ratio: float, 节点删除比例 (0-1)
        time_limit: float, 单分子增强的最大时间（秒）
        max_attempts: int, 最大尝试次数以确保连通性

    返回:
        augmented_data: torch_geometric.data.Data, 增强后的分子图
    """
    start_time = time.time()

    # 检查输入图有效性
    if data.x.shape[0] == 0 or data.edge_index.shape[1] == 0:
        print("Error: Invalid input graph")
        return data

    num_nodes = data.x.shape[0]
    num_drop = max(1, int(num_nodes * drop_ratio))
    num_keep = max(1, num_nodes - num_drop)  # 至少保留 1 个节点

    # 转换为 NetworkX 图
    G = to_networkx(data, to_undirected=True)

    # 尝试多次生成连通子图
    for attempt in range(max_attempts):
        if time.time() - start_time > time_limit:
            print(f"Time limit ({time_limit}s) exceeded for graph augmentation")
            return data

        try:
            # 随机游走采样连通子图
            start_node = np.random.choice(list(G.nodes))
            sampled_nodes = [start_node]
            visited = {start_node}

            while len(sampled_nodes) < num_keep and len(visited) < num_nodes:
                current = sampled_nodes[-1]
                neighbors = [n for n in G.neighbors(current) if n not in visited]
                if not neighbors:
                    break
                next_node = np.random.choice(neighbors)
                sampled_nodes.append(next_node)
                visited.add(next_node)

            if len(sampled_nodes) < 2:  # 至少需要 2 个节点
                print(f"Attempt {attempt + 1}/{max_attempts}: Too few nodes sampled")
                continue

            keep_nodes = torch.tensor(sampled_nodes, dtype=torch.long)
            edge_index, edge_attr = subgraph(
                keep_nodes, data.edge_index, data.edge_attr, relabel_nodes=True
            )[0:2]
            x = data.x[keep_nodes].clone()
            augmented_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

            # 检查连通性
            G_sub = to_networkx(augmented_data, to_undirected=True)
            if nx.is_connected(G_sub):
                return augmented_data
            else:
                print(f"Attempt {attempt + 1}/{max_attempts}: Generated graph is not connected")
                continue
        except Exception as e:
            print(f"Error in NodeDrop augmentation: {e}")
            continue

    print(f"No valid connected graph after {max_attempts} attempts")
    return data
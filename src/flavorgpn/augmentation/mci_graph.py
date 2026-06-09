import torch
from torch_geometric.data import Data
from copy import deepcopy
import random
import networkx as nx
import numpy as np
import time


def calculate_valence_degree(atomic_num, degree, num_h):
    """计算原子的价态，基于原子序数、连接度和氢原子数"""
    if atomic_num <= 10:
        delta_v = degree - num_h
    else:
        delta_v = (degree - num_h) / (atomic_num - degree) if (atomic_num - degree) != 0 else 0
    return delta_v


def graph_to_nx(data):
    """将 PyTorch Geometric 的 Data 对象转换为 NetworkX 图"""
    G = nx.Graph()
    # 添加节点
    for i in range(data.x.shape[0]):
        atomic_num = data.x[i, 0].item()
        num_h = data.x[i, 4].item()
        degree = data.x[i, 2].item()
        element = {6: 'C', 7: 'N', 8: 'O', 9: 'F', 17: 'Cl'}.get(atomic_num, 'C')
        delta_v = calculate_valence_degree(atomic_num, degree, num_h)
        is_in_ring = data.x[i, 7].item()
        G.add_node(i, element=element, atomic_num=atomic_num, num_h=num_h, delta_v=delta_v, is_in_ring=is_in_ring)

    # 添加边
    for i in range(data.edge_index.shape[1]):
        u, v = data.edge_index[0, i].item(), data.edge_index[1, i].item()
        weight = data.edge_attr[i, 0].item()
        G.add_edge(u, v, weight=weight)

    return G


def nx_to_graph(G, original_data):
    """将 NetworkX 图转换回 PyTorch Geometric 的 Data 对象"""
    x = original_data.x.clone()
    edge_index = []
    edge_attr = []

    for node in G.nodes:
        x[node, 4] = G.nodes[node]['num_h']
        degree = sum(G.edges[node, u]['weight'] for u in G.neighbors(node))
        x[node, 2] = degree
        x[node, 3] = degree + x[node, 4].item()

    bond_type_map = {1: 1, 2: 2, 3: 3, 4: 4}
    for u, v in G.edges:
        weight = G.edges[u, v]['weight']
        edge_index.append([u, v])
        edge_index.append([v, u])
        edge_attr.append([bond_type_map.get(weight, 1), 0, 0])
        edge_attr.append([bond_type_map.get(weight, 1), 0, 0])

    if not edge_index:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def check_mask_condition(G, v_i, v_j, v_k, v_l, omega_1, omega_2):
    """检查边交换的条件：键类型差异和氢原子约束"""
    if abs(omega_1 - omega_2) > 0.5:
        return False, "Edge weight difference too large"
    h_j = G.nodes[v_j]['num_h']
    h_l = G.nodes[v_l]['num_h']
    if h_j < omega_2 - 1 or h_l < omega_1 - 1:
        return False, "Insufficient hydrogen atoms"
    return True, "Valid"


def perform_edge_swap(G, v_i, v_j, v_k, v_l, omega_1, omega_2):
    """执行边交换并更新氢原子数"""
    G_new = deepcopy(G)
    if G_new.has_edge(v_i, v_j):
        G_new.remove_edge(v_i, v_j)
    if G_new.has_edge(v_k, v_l):
        G_new.remove_edge(v_k, v_l)
    G_new.add_edge(v_i, v_l, weight=omega_1)
    G_new.add_edge(v_k, v_j, weight=omega_2)
    for v in [v_j, v_l]:
        degree = sum(G_new.edges[v, u]['weight'] for u in G_new.neighbors(v))
        max_valence = {'C': 4, 'N': 3, 'O': 2}.get(G_new.nodes[v]['element'], 4)
        new_h = max(0, max_valence - int(degree))
        if degree + new_h > max_valence:
            return None
        G_new.nodes[v]['num_h'] = new_h
    return G_new


def check_graph_validity(G):
    """检查图的化学有效性：价态和连通性"""
    for node in G.nodes:
        degree = sum(G.edges[node, u]['weight'] for u in G.neighbors(node))
        num_h = G.nodes[node]['num_h']
        max_valence = {'C': 4, 'N': 3, 'O': 2}.get(G.nodes[node]['element'], 4)
        if degree + num_h > max_valence:
            return False, f"Invalid valence for {G.nodes[node]['element']} at node {node}"
    return True, "Valid"


def two_k_connectivity_augmentation(data, alpha=0.15, time_limit=60.0):
    """
    基于分子连通性指数的图数据增强

    参数:
        data: torch_geometric.data.Data, 输入的分子图
        alpha: float, 边交换比例
        time_limit: float, 单分子增强的最大时间（秒，默认 60 秒）

    返回:
        augmented_data: torch_geometric.data.Data, 增强后的分子图
    """
    start_time = time.time()
    G = graph_to_nx(data)
    if G is None or G.number_of_nodes() == 0:
        print("Error: Invalid input graph")
        return data

    num_edges = G.number_of_edges()
    target_swaps = max(1, int(alpha * num_edges))
    swap = 0
    max_tries = min(100, num_edges * 10)
    tries = 0

    non_ring_edges = [(u, v) for u, v in G.edges if not (G.nodes[u]['is_in_ring'] or G.nodes[v]['is_in_ring'])]

    while swap < target_swaps and tries < max_tries:
        if time.time() - start_time > time_limit:
            print(f"Time limit ({time_limit}s) exceeded for graph augmentation")
            return data
        tries += 1
        nodes = list(G.nodes)
        random.shuffle(nodes)

        for v_j in nodes:
            delta_v_j = G.nodes[v_j]['delta_v']
            edges_j = []
            for v_i in G.neighbors(v_j):
                weight = G.edges[v_i, v_j]['weight']
                if (v_i, v_j) in non_ring_edges or (v_j, v_i) in non_ring_edges:
                    edges_j.insert(0, (v_i, weight))
                else:
                    edges_j.append((v_i, weight))
            if not edges_j:
                continue

            for v_l in nodes:
                if v_l == v_j:
                    continue
                delta_v_l = G.nodes[v_l]['delta_v']
                if abs(delta_v_j - delta_v_l) > 1e-6:
                    continue

                edges_l = []
                for v_k in G.neighbors(v_l):
                    weight = G.edges[v_k, v_l]['weight']
                    if (v_k, v_l) in non_ring_edges or (v_l, v_k) in non_ring_edges:
                        edges_l.insert(0, (v_k, weight))
                    else:
                        edges_l.append((v_k, weight))
                if not edges_l:
                    continue

                random.shuffle(edges_j)
                random.shuffle(edges_l)

                for edge_j in edges_j:
                    for edge_l in edges_l:
                        v_i, omega_1 = edge_j
                        v_k, omega_2 = edge_l
                        if v_i == v_l or v_k == v_j or G.has_edge(v_i, v_l) or G.has_edge(v_k, v_j):
                            continue

                        valid, reason = check_mask_condition(G, v_i, v_j, v_k, v_l, omega_1, omega_2)
                        if not valid:
                            continue

                        G_new = perform_edge_swap(G, v_i, v_j, v_k, v_l, omega_1, omega_2)
                        if G_new is None:
                            continue

                        valid, reason = check_graph_validity(G_new)
                        if not valid:
                            continue

                        G = G_new
                        swap += 1
                        print(f"Swap successful: {swap}/{target_swaps}")
                        break
                    else:
                        continue
                    break
                else:
                    continue
                break
            else:
                continue
            break

        if tries % 10 == 0 and swap == 0:
            print(f"No valid swaps after {tries} tries")
            return data

    if swap == 0:
        print("No swaps performed")
        return data

    augmented_data = nx_to_graph(G, data)
    return augmented_data
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
import gensim.downloader as api
import seaborn as sns
import matplotlib.pyplot as plt
# 读取数据
data = pd.read_excel('Data/LabelDataBase.xlsx')
flavor_columns = ['Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']
labels = data[flavor_columns].values  # 提取七种风味标签
num_classes = labels.shape[1]  # 标签数量（应为7）


# 初始化共现次数矩阵（7x7）
cooccurrence_matrix = np.zeros((num_classes, num_classes))

# 计算共现次数
for i in range(num_classes):
    for j in range(num_classes):
        # 计算标签 i 和 j 同时为 1 的样本数
        cooccurrence_count = np.sum((labels[:, i] == 1) & (labels[:, j] == 1))
        cooccurrence_matrix[i, j] = cooccurrence_count


# 计算每个标签的出现次数 N_i
label_counts = np.sum(labels == 1, axis=0)  # 形状为 (7,)

# 计算条件概率矩阵 P
conditional_prob_matrix = np.zeros((num_classes, num_classes))
for i in range(num_classes):
    if label_counts[i] > 0:  # 避免除以零
        conditional_prob_matrix[i, :] = cooccurrence_matrix[i, :] / label_counts[i]

# 二值化相关性矩阵 tau的值在0.1，0.2，0.3中选一下
tau = 0.1  # 阈值，参考论文
binary_matrix = (conditional_prob_matrix >= tau).astype(int)

p = 0.2  # 加权参数，参考论文
reweighted_matrix = np.zeros((num_classes, num_classes))
for i in range(num_classes):
    neighbor_sum = np.sum(binary_matrix[i, :])
    for j in range(num_classes):
        if i == j:
            reweighted_matrix[i, j] = 1 - p
        elif neighbor_sum > 0:  # 避免除以零
            reweighted_matrix[i, j] = p * binary_matrix[i, j] / neighbor_sum


num_classes = len(flavor_columns)

# 步骤 1：加载 GloVe 词嵌入
# 使用 gensim 加载预训练 GloVe 模型（300 维）
glove = api.load('glove-wiki-gigaword-300')

# 为每个标签生成词嵌入
def get_label_embedding(label, glove_model, embedding_dim=300):
    # 处理多词标签（例如，"Off_flavor" -> ["Off", "flavor"]）
    words = label.replace('_', ' ').split()
    embeddings = []
    for word in words:
        try:
            emb = glove_model[word.lower()]
            embeddings.append(emb)
        except KeyError:
            # 如果词不在词汇表中，使用零向量
            embeddings.append(np.zeros(embedding_dim))
    # 取平均嵌入
    return np.mean(embeddings, axis=0) if embeddings else np.zeros(embedding_dim)
# 节点特征矩阵 Z (7 x 300)
node_features = np.array([get_label_embedding(label, glove) for label in flavor_columns])
node_features = torch.tensor(node_features, dtype=torch.float)  # 转换为 PyTorch 张量
print(node_features)

# 步骤 2：从 A' 构造边索引和边权重
edge_index = []
edge_weight = []
for i in range(num_classes):
    for j in range(num_classes):
        if reweighted_matrix[i, j] > 0 and i != j:  # 忽略自环
            edge_index.append([i, j])
            edge_weight.append(reweighted_matrix[i, j])

# 转换为 PyTorch 张量
edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()  # 形状 [2, E]
edge_weight = torch.tensor(edge_weight, dtype=torch.float)  # 形状 [E]

# 步骤 3：创建 PyTorch Geometric 的图数据对象
graph_data = Data(
    x=node_features,         # 节点特征矩阵 [7, 300]
    edge_index=edge_index,   # 边索引 [2, E]
    edge_weight=edge_weight  # 边权重 [E]
)

# 步骤 4：验证图数据
print("Graph Data:")
print(f"Number of nodes: {graph_data.num_nodes}")
print(f"Number of edges: {graph_data.num_edges}")
print(f"Node features shape: {graph_data.x.shape}")
print(f"Edge index shape: {graph_data.edge_index.shape}")
print(f"Edge weight shape: {graph_data.edge_weight.shape}")

# 可选：可视化图结构
import networkx as nx

G = nx.DiGraph()
G.add_nodes_from(flavor_columns)
for i, (src, dst) in enumerate(edge_index.t().numpy()):
    G.add_edge(flavor_columns[src], flavor_columns[dst], weight=edge_weight[i].item())

plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G)
nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=500, font_size=10, arrows=True)
edge_labels = nx.get_edge_attributes(G, 'weight')
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
plt.title('Label Correlation Graph', fontsize=14)
plt.savefig('label_correlation_graph.png')
plt.close()
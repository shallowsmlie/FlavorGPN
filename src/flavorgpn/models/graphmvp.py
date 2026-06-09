
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import add_self_loops
from torch_geometric.nn import dense_diff_pool
from torch_geometric.utils import to_dense_adj, to_dense_batch


class AtomEncoder(nn.Module):
    def __init__(self, emb_dim, atom_feature_dims=None):
        super().__init__()
        self.atom_feature_dims = atom_feature_dims or [119, 4, 12, 12, 10, 6, 6, 2, 2]
        self.atom_embedding_list = nn.ModuleList([
            nn.Embedding(dim, emb_dim) for dim in self.atom_feature_dims
        ])
        for emb in self.atom_embedding_list:
            nn.init.xavier_uniform_(emb.weight.data)

    def forward(self, x):
        if x.dtype not in (torch.int, torch.long):
            raise ValueError("Input x must be an integer tensor")
        return sum(emb(x[:, i].long()) for i, emb in enumerate(self.atom_embedding_list))

class BondEncoder(nn.Module):
    def __init__(self, emb_dim, bond_feature_dims=None):
        super().__init__()
        self.bond_feature_dims = bond_feature_dims or [5, 6, 2]
        self.bond_embedding_list = nn.ModuleList([
            nn.Embedding(dim, emb_dim) for dim in self.bond_feature_dims
        ])
        for emb in self.bond_embedding_list:
            nn.init.xavier_uniform_(emb.weight.data)

    def forward(self, edge_attr):
        if edge_attr.dtype not in (torch.int, torch.long):
            raise ValueError("Input edge_attr must be an integer tensor")
        return sum(emb(edge_attr[:, i].long()) for i, emb in enumerate(self.bond_embedding_list))

class GINConv(MessagePassing):
    def __init__(self, emb_dim, aggr="add"):
        super().__init__(aggr=aggr)
        self.eps = nn.Parameter(torch.Tensor([0.0]))
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.BatchNorm1d(2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim)
        )
        self.bond_encoder = BondEncoder(emb_dim)

    def forward(self, x, edge_index, edge_attr):
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        self_loop_attr = torch.zeros(x.size(0), 3, device=edge_attr.device, dtype=edge_attr.dtype)
        self_loop_attr[:, 0] = 4
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)
        edge_embeddings = self.bond_encoder(edge_attr)
        out = self.propagate(edge_index, x=x, edge_attr=edge_embeddings)
        return self.mlp((1 + self.eps) * x + out)

    def message(self, x_j, edge_attr):
        return F.relu(x_j + edge_attr)

class GNN(nn.Module):
    def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0., gnn_type="gin"):
        if num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")
        super().__init__()
        self.drop_ratio = drop_ratio
        self.num_layer = num_layer
        self.JK = JK
        self.atom_encoder = AtomEncoder(emb_dim)
        self.gnns = nn.ModuleList([GINConv(emb_dim, aggr="add") for _ in range(num_layer)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(emb_dim) for _ in range(num_layer)])

    def forward(self, *argv):
        if len(argv) == 3:
            x, edge_index, edge_attr = argv
        elif len(argv) == 1:
            data = argv[0]
            x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        else:
            raise ValueError("Unmatched number of arguments.")

        x = self.atom_encoder(x)
        h_list = [x]
        for layer in range(self.num_layer):
            h = self.gnns[layer](h_list[layer], edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            h = F.dropout(h if layer == self.num_layer - 1 else F.relu(h),
                         self.drop_ratio, training=self.training)
            h_list.append(h)

        if self.JK == "last":
            return h_list[-1]
        elif self.JK == "concat":
            return torch.cat(h_list, dim=1)
        elif self.JK == "max":
            return torch.max(torch.stack(h_list), dim=0)[0]
        elif self.JK == "sum":
            return torch.sum(torch.stack(h_list), dim=0)
        else:
            raise ValueError(f"Unsupported JK mode: {self.JK}")


class GNNGraphPred(nn.Module):
    def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0.1, graph_pooling="mean", gnn_type="gin"):
        super().__init__()
        if num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        self.gnn = GNN(num_layer, emb_dim, JK, drop_ratio, gnn_type)
        self.graph_pooling = graph_pooling

        # MSP 辅助预测头
        self.atom_fc = nn.Linear(emb_dim, 119)  # 原子级预测 (119 种原子类型)
        self.atom_count_fc = nn.Linear(emb_dim, 1)  # 原子数预测
        self.bond_count_fc = nn.Linear(emb_dim, 1)  # 键数预测
        self.graph_fc = nn.Linear(emb_dim, 3)  # 图级预测 (logP, qed, SAS)

    def forward(self, *argv):
        if len(argv) == 4:
            x, edge_index, edge_attr, batch = argv
        elif len(argv) == 1:
            data = argv[0]
            x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        else:
            raise ValueError("Unmatched number of arguments.")

        node_representation = self.gnn(x, edge_index, edge_attr)
        graph_representation = self.pool(node_representation, batch)
        return graph_representation  # 只返回图表示

    def msp_forward(self, x, edge_index, edge_attr, batch):
        """MSP 专用forward，返回预测输出"""
        node_representation = self.gnn(x, edge_index, edge_attr)
        graph_representation = self.pool(node_representation, batch)
        atom_preds = self.atom_fc(node_representation)  # Removed softmax, use raw logits for CE
        atom_count_pred = self.atom_count_fc(graph_representation)
        bond_count_pred = self.bond_count_fc(graph_representation)
        graph_preds = self.graph_fc(graph_representation)
        return graph_preds, atom_preds, atom_count_pred, bond_count_pred

    def pool(self, node_representation, batch):
        if self.graph_pooling == "sum":
            return global_add_pool(node_representation, batch)
        elif self.graph_pooling == "mean":
            return global_mean_pool(node_representation, batch)
        elif self.graph_pooling == "max":
            return global_max_pool(node_representation, batch)
        else:
            raise ValueError(f"Unsupported graph pooling type: {self.graph_pooling}")

    def from_pretrained(self, model_file):
        print(f"Loading from {model_file} ...")
        state_dict = torch.load(model_file, map_location="cpu")
        model_dict = self.gnn.state_dict()
        state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
        model_dict.update(state_dict)
        self.gnn.load_state_dict(model_dict)
        return self

class GNNGraphPred(nn.Module):
    def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0., graph_pooling="mean", gnn_type="gin"):
        super().__init__()
        if num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        self.gnn = GNN(num_layer, emb_dim, JK, drop_ratio, gnn_type)
        self.graph_pooling = graph_pooling

        # MSP 辅助预测头
        self.atom_fc = nn.Linear(emb_dim, 119)  # 原子级预测 (119 种原子类型)
        self.atom_count_fc = nn.Linear(emb_dim, 1)  # 原子数预测
        self.bond_count_fc = nn.Linear(emb_dim, 1)  # 键数预测
        self.graph_fc = nn.Linear(emb_dim, 7)  # 图级预测 (7 个二值风味标签)

    def forward(self, *argv):
        if len(argv) == 4:
            x, edge_index, edge_attr, batch = argv
        elif len(argv) == 1:
            data = argv[0]
            x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        else:
            raise ValueError("Unmatched number of arguments.")

        node_representation = self.gnn(x, edge_index, edge_attr)
        graph_representation = self.pool(node_representation, batch)
        return graph_representation  # 只返回图表示

    def msp_forward(self, x, edge_index, edge_attr, batch):
        """MSP 专用forward，返回预测输出"""
        node_representation = self.gnn(x, edge_index, edge_attr)
        graph_representation = self.pool(node_representation, batch)
        atom_preds = self.atom_fc(node_representation)  # Removed softmax, use raw logits for CE
        atom_count_pred = self.atom_count_fc(graph_representation)
        bond_count_pred = self.bond_count_fc(graph_representation)
        graph_preds = self.graph_fc(graph_representation)
        return graph_preds, atom_preds, atom_count_pred, bond_count_pred

    def pool(self, node_representation, batch):
        if self.graph_pooling == "sum":
            return global_add_pool(node_representation, batch)
        elif self.graph_pooling == "mean":
            return global_mean_pool(node_representation, batch)
        elif self.graph_pooling == "max":
            return global_max_pool(node_representation, batch)
        else:
            raise ValueError(f"Unsupported graph pooling type: {self.graph_pooling}")

    def from_pretrained(self, model_file):
        print(f"Loading from {model_file} ...")
        state_dict = torch.load(model_file, map_location="cpu")
        model_dict = self.gnn.state_dict()
        state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
        model_dict.update(state_dict)
        self.gnn.load_state_dict(model_dict)
        return self

from torch_geometric.nn import GATConv

class GNNPool1Attn(nn.Module):
    def __init__(self, emb_dim, k1):
        super().__init__()
        self.atom_encoder = AtomEncoder(emb_dim)       # 原子嵌入
        self.attn1 = GATConv(emb_dim, 128, heads=2, concat=False)  # 注意力卷积
        self.lin_out = nn.Linear(128, k1)              # 输出每个原子对簇的打分

    def forward(self, x, edge_index, edge_attr):
        # Step1: 原子特征嵌入
        x = self.atom_encoder(x)                       # [N_atoms, emb_dim]
        # Step2: 注意力卷积（忽略 edge_attr，因为 GATConv 不用额外边特征）
        x = F.elu(self.attn1(x, edge_index))
        # Step3: 输出簇分配 logits
        return self.lin_out(x)                         # [N_atoms, num_clusters1]



class GNNPool2Attn(nn.Module):
    def __init__(self, in_dim, k2):
        super().__init__()
        self.attn1 = GATConv(in_dim, 128, heads=2, concat=False)
        self.lin_out = nn.Linear(128, k2)

    def forward(self, x, edge_index):
        # x: 节点特征 (N1, in_dim)
        # edge_index: 簇图的边连接
        x = F.elu(self.attn1(x, edge_index))
        return self.lin_out(x)


class GNNGraphPredWithDiffPool(nn.Module):
    def __init__(self, num_layer, emb_dim,
                 num_clusters1, num_clusters2,
                 JK="last", drop_ratio=0., gnn_type="gin"):
        super().__init__()

        # 第一阶段
        self.gnn_embed1 = GNN(num_layer, emb_dim, JK, drop_ratio, gnn_type)
        self.gnn_pool1 = GNNPool1Attn(emb_dim, num_clusters1)

        # 第二阶段 - 注意力池化
        self.gnn_pool2 = GNNPool2Attn(emb_dim, num_clusters2)

        self.emb_dim = emb_dim
        self.num_clusters1 = num_clusters1
        self.num_clusters2 = num_clusters2

    def forward(self, data):
        # ===== 第一阶段 =====
        z1 = self.gnn_embed1(data.x, data.edge_index, data.edge_attr)  # [N, d]
        s1 = F.softmax(self.gnn_pool1(data.x, data.edge_index, data.edge_attr), dim=-1)  # [N, k1]

        z1_dense, mask1 = to_dense_batch(z1, data.batch)
        s1_dense, _     = to_dense_batch(s1, data.batch)
        adj1 = to_dense_adj(data.edge_index, batch=data.batch)

        x_pooled1, adj_pooled1, link_loss1, ent_loss1 = dense_diff_pool(
            z1_dense, adj1, s1_dense, mask1
        )

        # ===== 第二阶段（注意力池化） =====
        from torch_geometric.utils import dense_to_sparse
        B, N1, _ = adj_pooled1.size()
        x2_list, edge_index2_list, batch2_list = [], [], []
        for b in range(B):
            edge_index_b, _ = dense_to_sparse(adj_pooled1[b])
            edge_index_b = edge_index_b + b * N1
            edge_index2_list.append(edge_index_b)
            x2_list.append(x_pooled1[b])
            batch2_list.extend([b] * N1)

        x2_flat     = torch.cat(x2_list, dim=0)
        edge_index2 = torch.cat(edge_index2_list, dim=1).long()
        batch2      = torch.tensor(batch2_list, device=x_pooled1.device)

        s2 = F.softmax(self.gnn_pool2(x2_flat, edge_index2), dim=-1)  # [N1, k2]
        s2_dense, _ = to_dense_batch(s2, batch2)
        z2_dense    = x_pooled1

        x_pooled2, adj_pooled2, link_loss2, ent_loss2 = dense_diff_pool(
            z2_dense, adj_pooled1, s2_dense, None
        )
        # 全局Mean Pool
        graph_emb = x_pooled2.mean(dim=1)  # [B, emb_dim]
        # 如果其他池化
        # graph_emb = x_pooled2.max(dim=1)[0]  # Max Pool
        # graph_emb = x_pooled2.sum(dim=1)     # Sum Pool
        total_link_loss = link_loss1 + link_loss2
        total_ent_loss = ent_loss1 + ent_loss2



        return graph_emb, total_link_loss, total_ent_loss

    def from_pretrained(self, model_file):
        print(f"Loading from {model_file} ...")
        state_dict = torch.load(model_file, map_location="cpu")
        self.gnn_embed1.load_state_dict(state_dict, strict=True)
        print("⚠️ 第二阶段注意力池层随机初始化")
        return self
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch_geometric.nn import MessagePassing, global_add_pool, global_mean_pool, global_max_pool
# from torch_geometric.utils import add_self_loops
# from torch_geometric.nn import dense_diff_pool
# from torch_geometric.utils import to_dense_adj, to_dense_batch
# import networkx as nx  # 新增：用于最短路径计算
# from torch_geometric.utils import to_networkx  # 新增：图转NetworkX
#
# class AtomEncoder(nn.Module):
#     def __init__(self, emb_dim, atom_feature_dims=None):
#         super().__init__()
#         self.atom_feature_dims = atom_feature_dims or [119, 4, 12, 12, 10, 6, 6, 2, 2]
#         self.atom_embedding_list = nn.ModuleList([
#             nn.Embedding(dim, emb_dim) for dim in self.atom_feature_dims
#         ])
#         for emb in self.atom_embedding_list:
#             nn.init.xavier_uniform_(emb.weight.data)
#
#     def forward(self, x):
#         if x.dtype not in (torch.int, torch.long):
#             raise ValueError("Input x must be an integer tensor")
#         return sum(emb(x[:, i].long()) for i, emb in enumerate(self.atom_embedding_list))
#
# class BondEncoder(nn.Module):
#     def __init__(self, emb_dim, bond_feature_dims=None):
#         super().__init__()
#         self.bond_feature_dims = bond_feature_dims or [5, 6, 2]
#         self.bond_embedding_list = nn.ModuleList([
#             nn.Embedding(dim, emb_dim) for dim in self.bond_feature_dims
#         ])
#         for emb in self.bond_embedding_list:
#             nn.init.xavier_uniform_(emb.weight.data)
#
#     def forward(self, edge_attr):
#         if edge_attr.dtype not in (torch.int, torch.long):
#             raise ValueError("Input edge_attr must be an integer tensor")
#         return sum(emb(edge_attr[:, i].long()) for i, emb in enumerate(self.bond_embedding_list))
#
# class ChainAwareGINConv(MessagePassing):  # 修改：继承并重命名，原GINConv -> ChainAwareGINConv
#     def __init__(self, emb_dim, aggr="add", path_weight=0.5):  # 新增：路径权重超参
#         super().__init__(aggr=aggr)
#         self.eps = nn.Parameter(torch.Tensor([0.0]))
#         self.mlp = nn.Sequential(
#             nn.Linear(emb_dim, 2 * emb_dim),
#             nn.BatchNorm1d(2 * emb_dim),
#             nn.ReLU(),
#             nn.Linear(2 * emb_dim, emb_dim)
#         )
#         self.bond_encoder = BondEncoder(emb_dim)
#         self.path_weight = path_weight  # 新增：路径贡献权重
#
#     def forward(self, x, edge_index, edge_attr, batch=None):  # 修改：添加batch支持（per图路径计算）
#         edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
#         self_loop_attr = torch.zeros(x.size(0), 3, device=edge_attr.device, dtype=edge_attr.dtype)
#         self_loop_attr[:, 0] = 4
#         edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)
#         edge_embeddings = self.bond_encoder(edge_attr)
#
#         # 新增：链感知 - 预计算最短路径（per图）
#         if batch is not None:
#             # 假设batch是图批次；为每个图计算路径
#             num_graphs = int(batch.max().item()) + 1
#             path_msgs = torch.zeros_like(x)  # 路径消息初始化
#             for g in range(num_graphs):
#                 mask = batch == g
#                 g_nodes = mask.sum().item()
#                 if g_nodes < 2: continue  # 跳过小图
#                 g_edge_index = edge_index[:, mask.nonzero(as_tuple=True)[0]]  # 子图边
#                 g_x = x[mask]
#                 # 转NetworkX计算路径
#                 G = to_networkx(data=None, edge_index=g_edge_index, to_undirected=True)  # 无data，用edge_index
#                 for v in range(g_nodes):
#                     paths = nx.single_source_shortest_path_length(G, v)
#                     for u, dist in paths.items():
#                         if dist > 1:  # 只加非直接邻居路径
#                             w = 1.0 / (dist + 1)  # 衰减权重
#                             path_msgs[mask][v] += w * g_x[u] * self.path_weight
#             out = self.propagate(edge_index, x=x, edge_attr=edge_embeddings) + path_msgs  # 加路径消息
#         else:
#             # 单图fallback
#             out = self.propagate(edge_index, x=x, edge_attr=edge_embeddings)
#
#         return self.mlp((1 + self.eps) * x + out)
#
#     def message(self, x_j, edge_attr):
#         # 标准消息 + 路径增强已在forward聚合
#         return F.relu(x_j + edge_attr)
#
# class GNN(nn.Module):
#     def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0., gnn_type="gin"):
#         if num_layer < 2:
#             raise ValueError("Number of GNN layers must be greater than 1.")
#         super().__init__()
#         self.drop_ratio = drop_ratio
#         self.num_layer = num_layer
#         self.JK = JK
#         self.atom_encoder = AtomEncoder(emb_dim)
#         # 修改：用ChainAwareGINConv替换GINConv
#         self.gnns = nn.ModuleList([ChainAwareGINConv(emb_dim, aggr="add") for _ in range(num_layer)])
#         self.batch_norms = nn.ModuleList([nn.BatchNorm1d(emb_dim) for _ in range(num_layer)])
#
#     def forward(self, *argv):
#         if len(argv) == 3:
#             x, edge_index, edge_attr = argv
#             batch = None  # 单图
#         elif len(argv) == 1:
#             data = argv[0]
#             x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
#             batch = data.batch if hasattr(data, 'batch') else None
#         else:
#             raise ValueError("Unmatched number of arguments.")
#
#         x = self.atom_encoder(x)
#         h_list = [x]
#         for layer in range(self.num_layer):
#             # 修改：传递batch到Conv
#             h = self.gnns[layer](h_list[layer], edge_index, edge_attr, batch)
#             h = self.batch_norms[layer](h)
#             h = F.dropout(h if layer == self.num_layer - 1 else F.relu(h),
#                          self.drop_ratio, training=self.training)
#             h_list.append(h)
#
#         if self.JK == "last":
#             return h_list[-1]
#         elif self.JK == "concat":
#             return torch.cat(h_list, dim=1)
#         elif self.JK == "max":
#             return torch.max(torch.stack(h_list), dim=0)[0]
#         elif self.JK == "sum":
#             return torch.sum(torch.stack(h_list), dim=0)
#         else:
#             raise ValueError(f"Unsupported JK mode: {self.JK}")
#
# class GNNGraphPred(nn.Module):
#     def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0.,
#                  graph_pooling="mean", gnn_type="gin"):
#         super().__init__()
#         if num_layer < 2:
#             raise ValueError("Number of GNN layers must be greater than 1.")
#
#         self.gnn = GNN(num_layer, emb_dim, JK, drop_ratio, gnn_type)
#         self.graph_pooling = graph_pooling
#
#         if graph_pooling == "sum":
#             self.pool = global_add_pool
#         elif graph_pooling == "mean":
#             self.pool = global_mean_pool
#         elif graph_pooling == "max":
#             self.pool = global_max_pool
#         else:
#             raise ValueError(f"Unsupported graph pooling type: {graph_pooling}")
#
#     def forward(self, *argv):
#         if len(argv) == 4:
#             x, edge_index, edge_attr, batch = argv
#         elif len(argv) == 1:
#             data = argv[0]
#             x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
#         else:
#             raise ValueError("Unmatched number of arguments.")
#
#         node_representation = self.gnn(x, edge_index, edge_attr)  # batch自动传递
#         graph_representation = self.pool(node_representation, batch)
#         return graph_representation  # 只返回图表示
#
#     def from_pretrained(self, model_file):
#         """加载预训练权重"""
#         print(f"Loading from {model_file} ...")
#         state_dict = torch.load(model_file, map_location="cpu")
#         # 修改：部分加载（忽略不兼容键，如对比损失头）
#         model_dict = self.gnn.state_dict()
#         pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict}
#         model_dict.update(pretrained_dict)
#         self.gnn.load_state_dict(model_dict)
#         print(f"Loaded {len(pretrained_dict)} keys successfully.")
#         return self


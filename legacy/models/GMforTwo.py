import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import add_self_loops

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
    def __init__(self, num_layer, emb_dim, num_tasks=1, JK="last", drop_ratio=0.,
                 graph_pooling="mean", gnn_type="gin", hidden_dim=128):
        super().__init__()
        if num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # GNN 提取图特征
        self.gnn = GNN(num_layer, emb_dim, JK, drop_ratio, gnn_type)
        self.graph_pooling = graph_pooling

        # 图池化操作
        if graph_pooling == "sum":
            self.pool = global_add_pool
        elif graph_pooling == "mean":
            self.pool = global_mean_pool
        elif graph_pooling == "max":
            self.pool = global_max_pool
        else:
            raise ValueError(f"Unsupported graph pooling type: {graph_pooling}")

        # 计算 JK 后的特征维度
        if JK == "concat":
            self.input_dim = emb_dim * (num_layer + 1)  # 拼接所有层
        else:
            self.input_dim = emb_dim  # 只用最后一层或其他聚合方式

        # 二分类头
        self.classifier = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(drop_ratio),
            nn.Linear(hidden_dim, num_tasks),  # num_tasks=1 表示二分类输出 logits
        )

    def forward(self, *argv):
        if len(argv) == 4:
            x, edge_index, edge_attr, batch = argv
        elif len(argv) == 1:
            data = argv[0]
            x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        else:
            raise ValueError("Unmatched number of arguments.")

        # 获取节点表示
        node_representation = self.gnn(x, edge_index, edge_attr)
        # 图池化得到图表示
        graph_representation = self.pool(node_representation, batch)
        # 二分类预测
        logits = self.classifier(graph_representation)
        return logits  # 返回 logits 用于二分类

    def from_pretrained(self, model_file):
        """加载预训练权重"""
        print(f"Loading from {model_file} ...")
        state_dict = torch.load(model_file, map_location="cpu")
        self.gnn.load_state_dict(state_dict)
        return self
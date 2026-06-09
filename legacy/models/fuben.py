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
    def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0.,
                 graph_pooling="mean", gnn_type="gin"):
        super().__init__()
        if num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        self.gnn = GNN(num_layer, emb_dim, JK, drop_ratio, gnn_type)
        self.graph_pooling = graph_pooling

        if graph_pooling == "sum":
            self.pool = global_add_pool
        elif graph_pooling == "mean":
            self.pool = global_mean_pool
        elif graph_pooling == "max":
            self.pool = global_max_pool
        else:
            raise ValueError(f"Unsupported graph pooling type: {graph_pooling}")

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

    def from_pretrained(self, model_file):
        """加载预训练权重"""
        print(f"Loading from {model_file} ...")
        state_dict = torch.load(model_file, map_location="cpu")  # 直接在 torch.load 中处理 map_location
        self.gnn.load_state_dict(state_dict)
        return self





#######################################SmileToGrabph########################
import torch
from rdkit import Chem
from rdkit.Chem import rdchem
from torch_geometric.data import Data


def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)

    # 提取原子特征（9 维）
    atom_features = []
    for atom in mol.GetAtoms():
        atom_type = atom.GetAtomicNum()
        chirality = atom.GetChiralTag()
        degree = atom.GetDegree()
        total_degree = atom.GetTotalDegree()
        num_hs = atom.GetTotalNumHs()
        hybridization = atom.GetHybridization()
        hybridization_map = {
            rdchem.HybridizationType.SP: 0,
            rdchem.HybridizationType.SP2: 1,
            rdchem.HybridizationType.SP3: 2,
            rdchem.HybridizationType.SP3D: 3,
            rdchem.HybridizationType.SP3D2: 4,
            rdchem.HybridizationType.UNSPECIFIED: 5
        }
        hybridization = hybridization_map.get(hybridization, 5)
        is_aromatic = 1 if atom.GetIsAromatic() else 0
        is_in_ring = 1 if atom.IsInRing() else 0
        is_aromatic_atom = 1 if atom.GetIsAromatic() else 0

        feature = [
            atom_type, chirality, degree, total_degree, num_hs,
            hybridization, is_aromatic, is_in_ring, is_aromatic_atom
        ]
        atom_features.append(feature)

    # 提取边和边特征（3 维）
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_index.append([i, j])
        edge_index.append([j, i])
        bond_type = bond.GetBondTypeAsDouble()
        bond_type = int(bond_type)
        bond_dir = bond.GetBondDir()
        bond_dir_map = {
            rdchem.BondDir.NONE: 0,
            rdchem.BondDir.BEGINDASH: 1,
            rdchem.BondDir.BEGINWEDGE: 2,
            rdchem.BondDir.ENDDOWNRIGHT: 3,
            rdchem.BondDir.ENDUPRIGHT: 4,
            rdchem.BondDir.UNKNOWN: 5
        }
        bond_dir = bond_dir_map.get(bond_dir, 0)
        is_aromatic = 1 if bond.GetIsAromatic() else 0

        feature = [bond_type, bond_dir, is_aromatic]
        edge_attr.append(feature)
        edge_attr.append(feature)

    # 转换为张量
    x = torch.tensor(atom_features, dtype=torch.long)
    if len(edge_index) > 0:  # 检查是否有边
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.long)

        # 检查特征值范围
        edge_attr[:, 0] = torch.clamp(edge_attr[:, 0], 0, 4)  # 键类型
        edge_attr[:, 1] = torch.clamp(edge_attr[:, 1], 0, 5)  # 键方向
        edge_attr[:, 2] = torch.clamp(edge_attr[:, 2], 0, 1)  # 是否为芳香键
    else:
        # 如果没有边，创建空的 edge_index 和 edge_attr
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.long)

    # 检查原子特征值范围
    x[:, 0] = torch.clamp(x[:, 0], 0, 118)  # 原子类型
    x[:, 1] = torch.clamp(x[:, 1], 0, 3)  # 手性
    x[:, 2] = torch.clamp(x[:, 2], 0, 11)  # 度数
    x[:, 3] = torch.clamp(x[:, 3], 0, 11)  # 总连接数
    x[:, 4] = torch.clamp(x[:, 4], 0, 9)  # 氢原子数
    x[:, 5] = torch.clamp(x[:, 5], 0, 5)  # 杂化类型
    x[:, 6] = torch.clamp(x[:, 6], 0, 5)  # 芳香性
    x[:, 7] = torch.clamp(x[:, 7], 0, 1)  # 是否在环中
    x[:, 8] = torch.clamp(x[:, 8], 0, 1)  # 是否为芳香原子

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)




import os
import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset
from FlavorMinerWork.SmilesToGraph import smiles_to_graph
import torch.nn as nn
from torch_geometric.loader import DataLoader  # 使用 torch_geometric 的 DataLoader
from Model.FlavorClassifier_MLP import FlavorClassifier
from Model.GraphMVP import EnhancedGNNGraphPred
from sklearn.metrics import f1_score, hamming_loss, roc_auc_score, accuracy_score, precision_score, recall_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 读取数据
FlavorDatabase_path1 = os.path.join('..', 'Data', 'processed_fart_train.csv')
data_train = pd.read_csv(FlavorDatabase_path1)

FlavorDatabase_path2 = os.path.join('..', 'Data', 'processed_fart_val.csv')
data_val = pd.read_csv(FlavorDatabase_path2)

FlavorDatabase_path3 = os.path.join('..', 'Data', 'processed_fart_test.csv')
data_test = pd.read_csv(FlavorDatabase_path3)


# 提取SMILES和标签
train_smiles = data_train['Canonicalized SMILES'].values
train_labels = data_train[['bitter', 'sour', 'sweet', 'umami']].values


val_smiles = data_val['Canonicalized SMILES'].values
val_labels = data_val[['bitter', 'sour', 'sweet', 'umami']].values

test_smiles = data_test['Canonicalized SMILES'].values
test_labels = data_test[['bitter', 'sour', 'sweet', 'umami']].values


#将smiles格式处理为图数据datalist
# 转换为图数据
train_data = []
for smiles in train_smiles:
    data = smiles_to_graph(smiles)
    if data is not None:
        train_data.append(data)

val_data = []
for smiles in val_smiles:
    data = smiles_to_graph(smiles)
    if data is not None:
        val_data.append(data)

test_data = []
for smiles in test_smiles:
    data = smiles_to_graph(smiles)
    if data is not None:
        test_data.append(data)

print(f"训练集大小: {len(train_data)}")
print(f"标签大小: {len(train_labels)}")
print(f"验证集大小: {len(val_data)}")
print(f"标签大小: {len(val_labels)}")
print(f"测试集大小: {len(test_data)}")
print(f"标签大小: {len(val_labels)}")

#创建数据集
class MoleculeDataset(Dataset):
    def __init__(self, data_list, labels):
        self.data_list = data_list
        self.labels = labels

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        # 将标签转换为 PyTorch 张量
        return self.data_list[idx], torch.tensor(self.labels[idx], dtype=torch.float)

#将数据集封装为Dataset 和 DataLoader
batch_size = 10
train_dataset = MoleculeDataset(train_data, train_labels)
val_dataset = MoleculeDataset(val_data, val_labels)
test_dataset = MoleculeDataset(test_data, test_labels)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


#定义网络GM + 分类头
# 初始化分子特征提取模型
model = EnhancedGNNGraphPred(
    num_layer=5,
    emb_dim=300,
    JK="last",
    drop_ratio=0.1,
    gnn_type="gin"
)

# 加载预训练权重
pretrained_weights_path =os.path.join('..', 'Data', '11')  #pretraining_model.pth
try:
    model = model.from_pretrained(pretrained_weights_path)
    print("模型权重加载成功！")
except Exception as e:
    print("加载权重失败，错误信息:", e)

# 设置设备

model = model.to(device)
print("模型已移动到设备:", device)


# 初始化完整模型
num_classes = 4
classifier_model = FlavorClassifier(model, num_classes=num_classes)
classifier_model = classifier_model.to(device)

#定义损失函数，优化器
# 定义 BCE Loss
criterion = nn.BCEWithLogitsLoss(reduction='mean').to(device)

# 优化器
optimizer = torch.optim.Adam([
   {'params': classifier_model.gnn.parameters(), 'lr': 0.0001},  # 预训练部分使用较小的学习率
   {'params': classifier_model.classifier.parameters(), 'lr': 0.001}  # 分类头使用较大学习率
])


# 训练和验证函数
# 训练循环
num_epochs = 50
best_val_loss = float('inf')
best_model_path = "best_flavor_classifier.pth"

for epoch in range(num_epochs):
    classifier_model.train()
    total_loss = 0
    for batch_data, batch_labels in train_loader:
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)
        optimizer.zero_grad()
        out = classifier_model(batch_data)
        loss = criterion(out, batch_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {avg_loss:.4f}")

    # 验证部分
    classifier_model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch_data, batch_labels in val_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)
            out = classifier_model(batch_data)
            val_loss += criterion(out, batch_labels).item()
    avg_val_loss = val_loss / len(val_loader)
    print(f"Val Loss: {avg_val_loss:.4f}")

    # 保存最低验证损失的模型
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(classifier_model.state_dict(), best_model_path)
        print(f"New best model saved with Val Loss: {best_val_loss:.4f}")

# 加载最佳模型进行测试
classifier_model.load_state_dict(torch.load(best_model_path))
print(f"Loaded best model from {best_model_path} with Val Loss: {best_val_loss:.4f}")

# 测试部分
classifier_model.eval()
all_preds = []
all_probs = []
all_labels = []
with torch.no_grad():
    for batch_data, batch_labels in test_loader:
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)
        out = classifier_model(batch_data)
        probs = torch.sigmoid(out).cpu().numpy()
        preds = (probs > 0.5).astype(np.int32)
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(batch_labels.cpu().numpy())

all_preds = np.vstack(all_preds)
all_probs = np.vstack(all_probs)
all_labels = np.vstack(all_labels)

# 计算指标
label_names = ['bitter', 'sour', 'sweet', 'umami']
micro_f1 = f1_score(all_labels, all_preds, average="micro")
macro_f1 = f1_score(all_labels, all_preds, average="macro")
weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
hamming = hamming_loss(all_labels, all_preds)
roc_auc_micro = roc_auc_score(all_labels, all_probs, average="micro")
roc_auc_macro = roc_auc_score(all_labels, all_probs, average="macro")
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average="micro", zero_division=0)
recall = recall_score(all_labels, all_preds, average="micro", zero_division=0)

# 每个标签的指标
per_label_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
per_label_accuracy = []
per_label_auroc = []

for i in range(num_classes):
    # 准确率
    acc = accuracy_score(all_labels[:, i], all_preds[:, i])
    per_label_accuracy.append(acc)

    # AUROC
    try:
        auroc = roc_auc_score(all_labels[:, i], all_probs[:, i])
    except ValueError:
        # 如果某个标签的样本全为正或全为负，AUROC 无法计算，设为 0
        auroc = 0.0
    per_label_auroc.append(auroc)

# 打印测试结果
print("\nTest Results:")
print("\n每个标签的评估指标：")
print(f"{'Label':<15} {'Accuracy':<10} {'F1 Score':<10} {'AUROC':<10}")
print("-" * 45)
for label, acc, f1, auroc in zip(label_names, per_label_accuracy, per_label_f1, per_label_auroc):
    print(f"{label:<15} {acc:<10.4f} {f1:<10.4f} {auroc:<10.4f}")

# 验证 macro F1 和 macro AUROC
print(f"\n验证 Macro F1: {np.mean(per_label_f1):.4f} (应接近 {macro_f1:.4f})")
print(f"验证 Macro AUROC: {np.mean(per_label_auroc):.4f} (应接近 {roc_auc_macro:.4f})")

# 打印总体指标
print(f"\n总体指标：")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"Micro F1: {micro_f1:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")
print(f"Hamming Loss: {hamming:.4f}")
print(f"ROC-AUC Micro: {roc_auc_micro:.4f}")
print(f"ROC-AUC Macro: {roc_auc_macro:.4f}")

print(f"\nBest model saved to {best_model_path}")
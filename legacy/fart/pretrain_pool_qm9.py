import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import QM9

from Model.GraphMVP import GNN, GNNGraphPredWithDiffPool
from FlavorMinerWork.SmilesToGraph import smiles_to_graph

# ===== 配置 =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
emb_dim = 300
num_clusters1 = 8
num_clusters2 = 4
batch_size = 64
num_epochs = 50

pretrained_weights_path = os.path.join('..', 'Data', 'pretraining_model.pth')
save_pool_path = "pretrained_pool_qm9.pth"

lambda_link = 1.0
lambda_ent = 0.5

# ===== Step1: 自定义 QM9 数据集加载器（带容错解析） =====
class QM9SmilesDataset(Dataset):
    def __init__(self, root):
        self.raw_dataset = QM9(root=root)
        self.smiles_list = self.raw_dataset.smiles
        self.labels = self.raw_dataset.data.y
        # 标签归一化
        self.mean = self.labels.mean(dim=0, keepdim=True)
        self.std = self.labels.std(dim=0, keepdim=True)
        self.labels = (self.labels - self.mean) / self.std

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        try:
            graph = smiles_to_graph(smiles)
        except Exception as e:
            print(f"[WARN] SMILES解析失败，跳过: {smiles} | 错误: {e}")
            return None
        if graph is None:
            print(f"[WARN] smiles_to_graph返回None，跳过: {smiles}")
            return None

        # 保证 y 是二维 [1, 19]
        graph.y = self.labels[idx].unsqueeze(0)
        return graph


# ===== Step2: 过滤非法分子 =====
print("Loading QM9 dataset and filtering invalid molecules...")
full_dataset = QM9SmilesDataset(root="dataset/QM9")

# 过滤
filtered_data = []
for i in range(len(full_dataset)):
    data = full_dataset[i]
    if data is not None:
        filtered_data.append(data)

print(f"✅ QM9数据加载完成: 原始 {len(full_dataset)} 分子, 有效 {len(filtered_data)} 分子")

# 划分训练 / 验证
train_size = int(0.9 * len(filtered_data))
train_dataset, val_dataset = torch.utils.data.random_split(filtered_data, [train_size, len(filtered_data) - train_size])

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# ===== Step3: 加载预训练 embedding 层并冻结 =====
pretrained_gnn = GNN(num_layer=5, emb_dim=emb_dim, JK="last", drop_ratio=0.0, gnn_type="gin")
print(f"Loading pretrained embedding weights from {pretrained_weights_path} ...")
state_dict = torch.load(pretrained_weights_path, map_location="cpu")
pretrained_gnn.load_state_dict(state_dict)
for p in pretrained_gnn.parameters():
    p.requires_grad = False

# ===== Step4: 初始化 DiffPool 模型 =====
pool_model = GNNGraphPredWithDiffPool(
    num_layer=5,
    emb_dim=emb_dim,
    num_clusters1=num_clusters1,
    num_clusters2=num_clusters2,
    JK="last",
    drop_ratio=0.0,
    gnn_type="gin"
)
pool_model.gnn_embed1 = pretrained_gnn.to(device)
pool_model = pool_model.to(device)

# ===== Step5: 多任务预测头 =====
pred_head = nn.Sequential(
    nn.Linear(num_clusters2 * emb_dim, 256),
    nn.ReLU(),
    nn.Linear(256, 19)  # QM9有19个性质
).to(device)

# ===== Step6: 优化器 & Loss =====
optimizer = torch.optim.Adam(
    [
        {'params': pool_model.gnn_pool1.parameters(), 'lr': 0.001},
        {'params': pool_model.gnn_pool2.parameters(), 'lr': 0.001},
        {'params': pred_head.parameters(), 'lr': 0.001}
    ]
)
criterion = nn.MSELoss()

# ===== Step7: 有监督 + 结构约束训练 =====
for epoch in range(num_epochs):
    pool_model.train()
    pred_head.train()
    total_loss = 0

    for batch_data in train_loader:
        batch_data = batch_data.to(device)
        graph_emb, link_loss, ent_loss = pool_model(batch_data)

        out = pred_head(graph_emb)  # [B, 19]
        y = batch_data.y            # [B, 19]
        task_loss = criterion(out, y)


        loss = task_loss + lambda_link * link_loss + lambda_ent * ent_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"[Epoch {epoch+1}] Train Total Loss: {avg_loss:.4f}")

# ===== Step8: 验证 =====
pool_model.eval()
pred_head.eval()
val_loss = 0
with torch.no_grad():
    for batch_data in val_loader:
        batch_data = batch_data.to(device)
        graph_emb, _, _ = pool_model(batch_data)
        out = pred_head(graph_emb)
        y = batch_data.y
        loss = criterion(out, y)
        val_loss += loss.item()
val_loss /= len(val_loader)
print(f"Validation Task MSE Loss: {val_loss:.4f}")

# ===== Step9: 保存池化层权重 =====
torch.save({
    'gnn_pool1': pool_model.gnn_pool1.state_dict(),
    'gnn_pool2': pool_model.gnn_pool2.state_dict()
}, save_pool_path)

print(f"✅ 有监督+结构约束预训练完成，Pool 层权重已保存到 {save_pool_path}")

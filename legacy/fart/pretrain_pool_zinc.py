import os
import torch
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from Model.GraphMVP import GNN, GNNGraphPredWithDiffPool
from FlavorMinerWork.SmilesToGraph import smiles_to_graph

# ====== 配置 ======
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
emb_dim = 300
num_clusters1 = 8
num_clusters2 = 4
batch_size = 32
num_epochs = 10

pretrained_weights_path = os.path.join('..', 'Data', 'pretraining_model.pth')  # 预训练 GNN 权重
save_pool_path = "pretrained_pool_zinc01_84.pth"  # 保存文件
csv_path = os.path.join('..', 'Data', 'zinc_smiles.csv')  # 你的 SMILES CSV 文件


# ====== Step1: 自定义 Dataset（返回 PyG Data 值） ======
class ZincSmilesDataset(Dataset):
    def __init__(self, csv_file):
        self.df = pd.read_csv(csv_file)
        if "smiles" not in self.df.columns:
            raise ValueError(f"CSV 文件缺少 'smiles' 列，实际列: {self.df.columns.tolist()}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        smiles = self.df.iloc[idx]["smiles"]
        data = smiles_to_graph(smiles)
        if data is None:
            raise ValueError(f"SMILES 解析失败: {smiles}")
        return data  # 返回 PyG Data 对象


# ====== Step2: 加载数据（用 PyG DataLoader） ======
train_dataset = ZincSmilesDataset(csv_path)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# ====== Step3: 加载预训练 embedding 层并冻结 ======
pretrained_gnn = GNN(num_layer=5, emb_dim=emb_dim, JK="last", drop_ratio=0.0, gnn_type="gin")
print(f"Loading pretrained embedding weights from {pretrained_weights_path} ...")
state_dict = torch.load(pretrained_weights_path, map_location="cpu")
pretrained_gnn.load_state_dict(state_dict)
for p in pretrained_gnn.parameters():
    p.requires_grad = False  # 冻结 Embedding 层

# ====== Step4: 初始化 DiffPool 模型并替换第一阶段 embedding ======
pool_model = GNNGraphPredWithDiffPool(
    num_layer=5,
    emb_dim=emb_dim,
    num_clusters1=num_clusters1,
    num_clusters2=num_clusters2,
    JK="last",
    drop_ratio=0.0,
    gnn_type="gin"
)
# 确保预训练 embedding 和整个模型都在 GPU
pool_model.gnn_embed1 = pretrained_gnn.to(device)
pool_model = pool_model.to(device)
# ====== Step5: 只训练 pool 层参数 ======
optimizer = torch.optim.Adam([
    {'params': pool_model.gnn_pool1.parameters(), 'lr': 0.001},
    {'params': pool_model.gnn_pool2.parameters(), 'lr': 0.001}
])

# ====== Step6: 无监督训练 ======
for epoch in range(num_epochs):
    pool_model.train()
    total_loss = 0

    for batch_data in train_loader:
        # 显式迁移到 device
        batch_data = batch_data.to(device)

        # 检查是否在同一设备
        model_device = next(pool_model.parameters()).device
        assert batch_data.x.device == model_device, \
            f"数据在 {batch_data.x.device}, 模型在 {model_device}"

        # 前向传播
        _, link_loss, ent_loss = pool_model(batch_data)

        # 无监督损失
        loss = 1.0 * link_loss + 0.5 * ent_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"[Epoch {epoch + 1}] Pretrain Pool Loss: {avg_loss:.4f}")

# ====== Step7: 保存预训练 Pool 层权重 ======
torch.save({
    'gnn_pool1': pool_model.gnn_pool1.state_dict(),
    'gnn_pool2': pool_model.gnn_pool2.state_dict()
}, save_pool_path)

print(f"✅ Pool 层预训练完成，权重已保存到 {save_pool_path}")

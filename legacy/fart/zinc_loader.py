import torch
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import ZINC

# 加载分开 split (root 共享, 自动下载 ~250k)
root = './data/zinc'  # 本地目录
train_dataset_raw = ZINC(root=root, split='train')
val_dataset_raw = ZINC(root=root, split='val')
test_dataset_raw = ZINC(root=root, split='test')

print(f"Train size: {len(train_dataset_raw)}, Val: {len(val_dataset_raw)}, Test: {len(test_dataset_raw)}")
sample = train_dataset_raw[0]
print(f"Sample x shape: {sample.x.shape} (dim {sample.x.shape[1]} ==9? {sample.x.shape[1]==9})")
print(f"Edge_attr: {getattr(sample, 'edge_attr', 'None').shape if hasattr(sample, 'edge_attr') else 'No'}")
print(f"y (logP): {sample.y}")

# 你的 Dataset 风格 (可选，直接 DataLoader 也行)
class ZincDataset(Dataset):
    def __init__(self, dataset_raw):
        self.dataset_raw = dataset_raw

    def __len__(self):
        return len(self.dataset_raw)

    def __getitem__(self, idx):
        return self.dataset_raw[idx]

train_dataset = ZincDataset(train_dataset_raw)
val_dataset = ZincDataset(val_dataset_raw)
test_dataset = ZincDataset(test_dataset_raw)

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 测试 batch
for batch in train_loader:
    print(f"Batch x: {batch.x.shape}, y: {batch.y.shape}, num_graphs: {batch.num_graphs}")
    break

print("PYG ZINC 加载成功！(分开 split fix)")
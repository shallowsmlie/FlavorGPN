import os
import torch
import torch.nn as nn
from zinc_loader import train_loader, val_loader, test_loader  # PYG loaders
from Model.GraphMVP import GNNGraphPred  # 你的
from Model.FlavorClassifier_MLP import FlavorClassifier  # 借用 MLP
from himol_gnn import HMGNNGNNGraphPred
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# 替换原 gnn_model
gnn_model = HMGNNGNNGraphPred(  # 用新类
    num_layer=5, emb_dim=300, JK="last", drop_ratio=0.2,
    graph_pooling="mean", gnn_type="gin"
)

# 加载预训练 (新模型有 from_pretrained, partial OK)
pretrained_weights_path = os.path.join('..', 'Data', 'pretraining_model.pth')
try:
    gnn_model = gnn_model.from_pretrained(pretrained_weights_path)
    print("GraphMVP 加载成功！(partial to HMGNN)")
except Exception as e:
    print(f"加载失败: {e}")

gnn_model = gnn_model.to(device)

# 回归头：不变，但 forward 用新 gnn (Hg 输出 [batch,300])
class ZincRegHead(nn.Module):
    def __init__(self, gnn):
        super().__init__()
        self.gnn = gnn
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(300, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, data):
        rep = self.gnn(data)  # 新: Hg
        return self.classifier(rep)

model = ZincRegHead(gnn_model).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam([
    {'params': model.gnn.parameters(), 'lr': 0.0001},
    {'params': model.classifier.parameters(), 'lr': 0.001}
])

num_epochs = 10
best_val_loss = float('inf')
best_path = "base_zinc_reg.pth"

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    num_batches = 0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out = model(batch)
        loss = criterion(out.squeeze(), batch.y.squeeze())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
        if num_batches >= 200:  # 限速
            break
    print(f"Epoch {epoch+1}, Train Loss: {total_loss / num_batches:.4f}")

    model.eval()
    val_loss = 0
    num_vb = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            out = model(batch)
            val_loss += criterion(out.squeeze(), batch.y.squeeze()).item()
            num_vb += 1
            if num_vb >= 100:
                break
    avg_val = val_loss / num_vb
    print(f"Val Loss: {avg_val:.4f}")

    if avg_val < best_val_loss:
        best_val_loss = avg_val
        torch.save(model.state_dict(), best_path)
        print(f"Best: {best_val_loss:.4f}")

# Test MAE
model.eval()
test_mae = 0
num_tb = 0
with torch.no_grad():
    for batch in test_loader:
        batch = batch.to(device)
        out = model(batch)
        test_mae += torch.abs(out.squeeze() - batch.y.squeeze()).mean().item()
        num_tb += 1
        if num_tb >= 50:
            break
print(f"Test MAE: {test_mae / num_tb:.4f}")

print("基线完成！(预期 MAE <0.5)")
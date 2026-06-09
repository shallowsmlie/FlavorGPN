import os
import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
import torch.nn as nn
from sklearn.metrics import f1_score, hamming_loss, roc_auc_score, accuracy_score, precision_score, recall_score

# 从 Model.GraphMVP 导入两个版本
from Model.GraphMVP import GNNGraphPred, GNNGraphPredWithDiffPool

# 从 FlavorClassifier 导入分类器
from Model.FlavorClassifier_MLP import FlavorClassifier_diff

from FlavorMinerWork.SmilesToGraph import smiles_to_graph

# ==================== 配置区 ====================
use_diffpool = True  # True 表示用 DiffPool
emb_dim = 300
num_clusters1 = 8  # 第一层聚成簇数
num_clusters2 = 4   # 第二层聚成簇数
num_classes = 4
batch_size = 10
num_epochs = 30
pretrained_weights_path = os.path.join('..', 'Data', 'pretraining_model.pth')
best_model_path = "best_flavor_classifier.pth"
# =================================================

# ==================== 加载数据 ====================
def load_dataset(file_path):
    data_df = pd.read_csv(file_path)
    smiles_list = data_df['Canonicalized SMILES'].values
    labels = data_df[['bitter', 'sour', 'sweet', 'umami']].values
    graph_list = []
    for smiles in smiles_list:
        data = smiles_to_graph(smiles)
        if data is not None:
            graph_list.append(data)
    return graph_list, labels

train_data, train_labels = load_dataset(os.path.join('..', 'Data', 'processed_fart_train.csv'))
val_data, val_labels = load_dataset(os.path.join('..', 'Data', 'processed_fart_val.csv'))
test_data, test_labels = load_dataset(os.path.join('..', 'Data', 'processed_fart_test.csv'))

# 合并训练集和验证集
combined_train_data = train_data + val_data
combined_train_labels = np.vstack([train_labels, val_labels])

print(f"合并训练集: {len(combined_train_data)}, 测试集: {len(test_data)}")

class MoleculeDataset(Dataset):
    def __init__(self, data_list, labels):
        self.data_list = data_list
        self.labels = labels

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx], torch.tensor(self.labels[idx], dtype=torch.float)

train_loader = DataLoader(MoleculeDataset(combined_train_data, combined_train_labels), batch_size=batch_size, shuffle=True)
test_loader = DataLoader(MoleculeDataset(test_data, test_labels), batch_size=batch_size, shuffle=False)

# ==================== 初始化模型 ====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if use_diffpool:
    gnn_model = GNNGraphPredWithDiffPool(
        num_layer=5,
        emb_dim=emb_dim,
        num_clusters1=num_clusters1,
        num_clusters2=num_clusters2,
        JK="last",
        drop_ratio=0.0,
        gnn_type="gin"
    ).from_pretrained(pretrained_weights_path)  # 加载 embedding 层权重

    # 加载预训练好的 pool 层权重
    pool_weights = torch.load("pretrained_pool_zinc01_84.pth", map_location=device)
    gnn_model.gnn_pool1.load_state_dict(pool_weights['gnn_pool1'])
    gnn_model.gnn_pool2.load_state_dict(pool_weights['gnn_pool2'])

    classifier_model = FlavorClassifier_diff(
        pretrained_gnn=gnn_model,
        num_classes=num_classes,
        emb_dim=emb_dim,
        num_clusters=num_clusters2,
        use_diffpool=True
    )

else:
    gnn_model = GNNGraphPred(
        num_layer=5,
        emb_dim=emb_dim,
        JK="last",
        drop_ratio=0.0,
        graph_pooling="mean",
        gnn_type="gin"
    ).from_pretrained(pretrained_weights_path)

    classifier_model = FlavorClassifier_diff(
        pretrained_gnn=gnn_model,
        num_classes=num_classes,
        emb_dim=emb_dim,
        use_diffpool=False
    )

classifier_model = classifier_model.to(device)

# ==================== 损失函数 & 优化器 ====================
criterion = nn.BCEWithLogitsLoss(reduction='mean').to(device)

if use_diffpool:
    optimizer = torch.optim.Adam([
       {'params': classifier_model.gnn.gnn_embed1.parameters(), 'lr': 0.0001},
       {'params': classifier_model.gnn.gnn_pool1.parameters(), 'lr': 0.001},
       {'params': classifier_model.gnn.gnn_pool2.parameters(), 'lr': 0.001},
       {'params': classifier_model.classifier.parameters(), 'lr': 0.001}
    ])

else:
    optimizer = torch.optim.Adam([
       {'params': classifier_model.gnn.parameters(), 'lr': 0.0001},
       {'params': classifier_model.classifier.parameters(), 'lr': 0.001}
    ])

# ==================== 训练 ====================
best_val_loss = float('inf')

for epoch in range(num_epochs):
    classifier_model.train()
    total_loss = 0

    for batch_data, batch_labels in train_loader:
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)
        optimizer.zero_grad()

        if use_diffpool:
            out, link_loss, ent_loss = classifier_model(batch_data)
            loss = criterion(out, batch_labels) + 0.5 * link_loss + 0.3 * ent_loss
        else:
            out = classifier_model(batch_data)
            loss = criterion(out, batch_labels)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"[Epoch {epoch+1}] Train Loss: {avg_loss:.4f}")

    # 使用测试集进行早停判定
    classifier_model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device)
            if use_diffpool:
                out, link_loss, ent_loss = classifier_model(batch_data)
                batch_loss = criterion(out, batch_labels) + 0.5 * link_loss + 0.3 * ent_loss
            else:
                out = classifier_model(batch_data)
                batch_loss = criterion(out, batch_labels)
            val_loss += batch_loss.item()
    avg_val_loss = val_loss / len(test_loader)
    print(f"Test Loss (for early stopping): {avg_val_loss:.4f}")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(classifier_model.state_dict(), best_model_path)
        print(f"✅ New best model saved with Test Loss: {best_val_loss:.4f}")

# ==================== 测试阶段 ====================
classifier_model.load_state_dict(torch.load(best_model_path))
classifier_model.eval()

all_preds, all_probs, all_labels = [], [], []
with torch.no_grad():
    for batch_data, batch_labels in test_loader:
        batch_data = batch_data.to(device)
        batch_labels = batch_labels.to(device)
        if use_diffpool:
            out, _, _ = classifier_model(batch_data)
        else:
            out = classifier_model(batch_data)
        probs = torch.sigmoid(out).cpu().numpy()
        preds = (probs > 0.5).astype(np.int32)
        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(batch_labels.cpu().numpy())

all_preds = np.vstack(all_preds)
all_probs = np.vstack(all_probs)
all_labels = np.vstack(all_labels)

# ==================== 计算指标 ====================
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

# 每类指标
per_label_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)
per_label_accuracy = []
per_label_auroc = []

for i in range(num_classes):
    acc = accuracy_score(all_labels[:, i], all_preds[:, i])
    per_label_accuracy.append(acc)
    try:
        auroc = roc_auc_score(all_labels[:, i], all_probs[:, i])
    except ValueError:
        auroc = 0.0
    per_label_auroc.append(auroc)

print("\n===== Test Results =====")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"Micro F1: {micro_f1:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")
print(f"Hamming Loss: {hamming:.4f}")
print(f"ROC-AUC Micro: {roc_auc_micro:.4f}")
print(f"ROC-AUC Macro: {roc_auc_macro:.4f}")
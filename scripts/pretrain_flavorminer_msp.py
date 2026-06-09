# -*- coding: utf-8 -*-
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# MSP.py (Modified for new dataset: LabelDataBase.xlsx with 7 binary labels for multi-label classification)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from tqdm import tqdm
import pandas as pd
import os
from rdkit import Chem
import numpy as np
from src.flavorgpn.models.graphmvp import GNNGraphPred
from src.flavorgpn.data.smiles_to_graph import smiles_to_graph
from src.flavorgpn.paths import (
    FLAVORMINER_MSP_PRETRAINED,
    FLAVORMINER_RAW_XLSX,
    GRAPHMVP_PRETRAINED,
    PROCESSED_DATA_DIR,
)


# 加载或转换LabelDataBase数据集为图数?
def load_or_convert_label_data(
    xlsx_path, save_path=PROCESSED_DATA_DIR / "flavorminer" / "flavor_data.pt", num_samples=13000
):
    """Load cached graph data or convert it from the FlavorMiner XLSX file."""
    if os.path.exists(save_path):
        print(f"Loading preprocessed graph data from {save_path} ...")
        return torch.load(save_path)

    print(f"Converting LabelDataBase data from {xlsx_path} to graph data ...")
    df = pd.read_excel(xlsx_path)
    required_columns = ['Isomeric Smiles', 'Bitter', 'Floral', 'Fruity', 'Off_flavor', 'Nutty', 'Sour', 'Sweet']
    if not all(col in df.columns for col in required_columns):
        raise ValueError(f"XLSX file must contain {required_columns}")
    data_list = df[required_columns].head(num_samples).values.tolist()

    graph_data = []
    for idx, (smiles, bitter, floral, fruity, off_flavor, nutty, sour, sweet) in tqdm(enumerate(data_list), desc="Processing LabelDataBase"):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        data = smiles_to_graph(smiles)
        if data is not None:
            data.atom_labels = data.atom_labels
            data.atom_count_labels = torch.tensor([data.num_atoms], dtype=torch.float)
            data.bond_count_labels = torch.tensor([data.mol_bond_count], dtype=torch.float)
            # 七个二值标签（无标准化?
            data.y = torch.tensor([[bitter, floral, fruity, off_flavor, nutty, sour, sweet]], dtype=torch.float)
            graph_data.append(data)
    torch.save(graph_data, save_path)
    print(f"Graph data saved to {save_path}")
    return graph_data


class MSPLoss(nn.Module):
    """MSP loss combining atom-level and graph-level objectives."""

    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss()
        self.bce = nn.BCEWithLogitsLoss()  # 用于多标签二值分?
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(self, graph_preds, atom_preds, atom_count_pred, bond_count_pred,
                graph_labels, atom_labels, atom_count_labels, bond_count_labels, batch_size, num_atoms_list):
        graph_loss = self.bce(graph_preds, graph_labels)  # 多标签分类损?
        total_atom_loss = 0
        start_idx = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for i, num_atoms in enumerate(num_atoms_list):
            if num_atoms == 0:
                continue  # 避免空图
            atom_pred = atom_preds[start_idx:start_idx + num_atoms]
            atom_label = atom_labels[start_idx:start_idx + num_atoms].to(device)
            total_atom_loss += self.ce(atom_pred, atom_label)
            start_idx += num_atoms
        atom_loss = total_atom_loss / batch_size if batch_size > 0 else 0.0
        atom_count_loss = self.smooth_l1(atom_count_pred.squeeze(-1), atom_count_labels.squeeze(-1))
        bond_count_loss = self.smooth_l1(bond_count_pred.squeeze(-1), bond_count_labels.squeeze(-1))
        total_loss = (0.4 * graph_loss + 0.4 * atom_loss +
                     0.1 * atom_count_loss + 0.1 * bond_count_loss)  # 调整权重
        return total_loss


# 主训练函?
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 选择训练模式：True 冻结 gnn，False 全部训练
    freeze_gnn = False  # 设置?True ?False
    print(f"Training mode: {'Freezing GNN' if freeze_gnn else 'Training all parameters'}")

    # 初始化模?
    model = GNNGraphPred(num_layer=5, emb_dim=300, JK="last", drop_ratio=0.1, gnn_type="gin").to(device)
    optimizer = torch.optim.Adam([
        {'params': model.gnn.parameters(), 'lr': 1e-5 if freeze_gnn else 1e-5},
        {'params': [p for n, p in model.named_parameters() if 'gnn' not in n], 'lr': 1e-3}
    ], lr=1e-3)
    criterion = MSPLoss(alpha=0.5)

    # 加载预训练权重（仅加?gnn 部分?
    pretrained_path = GRAPHMVP_PRETRAINED
    if os.path.exists(pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path} ...")
        pretrained_dict = torch.load(pretrained_path, map_location=device)
        model_dict = model.gnn.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        missing_keys = set(model_dict.keys()) - set(pretrained_dict.keys())
        if missing_keys:
            print(f"Missing keys in pretrained: {missing_keys}")
        model_dict.update(pretrained_dict)
        model.gnn.load_state_dict(model_dict)
        print("Pretrained GNN weights loaded successfully.")
    else:
        print("No pretrained weights found, training GNN from scratch.")

    # 冻结 gnn 部分
    if freeze_gnn:
        for param in model.gnn.parameters():
            param.requires_grad = False
        print("GNN parameters frozen.")
    else:
        print("GNN parameters will be trained.")

    # 加载或转换LabelDataBase数据?
    xlsx_path = FLAVORMINER_RAW_XLSX
    save_path = PROCESSED_DATA_DIR / 'flavorminer' / 'flavor_data.pt'
    label_data = load_or_convert_label_data(xlsx_path, save_path)
    label_loader = DataLoader(label_data, batch_size=32, shuffle=True, num_workers=0)

    # 训练循环
    epochs = 100
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(label_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            batch = batch.to(device)
            optimizer.zero_grad()
            graph_preds, atom_preds, atom_count_pred, bond_count_pred = model.msp_forward(
                batch.x, batch.edge_index, batch.edge_attr, batch.batch
            )
            batch_size = graph_preds.size(0)
            graph_labels = batch.y.to(device)
            atom_labels = batch.atom_labels.to(device)
            atom_count_labels = batch.atom_count_labels.to(device)
            bond_count_labels = batch.bond_count_labels.to(device)
            num_atoms_list = batch.num_atoms.to(device)
            loss = criterion(graph_preds, atom_preds, atom_count_pred, bond_count_pred,
                             graph_labels, atom_labels, atom_count_labels, bond_count_labels, batch_size, num_atoms_list)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(label_loader)
        print(f"Epoch {epoch + 1}/{epochs}, Average Loss: {avg_loss:.4f}")

    # 保存整个模型权重
    FLAVORMINER_MSP_PRETRAINED.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), FLAVORMINER_MSP_PRETRAINED)
    state_dict = torch.load(FLAVORMINER_MSP_PRETRAINED)
    print("Saved state_dict keys:", state_dict.keys())
    for name, param in model.named_parameters():
        print(f"Parameter {name} requires_grad: {param.requires_grad}, grad: {param.grad is not None}")

    print("Pretraining completed, model saved as pretrained_msp_label_flavor.pth")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


# 加载或转换ZINC数据集为图数?
def load_or_convert_zinc_data(csv_path, save_path="data/processed/zinc/zinc_graph_data.pt", num_samples=250000):
    """Load cached graph data or convert it from the ZINC CSV file."""
    if os.path.exists(save_path):
        print(f"Loading preprocessed graph data from {save_path} ...")
        return torch.load(save_path)

    print(f"Converting ZINC data from {csv_path} to graph data ...")
    df = pd.read_csv(csv_path)
    if 'smiles' not in df.columns or 'logP' not in df.columns or 'qed' not in df.columns or 'SAS' not in df.columns:
        raise ValueError("CSV file must contain 'smiles', 'logP', 'qed', and 'SAS' columns")
    smiles_list = df[['smiles', 'logP', 'qed', 'SAS']].head(num_samples).values.tolist()

    # 计算均值和标准差进行标准化
    logp_values = [logp for _, logp, _, _ in smiles_list]
    sas_values = [sas for _, _, _, sas in smiles_list]
    qed_values = [qed for _, _, qed, _ in smiles_list]

    logp_mean, logp_std = np.mean(logp_values), np.std(logp_values)
    sas_mean, sas_std = np.mean(sas_values), np.std(sas_values)
    qed_mean, qed_std = np.mean(qed_values), np.std(qed_values)

    data_list = []
    for idx, (smiles, logp, qed, sas) in tqdm(enumerate(smiles_list), desc="Processing ZINC"):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        data = smiles_to_graph(smiles)
        if data is not None:
            data.atom_labels = data.atom_labels
            data.atom_count_labels = torch.tensor([data.num_atoms], dtype=torch.float)
            data.bond_count_labels = torch.tensor([data.mol_bond_count], dtype=torch.float)
            # 标准?
            logp_norm = (logp - logp_mean) / (logp_std + 1e-6)
            sas_norm = (sas - sas_mean) / (sas_std + 1e-6)
            qed_norm = (qed - qed_mean) / (qed_std + 1e-6)
            data.y = torch.tensor([[logp_norm, qed_norm, sas_norm]], dtype=torch.float)
            data_list.append(data)
    torch.save(data_list, save_path)
    print(f"Graph data saved to {save_path} with normalization (mean/std): "
          f"logP: {logp_mean:.2f}/{logp_std:.2f}, qed: {qed_mean:.2f}/{qed_std:.2f}, SAS: {sas_mean:.2f}/{sas_std:.2f}")
    return data_list


class MSPLoss(nn.Module):
    """MSP loss combining atom-level and graph-level objectives."""

    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(self, graph_preds, atom_preds, atom_count_pred, bond_count_pred,
                graph_labels, atom_labels, atom_count_labels, bond_count_labels, batch_size, num_atoms_list):
        graph_loss = self.mse(graph_preds, graph_labels)
        total_atom_loss = 0
        start_idx = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for i, num_atoms in enumerate(num_atoms_list):
            if num_atoms == 0:
                continue
            atom_pred = atom_preds[start_idx:start_idx + num_atoms]
            atom_label = atom_labels[start_idx:start_idx + num_atoms].to(device)
            total_atom_loss += self.ce(atom_pred, atom_label)
            start_idx += num_atoms
        atom_loss = total_atom_loss / batch_size if batch_size > 0 else 0.0
        atom_count_loss = self.smooth_l1(atom_count_pred.squeeze(-1), atom_count_labels.squeeze(-1))
        bond_count_loss = self.smooth_l1(bond_count_pred.squeeze(-1), bond_count_labels.squeeze(-1))
        total_loss = (0.4 * graph_loss + 0.4 * atom_loss +
                      0.1 * atom_count_loss + 0.1 * bond_count_loss)
        return total_loss


# 主训练函?
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 选择训练模式：True 冻结 gnn，False 全部训练
    freeze_gnn = False
    print(f"Training mode: {'Freezing GNN' if freeze_gnn else 'Training all parameters'}")

    # 初始化模?
    model = GNNGraphPred(num_layer=5, emb_dim=300, JK="last", drop_ratio=0.1, gnn_type="gin").to(device)
    optimizer = torch.optim.Adam([
        {'params': model.gnn.parameters(), 'lr': 1e-5 if freeze_gnn else 1e-5},
        {'params': [p for n, p in model.named_parameters() if 'gnn' not in n], 'lr': 1e-3}
    ], lr=1e-3)
    criterion = MSPLoss(alpha=0.5)

    # 加载预训练权重（仅加?gnn 部分?
    pretrained_path = os.path.join('artifacts', 'checkpoints', 'pretraining', 'pretraining_model.pth')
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

    # 加载或转换ZINC数据?
    csv_path = os.path.join('data', 'raw', 'zinc', 'zinc_smiles.csv')
    save_path = os.path.join('data', 'processed', 'zinc', 'zinc_graph_data.pt')
    zinc_data = load_or_convert_zinc_data(csv_path, save_path)
    zinc_loader = DataLoader(zinc_data, batch_size=32, shuffle=True, num_workers=0)  # 移除 custom_collate

    # 调试：打印第一?batch
    for batch in zinc_loader:
        print("Batch loaded:", batch)
        print("num_atoms:", batch.num_atoms)
        break

    # 训练循环
    epochs = 10
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(zinc_loader, desc=f"Epoch {epoch + 1}/{epochs}", mininterval=1.0):
            if batch.x is None or torch.any(torch.isnan(batch.x)):
                print("Invalid batch data, skipping")
                continue
            batch = batch.to(device)
            # print("CUDA memory allocated:", torch.cuda.memory_allocated() / 1024**2, "MB")
            optimizer.zero_grad()
            graph_preds, atom_preds, atom_count_pred, bond_count_pred = model.msp_forward(
                batch.x, batch.edge_index, batch.edge_attr, batch.batch
            )
            batch_size = graph_preds.size(0)
            graph_labels = batch.y.to(device)
            atom_labels = batch.atom_labels.to(device)
            atom_count_labels = batch.atom_count_labels.to(device)
            bond_count_labels = batch.bond_count_labels.to(device)
            num_atoms_list = batch.num_atoms.to(device)  # 使用 batch.num_atoms
            loss = criterion(graph_preds, atom_preds, atom_count_pred, bond_count_pred,
                             graph_labels, atom_labels, atom_count_labels, bond_count_labels, batch_size, num_atoms_list)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(zinc_loader)
        print(f"Epoch {epoch + 1}/{epochs}, Average Loss: {avg_loss:.4f}")

    # 保存整个模型权重
    torch.save(model.state_dict(), "artifacts/checkpoints/pretraining/pretrained_msp_F100.pth")
    state_dict = torch.load("artifacts/checkpoints/pretraining/pretrained_msp_F100.pth")
    print("Saved state_dict keys:", state_dict.keys())
    for name, param in model.named_parameters():
        print(f"Parameter {name} requires_grad: {param.requires_grad}, grad: {param.grad is not None}")

    print("Pretraining completed, model saved as pretrained_msp_F100.pth")


if __name__ == "__main__":
    main()

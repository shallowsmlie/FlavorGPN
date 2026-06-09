# -*- coding: utf-8 -*-
import numpy as np
import torch
from src.flavorgpn.augmentation.molecule_augment import augment_molecule
from src.flavorgpn.augmentation.mci_smiles import two_k_connectivity_augmentation
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs
import sys
from src.flavorgpn.paths import REINVENT4_DIR, REINVENT4_MOL2MOL_PRIOR

if str(REINVENT4_DIR) not in sys.path:
    sys.path.insert(0, str(REINVENT4_DIR))

from reinvent.models.model_factory.sample_batch import SmilesState  # 显式导入 SmilesState
from src.flavorgpn.augmentation.reinvent4 import generate_mol2mol_variants

def calculate_irlbl(labels):
    """计算每个标签?IRLbl"""
    label_counts = np.sum(labels, axis=0)
    max_count = np.max(label_counts)
    return max_count / label_counts

def calculate_mean_ir(labels):
    """计算 MeanIR"""
    return np.mean(calculate_irlbl(labels))

def ml_ros(smiles, labels, percentage, k=0, similarity_threshold=0.7, max_retries=3):
    """
    多标签随机过采样 (ML-ROS)，添加相似性检?

    参数:
        smiles: 分子列表 (list of str, SMILES strings)
        labels: torch.Tensor, 标签矩阵 [n_samples, n_labels]
        percentage: float, 过采样比?(例如 0.1 表示 10%)
        k: float, 动态阈值调整参?
        similarity_threshold: float, 相似度阈?(0-1)，低于此值丢弃增强样?
        max_retries: int, 生成失败时最大重试次?

    返回:
        new_smiles: 过采样后的分子图列表
        new_labels: 过采样后的标签矩?
    """
    # 转换?numpy 便于索引操作
    labels_np = labels.numpy()
    n_samples = len(smiles)
    samples_to_clone = int(n_samples * percentage)

    # 计算 IRLbl 和动态阈?
    irlbl = calculate_irlbl(labels_np)
    print(f"IRLbl: {irlbl}")
    mean_ir = np.mean(irlbl)
    std_ir = np.std(irlbl)
    print(f"MeanIR: {mean_ir}, StdIR: {std_ir}")
    threshold = mean_ir + k * std_ir
    print(f"Dynamic Threshold: {threshold}")

    # 找到少数类标?(IRLbl > 动态阈?
    min_label_indices = np.where(irlbl > threshold)[0]
    #min_label_indices = np.array([0, 1, 2, 3, 4])
    if len(min_label_indices) == 0:
        print("No minority labels found.")
        return smiles, labels

    print(f"Minority Label Indices: {min_label_indices}")

    # 构建少数类样本集
    min_sets = [np.where(labels_np[:, label_idx] == 1)[0] for label_idx in min_label_indices]

    new_smiles = smiles.copy()
    new_labels = labels.clone()

    # 克隆样本
    cloned_count = 0
    while cloned_count < samples_to_clone:
        for sample_indices in min_sets:
            if len(sample_indices) == 0 or cloned_count >= samples_to_clone:
                continue
            idx = np.random.choice(sample_indices)
            original_smiles = new_smiles[idx]

            # 尝试生成增强 SMILES
            for retry in range(max_retries):
                try:
                    variants = generate_mol2mol_variants([original_smiles], model_file=REINVENT4_MOL2MOL_PRIOR, num_smiles=2)
                    for smi, state, nll, tan in variants:
                        if isinstance(state, SmilesState) and state == SmilesState.VALID and tan >= similarity_threshold:
                            new_smiles.append(smi)
                            new_labels = torch.cat([new_labels, new_labels[idx].unsqueeze(0)], dim=0)
                            cloned_count += 1
                            if cloned_count >= samples_to_clone:
                                break
                    if cloned_count >= samples_to_clone:
                        break
                except Exception as e:
                    print(f"Retry {retry + 1}/{max_retries} failed: {str(e)}")
                    continue
            if cloned_count >= samples_to_clone:
                break

    return new_smiles, new_labels

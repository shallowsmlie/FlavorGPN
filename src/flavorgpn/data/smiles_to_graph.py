# SmilesToGraph.py (Modified: minor, added handling for NaN in mode with better fallback, but main fixes are in other files)
# import torch
# from rdkit import Chem
# from rdkit.Chem import rdchem, BRICS
# from rdkit.Chem.rdmolops import GetMolFrags
# from torch_geometric.data import Data
# import numpy as np
# from scipy import stats
#
#
# def get_motifs(mol):
#     """论文motif分解: BRICS + 处理大环 (break large rings, select min rings)"""
#     brics_mol = BRICS.BreakBRICSBonds(mol)
#     atom_maps = []
#     frag_mols = GetMolFrags(brics_mol, asMols=True, fragsMolAtomMapping=atom_maps)
#     motif_list = []
#     for frag_idx, frag in enumerate(frag_mols):
#         frag_atoms = [i for i in atom_maps[frag_idx] if brics_mol.GetAtomWithIdx(i).GetAtomicNum() != 0]  # 过滤dummy
#         if len(frag_atoms) <= 1:
#             continue
#         rings = Chem.GetSymmSSSR(frag)
#         if len(rings) > 0:
#             max_ring_size = max(len(r) for r in rings)
#             if max_ring_size > 6:
#                 min_ring = min(rings, key=len)
#                 min_ring_atoms = [frag_atoms[local_idx] for local_idx in min_ring]
#                 sub_mol = Chem.RWMol()  # 支持添加
#                 atom_idx_map = {}
#                 for new_idx, orig_idx in enumerate(min_ring_atoms):
#                     atom = mol.GetAtomWithIdx(orig_idx)
#                     new_atom = Chem.Atom(atom.GetAtomicNum())
#                     new_atom.SetFormalCharge(atom.GetFormalCharge())
#                     new_atom.SetChiralTag(atom.GetChiralTag())
#                     new_atom.SetIsAromatic(atom.GetIsAromatic())
#                     sub_mol.AddAtom(new_atom)
#                     atom_idx_map[orig_idx] = new_idx
#                 for bond in mol.GetBonds():
#                     begin = bond.GetBeginAtomIdx()
#                     end = bond.GetEndAtomIdx()
#                     if begin in atom_idx_map and end in atom_idx_map:
#                         sub_mol.AddBond(atom_idx_map[begin], atom_idx_map[end], bond.GetBondType())
#                 motif_list.append((sub_mol.GetMol(), min_ring_atoms))  # 转Mol
#             else:
#                 motif_list.append((frag, frag_atoms))
#         else:
#             motif_list.append((frag, frag_atoms))
#     unique = []
#     seen = set()
#     for m, atoms in motif_list:
#         if len(atoms) > 1:
#             smi = Chem.MolToSmiles(m)
#             if smi not in seen:
#                 seen.add(smi)
#                 unique.append((m, atoms))
#     return unique  # list of (mol, atom_idxs)
#
#
# def smiles_to_graph(smiles):
#     """
#     SMILES转图，优化版：
#     1. motif_feat 使用 mode (最频值) 而非 mean，避免 categorical 平均噪声
#     2. 保留分子级 bond_count (不包含增强边)
#     3. 原子标签只包含真实原子 (便于 MSP 自监督)
#     """
#     mol = Chem.MolFromSmiles(smiles)
#     if mol is None:
#         return None
#     mol = Chem.AddHs(mol)
#
#     # 原原子特征提取
#     atom_features = []
#     for atom in mol.GetAtoms():
#         atom_type = atom.GetAtomicNum()
#         chirality = atom.GetChiralTag()
#         degree = atom.GetDegree()
#         total_degree = atom.GetTotalDegree()
#         num_hs = atom.GetTotalNumHs()
#         hybridization = atom.GetHybridization()
#         hybridization_map = {
#             rdchem.HybridizationType.SP: 0,
#             rdchem.HybridizationType.SP2: 1,
#             rdchem.HybridizationType.SP3: 2,
#             rdchem.HybridizationType.SP3D: 3,
#             rdchem.HybridizationType.SP3D2: 4,
#             rdchem.HybridizationType.UNSPECIFIED: 5
#         }
#         hybridization = hybridization_map.get(hybridization, 5)
#         is_aromatic = 1 if atom.GetIsAromatic() else 0
#         is_in_ring = 1 if atom.IsInRing() else 0
#         is_aromatic_atom = 1 if atom.GetIsAromatic() else 0
#
#         feature = [
#             atom_type, chirality, degree, total_degree, num_hs,
#             hybridization, is_aromatic, is_in_ring, is_aromatic_atom
#         ]
#         atom_features.append(feature)
#
#     # 原边提取（只分子边）
#     edge_index = []
#     edge_attr = []
#     for bond in mol.GetBonds():
#         i = bond.GetBeginAtomIdx()
#         j = bond.GetEndAtomIdx()
#         edge_index.append([i, j])
#         edge_index.append([j, i])
#         bond_type = bond.GetBondTypeAsDouble()
#         bond_type = int(bond_type)
#         bond_dir = bond.GetBondDir()
#         bond_dir_map = {
#             rdchem.BondDir.NONE: 0,
#             rdchem.BondDir.BEGINDASH: 1,
#             rdchem.BondDir.BEGINWEDGE: 2,
#             rdchem.BondDir.ENDDOWNRIGHT: 3,
#             rdchem.BondDir.ENDUPRIGHT: 4,
#             rdchem.BondDir.UNKNOWN: 5
#         }
#         bond_dir = bond_dir_map.get(bond_dir, 0)
#         is_aromatic = 1 if bond.GetIsAromatic() else 0
#
#         feature = [bond_type, bond_dir, is_aromatic]
#         edge_attr.append(feature)
#         edge_attr.append(feature)
#
#     # 计算分子级键数（用于 MSP 自监督标签）
#     mol_bond_count = len(mol.GetBonds())
#
#     # motif分解
#     motifs = get_motifs(mol)
#     num_atoms = len(atom_features)
#     motif_features = []
#     motif_atom_maps = []
#
#     for motif_mol, motif_atoms in motifs:
#         valid_atoms = [i for i in motif_atoms if i < num_atoms]
#         if len(valid_atoms) <= 1:
#             continue
#
#         # 优化：使用 mode (最频值) 计算 motif 特征
#         atom_feats_np = np.array([atom_features[i] for i in valid_atoms])
#
#         # 对每个特征维度取最频值（处理 categorical 特征）
#         # scipy.stats.mode 返回 (mode, count)，我们取 mode
#         mode_result = stats.mode(atom_feats_np, axis=0, keepdims=False)
#         motif_feat_array = mode_result.mode.flatten()
#
#         # 处理 mode 返回 NaN 的情况（fallback to mean if NaN）
#         if np.any(np.isnan(motif_feat_array)):
#             motif_feat_array = np.nanmean(atom_feats_np, axis=0).astype(int)
#
#         motif_features.append(motif_feat_array.tolist())
#         motif_atom_maps.append(valid_atoms)
#
#     num_motifs = len(motif_atom_maps)
#
#     # 合并原子 + motif x
#     all_features = atom_features + motif_features
#
#     # 添加graph-level node（优化：使用原子特征的全局 mode）
#     if num_atoms > 0:
#         atom_feats_np = np.array(atom_features)
#         mode_result = stats.mode(atom_feats_np, axis=0, keepdims=False)
#         graph_feat_array = mode_result.mode.flatten()
#         if np.any(np.isnan(graph_feat_array)):
#             graph_feat_array = np.nanmean(atom_feats_np, axis=0).astype(int)
#     else:
#         graph_feat_array = np.zeros(9, dtype=int)
#
#     all_features.append(graph_feat_array.tolist())
#     x = torch.tensor(all_features, dtype=torch.long)
#
#     # 添加原子-motif边
#     dummy_attr = [0, 0, 0]
#     for motif_idx, atoms in enumerate(motif_atom_maps):
#         motif_global_idx = num_atoms + motif_idx
#         for atom_idx in atoms:
#             edge_index.append([atom_idx, motif_global_idx])
#             edge_index.append([motif_global_idx, atom_idx])
#             edge_attr.append(dummy_attr)
#             edge_attr.append(dummy_attr)
#
#     # 添加graph to motifs (or atoms if no motif)
#     graph_idx = x.size(0) - 1
#     connect_to = list(range(num_atoms, num_atoms + num_motifs)) if num_motifs > 0 else list(range(0, num_atoms))
#     for conn_idx in connect_to:
#         edge_index.append([conn_idx, graph_idx])
#         edge_index.append([graph_idx, conn_idx])
#         edge_attr.append(dummy_attr)
#         edge_attr.append(dummy_attr)
#
#     # 转换为张量
#     if len(edge_index) > 0:
#         edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
#         edge_attr = torch.tensor(edge_attr, dtype=torch.long)
#
#         # clamp edge_attr
#         edge_attr[:, 0] = torch.clamp(edge_attr[:, 0], 0, 4)
#         edge_attr[:, 1] = torch.clamp(edge_attr[:, 1], 0, 5)
#         edge_attr[:, 2] = torch.clamp(edge_attr[:, 2], 0, 1)
#     else:
#         edge_index = torch.empty((2, 0), dtype=torch.long)
#         edge_attr = torch.empty((0, 3), dtype=torch.long)
#
#     # clamp x（保持原范围）
#     x[:, 0] = torch.clamp(x[:, 0], 0, 118)  # atomic_num
#     x[:, 1] = torch.clamp(x[:, 1], 0, 3)  # chirality
#     x[:, 2] = torch.clamp(x[:, 2], 0, 11)  # degree
#     x[:, 3] = torch.clamp(x[:, 3], 0, 11)  # total_degree
#     x[:, 4] = torch.clamp(x[:, 4], 0, 9)  # num_hs
#     x[:, 5] = torch.clamp(x[:, 5], 0, 5)  # hybridization
#     x[:, 6] = torch.clamp(x[:, 6], 0, 5)  # is_aromatic (实际0-1，但预留)
#     x[:, 7] = torch.clamp(x[:, 7], 0, 1)  # is_in_ring
#     x[:, 8] = torch.clamp(x[:, 8], 0, 1)  # is_aromatic_atom
#
#     data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
#
#     # MSP 自监督标签（优化）
#     data.num_atoms = num_atoms
#     data.num_motifs = num_motifs
#     data.mol_bond_count = mol_bond_count  # 分子级键数（用于主代码标签）
#     data.atom_labels = x[:num_atoms, 0].long()  # 只真实原子的原子类型标签
#
#     # 标记节点类型（便于后续筛选）
#     data.is_graph_node = torch.zeros(x.size(0), dtype=torch.bool)
#     data.is_graph_node[graph_idx] = True
#     data.is_motif_node = torch.zeros(x.size(0), dtype=torch.bool)
#     data.is_motif_node[num_atoms:num_atoms + num_motifs] = True
#
#     return data
# FlavorMinerWork/SmilesToGraph.py  (微调版)

# FlavorMinerWork/SmilesToGraph.py  (normalized outputs)

import torch
from rdkit import Chem
from rdkit.Chem import rdchem, BRICS
from rdkit.Chem.rdmolops import GetMolFrags
from torch_geometric.data import Data
import numpy as np
from scipy import stats

def unique_preserve_order(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def get_motifs(mol):
    brics_mol = BRICS.BreakBRICSBonds(mol)
    atom_maps = []
    frag_mols = GetMolFrags(brics_mol, asMols=True, fragsMolAtomMapping=atom_maps)

    motif_list = []
    for frag_idx, frag in enumerate(frag_mols):
        frag_atoms = [i for i in atom_maps[frag_idx] if brics_mol.GetAtomWithIdx(i).GetAtomicNum() != 0]
        if len(frag_atoms) <= 1:
            continue
        rings = Chem.GetSymmSSSR(frag)
        if len(rings) > 0:
            max_ring_size = max(len(r) for r in rings)
            if max_ring_size > 6:
                min_ring = min(rings, key=len)
                min_ring_atoms = [frag_atoms[local_idx] for local_idx in min_ring]
                sub_mol = Chem.RWMol()
                atom_idx_map = {}
                for new_idx, orig_idx in enumerate(min_ring_atoms):
                    atom = mol.GetAtomWithIdx(orig_idx)
                    new_atom = Chem.Atom(atom.GetAtomicNum())
                    new_atom.SetFormalCharge(atom.GetFormalCharge())
                    new_atom.SetChiralTag(atom.GetChiralTag())
                    new_atom.SetIsAromatic(atom.GetIsAromatic())
                    sub_mol.AddAtom(new_atom)
                    atom_idx_map[orig_idx] = new_idx
                for bond in mol.GetBonds():
                    begin = bond.GetBeginAtomIdx()
                    end = bond.GetEndAtomIdx()
                    if begin in atom_idx_map and end in atom_idx_map:
                        sub_mol.AddBond(atom_idx_map[begin], atom_idx_map[end], bond.GetBondType())
                motif_list.append((sub_mol.GetMol(), min_ring_atoms))
            else:
                motif_list.append((frag, frag_atoms))
        else:
            motif_list.append((frag, frag_atoms))

    # 去重
    unique = []
    seen = set()
    for m, atoms in motif_list:
        if len(atoms) > 1:
            smi = Chem.MolToSmiles(m)
            if smi not in seen:
                seen.add(smi)
                unique.append((m, atoms))
    return unique

def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)

    # ----- 原子特征 -----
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

    # ----- 分子边 -----
    edge_index = []
    edge_attr  = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_index.append([i, j]); edge_index.append([j, i])
        bond_type = int(bond.GetBondTypeAsDouble())
        bond_dir_map = {
            rdchem.BondDir.NONE: 0,
            rdchem.BondDir.BEGINDASH: 1,
            rdchem.BondDir.BEGINWEDGE: 2,
            rdchem.BondDir.ENDDOWNRIGHT: 3,
            rdchem.BondDir.ENDUPRIGHT: 4,
            rdchem.BondDir.UNKNOWN: 5
        }
        bond_dir = bond_dir_map.get(bond.GetBondDir(), 0)
        is_aromatic = 1 if bond.GetIsAromatic() else 0
        feature = [bond_type, bond_dir, is_aromatic]
        edge_attr.append(feature); edge_attr.append(feature)

    mol_bond_count = len(mol.GetBonds())

    # ----- motifs -----
    motifs = get_motifs(mol)
    num_atoms = len(atom_features)
    motif_features = []
    motif_atom_maps = []
    motif_subgraphs = []  # [(atoms_local(list[int]), sub_edge_index_local[2,E], sub_edge_attr_local[E,3])]

    for motif_mol, motif_atoms in motifs:
        valid_atoms = [i for i in motif_atoms if 0 <= i < num_atoms]
        # 保持顺序 + 去重
        valid_atoms = unique_preserve_order(valid_atoms)
        if len(valid_atoms) <= 1:
            continue

        # motif 特征：原子特征众数（必要时用均值） -> int
        atom_feats_np = np.array([atom_features[i] for i in valid_atoms], dtype=np.int64)
        try:
            mode_result = stats.mode(atom_feats_np, axis=0, keepdims=False)
            motif_feat_array = np.asarray(mode_result.mode).reshape(-1)
        except Exception:
            motif_feat_array = np.mean(atom_feats_np, axis=0)
        if np.any(np.isnan(motif_feat_array)):
            motif_feat_array = np.nanmean(atom_feats_np, axis=0)
        motif_feat_array = motif_feat_array.astype(int)
        motif_features.append(motif_feat_array.tolist())
        motif_atom_maps.append(valid_atoms)

        # 子图边（局部索引 0..k-1，保持与 valid_atoms 顺序一致）
        local_map = {gidx: lidx for lidx, gidx in enumerate(valid_atoms)}
        sub_ei = []
        sub_ea = []
        for bond in mol.GetBonds():
            a = bond.GetBeginAtomIdx()
            b = bond.GetEndAtomIdx()
            if a in local_map and b in local_map:
                u = local_map[a]; v = local_map[b]
                sub_ei.append([u, v]); sub_ei.append([v, u])
                bond_type = int(bond.GetBondTypeAsDouble())
                bond_dir  = 0  # 简化
                is_arom   = 1 if bond.GetIsAromatic() else 0
                sub_ea.append([bond_type, bond_dir, is_arom])
                sub_ea.append([bond_type, bond_dir, is_arom])
        if len(sub_ei) == 0:
            sub_edge_index = torch.empty((2, 0), dtype=torch.long)
            sub_edge_attr  = torch.empty((0, 3), dtype=torch.long)
        else:
            sub_edge_index = torch.tensor(sub_ei, dtype=torch.long).t().contiguous()  # [2,E]
            sub_edge_attr  = torch.tensor(sub_ea, dtype=torch.long)                    # [E,3]
            # clamp
            sub_edge_attr[:, 0] = torch.clamp(sub_edge_attr[:, 0], 0, 4)
            sub_edge_attr[:, 1] = torch.clamp(sub_edge_attr[:, 1], 0, 5)
            sub_edge_attr[:, 2] = torch.clamp(sub_edge_attr[:, 2], 0, 1)

        # 统一三元组格式（局部原子索引 list[int]，边 [2,E] long，属性 [E,3] long）
        motif_subgraphs.append((valid_atoms, sub_edge_index, sub_edge_attr))

    num_motifs = len(motif_atom_maps)

    # ----- 拼整体节点特征（原子 + motif + graph-level） -----
    all_features = atom_features + motif_features
    if num_atoms > 0:
        atom_feats_np = np.array(atom_features, dtype=np.int64)
        try:
            mode_result = stats.mode(atom_feats_np, axis=0, keepdims=False)
            graph_feat_array = np.asarray(mode_result.mode).reshape(-1)
        except Exception:
            graph_feat_array = np.mean(atom_feats_np, axis=0)
        if np.any(np.isnan(graph_feat_array)):
            graph_feat_array = np.nanmean(atom_feats_np, axis=0)
    else:
        graph_feat_array = np.zeros(9, dtype=np.int64)
    graph_feat_array = graph_feat_array.astype(int)
    all_features.append(graph_feat_array.tolist())

    x = torch.tensor(all_features, dtype=torch.long)

    # ----- motif / graph-level 的“虚边” -----
    dummy_attr = [0, 0, 0]
    # 原子 <-> 对应 motif 节点（motif 节点放在 num_atoms..num_atoms+num_motifs-1）
    for motif_idx, atoms in enumerate(motif_atom_maps):
        motif_global_idx = num_atoms + motif_idx
        for atom_idx in atoms:
            edge_index.append([atom_idx, motif_global_idx])
            edge_index.append([motif_global_idx, atom_idx])
            edge_attr.append(dummy_attr); edge_attr.append(dummy_attr)

    # graph-level 节点（最后一个）连接到：若存在 motif，则连所有 motif；否则连所有原子
    graph_idx = x.size(0) - 1
    connect_to = list(range(num_atoms, num_atoms + num_motifs)) if num_motifs > 0 else list(range(0, num_atoms))
    for cid in connect_to:
        edge_index.append([cid, graph_idx]); edge_index.append([graph_idx, cid])
        edge_attr.append(dummy_attr); edge_attr.append(dummy_attr)

    if len(edge_index) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr  = torch.empty((0, 3), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(edge_attr, dtype=torch.long)
        edge_attr[:, 0] = torch.clamp(edge_attr[:, 0], 0, 4)
        edge_attr[:, 1] = torch.clamp(edge_attr[:, 1], 0, 5)
        edge_attr[:, 2] = torch.clamp(edge_attr[:, 2], 0, 1)

    # clamp 节点特征列
    x[:, 0] = torch.clamp(x[:, 0], 0, 118)
    x[:, 1] = torch.clamp(x[:, 1], 0, 3)
    x[:, 2] = torch.clamp(x[:, 2], 0, 11)
    x[:, 3] = torch.clamp(x[:, 3], 0, 11)
    x[:, 4] = torch.clamp(x[:, 4], 0, 9)
    x[:, 5] = torch.clamp(x[:, 5], 0, 5)
    x[:, 6] = torch.clamp(x[:, 6], 0, 5)
    x[:, 7] = torch.clamp(x[:, 7], 0, 1)
    x[:, 8] = torch.clamp(x[:, 8], 0, 1)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.num_atoms = num_atoms
    data.num_motifs = int(num_motifs)  # 标量 int，Batch 后会合并成 [B]
    data.mol_bond_count = mol_bond_count
    data.atom_labels = x[:num_atoms, 0].long()

    data.is_graph_node = torch.zeros(x.size(0), dtype=torch.bool)
    data.is_graph_node[graph_idx] = True
    data.is_motif_node = torch.zeros(x.size(0), dtype=torch.bool)
    data.is_motif_node[num_atoms:num_atoms + num_motifs] = True

    # 子图信息（严格三元组，局部索引 & 形状规范）
    data.motif_subgraphs = motif_subgraphs

    return data

# #测试
# test_smiles = "O=c1n(CCO)c2ccccc2n1CCO"
# data = smiles_to_graph(test_smiles)
# if data is not None:
#     print("Num atoms:", data.num_atoms)
#     print("Num motifs:", data.num_motifs)
#     print("Node features shape:", data.x.shape)
#     print("Edge index shape:", data.edge_index.shape)
#     print("Edge attr shape:", data.edge_attr.shape)
#     print("Graph node count:", data.is_graph_node.sum().item())
#     mol = Chem.MolFromSmiles(test_smiles)
#     motifs = get_motifs(mol)
#     print("Motif SMILES:")
#     for m, _ in motifs:
#         print(Chem.MolToSmiles(m))
#     if data.num_motifs > 0:
#         print("First motif feature:", data.x[data.num_atoms].tolist())
# else:
#     print("Data is None")

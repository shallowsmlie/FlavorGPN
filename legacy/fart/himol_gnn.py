import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops
from torch_geometric.nn import MessagePassing, global_mean_pool
from Model.GraphMVP import GINConv, AtomEncoder, BondEncoder, GNN  # 你的类
from rdkit import Chem
from rdkit.Chem import BRICS, rdMolDescriptors  # 模体分解
import torch_geometric.data as data


class MotifDecomposer:
    """HiMol 模体分解 (Fig.1: SMILES → motifs)"
    """

    @staticmethod
    def decompose(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return []
        # BRICS 分解 (化学规则，避免破坏结构)
        frags = list(BRICS.BRICSDecompose(mol))
        motifs = []
        for frag in frags:
            # 简化：每个 frag 作为 motif (实际加最小环过滤)
            motif_smiles = Chem.MolToSmiles(frag)
            motifs.append(motif_smiles)
        # 加最小环作为额外 motif (Fig.1 示例环)
        rings = rdMolDescriptors.CalcNumRings(mol)
        if rings > 0:
            motifs.append('c1ccccc1')  # 苯环示例，实际用 ring_info
        return list(set(motifs))  # 去重, ~5-10


class HMGNNGNNGraphPred(nn.Module):
    """GM-HiMol: 你的 GNNGraphPred + HiMol 层次 (Ha, Hm, Hg)"
    """

    def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0., graph_pooling="mean", gnn_type="gin"):
        super().__init__()
        self.gnn = GNN(num_layer, emb_dim, JK, drop_ratio, gnn_type)  # 你的 GNN
        self.graph_pooling = graph_pooling
        if graph_pooling == "mean":
            self.pool = global_mean_pool
        # 新：模体/图级投影 (Fig.1: Hm, Hg)
        self.motif_proj = nn.Linear(emb_dim, emb_dim)
        self.graph_proj = nn.Linear(emb_dim, emb_dim)
        self.pool = global_mean_pool  # 你的池化

    def forward(self, batch_data):
        # 1. 模体分解 (batch 处理，预存 data.motifs 或实时)
        if not hasattr(batch_data, 'smiles'):  # ZINC 无 SMILES，用 dummy
            num_graphs = batch_data.num_graphs
            motifs_list = [['c1ccccc1'] for _ in range(num_graphs)]  # dummy 1 motif
        else:
            motifs_list = [MotifDecomposer.decompose(smiles) for smiles in batch_data.smiles]

        x, edge_index, edge_attr, batch = batch_data.x, batch_data.edge_index, batch_data.edge_attr, batch_data.batch

        # 2. 图增强 Ĝ (Fig.1: 加 motif/图级节点 + 边)
        num_atoms = x.size(0)
        num_motifs_total = sum(len(m) for m in motifs_list)
        num_graphs = batch_data.num_graphs
        total_nodes = num_atoms + num_motifs_total + num_graphs  # + 图级节点

        # 扩展 x: 原原子 + 模体 (零 init) + 图级 (零)
        x_aug = torch.zeros(total_nodes, x.size(1), device=x.device, dtype=x.dtype)
        x_aug[:num_atoms] = x
        # 模体初始: avg 原子 emb (简化, 实际用 motif 子图 emb)
        motif_start = num_atoms
        atom_emb = self.gnn.atom_encoder(x)  # 先 emb 原子
        for g_id, motifs in enumerate(motifs_list):
            for m_id, m_smiles in enumerate(motifs):
                # 简化: 模体 emb = 原子 avg (实际 RDKit 子图 featurize)
                x_aug[motif_start] = atom_emb[batch == g_id].mean(0)  # avg 该图原子
                motif_start += 1
        graph_start = motif_start
        x_aug[graph_start:] = 0  # 图级零 init

        # 扩展 edge_index: 原边 + 原子-motif 边 + motif-图级边
        edge_index_aug = edge_index.clone()
        new_edges = []
        motif_offset = 0
        for g_id in range(num_graphs):
            g_atoms = (batch == g_id).nonzero().squeeze()  # 该图原子索引
            g_motifs = len(motifs_list[g_id])
            # 原子-motif 边 (全连, 简化; 实际基于连接)
            for a in g_atoms:
                for m in range(g_motifs):
                    new_edges.append([a.item(), motif_offset + m])
                    new_edges.append([motif_offset + m, a.item()])  # 无向
            # motif-图级边 (全连)
            g_graph_node = graph_start + g_id
            for m in range(g_motifs):
                new_edges.append([motif_offset + m, g_graph_node])
                new_edges.append([g_graph_node, motif_offset + m])
            motif_offset += g_motifs
        new_edges = torch.tensor(new_edges).t().to(edge_index.device)
        edge_index_aug = torch.cat([edge_index_aug, new_edges], dim=1)

        # 扩展 edge_attr: 原 + 新边 attr (零无键)
        if len(edge_attr.shape) == 1:
            new_attr_size = new_edges.shape[1] * 2  # 双向
            new_edge_attr = torch.zeros(new_attr_size, dtype=edge_attr.dtype, device=edge_attr.device)
        else:
            new_attr_size = new_edges.shape[1] * 2
            new_edge_attr = torch.zeros(new_attr_size, edge_attr.shape[1], dtype=edge_attr.dtype,
                                        device=edge_attr.device)
        edge_attr_aug = torch.cat([edge_attr, new_edge_attr], dim=0)

        # 3. GNN 传播 (你的 GIN on Ĝ)
        node_rep = self.gnn(x_aug, edge_index_aug, edge_attr_aug)

        # 4. 层次表示 (Fig.1: Ha, Hm, Hg)
        ha = node_rep[:num_atoms]  # 原子级 (原)
        hm = self.motif_proj(node_rep[num_atoms:graph_start])  # 模体级
        hg_list = []
        for g_id in range(num_graphs):
            g_mask = batch == g_id
            g_hm = hm[torch.cumsum(torch.tensor([len(m) for m in motifs_list[:g_id + 1]], device=hm.device))[-1] - len(
                motifs_list[g_id]):]  # 该图 hm (简化 cumsum offset)
            hg = self.graph_proj(g_hm.mean(0))  # avg motif → Hg
            hg_list.append(hg)
        hg = torch.stack(hg_list)  # [num_graphs, emb_dim]

        # 池化 (你的, 但用 Hg)
        graph_rep = self.pool(hg, batch[:num_graphs]) if self.graph_pooling == "mean" else hg  # fallback hg
        return graph_rep  # 下游 MLP 用

    def from_pretrained(self, model_file):
        # 你的原方法, partial
        print(f"Loading from {model_file} ...")
        state_dict = torch.load(model_file, map_location="cpu")
        self.gnn.load_state_dict(state_dict, strict=False)
        return self
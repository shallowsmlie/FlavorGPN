from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import DataStructs
from sklearn.metrics import f1_score, hamming_loss, roc_auc_score

from src.flavorgpn.paths import PROJECT_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SMILES_COLUMN = "Canonicalized SMILES"
LABEL_COLUMNS = ["bitter", "sour", "sweet", "umami"]
BIN_LABELS = ["<0.3", "0.3-0.5", "0.5-0.7", ">=0.7"]


@dataclass
class PreparedMolecule:
    row_index: int
    smiles: str
    labels: np.ndarray
    fingerprint: object
    graph: object


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def make_morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None

    try:
        from rdkit.Chem import rdFingerprintGenerator

        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius,
            fpSize=n_bits,
        )
        return generator.GetFingerprint(mol)
    except Exception:
        from rdkit.Chem import AllChem

        return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def build_training_fingerprints(
    train_smiles: Iterable[str],
    radius: int = 2,
    n_bits: int = 2048,
):
    fingerprints = []
    skipped = 0
    for smiles in train_smiles:
        fp = make_morgan_fingerprint(smiles, radius=radius, n_bits=n_bits)
        if fp is None:
            skipped += 1
            continue
        fingerprints.append(fp)

    if not fingerprints:
        raise ValueError("No valid training fingerprints were generated.")
    return fingerprints, skipped


def max_tanimoto_similarities(target_fingerprints, training_fingerprints) -> np.ndarray:
    max_sims = []
    for fp in target_fingerprints:
        sims = DataStructs.BulkTanimotoSimilarity(fp, training_fingerprints)
        max_sims.append(max(sims) if sims else np.nan)
    return np.asarray(max_sims, dtype=float)


def assign_similarity_bins(similarities: Iterable[float]) -> list[str]:
    groups = []
    for sim in similarities:
        if sim < 0.3:
            groups.append("<0.3")
        elif sim < 0.5:
            groups.append("0.3-0.5")
        elif sim < 0.7:
            groups.append("0.5-0.7")
        else:
            groups.append(">=0.7")
    return groups


def safe_macro_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    per_label_auc = []
    for label_idx in range(y_true.shape[1]):
        column = y_true[:, label_idx]
        if np.unique(column).size < 2:
            continue
        per_label_auc.append(roc_auc_score(column, y_prob[:, label_idx]))

    if not per_label_auc:
        return float("nan")
    return float(np.mean(per_label_auc))


def evaluate_by_similarity_bin(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_similarities: np.ndarray,
    decision_threshold: float = 0.5,
) -> list[dict[str, float | int | str]]:
    y_pred = (y_prob >= decision_threshold).astype(int)
    bin_assignments = np.asarray(assign_similarity_bins(max_similarities))
    rows = []

    for bin_label in BIN_LABELS:
        mask = bin_assignments == bin_label
        n_samples = int(mask.sum())
        if n_samples == 0:
            rows.append(
                {
                    "Max Tanimoto to training set": bin_label,
                    "n": 0,
                    "Macro-F1": float("nan"),
                    "Micro-F1": float("nan"),
                    "AUC-ROC": float("nan"),
                    "Hamming Loss": float("nan"),
                }
            )
            continue

        rows.append(
            {
                "Max Tanimoto to training set": bin_label,
                "n": n_samples,
                "Macro-F1": float(
                    f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)
                ),
                "Micro-F1": float(
                    f1_score(y_true[mask], y_pred[mask], average="micro", zero_division=0)
                ),
                "AUC-ROC": safe_macro_auc(y_true[mask], y_prob[mask]),
                "Hamming Loss": float(hamming_loss(y_true[mask], y_pred[mask])),
            }
        )

    return rows


def detect_checkpoint_backbone(state_dict: dict) -> str:
    keys = state_dict.keys()
    if any(".subgraph_gnn." in key or ".attention." in key for key in keys):
        return "enhanced"
    return "plain"


def load_fart_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_columns = [SMILES_COLUMN, *LABEL_COLUMNS]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing required columns: {missing}")
    return df


def prepare_molecules_for_prediction(
    df: pd.DataFrame,
    radius: int,
    n_bits: int,
) -> tuple[list[PreparedMolecule], dict[str, int]]:
    from src.flavorgpn.data.smiles_to_graph import smiles_to_graph

    prepared = []
    skipped_invalid_fp = 0
    skipped_invalid_graph = 0

    for row_index, row in df.iterrows():
        smiles = row[SMILES_COLUMN]
        fingerprint = make_morgan_fingerprint(smiles, radius=radius, n_bits=n_bits)
        if fingerprint is None:
            skipped_invalid_fp += 1
            continue

        graph = smiles_to_graph(smiles)
        if graph is None:
            skipped_invalid_graph += 1
            continue

        labels = row[LABEL_COLUMNS].to_numpy(dtype=float)
        prepared.append(
            PreparedMolecule(
                row_index=int(row_index),
                smiles=str(smiles),
                labels=labels,
                fingerprint=fingerprint,
                graph=graph,
            )
        )

    skipped = {
        "invalid_fingerprint": skipped_invalid_fp,
        "invalid_graph": skipped_invalid_graph,
    }
    return prepared, skipped


def predict_probabilities(
    graphs,
    checkpoint_path: Path,
    batch_size: int,
    device_name: str,
) -> np.ndarray:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import Batch
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import global_mean_pool

    from src.flavorgpn.models.graphmvp import AtomEncoder, GINConv, GNNGraphPred

    class CheckpointFlavorClassifier(nn.Module):
        def __init__(self, pretrained_gnn, num_classes: int):
            super().__init__()
            self.gnn = pretrained_gnn
            self.classifier = nn.Sequential(
                nn.Linear(300, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.0),
                nn.Linear(64, num_classes),
            )

        def forward(self, data):
            graph_embedding = self.gnn(data)
            return self.classifier(graph_embedding)

    class _SubgraphGIN(nn.Module):
        def __init__(self, emb_dim: int, num_layers: int = 2):
            super().__init__()
            self.gnns = nn.ModuleList(
                [GINConv(emb_dim, aggr="add") for _ in range(num_layers)]
            )
            self.batch_norms = nn.ModuleList(
                [nn.BatchNorm1d(emb_dim) for _ in range(num_layers)]
            )

        def forward(self, x, edge_index, edge_attr, batch):
            h = x
            for i, gnn in enumerate(self.gnns):
                h = gnn(h, edge_index, edge_attr)
                h = self.batch_norms[i](h)
                h = F.relu(h)
            return global_mean_pool(h, batch)

    class _EnhancedGNN(nn.Module):
        def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0.0):
            super().__init__()
            if num_layer < 2:
                raise ValueError("Number of GNN layers must be greater than 1.")
            self.drop_ratio = drop_ratio
            self.num_layer = num_layer
            self.JK = JK
            self.atom_encoder = AtomEncoder(emb_dim)
            self.gnns = nn.ModuleList(
                [GINConv(emb_dim, aggr="add") for _ in range(num_layer)]
            )
            self.batch_norms = nn.ModuleList(
                [nn.BatchNorm1d(emb_dim) for _ in range(num_layer)]
            )
            self.subgraph_gnn = _SubgraphGIN(emb_dim, num_layers=2)
            self.attention = nn.Sequential(
                nn.Linear(emb_dim * 2, emb_dim),
                nn.ReLU(),
                nn.Linear(emb_dim, 1),
                nn.Sigmoid(),
            )

        def forward(self, data):
            x, edge_index, edge_attr, batch = (
                data.x,
                data.edge_index,
                data.edge_attr,
                data.batch,
            )
            x = self.atom_encoder(x)
            h_list = [x]
            for layer in range(self.num_layer):
                h = self.gnns[layer](h_list[layer], edge_index, edge_attr)
                h = self.batch_norms[layer](h)
                h = F.dropout(
                    h if layer == self.num_layer - 1 else F.relu(h),
                    self.drop_ratio,
                    training=self.training,
                )
                h_list.append(h)

            if self.JK == "last":
                node_rep = h_list[-1]
            elif self.JK == "concat":
                node_rep = torch.cat(h_list, dim=1)
            elif self.JK == "max":
                node_rep = torch.max(torch.stack(h_list), dim=0)[0]
            elif self.JK == "sum":
                node_rep = torch.sum(torch.stack(h_list), dim=0)
            else:
                raise ValueError(f"Unsupported JK mode: {self.JK}")

            batch_size = int(batch.max().item()) + 1
            atom_mask = (~data.is_graph_node) & (~data.is_motif_node)
            graph_rep = global_mean_pool(
                node_rep[atom_mask],
                batch[atom_mask],
                size=batch_size,
            )

            if hasattr(data, "num_motifs"):
                num_motifs = data.num_motifs.to(x.device).long().view(-1)
            else:
                num_motifs = torch.zeros(batch_size, device=x.device, dtype=torch.long)
            cum_motifs = torch.cat(
                [
                    torch.zeros(1, device=x.device, dtype=torch.long),
                    torch.cumsum(num_motifs, dim=0),
                ],
                dim=0,
            )
            ptr = data.ptr.to(x.device)

            def _is_int_like(value):
                return isinstance(value, (int, np.integer)) or (
                    isinstance(value, float) and float(value).is_integer()
                )

            def _flatten_keep_order(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.view(-1).tolist()
                if isinstance(obj, np.ndarray):
                    return obj.reshape(-1).tolist()
                if isinstance(obj, (list, tuple)):
                    out = []
                    for item in obj:
                        if isinstance(item, (list, tuple, np.ndarray, torch.Tensor)):
                            out.extend(_flatten_keep_order(item))
                        else:
                            out.append(item)
                    return out
                return [obj]

            def _coerce_edge_index(obj):
                if isinstance(obj, torch.Tensor):
                    t = obj.long()
                    if t.ndim == 2 and t.shape[0] == 2:
                        return t
                    if t.ndim == 2 and t.shape[1] == 2:
                        return t.t().contiguous()
                    obj = t.cpu().tolist()
                if isinstance(obj, (list, tuple)):
                    src, dst = [], []
                    for item in obj:
                        pair = item.view(-1).tolist() if isinstance(item, torch.Tensor) else item
                        if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) < 2:
                            continue
                        u, v = pair[0], pair[1]
                        if _is_int_like(u) and _is_int_like(v):
                            src.append(int(u))
                            dst.append(int(v))
                    if src:
                        return torch.tensor([src, dst], dtype=torch.long)
                return torch.empty((2, 0), dtype=torch.long)

            def _coerce_edge_attr(obj, edge_count):
                if obj is None:
                    return torch.zeros((edge_count, 3), dtype=torch.long)
                try:
                    t = torch.as_tensor(obj, dtype=torch.long)
                except Exception:
                    return torch.zeros((edge_count, 3), dtype=torch.long)
                if t.ndim == 2 and t.shape == (edge_count, 3):
                    pass
                elif t.ndim == 2 and t.shape == (3, edge_count):
                    t = t.t().contiguous()
                elif t.ndim == 1 and t.numel() == 3 and edge_count == 1:
                    t = t.view(1, 3)
                else:
                    return torch.zeros((edge_count, 3), dtype=torch.long)
                t[:, 0] = torch.clamp(t[:, 0], 0, 4)
                t[:, 1] = torch.clamp(t[:, 1], 0, 5)
                t[:, 2] = torch.clamp(t[:, 2], 0, 1)
                return t

            motif_reps = torch.zeros(batch_size, node_rep.size(1), device=x.device)
            flat_motif_list = getattr(data, "motif_subgraphs", [])
            if flat_motif_list and isinstance(flat_motif_list[0], list):
                flat_motif_list = [
                    motif
                    for graph_motifs in flat_motif_list
                    for motif in graph_motifs
                ]

            for graph_idx in range(batch_size):
                start_idx = int(cum_motifs[graph_idx].item())
                end_idx = int(cum_motifs[graph_idx + 1].item())
                this_graph_motifs = flat_motif_list[start_idx:end_idx]
                if not this_graph_motifs:
                    continue

                node_offset = int(ptr[graph_idx].item())
                batch_motif_reps = []
                for item in this_graph_motifs:
                    if not isinstance(item, (list, tuple)) or len(item) < 2:
                        continue
                    atoms_local = item[0]
                    edge_index_obj = item[1]
                    edge_attr_obj = item[2] if len(item) >= 3 else None

                    edge_index_t = _coerce_edge_index(edge_index_obj)
                    edge_attr_t = _coerce_edge_attr(edge_attr_obj, edge_index_t.shape[1])

                    atoms_seq = [
                        int(value)
                        for value in _flatten_keep_order(atoms_local)
                        if _is_int_like(value)
                    ]
                    if not atoms_seq:
                        continue

                    global_list = [value + node_offset for value in atoms_seq]
                    keep_pos = [
                        pos
                        for pos, global_idx in enumerate(global_list)
                        if 0 <= global_idx < node_rep.size(0)
                    ]
                    if not keep_pos:
                        continue
                    old_to_new = {old: new for new, old in enumerate(keep_pos)}
                    kept_global_idx = torch.tensor(
                        [global_list[pos] for pos in keep_pos],
                        dtype=torch.long,
                        device=x.device,
                    )
                    sub_nodes = node_rep[kept_global_idx]

                    if edge_index_t.numel() == 0:
                        new_edge_index = torch.empty((2, 0), dtype=torch.long, device=x.device)
                        new_edge_attr = torch.empty((0, 3), dtype=torch.long, device=x.device)
                    else:
                        keep_set = set(keep_pos)
                        new_src, new_dst, new_attrs = [], [], []
                        for col in range(edge_index_t.shape[1]):
                            u_old = int(edge_index_t[0, col].item())
                            v_old = int(edge_index_t[1, col].item())
                            if u_old in keep_set and v_old in keep_set:
                                new_src.append(old_to_new[u_old])
                                new_dst.append(old_to_new[v_old])
                                new_attrs.append(edge_attr_t[col].tolist())
                        if new_src:
                            new_edge_index = torch.tensor(
                                [new_src, new_dst],
                                dtype=torch.long,
                                device=x.device,
                            )
                            new_edge_attr = torch.tensor(
                                new_attrs,
                                dtype=torch.long,
                                device=x.device,
                            )
                        else:
                            new_edge_index = torch.empty((2, 0), dtype=torch.long, device=x.device)
                            new_edge_attr = torch.empty((0, 3), dtype=torch.long, device=x.device)

                    sub_batch = torch.zeros(
                        sub_nodes.size(0),
                        dtype=torch.long,
                        device=x.device,
                    )
                    sub_rep = self.subgraph_gnn(
                        sub_nodes,
                        new_edge_index,
                        new_edge_attr,
                        sub_batch,
                    )
                    batch_motif_reps.append(sub_rep)

                if batch_motif_reps:
                    motif_reps[graph_idx] = torch.stack(batch_motif_reps, dim=0).mean(dim=0).squeeze(0)

            combined_rep = torch.cat([graph_rep, motif_reps], dim=1)
            attn_weights = self.attention(combined_rep)
            return graph_rep * (1 - attn_weights) + motif_reps * attn_weights

    class _EnhancedGNNGraphPred(nn.Module):
        def __init__(self, num_layer, emb_dim, JK="last", drop_ratio=0.1):
            super().__init__()
            self.gnn = _EnhancedGNN(num_layer, emb_dim, JK=JK, drop_ratio=drop_ratio)

        def forward(self, data):
            return self.gnn(data)

    def enhanced_collate_fn(batch):
        batch_data = Batch.from_data_list(batch)
        batch_data.motif_subgraphs = [
            motif for data in batch for motif in data.motif_subgraphs
        ]
        return batch_data

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    state_dict = torch.load(checkpoint_path, map_location=device)
    backbone_type = detect_checkpoint_backbone(state_dict)
    if backbone_type == "enhanced":
        backbone = _EnhancedGNNGraphPred(
            num_layer=5,
            emb_dim=300,
            JK="last",
            drop_ratio=0.1,
        )
        collate_fn = enhanced_collate_fn
    else:
        backbone = GNNGraphPred(
            num_layer=5,
            emb_dim=300,
            JK="last",
            drop_ratio=0.1,
            graph_pooling="mean",
            gnn_type="gin",
        )
        collate_fn = None

    model = CheckpointFlavorClassifier(backbone, num_classes=len(LABEL_COLUMNS)).to(device)
    model.load_state_dict(state_dict, strict=backbone_type == "enhanced")
    model.eval()

    loader = DataLoader(
        graphs,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    probs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            probs.append(torch.sigmoid(logits).cpu().numpy())

    return np.vstack(probs)


def write_results(
    rows: list[dict[str, float | int | str]],
    per_molecule_df: pd.DataFrame,
    output_dir: Path,
    split_name: str,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"fart_ad_{split_name}_metrics.csv"
    per_molecule_path = output_dir / f"fart_ad_{split_name}_per_molecule.csv"

    pd.DataFrame(rows).to_csv(metrics_path, index=False, float_format="%.4f")
    per_molecule_df.to_csv(per_molecule_path, index=False, float_format="%.6f")
    return metrics_path, per_molecule_path


def run_split_analysis(
    split_name: str,
    split_csv: Path,
    training_fingerprints,
    checkpoint_path: Path,
    output_dir: Path,
    radius: int,
    n_bits: int,
    batch_size: int,
    device: str,
    decision_threshold: float,
) -> pd.DataFrame:
    df = load_fart_csv(split_csv)
    prepared, skipped = prepare_molecules_for_prediction(
        df,
        radius=radius,
        n_bits=n_bits,
    )
    if not prepared:
        raise ValueError(f"No valid molecules prepared for split: {split_name}")

    labels = np.vstack([item.labels for item in prepared])
    fingerprints = [item.fingerprint for item in prepared]
    max_sims = max_tanimoto_similarities(fingerprints, training_fingerprints)
    probs = predict_probabilities(
        [item.graph for item in prepared],
        checkpoint_path=checkpoint_path,
        batch_size=batch_size,
        device_name=device,
    )

    rows = evaluate_by_similarity_bin(
        labels,
        probs,
        max_sims,
        decision_threshold=decision_threshold,
    )

    per_molecule_data = {
        "row_index": [item.row_index for item in prepared],
        "smiles": [item.smiles for item in prepared],
        "max_tanimoto_to_training": max_sims,
        "ad_group": assign_similarity_bins(max_sims),
    }
    for label_idx, label in enumerate(LABEL_COLUMNS):
        per_molecule_data[f"true_{label}"] = labels[:, label_idx]
        per_molecule_data[f"prob_{label}"] = probs[:, label_idx]
        per_molecule_data[f"pred_{label}"] = (
            probs[:, label_idx] >= decision_threshold
        ).astype(int)

    per_molecule_df = pd.DataFrame(per_molecule_data)
    metrics_path, per_molecule_path = write_results(
        rows,
        per_molecule_df,
        output_dir=output_dir,
        split_name=split_name,
    )

    metrics_df = pd.DataFrame(rows)
    print(f"\n[{split_name}] skipped molecules: {skipped}")
    print(f"[{split_name}] metrics saved to: {metrics_path}")
    print(f"[{split_name}] per-molecule AD data saved to: {per_molecule_path}")
    print(metrics_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return metrics_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tanimoto similarity-based applicability domain analysis for the "
            "FART flavor dataset."
        )
    )
    parser.add_argument("--train-csv", default="data/processed/fart/processed_fart_train.csv")
    parser.add_argument("--val-csv", default="data/processed/fart/processed_fart_val.csv")
    parser.add_argument("--test-csv", default="data/processed/fart/processed_fart_test.csv")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/fart_best_flavor_classifier.pth")
    parser.add_argument("--output-dir", default="artifacts/results/ad_analysis")
    parser.add_argument("--split", choices=["val", "test", "both"], default="test")
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n-bits", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_csv = resolve_path(args.train_csv)
    val_csv = resolve_path(args.val_csv)
    test_csv = resolve_path(args.test_csv)
    checkpoint_path = resolve_path(args.checkpoint)
    output_dir = resolve_path(args.output_dir)

    train_df = load_fart_csv(train_csv)
    training_fingerprints, skipped_train = build_training_fingerprints(
        train_df[SMILES_COLUMN],
        radius=args.radius,
        n_bits=args.n_bits,
    )
    print(f"Training fingerprints: {len(training_fingerprints)}")
    print(f"Skipped invalid training fingerprints: {skipped_train}")
    print(f"Checkpoint: {checkpoint_path}")

    if args.split in ("val", "both"):
        run_split_analysis(
            "val",
            val_csv,
            training_fingerprints,
            checkpoint_path,
            output_dir,
            radius=args.radius,
            n_bits=args.n_bits,
            batch_size=args.batch_size,
            device=args.device,
            decision_threshold=args.decision_threshold,
        )

    if args.split in ("test", "both"):
        run_split_analysis(
            "test",
            test_csv,
            training_fingerprints,
            checkpoint_path,
            output_dir,
            radius=args.radius,
            n_bits=args.n_bits,
            batch_size=args.batch_size,
            device=args.device,
            decision_threshold=args.decision_threshold,
        )


if __name__ == "__main__":
    main()

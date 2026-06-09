import numpy as np

from src.flavorgpn.evaluation.applicability_domain import (
    BIN_LABELS,
    assign_similarity_bins,
    detect_checkpoint_backbone,
    evaluate_by_similarity_bin,
    resolve_path,
)
from src.flavorgpn.paths import PROJECT_ROOT


def test_assign_similarity_bins_uses_expected_intervals():
    similarities = np.array([0.0, 0.2999, 0.3, 0.5, 0.6999, 0.7, 1.0])

    groups = assign_similarity_bins(similarities)

    assert groups == [
        "<0.3",
        "<0.3",
        "0.3-0.5",
        "0.5-0.7",
        "0.5-0.7",
        ">=0.7",
        ">=0.7",
    ]


def test_evaluate_by_similarity_bin_reports_metrics_for_each_group():
    y_true = np.array(
        [
            [1, 0],
            [0, 1],
            [1, 0],
            [0, 1],
            [1, 0],
            [0, 1],
            [1, 0],
            [0, 1],
        ]
    )
    y_prob = np.array(
        [
            [0.9, 0.1],
            [0.1, 0.9],
            [0.8, 0.2],
            [0.2, 0.8],
            [0.9, 0.1],
            [0.1, 0.9],
            [0.8, 0.2],
            [0.2, 0.8],
        ]
    )
    max_sim = np.array([0.2, 0.25, 0.35, 0.4, 0.6, 0.65, 0.8, 0.9])

    rows = evaluate_by_similarity_bin(y_true, y_prob, max_sim)

    assert [row["Max Tanimoto to training set"] for row in rows] == BIN_LABELS
    assert [row["n"] for row in rows] == [2, 2, 2, 2]
    assert all(row["Macro-F1"] == 1.0 for row in rows)
    assert all(row["Micro-F1"] == 1.0 for row in rows)
    assert all(row["Hamming Loss"] == 0.0 for row in rows)


def test_evaluate_by_similarity_bin_reports_empty_groups():
    y_true = np.array([[1, 0], [0, 1]])
    y_prob = np.array([[0.9, 0.1], [0.1, 0.9]])
    max_sim = np.array([0.8, 0.9])

    rows = evaluate_by_similarity_bin(y_true, y_prob, max_sim)

    assert [row["n"] for row in rows] == [0, 0, 0, 2]
    assert np.isnan(rows[0]["Macro-F1"])
    assert rows[-1]["Macro-F1"] == 1.0


def test_evaluate_by_similarity_bin_handles_groups_without_auc():
    y_true = np.array([[1, 0], [1, 0]])
    y_prob = np.array([[0.9, 0.1], [0.8, 0.2]])
    max_sim = np.array([0.8, 0.9])

    rows = evaluate_by_similarity_bin(y_true, y_prob, max_sim)
    very_high = rows[-1]

    assert very_high["n"] == 2
    assert np.isnan(very_high["AUC-ROC"])


def test_detect_checkpoint_backbone_from_state_dict_keys():
    assert detect_checkpoint_backbone({"gnn.gnn.subgraph_gnn.gnns.0.eps": object()}) == "enhanced"
    assert detect_checkpoint_backbone({"gnn.gnn.gnns.0.eps": object()}) == "plain"


def test_resolve_path_uses_project_root_for_relative_paths():
    assert resolve_path("data/processed/fart/processed_fart_train.csv") == (
        PROJECT_ROOT / "data" / "processed" / "fart" / "processed_fart_train.csv"
    )

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"
RESULTS_DIR = ARTIFACTS_DIR / "results"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
REINVENT4_DIR = THIRD_PARTY_DIR / "REINVENT4" / "REINVENT4-main"
REINVENT4_MOL2MOL_PRIOR = REINVENT4_DIR / "priors" / "mol2mol_high_similarity.prior"

FLAVORMINER_RAW_XLSX = RAW_DATA_DIR / "flavorminer" / "LabelDataBase.xlsx"
FLAVORMINER_GRAPH_DATA = PROCESSED_DATA_DIR / "flavorminer" / "data_list.pt"
FART_TRAIN_CSV = PROCESSED_DATA_DIR / "fart" / "processed_fart_train.csv"
FART_VAL_CSV = PROCESSED_DATA_DIR / "fart" / "processed_fart_val.csv"
FART_TEST_CSV = PROCESSED_DATA_DIR / "fart" / "processed_fart_test.csv"
ZINC_SMILES_CSV = RAW_DATA_DIR / "zinc" / "zinc_smiles.csv"

GRAPHMVP_PRETRAINED = CHECKPOINT_DIR / "pretraining" / "pretraining_model.pth"
FART_MSP_PRETRAINED = CHECKPOINT_DIR / "pretraining" / "pretrained_msp_F100.pth"
FLAVORMINER_MSP_PRETRAINED = (
    CHECKPOINT_DIR / "pretraining" / "pretrained_msp_label_flavor.pth"
)
FART_BEST_CHECKPOINT = CHECKPOINT_DIR / "fart_best_flavor_classifier.pth"
FLAVORMINER_BEST_CHECKPOINT = CHECKPOINT_DIR / "flavorminer_best_flavor_classifier.pth"


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)

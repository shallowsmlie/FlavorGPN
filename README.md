# FlavorGPN / Multi-label Flavor

This repository contains the code and experiment assets used for multi-label molecular flavor prediction.

## Project Layout

- `src/flavorgpn/`: reusable project code
  - `models/`: GraphMVP backbone and flavor classifiers
  - `data/`: SMILES-to-graph conversion utilities
  - `augmentation/`: molecule and graph augmentation methods
  - `losses/`: loss functions
  - `evaluation/`: evaluation experiments, including FART applicability-domain analysis
  - `paths.py`: central project paths
- `scripts/`: runnable experiment entry points
- `tests/`: lightweight regression tests
- `data/`: raw, processed, generated, and external datasets
- `artifacts/`: checkpoints and experiment outputs
- `legacy/`: old, exploratory, or inactive experiment files kept for reference
- `third_party/`: vendored external code, including REINVENT4

Compatibility wrappers remain in the old top-level folders (`Model/`, `Loss/`, `FlavorMinerWork/`, `MutiLabel/`, `FART/`) so older imports continue to work while new code should import from `src.flavorgpn`.

## Common Commands

Run the FART applicability-domain analysis:

```powershell
.\venv\Scripts\python.exe FART\applicability_domain_analysis.py --split test --device cpu --batch-size 128
```

Run the main active training scripts:

```powershell
.\venv\Scripts\python.exe scripts\train_fart.py
.\venv\Scripts\python.exe scripts\train_fart_augmented.py
.\venv\Scripts\python.exe scripts\train_flavorminer.py
```

Run tests:

```powershell
.\venv\Scripts\python.exe -m pytest tests -q
```

## Important Paths

- FART splits: `data/processed/fart/`
- FlavorMiner raw Excel: `data/raw/flavorminer/LabelDataBase.xlsx`
- FlavorMiner graph cache: `data/processed/flavorminer/data_list.pt`
- ZINC raw CSV: `data/raw/zinc/zinc_smiles.csv`
- ZINC graph cache: `data/processed/zinc/zinc_graph_data.pt`
- Checkpoints: `artifacts/checkpoints/`
- Applicability-domain results: `artifacts/results/ad_analysis/`

## Notes

Files in `legacy/` are preserved for traceability but are not the preferred entry points after this cleanup. If a legacy experiment needs to be revived, migrate it into `scripts/` and update its imports to `src.flavorgpn`.

# SERS-MambaMIL

This repository provides an anonymized implementation of SERS-MambaMIL for patient-level serum SERS spectral sequence mining.

## Contents

- `src/sers_mambamil_train.py`: patient-level CNN-Mamba-MIL training and out-of-fold evaluation.
- `src/sers_mambamil_results.py`: result-table loading and figure generation.
- `results/`: reported summary, ablation, and baseline-comparison tables.

## Data

The clinical serum SERS dataset is not included because it contains non-public patient-level measurements. To run training, place the data file under `data/` or set the environment variable `SERS_MAMBAMIL_DATA_DIR`.

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

Generate figures from the included result tables:

```bash
python src/sers_mambamil_results.py
```

Run model training after preparing the non-public data file:

```bash
python src/sers_mambamil_train.py --tasks bm,her2,tri
```

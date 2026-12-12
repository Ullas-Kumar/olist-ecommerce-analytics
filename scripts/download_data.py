"""Download the Olist Brazilian E-Commerce dataset from Kaggle into data/.

Needs a Kaggle API token at %USERPROFILE%\\.kaggle\\kaggle.json
(Kaggle > Settings > API > Create New Token).

Usage:  python scripts/download_data.py
"""
from pathlib import Path

DATASET = "olistbr/brazilian-ecommerce"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    DATA_DIR.mkdir(exist_ok=True)
    api.dataset_download_files(DATASET, path=str(DATA_DIR), unzip=True)
    csvs = sorted(p.name for p in DATA_DIR.glob("*.csv"))
    print(f"Downloaded {len(csvs)} CSV files to {DATA_DIR}:")
    for name in csvs:
        print("  ", name)


if __name__ == "__main__":
    main()

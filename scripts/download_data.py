"""Download the MovieLens 100K dataset into data/ml-100k.

The dataset licence does not allow redistribution, so it is not committed
to this repository. Run this once before training:

    python scripts/download_data.py
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    target = DATA_DIR / "ml-100k"
    if (target / "u.data").exists():
        print(f"Dataset already present at {target}")
        return
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    DATA_DIR.mkdir(exist_ok=True)
    archive.extractall(DATA_DIR)
    print(f"Extracted to {target}")


if __name__ == "__main__":
    main()

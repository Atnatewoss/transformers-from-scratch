from pathlib import Path

ROOT_DIR = Path(__file__).parent
DATASET_PATH = ROOT_DIR / "data" / "tiny_corpus.csv"


def load_data():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        texts = f.read()
        return texts
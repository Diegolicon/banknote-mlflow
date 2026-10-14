"""Download, validação e divisão reproduzível do dataset UCI."""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip"
COLUMNS = ["variance", "skewness", "curtosis", "entropy", "class"]


def load_data(root):
    path = Path(root) / "data" / "data_banknote_authentication.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        path.write_bytes(archive.read("data_banknote_authentication.txt"))
    frame = pd.read_csv(path, header=None, names=COLUMNS)
    if frame.shape != (1372, 5) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Dataset UCI inesperado: formato, quantidade ou valores inválidos")
    if set(frame["class"].unique()) != {0, 1}:
        raise ValueError("Classes inválidas")
    if frame.groupby(COLUMNS[:-1])["class"].nunique().max() > 1:
        raise ValueError("Atributos idênticos com classes conflitantes")
    metadata = {"source": URL, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "original_rows": len(frame), "duplicates_removed": int(frame.duplicated().sum())}
    frame = frame.drop_duplicates().copy()
    frame["class"] = frame["class"].astype(int)
    return frame, metadata


def split_data(frame, seed=42):
    train_val, test = train_test_split(frame, test_size=0.20, stratify=frame["class"], random_state=seed)
    train, val = train_test_split(train_val, test_size=0.25, stratify=train_val["class"], random_state=seed)
    return {"train": train, "validation": val, "test": test}

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_preparation import (
    NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
    normalize_text,
    write_near_duplicate_report,
)

RAW = ROOT / "data/raw/Indonesia Political Hoax Dataset"
FILES = {
    "train": RAW / "combined_train.csv",
    "validation": RAW / "combined_val.csv",
    "test": RAW / "combined_test.csv",
}

parts = []
for split, path in FILES.items():
    df = pd.read_csv(path)
    df["text_norm"] = df["cleaned"].map(normalize_text)
    df["source_split"] = split
    parts.append(df[["text_norm", "label", "source_split"]])
all_df = pd.concat(parts, ignore_index=True)
all_df = all_df.drop_duplicates("text_norm").reset_index(drop=True)
texts = all_df["text_norm"].tolist()
labels = all_df["label"].astype(int).tolist()
source_splits = all_df["source_split"].astype(str).tolist()
print("Unique documents:", len(texts), flush=True)

vectorizer = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), min_df=2,
    max_features=150000, dtype=np.float32, sublinear_tf=True
)
X = vectorizer.fit_transform(texts)
print("TF-IDF shape:", X.shape, "nnz:", X.nnz, flush=True)

neighbor_count = min(10, len(texts))
if neighbor_count < 2:
    raise ValueError("At least two unique documents are required for near-duplicate detection")
nn = NearestNeighbors(
    metric="cosine", algorithm="brute", n_neighbors=neighbor_count, n_jobs=2
)
nn.fit(X)
distances, indices = nn.kneighbors(X, return_distance=True)
pairs = []
for i in range(len(texts)):
    for distance, j in zip(distances[i], indices[i]):
        if i == j or j <= i:
            continue
        similarity = 1.0 - float(distance)
        if similarity >= NEAR_DUPLICATE_SIMILARITY_THRESHOLD:
            a, b = all_df.iloc[i], all_df.iloc[j]
            pairs.append({
                "left_index": i, "right_index": int(j),
                "similarity": similarity,
                "left_label": int(a["label"]), "right_label": int(b["label"]),
                "left_split": a["source_split"], "right_split": b["source_split"],
                "left_text": a["text_norm"][:600], "right_text": b["text_norm"][:600],
            })

if pairs:
    pairs.sort(key=lambda row: row["similarity"], reverse=True)

report_path = ROOT / "reports/near_duplicate_candidates.csv"
_, manifest_path = write_near_duplicate_report(
    report_path, pairs, texts, labels, source_splits
)
print(f"Pairs >= {NEAR_DUPLICATE_SIMILARITY_THRESHOLD:.2f}:", len(pairs), flush=True)
if pairs:
    result = pd.DataFrame(pairs)
    print("Mixed-label pairs:", int((result.left_label != result.right_label).sum()), flush=True)
    print("Cross-split pairs:", int((result.left_split != result.right_split).sum()), flush=True)
print("Saved:", report_path, flush=True)
print("Manifest:", manifest_path, flush=True)

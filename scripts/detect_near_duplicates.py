from pathlib import Path
import re, unicodedata
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/Indonesia Political Hoax Dataset"
FILES = {
    "train": RAW / "combined_train.csv",
    "validation": RAW / "combined_val.csv",
    "test": RAW / "combined_test.csv",
}
def norm(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", value).strip()

parts = []
for split, path in FILES.items():
    df = pd.read_csv(path)
    df["text_norm"] = df["cleaned"].map(norm)
    df["source_split"] = split
    parts.append(df[["text_norm", "label", "source_split"]])
all_df = pd.concat(parts, ignore_index=True)
all_df = all_df.drop_duplicates("text_norm").reset_index(drop=True)
texts = all_df["text_norm"].tolist()
print("Unique documents:", len(texts), flush=True)

vectorizer = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), min_df=2,
    max_features=150000, dtype=np.float32, sublinear_tf=True
)
X = vectorizer.fit_transform(texts)
print("TF-IDF shape:", X.shape, "nnz:", X.nnz, flush=True)

nn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=10, n_jobs=2)
nn.fit(X)
distances, indices = nn.kneighbors(X, return_distance=True)
pairs = []
for i in range(len(texts)):
    for distance, j in zip(distances[i], indices[i]):
        if i == j or j <= i:
            continue
        similarity = 1.0 - float(distance)
        if similarity >= 0.95:
            a, b = all_df.iloc[i], all_df.iloc[j]
            pairs.append({
                "left_index": i, "right_index": int(j),
                "similarity": similarity,
                "left_label": int(a["label"]), "right_label": int(b["label"]),
                "left_split": a["source_split"], "right_split": b["source_split"],
                "left_text": a["text_norm"][:600], "right_text": b["text_norm"][:600],
            })
out = ROOT / "reports/near_duplicate_candidates.csv"
out.parent.mkdir(parents=True, exist_ok=True)
result = pd.DataFrame(pairs)
if not result.empty:
    result = result.drop_duplicates(["left_index", "right_index"]).sort_values("similarity", ascending=False)
result.to_csv(out, index=False)
print("Pairs >= 0.95:", len(result), flush=True)
if not result.empty:
    print("Mixed-label pairs:", int((result.left_label != result.right_label).sum()), flush=True)
    print("Cross-split pairs:", int((result.left_split != result.right_split).sum()), flush=True)
print("Saved:", out, flush=True)

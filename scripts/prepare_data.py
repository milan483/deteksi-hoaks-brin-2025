from pathlib import Path
import re
import unicodedata
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/Indonesia Political Hoax Dataset"
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data/processed"
FILES = {
    "train": RAW / "combined_train.csv",
    "validation": RAW / "combined_val.csv",
    "test": RAW / "combined_test.csv",
}
PRIORITY = {"train": 0, "validation": 1, "test": 2}

def normalize_text(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", value).strip()

parts = []
for split, path in FILES.items():
    df = pd.read_csv(path)
    if list(df.columns) != ["cleaned", "label"]:
        raise ValueError(f"Unexpected schema in {path.name}: {list(df.columns)}")
    if df["cleaned"].isna().any() or df["label"].isna().any():
        raise ValueError(f"Missing values in {path.name}")
    if not set(pd.to_numeric(df["label"], errors="coerce").unique()).issubset({0, 1}):
        raise ValueError(f"Unknown labels in {path.name}")
    df["text"] = df["cleaned"].map(normalize_text)
    df["label"] = df["label"].astype(int)
    df["original_split"] = split
    parts.append(df[["text", "label", "original_split"]])

all_rows = pd.concat(parts, ignore_index=True)
if (all_rows["text"].str.len() == 0).any():
    raise ValueError("Empty documents found after normalization")

label_conflicts = all_rows.groupby("text")["label"].nunique()
conflicting_texts = label_conflicts[label_conflicts > 1]
if not conflicting_texts.empty:
    raise ValueError(f"{len(conflicting_texts)} exact duplicate texts have conflicting labels")

# Keep one copy of each exact text, preserving the earliest official split.
unique = all_rows.drop_duplicates("text", keep="first").reset_index(drop=True)
unique["group_root"] = range(len(unique))

# Union near-duplicate candidates so related texts cannot cross data splits.
parent = list(range(len(unique)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(int(a)), find(int(b))
    if ra != rb:
        parent[max(ra, rb)] = min(ra, rb)

pairs_path = REPORTS / "near_duplicate_candidates.csv"
pairs = pd.read_csv(pairs_path) if pairs_path.exists() else pd.DataFrame()
for row in pairs.itertuples(index=False):
    if float(row.similarity) >= 0.95 and int(row.left_label) == int(row.right_label):
        union(row.left_index, row.right_index)

roots = [find(i) for i in range(len(unique))]
root_to_id = {root: idx for idx, root in enumerate(sorted(set(roots)))}
unique["group_id"] = [root_to_id[root] for root in roots]

# Assign every near-duplicate cluster to its earliest original split.
group_split = {}
group_labels = {}
for group_id, group in unique.groupby("group_id"):
    group_labels[group_id] = set(group["label"].tolist())
    if len(group_labels[group_id]) != 1:
        raise ValueError(f"Near-duplicate group {group_id} has conflicting labels")
    group_split[group_id] = min(group["original_split"], key=lambda s: PRIORITY[s])
unique["split"] = unique["group_id"].map(group_split)
unique["text_chars"] = unique["text"].str.len()

PROCESSED.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)
unique.to_csv(PROCESSED / "dataset_deduplicated_grouped.csv", index=False)
for split in ["train", "validation", "test"]:
    unique[unique["split"] == split].to_csv(PROCESSED / f"{split}.csv", index=False)

# Quality gates: no exact text or duplicate group may cross splits.
assert unique.groupby("text")["split"].nunique().max() == 1
assert unique.groupby("group_id")["split"].nunique().max() == 1
assert unique["label"].isin([0, 1]).all()

lines = [
    "# Data preparation report",
    "",
    f"- Raw rows: {len(all_rows)}",
    f"- Unique exact texts: {len(unique)}",
    f"- Exact duplicates removed: {len(all_rows) - len(unique)}",
    f"- Near-duplicate candidate pairs (cosine >= 0.95): {len(pairs)}",
    f"- Near-duplicate groups: {unique['group_id'].nunique()}",
    f"- Exact-label conflicts: {len(conflicting_texts)}",
    "",
    "## Final split sizes",
    "",
    unique.groupby(["split", "label"]).size().unstack(fill_value=0).to_string(),
    "",
    "## Notes",
    "",
    "Near-duplicate clusters were assigned to the earliest original split (train, then validation, then test). This moves later-split copies into the earlier split rather than allowing related texts to appear in both training and evaluation data.",
]
(REPORTS / "data_preparation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print("\nSaved processed datasets under:", PROCESSED)

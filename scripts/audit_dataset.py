from pathlib import Path
import re
import unicodedata
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/Indonesia Political Hoax Dataset"
FILES = {
    "train": RAW / "combined_train.csv",
    "validation": RAW / "combined_val.csv",
    "test": RAW / "combined_test.csv",
}

def normalize_text(value):
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", value).strip()

frames = {}
lines = []
def log(message=""):
    print(message)
    lines.append(str(message))

for split, path in FILES.items():
    df = pd.read_csv(path)
    log(f"\n[{split}] shape={df.shape}")
    log(f"columns: {list(df.columns)}")
    log(f"dtypes: {df.dtypes.astype(str).to_dict()}")
    log(f"missing: {df.isna().sum().to_dict()}")
    if "label" not in df.columns or "cleaned" not in df.columns:
        raise ValueError(f"Unexpected schema in {path.name}: {list(df.columns)}")
    log(f"labels: {df['label'].value_counts(dropna=False).sort_index().to_dict()}")
    df["__norm_text"] = df["cleaned"].map(normalize_text)
    df["__label_norm"] = pd.to_numeric(df["label"], errors="coerce")
    df["__source_split"] = split
    frames[split] = df

all_rows = pd.concat(list(frames.values()), ignore_index=True)
log("\n[COMBINED]")
log(f"rows: {len(all_rows)}")
log(f"unique normalized texts: {all_rows['__norm_text'].nunique()}")
log(f"duplicate rows: {len(all_rows) - all_rows['__norm_text'].nunique()}")
log(f"empty normalized texts: {(all_rows['__norm_text'] == '').sum()}")
log(f"unknown labels: {(~all_rows['__label_norm'].isin([0, 1])).sum()}")
log(f"label distribution: {all_rows['__label_norm'].value_counts(dropna=False).sort_index().to_dict()}")

dup_groups = all_rows[all_rows.duplicated("__norm_text", keep=False)].groupby("__norm_text")
conflicts = dup_groups.filter(lambda g: g["__label_norm"].nunique(dropna=False) > 1)
log(f"duplicate groups: {dup_groups.ngroups}")
log(f"duplicate groups with conflicting labels: {conflicts['__norm_text'].nunique()}")
log(f"rows in conflicting groups: {len(conflicts)}")

sets = {name: set(df["__norm_text"]) - {""} for name, df in frames.items()}
for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    log(f"overlap {left}/{right}: {len(sets[left] & sets[right])} unique texts")

all_rows["text_chars"] = all_rows["__norm_text"].str.len()
log("\n[text length by label]")
log(all_rows.groupby("__label_norm")["text_chars"].describe().round(1).to_string())

report = ROOT / "reports/dataset_audit_local.md"
report.parent.mkdir(parents=True, exist_ok=True)
report.write_text("# Local dataset audit\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
log(f"\nSaved report: {report}")

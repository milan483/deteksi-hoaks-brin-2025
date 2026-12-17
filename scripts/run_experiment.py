from pathlib import Path
from datetime import datetime, timezone
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay, confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hoax_pipeline import SastrawiPreprocessor, preprocessing_metadata

DATA_PATH = ROOT / "data/processed/dataset_deduplicated_grouped.csv"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
for folder in [REPORTS, FIGURES, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
LABEL_NAMES = {0: "Fakta / non-hoaks", 1: "Hoaks"}
sns.set_theme(style="whitegrid")

def build_pipeline(classifier):
    return Pipeline([
        ("preprocess", SastrawiPreprocessor()),
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=120000,
            sublinear_tf=True,
            strip_accents="unicode",
            dtype=np.float32,
        )),
        ("classifier", classifier),
    ])

def metric_dict(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

def save_confusion(y_true, y_pred, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=[0, 1],
        display_labels=["Fakta", "Hoaks"],
        cmap="Blues", values_format="d", ax=ax, colorbar=False
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

started = time.time()
data = pd.read_csv(DATA_PATH)
required = {"text", "label", "split", "group_id", "original_split"}
if not required.issubset(data.columns):
    raise ValueError(f"Missing columns: {required - set(data.columns)}")
if data[list(required)].isna().any().any():
    raise ValueError("Null values found in required fields")
if not data["label"].isin([0, 1]).all():
    raise ValueError("Labels must be exactly 0 or 1")

train = data[data["split"] == "train"].copy()
validation = data[data["split"] == "validation"].copy()
test = data[data["split"] == "test"].copy()
if min(len(train), len(validation), len(test)) == 0:
    raise ValueError("One of the data splits is empty")

# Leakage gates: exact texts and near-duplicate groups must be disjoint.
for left_name, left in [("train", train), ("validation", validation), ("test", test)]:
    for right_name, right in [("train", train), ("validation", validation), ("test", test)]:
        if left_name >= right_name:
            continue
        if set(left["text"]) & set(right["text"]):
            raise ValueError(f"Exact text overlap: {left_name}/{right_name}")
        if set(left["group_id"]) & set(right["group_id"]):
            raise ValueError(f"Near-duplicate group overlap: {left_name}/{right_name}")

print("DATA SPLITS")
for name, frame in [("train", train), ("validation", validation), ("test", test)]:
    print(name, len(frame), frame["label"].value_counts().sort_index().to_dict())
print("Sastrawi:", preprocessing_metadata())

# Preprocess once for EDA and cache; the fitted sklearn pipelines use the same transformer.
preprocessor = SastrawiPreprocessor()
data["text_preprocessed"] = preprocessor.transform(data["text"].astype(str))
empty_mask = data["text_preprocessed"].str.len() == 0
empty_after_preprocessing = int(empty_mask.sum())
print("Empty documents after preprocessing:", empty_after_preprocessing)
if empty_after_preprocessing:
    excluded = data.loc[empty_mask].copy()
    excluded["exclusion_reason"] = "No usable tokens after URL removal, tokenization, and stopword removal"
    excluded.to_csv(REPORTS / "excluded_empty_after_preprocessing.csv", index=False)
    data = data.loc[~empty_mask].copy()

# Rebuild split frames after explicitly excluding unusable documents.
train = data[data["split"] == "train"].copy()
validation = data[data["split"] == "validation"].copy()
test = data[data["split"] == "test"].copy()
if min(len(train), len(validation), len(test)) == 0:
    raise ValueError("One of the data splits is empty after preprocessing")

data.to_csv(ROOT / "data/processed/dataset_preprocessed_sastrawi.csv", index=False)

# EDA uses training data only; validation/test are not used to construct exploratory vocabulary.
train_processed = data[data["split"] == "train"]
fig, ax = plt.subplots(figsize=(7, 4))
dist = train.groupby("label").size().rename(index=LABEL_NAMES)
dist.plot(kind="bar", ax=ax)
ax.set_title("Distribusi kelas - data training")
ax.set_xlabel("Kelas")
ax.set_ylabel("Jumlah dokumen")
ax.tick_params(axis="x", rotation=0)
fig.tight_layout()
fig.savefig(FIGURES / "train_class_distribution.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
for label, name in LABEL_NAMES.items():
    values = train.loc[train["label"] == label, "text"].str.len()
    sns.histplot(values.clip(upper=6000), bins=40, stat="density", element="step",
                 fill=False, label=name, ax=ax)
ax.set_title("Panjang teks training (dibatasi 6.000 karakter untuk visualisasi)")
ax.set_xlabel("Jumlah karakter")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "train_text_length.png", dpi=160)
plt.close(fig)

for label, name, filename in [(0, "Fakta / non-hoaks", "wordcloud_fakta.png"),
                              (1, "Hoaks", "wordcloud_hoaks.png")]:
    corpus = " ".join(train_processed.loc[train_processed["label"] == label, "text_preprocessed"])
    cloud = WordCloud(width=1200, height=650, background_color="white",
                      collocations=False, max_words=100).generate(corpus)
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"Word cloud training: {name}")
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=160)
    plt.close(fig)

# Audit potentially revealing fact-checking/source language in the raw text.
cues = ["cek fakta", "berdasarkan penelusuran", "hasil penelusuran",
        "turnbackhoax", "kompas.com", "hoaks", "hoax", "klarifikasi",
        "menyesatkan", "tidak benar"]
cue_rows = []
for label, name in LABEL_NAMES.items():
    subset = train[train["label"] == label]["text"].astype(str)
    for cue in cues:
        cue_rows.append({
            "label": label, "class": name, "cue": cue,
            "documents_containing_cue": int(subset.str.contains(cue, case=False, regex=False).sum()),
            "documents": len(subset),
        })
pd.DataFrame(cue_rows).to_csv(REPORTS / "factcheck_cue_diagnostics.csv", index=False)

models = {
    "Naive Bayes": MultinomialNB(alpha=0.5),
    "LinearSVC": LinearSVC(C=1.0, random_state=RANDOM_STATE),
}
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}
cv_rows = []
validation_rows = []
final_test_rows = []
final_predictions = {}
final_pipelines = {}

for name, classifier in models.items():
    print(f"\nCROSS-VALIDATION: {name}", flush=True)
    pipeline = build_pipeline(classifier)
    scores = cross_validate(
        pipeline, train["text"].astype(str), train["label"],
        groups=train["group_id"], cv=cv, scoring=scoring,
        n_jobs=1, return_train_score=False, error_score="raise"
    )
    row = {"model": name}
    for metric in scoring:
        vals = scores[f"test_{metric}"]
        row[f"{metric}_mean"] = float(np.mean(vals))
        row[f"{metric}_std"] = float(np.std(vals, ddof=1))
    row["fit_time_mean_seconds"] = float(np.mean(scores["fit_time"]))
    cv_rows.append(row)
    print(row, flush=True)

    # Validation report is secondary; model selection is based on training CV only.
    pipeline.fit(train["text"].astype(str), train["label"])
    val_pred = pipeline.predict(validation["text"].astype(str))
    validation_rows.append({"model": name, **metric_dict(validation["label"], val_pred)})

    # Refit on train + validation, then evaluate the untouched test set.
    train_val = pd.concat([train, validation], ignore_index=True)
    final_pipeline = build_pipeline(classifier)
    final_pipeline.fit(train_val["text"].astype(str), train_val["label"])
    test_pred = final_pipeline.predict(test["text"].astype(str))
    final_test_rows.append({"model": name, **metric_dict(test["label"], test_pred)})
    final_predictions[name] = test_pred
    final_pipelines[name] = final_pipeline
    joblib.dump(final_pipeline, MODELS / f"{name.lower().replace(' ', '_')}_pipeline.joblib")

cv_df = pd.DataFrame(cv_rows).sort_values("f1_macro_mean", ascending=False)
validation_df = pd.DataFrame(validation_rows)
test_df = pd.DataFrame(final_test_rows)
cv_df.to_csv(REPORTS / "cross_validation_results.csv", index=False)
validation_df.to_csv(REPORTS / "validation_metrics.csv", index=False)
test_df.to_csv(REPORTS / "test_metrics.csv", index=False)

best_name = str(cv_df.iloc[0]["model"])
best_pipeline = final_pipelines[best_name]
joblib.dump(best_pipeline, MODELS / "best_model_pipeline.joblib")

# Per-model final test reports, confusion matrices, and misclassified examples.
errors = []
reports = {}
for name, y_pred in final_predictions.items():
    y_true = test["label"].to_numpy()
    reports[name] = classification_report(
        y_true, y_pred, labels=[0, 1],
        target_names=["Fakta / non-hoaks", "Hoaks"],
        output_dict=True, zero_division=0
    )
    save_confusion(y_true, y_pred, f"Confusion matrix - {name}",
                   FIGURES / f"confusion_matrix_{name.lower().replace(' ', '_')}.png")
    for idx, (actual, predicted) in enumerate(zip(y_true, y_pred)):
        if actual != predicted:
            row = test.iloc[idx]
            errors.append({
                "model": name,
                "actual_label": int(actual),
                "predicted_label": int(predicted),
                "error_type": "false_positive" if actual == 0 else "false_negative",
                "text": str(row["text"])[:1200],
                "group_id": int(row["group_id"]),
            })
    with open(REPORTS / f"classification_report_{name.lower().replace(' ', '_')}.json",
              "w", encoding="utf-8") as handle:
        json.dump(reports[name], handle, ensure_ascii=False, indent=2)

pd.DataFrame(errors).to_csv(REPORTS / "error_analysis.csv", index=False)

# Model-specific top weighted terms. Positive scores point toward class 1 (hoaks).
feature_rows = []
for name, pipeline in final_pipelines.items():
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    features = vectorizer.get_feature_names_out()
    if hasattr(classifier, "coef_"):
        scores = classifier.coef_[0]
    elif hasattr(classifier, "feature_log_prob_"):
        scores = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    else:
        continue
    for direction, indices in [
        ("hoaks", np.argsort(scores)[-25:][::-1]),
        ("fakta", np.argsort(scores)[:25]),
    ]:
        for rank, index in enumerate(indices, start=1):
            feature_rows.append({
                "model": name, "direction": direction, "rank": rank,
                "feature": str(features[index]), "weight": float(scores[index]),
            })
features_df = pd.DataFrame(feature_rows)
features_df.to_csv(REPORTS / "feature_importance.csv", index=False)

svc_features = features_df[features_df["model"] == "LinearSVC"]
if not svc_features.empty:
    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    for ax, direction, title in [
        (axes[0], "fakta", "Fitur yang mendukung kelas fakta"),
        (axes[1], "hoaks", "Fitur yang mendukung kelas hoaks"),
    ]:
        subset = svc_features[svc_features["direction"] == direction].sort_values("weight")
        ax.barh(subset["feature"], subset["weight"])
        ax.set_title(title)
        ax.set_xlabel("Koefisien LinearSVC")
    fig.suptitle("Top 25 fitur LinearSVC (train + validation)")
    fig.tight_layout()
    fig.savefig(FIGURES / "top_features_linear_svc.png", dpi=160)
    plt.close(fig)

error_frame = pd.DataFrame(errors)
error_counts = {}
if not error_frame.empty:
    for model_name, group in error_frame.groupby("model"):
        error_counts[model_name] = {
            str(kind): int(count) for kind, count in group.groupby("error_type").size().items()
        }
test_confusion_matrices = {
    name: confusion_matrix(test["label"], predictions, labels=[0, 1]).tolist()
    for name, predictions in final_predictions.items()
}

metadata = {
    "dataset": "Indonesia Political Hoax Dataset",
    "doi": "10.17632/mzx5rd397v.1",
    "license": "CC BY 4.0",
    "domain": "political news",
    "label_mapping": {"0": "fakta/non-hoaks", "1": "hoaks"},
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "python": sys.version.split()[0],
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "scikit_learn": __import__("sklearn").__version__,
    "preprocessing": preprocessing_metadata(),
    "excluded_empty_after_preprocessing": empty_after_preprocessing,
    "split_sizes": {
        name: {"documents": int(len(frame)),
               "labels": {str(k): int(v) for k, v in frame["label"].value_counts().sort_index().items()}}
        for name, frame in [("train", train), ("validation", validation), ("test", test)]
    },
    "cross_validation": cv_rows,
    "validation_metrics": validation_rows,
    "test_metrics": final_test_rows,
    "test_confusion_matrices_labels_0_1": test_confusion_matrices,
    "test_error_counts": error_counts,
    "selected_model_by_cv_macro_f1": best_name,
    "notes": [
        "Model selection uses grouped 5-fold cross-validation on training data only.",
        "Validation is used for secondary reporting; final pipelines are refit on train + validation.",
        "The test set is used only for final evaluation.",
        "Exact and detected near-duplicate clusters are kept within a single split; near-duplicate detection is heuristic.",
        "The dataset contains political news only and does not establish generalization to all Indonesian news.",
        "The dataset has only cleaned text and label columns; source-level holdout cannot be performed.",
        "Text includes fact-checking and publisher cues; possible source/style shortcut learning remains a limitation.",
        "Metrics describe this dataset and split, not real-world truth verification capability.",
    ],
    "elapsed_seconds": round(time.time() - started, 2),
}
with open(MODELS / "model_metadata.json", "w", encoding="utf-8") as handle:
    json.dump(metadata, handle, ensure_ascii=False, indent=2)

best_test = next(row for row in final_test_rows if row["model"] == best_name)
best_errors = error_counts.get(best_name, {})
best_cm = test_confusion_matrices.get(best_name)
report = [
    "# Experiment report",
    "",
    f"- Selected model (training CV macro-F1): **{best_name}**",
    f"- Sastrawi: **{metadata['preprocessing']['sastrawi_version']}**",
    f"- Documents excluded after preprocessing: **{empty_after_preprocessing}** (unusable punctuation/URL-only text)",
    f"- Training documents: **{len(train):,}**",
    f"- Validation documents: **{len(validation):,}**",
    f"- Test documents: **{len(test):,}**",
    "",
    "## Cross-validation",
    "",
    cv_df.to_string(index=False),
    "",
    "## Final test metrics",
    "",
    test_df.to_string(index=False),
    "",
    "## Best model test diagnostics",
    "",
    f"- Confusion matrix (label order [fakta, hoaks]): {best_cm}",
    f"- False positives: {best_errors.get('false_positive', 0)}",
    f"- False negatives: {best_errors.get('false_negative', 0)}",
    "",
    "## Interpretation constraints",
    "",
    "- Dataset scope is political news.",
    "- Source/publisher identifiers are not supplied as separate metadata, so source-held-out evaluation is unavailable.",
    "- Some documents contain fact-checking language and publisher cues; these may be predictive shortcuts.",
    "- Some false positives are factual articles that quote or debunk hoax claims.",
    "- The classifier predicts dataset labels, not objective truth. Outputs require independent fact-checking.",
    "",
    f"Best model test metrics: {best_test}",
    "",
    f"Elapsed seconds: {metadata['elapsed_seconds']}",
]
(REPORTS / "experiment_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

print("\nFINAL TEST RESULTS")
print(test_df.to_string(index=False))
print("\nSELECTED MODEL:", best_name)
print("Elapsed seconds:", metadata["elapsed_seconds"])
print("Outputs:", ROOT)

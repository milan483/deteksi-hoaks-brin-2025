from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cue_ablation import CUE_GROUPS, EDITORIAL_MARKER_RE, CueAblationTransformer
from hoax_pipeline import SastrawiPreprocessor, preprocessing_metadata

DATA_PATH = ROOT / "data/processed/dataset_deduplicated_grouped.csv"
OUTPUT_DIR = ROOT / "reports/cue_ablation"
RANDOM_STATE = 42
N_SPLITS = 5
SCORING = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}
VARIANTS = {
    "baseline": (),
    "drop_domains": ("domains",),
    "drop_publishers": ("publishers",),
    "drop_fact_check_phrases": ("fact_check",),
    "drop_hoax_terms": ("hoax_terms",),
    "drop_editorial_metadata": ("editorial_metadata",),
    "drop_all_cues": CUE_GROUPS,
}


def build_pipeline(groups):
    return Pipeline([
        ("cue_ablation", CueAblationTransformer(groups=groups)),
        ("preprocess", SastrawiPreprocessor()),
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=120000,
            sublinear_tf=True,
            strip_accents="unicode",
            dtype=np.float32,
        )),
        ("classifier", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
    ])


def fold_indices_sha256(fold_indices):
    digest = hashlib.sha256()
    for train_indices, validation_indices in fold_indices:
        digest.update(np.asarray(train_indices, dtype="<i8").tobytes())
        digest.update(b"\0")
        digest.update(np.asarray(validation_indices, dtype="<i8").tobytes())
        digest.update(b"\n")
    return digest.hexdigest()


def metric_dict(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data():
    data = pd.read_csv(DATA_PATH)
    required = {"text", "label", "split", "group_id", "original_split"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data[list(required)].isna().any().any():
        raise ValueError("Null values found in required fields")
    if not data["label"].isin([0, 1]).all():
        raise ValueError("Labels must be exactly 0 or 1")
    if not set(data["split"].unique()).issubset({"train", "validation", "test"}):
        raise ValueError("Unexpected split name found")

    base_processed = SastrawiPreprocessor().transform(data["text"].astype(str))
    empty_mask = pd.Series(base_processed, index=data.index).str.len().eq(0)
    excluded_empty = int(empty_mask.sum())
    excluded_by_split = (
        data.loc[empty_mask].groupby(["split", "label"]).size().to_dict()
    )
    data = data.loc[~empty_mask].copy()

    frames = {
        name: data.loc[data["split"].eq(name)].copy()
        for name in ("train", "validation", "test")
    }
    if any(frame.empty for frame in frames.values()):
        raise ValueError("A data split is empty after baseline preprocessing exclusions")

    for left_name, right_name in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        left, right = frames[left_name], frames[right_name]
        if set(left["text"]) & set(right["text"]):
            raise ValueError(f"Exact text overlap: {left_name}/{right_name}")
        if set(left["group_id"]) & set(right["group_id"]):
            raise ValueError(f"Near-duplicate group overlap: {left_name}/{right_name}")

    metadata = {
        "dataset_sha256": sha256_file(DATA_PATH),
        "base_empty_documents_excluded": excluded_empty,
        "base_empty_exclusions_by_split_label": {
            f"{split}_{label}": int(count)
            for (split, label), count in excluded_by_split.items()
        },
        "split_sizes": {name: int(len(frame)) for name, frame in frames.items()},
        "split_label_counts": {
            name: {
                str(label): int(count)
                for label, count in frame["label"].value_counts().sort_index().items()
            }
            for name, frame in frames.items()
        },
    }
    return frames, metadata


def upsert_csv(path, rows, variant):
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old.loc[old["variant"].ne(variant)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def write_editorial_diagnostics(frames):
    transformer = CueAblationTransformer(groups=("editorial_metadata",)).fit(
        frames["train"]["text"].astype(str)
    )
    tail_rows = []
    marker_rows = []
    label_names = {0: "fakta/non-hoaks", 1: "hoaks"}
    marker_names = ("referensi", "sumber", "editor", "penulis")

    for split_name, frame in frames.items():
        texts = frame["text"].astype(str).tolist()
        cut_positions = [
            CueAblationTransformer._editorial_cut_position(text)
            for text in texts
        ]
        removed_chars = [
            len(text) - cut if cut is not None else 0
            for text, cut in zip(texts, cut_positions)
        ]
        for label, label_name in label_names.items():
            indices = [index for index, value in enumerate(frame["label"].tolist()) if int(value) == label]
            group_removed = [removed_chars[index] for index in indices]
            affected = [value for value in group_removed if value > 0]
            fractions = [
                removed_chars[index] / max(1, len(texts[index]))
                for index in indices if removed_chars[index] > 0
            ]
            ordered_fractions = sorted(fractions)
            tail_rows.append({
                "split": split_name,
                "label": label,
                "class": label_name,
                "documents": len(indices),
                "affected_documents": len(affected),
                "affected_rate": len(affected) / max(1, len(indices)),
                "mean_chars_removed_per_document": float(np.mean(group_removed)) if group_removed else 0.0,
                "median_fraction_removed_when_affected": float(np.median(ordered_fractions)) if ordered_fractions else 0.0,
                "p90_fraction_removed_when_affected": float(np.quantile(ordered_fractions, 0.9)) if ordered_fractions else 0.0,
            })

            for marker in marker_names:
                count = 0
                for index in indices:
                    text = texts[index]
                    if any(
                        match.group(0).casefold().startswith(marker)
                        and match.start() >= int(len(text) * 0.60)
                        for match in EDITORIAL_MARKER_RE.finditer(text)
                    ):
                        count += 1
                marker_rows.append({
                    "split": split_name,
                    "label": label,
                    "class": label_name,
                    "marker": marker,
                    "documents_with_trailing_marker": count,
                    "rate": count / max(1, len(indices)),
                })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tail_rows).to_csv(OUTPUT_DIR / "editorial_tail_diagnostics.csv", index=False)
    pd.DataFrame(marker_rows).to_csv(OUTPUT_DIR / "editorial_marker_prevalence.csv", index=False)


def write_summary():
    cv_path = OUTPUT_DIR / "cv_summary.csv"
    validation_path = OUTPUT_DIR / "validation_metrics.csv"
    test_path = OUTPUT_DIR / "test_metrics.csv"
    if not cv_path.exists() or not test_path.exists():
        return

    cv = pd.read_csv(cv_path)
    test = pd.read_csv(test_path)
    validation = pd.read_csv(validation_path) if validation_path.exists() else pd.DataFrame()
    order = {name: index for index, name in enumerate(VARIANTS)}
    cv["_order"] = cv["variant"].map(order)
    test["_order"] = test["variant"].map(order)
    cv = cv.sort_values("_order").drop(columns="_order")
    test = test.sort_values("_order").drop(columns="_order")
    if not validation.empty:
        validation["_order"] = validation["variant"].map(order)
        validation = validation.sort_values("_order").drop(columns="_order")

    baseline_cv = cv.loc[cv["variant"].eq("baseline"), "f1_macro_mean"]
    baseline_test = test.loc[test["variant"].eq("baseline"), "f1_macro" ]
    lines = [
        "# Cue ablation study",
        "",
        "- Classifier: LinearSVC (C=1.0), with the baseline TF-IDF and Sastrawi settings.",
        "- Cross-validation: 5-fold StratifiedGroupKFold, identical fold indices for every variant.",
        "- Model fitting and active publisher-alias selection use training data only within each fold.",
        "- The fixed candidate publisher-alias list was curated from the full training split before CV; CV estimates for publisher-containing variants are exploratory, not fully nested.",
        "- Validation is secondary; the test split is evaluated only for the predeclared variants and is not used for selection or tuning.",
        "- Source metadata is unavailable, so source-held-out evaluation is not possible.",
        "- Publisher-name removal is intentionally broad and may remove semantically meaningful mentions; interpret it as a sensitivity test, not a causal estimate.",
        "- Editorial-metadata removal truncates text from the first referensi/sumber/editor/penulis marker found in the final 40% of a document; it removes the following tail, not just the marker token.",
        "",
        "## Results",
        "",
        "| Variant | Removed cues | CV macro-F1 | Validation macro-F1 | Test macro-F1 | Test accuracy |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in cv.to_dict("records"):
        variant = row["variant"]
        groups = ", ".join(VARIANTS.get(variant, ())) or "none"
        val_rows = validation.loc[validation["variant"].eq(variant)] if not validation.empty else pd.DataFrame()
        test_rows = test.loc[test["variant"].eq(variant)]
        val_f1 = f"{float(val_rows.iloc[0]['f1_macro']):.4f}" if not val_rows.empty else "pending"
        test_f1 = f"{float(test_rows.iloc[0]['f1_macro']):.4f}" if not test_rows.empty else "pending"
        test_acc = f"{float(test_rows.iloc[0]['accuracy']):.4f}" if not test_rows.empty else "pending"
        lines.append(
            f"| {variant} | {groups} | {row['f1_macro_mean']:.4f} ± {row['f1_macro_std']:.4f} | {val_f1} | {test_f1} | {test_acc} |"
        )

    tail_path = OUTPUT_DIR / "editorial_tail_diagnostics.csv"
    if tail_path.exists():
        tail = pd.read_csv(tail_path)
        lines.extend([
            "",
            "## Editorial-tail coverage",
            "",
            "| Split | Class | Documents | Affected | Affected rate | Mean chars removed/document |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in tail.to_dict("records"):
            lines.append(
                f"| {row['split']} | {row['class']} | {int(row['documents'])} | "
                f"{int(row['affected_documents'])} | {row['affected_rate']:.1%} | "
                f"{row['mean_chars_removed_per_document']:.1f} |"
            )

    marker_path = OUTPUT_DIR / "editorial_marker_prevalence.csv"
    if marker_path.exists():
        marker = pd.read_csv(marker_path)
        lines.extend([
            "",
            "## Trailing editorial-marker prevalence",
            "",
            "| Split | Class | Marker | Documents | Rate |",
            "|---|---|---|---:|---:|",
        ])
        for row in marker.to_dict("records"):
            lines.append(
                f"| {row['split']} | {row['class']} | {row['marker']} | "
                f"{int(row['documents_with_trailing_marker'])} | {row['rate']:.1%} |"
            )

    if not baseline_cv.empty and not baseline_test.empty:
        base_cv = float(baseline_cv.iloc[0])
        base_test = float(baseline_test.iloc[0])
        lines.extend([
            "",
            "## Difference from baseline",
            "",
            "| Variant | Δ CV macro-F1 | Δ test macro-F1 |",
            "|---|---:|---:|",
        ])
        for variant in VARIANTS:
            cv_rows = cv.loc[cv["variant"].eq(variant)]
            test_rows = test.loc[test["variant"].eq(variant)]
            if cv_rows.empty or test_rows.empty:
                continue
            delta_cv = float(cv_rows.iloc[0]["f1_macro_mean"]) - base_cv
            delta_test = float(test_rows.iloc[0]["f1_macro"]) - base_test
            lines.append(f"| {variant} | {delta_cv:+.4f} | {delta_test:+.4f} |")

    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "- A performance drop after cue removal is evidence of sensitivity to those tokens, not proof that the model learned only shortcuts.",
        "- Removing publisher names can also remove legitimate entities in article content.",
        "- The dataset contains political news only; these results do not establish generalization to other news domains or real-world truth verification.",
        "- Do not tune the cue list or model against the test results. Any follow-up changes require a new independent evaluation set.",
    ])
    (OUTPUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_variant(variant, frames, dataset_metadata):
    groups = VARIANTS[variant]
    train = frames["train"]
    validation = frames["validation"]
    test = frames["test"]
    train_text = train["text"].astype(str)
    train_labels = train["label"]
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_indices = list(cv.split(train_text, train_labels, groups=train["group_id"]))
    fold_hash = fold_indices_sha256(fold_indices)

    started = time.time()
    pipeline = build_pipeline(groups)
    scores = cross_validate(
        pipeline,
        train_text,
        train_labels,
        groups=train["group_id"],
        cv=fold_indices,
        scoring=SCORING,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )

    fold_rows = []
    for index in range(N_SPLITS):
        row = {"variant": variant, "fold": index + 1, "groups_removed": ",".join(groups)}
        for metric in SCORING:
            row[metric] = float(scores[f"test_{metric}"][index])
        row["fit_time_seconds"] = float(scores["fit_time"][index])
        row["score_time_seconds"] = float(scores["score_time"][index])
        fold_rows.append(row)

    cv_row = {"variant": variant, "groups_removed": ",".join(groups)}
    for metric in SCORING:
        values = scores[f"test_{metric}"]
        cv_row[f"{metric}_mean"] = float(np.mean(values))
        cv_row[f"{metric}_std"] = float(np.std(values, ddof=1))
    cv_row["fit_time_mean_seconds"] = float(np.mean(scores["fit_time"]))

    validation_pipeline = build_pipeline(groups)
    validation_pipeline.fit(train_text, train_labels)
    validation_predictions = validation_pipeline.predict(validation["text"].astype(str))
    validation_row = {
        "variant": variant,
        "groups_removed": ",".join(groups),
        **metric_dict(validation["label"], validation_predictions),
    }

    train_validation = pd.concat([train, validation], ignore_index=True)
    final_pipeline = build_pipeline(groups)
    final_pipeline.fit(train_validation["text"].astype(str), train_validation["label"])
    test_predictions = final_pipeline.predict(test["text"].astype(str))
    test_row = {
        "variant": variant,
        "groups_removed": ",".join(groups),
        **metric_dict(test["label"], test_predictions),
    }

    cue_transformer = final_pipeline.named_steps["cue_ablation"]
    preprocessor = final_pipeline.named_steps["preprocess"]
    empty_after_ablation = {}
    for split_name, frame in frames.items():
        cue_text = cue_transformer.transform(frame["text"].astype(str))
        processed_text = preprocessor.transform(cue_text)
        empty_after_ablation[split_name] = int(sum(not str(value).strip() for value in processed_text))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    upsert_csv(OUTPUT_DIR / "cv_folds.csv", fold_rows, variant)
    upsert_csv(OUTPUT_DIR / "cv_summary.csv", [cv_row], variant)
    upsert_csv(OUTPUT_DIR / "validation_metrics.csv", [validation_row], variant)
    upsert_csv(OUTPUT_DIR / "test_metrics.csv", [test_row], variant)

    confusion_path = OUTPUT_DIR / "confusion_matrices.json"
    if confusion_path.exists():
        confusion_data = json.loads(confusion_path.read_text(encoding="utf-8"))
    else:
        confusion_data = {}
    confusion_data[variant] = confusion_matrix(test["label"], test_predictions, labels=[0, 1]).tolist()
    confusion_path.write_text(json.dumps(confusion_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    metadata_path = OUTPUT_DIR / "variant_metadata.json"
    if metadata_path.exists():
        variant_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        variant_metadata = {}
    variant_metadata[variant] = {
        **dataset_metadata,
        "variant": variant,
        "groups_removed": list(groups),
        "folds": N_SPLITS,
        "random_state": RANDOM_STATE,
        "cv_fold_indices_sha256": fold_hash,
        "publisher_aliases_activated_for_final_fit": list(cue_transformer.active_aliases_),
        "publisher_candidate_list_cv_note": "fixed candidate list curated from full training split before CV; publisher-containing CV estimates are exploratory, not fully nested",
        "empty_after_ablation": empty_after_ablation,
        "preprocessing": preprocessing_metadata(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "elapsed_seconds": round(time.time() - started, 2),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(variant_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_summary()

    print(f"VARIANT: {variant}", flush=True)
    print("Removed groups:", groups or "none", flush=True)
    print("CV summary:", cv_row, flush=True)
    print("Validation:", validation_row, flush=True)
    print("Test:", test_row, flush=True)
    print("Empty after ablation:", empty_after_ablation, flush=True)
    print("Active publisher aliases:", cue_transformer.active_aliases_, flush=True)
    print("Elapsed seconds:", round(time.time() - started, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run one predeclared LinearSVC cue-ablation variant.")
    parser.add_argument("--variant", required=True, choices=tuple(VARIANTS))
    args = parser.parse_args()

    frames, metadata = load_data()
    print("Dataset:", metadata, flush=True)
    write_editorial_diagnostics(frames)
    run_variant(args.variant, frames, metadata)


if __name__ == "__main__":
    main()

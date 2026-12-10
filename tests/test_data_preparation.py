import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data_preparation import (
    NEAR_DUPLICATE_ALGORITHM,
    NEAR_DUPLICATE_REPORT_COLUMNS,
    NEAR_DUPLICATE_REPORT_SCHEMA_VERSION,
    NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
    dataset_fingerprint,
    normalize_text,
    write_near_duplicate_report,
)
from prepare_data import main as prepare_data_main


class NearDuplicatePreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.raw = self.root / "data/raw/Indonesia Political Hoax Dataset"
        self.raw.mkdir(parents=True)
        self.report_path = self.root / "reports/near_duplicate_candidates.csv"
        self.manifest_path = self.report_path.with_suffix(".manifest.json")
        self._write_source_data()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _write_source_data(self):
        source_rows = {
            "combined_train.csv": [
                {"cleaned": "Berita pemerintah mengumumkan kebijakan nasional hari ini.", "label": 0}
            ],
            "combined_val.csv": [
                {"cleaned": "Berita pemerintah mengumumkan kebijakan nasional hari ini dengan keterangan tambahan.", "label": 0}
            ],
            "combined_test.csv": [
                {"cleaned": "Klaim palsu beredar luas melalui pesan media sosial.", "label": 1}
            ],
        }
        for filename, rows in source_rows.items():
            pd.DataFrame(rows).to_csv(self.raw / filename, index=False)

    def _dataset_rows(self):
        rows = []
        for split, filename in (
            ("train", "combined_train.csv"),
            ("validation", "combined_val.csv"),
            ("test", "combined_test.csv"),
        ):
            frame = pd.read_csv(self.raw / filename)
            for row in frame.to_dict("records"):
                rows.append({
                    "text": normalize_text(row["cleaned"]),
                    "label": int(row["label"]),
                    "split": split,
                })
        unique = []
        seen = set()
        for row in rows:
            if row["text"] not in seen:
                unique.append(row)
                seen.add(row["text"])
        return unique

    def _write_report(self, rows):
        dataset = self._dataset_rows()
        return write_near_duplicate_report(
            self.report_path,
            rows,
            [row["text"] for row in dataset],
            [row["label"] for row in dataset],
            [row["split"] for row in dataset],
        )

    def _candidate(self, left_index=0, right_index=1, **overrides):
        dataset = self._dataset_rows()
        left, right = dataset[left_index], dataset[right_index]
        row = {
            "left_index": left_index,
            "right_index": right_index,
            "similarity": 0.97,
            "left_label": left["label"],
            "right_label": right["label"],
            "left_split": left["split"],
            "right_split": right["split"],
            "left_text": left["text"][:600],
            "right_text": right["text"][:600],
        }
        row.update(overrides)
        return row

    def _write_manifest_for_bytes(self, report_bytes):
        dataset = self._dataset_rows()
        manifest = {
            "schema_version": NEAR_DUPLICATE_REPORT_SCHEMA_VERSION,
            "algorithm": NEAR_DUPLICATE_ALGORITHM,
            "similarity_threshold": NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
            "document_count": len(dataset),
            "dataset_sha256": dataset_fingerprint(
                [row["text"] for row in dataset],
                [row["label"] for row in dataset],
                [row["split"] for row in dataset],
            ),
            "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        }
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_missing_candidate_report_fails_before_processed_output(self):
        with self.assertRaisesRegex(FileNotFoundError, "detect_near_duplicates.py"):
            prepare_data_main(self.root)
        self.assertFalse((self.root / "data/processed").exists())

    def test_missing_manifest_fails_closed(self):
        self._write_report([])
        self.manifest_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "manifest"):
            prepare_data_main(self.root)
        self.assertFalse((self.root / "data/processed").exists())

    def test_header_only_report_is_a_valid_zero_candidate_result(self):
        self._write_report([])
        self.assertEqual(
            pd.read_csv(self.report_path).columns.tolist(),
            NEAR_DUPLICATE_REPORT_COLUMNS,
        )
        prepare_data_main(self.root)
        grouped = pd.read_csv(self.root / "data/processed/dataset_deduplicated_grouped.csv")
        self.assertEqual(len(grouped), 3)
        self.assertEqual(grouped["group_id"].nunique(), 3)

    def test_valid_same_label_candidate_stays_in_earliest_split(self):
        self._write_report([self._candidate()])
        prepare_data_main(self.root)
        grouped = pd.read_csv(self.root / "data/processed/dataset_deduplicated_grouped.csv")
        train_text = normalize_text(
            "Berita pemerintah mengumumkan kebijakan nasional hari ini."
        )
        validation_text = normalize_text(
            "Berita pemerintah mengumumkan kebijakan nasional hari ini dengan keterangan tambahan."
        )
        pair = grouped[grouped["text"].isin([train_text, validation_text])]
        self.assertEqual(len(pair), 2)
        self.assertEqual(pair["group_id"].nunique(), 1)
        self.assertEqual(set(pair["split"]), {"train"})

    def test_report_from_different_dataset_is_rejected(self):
        self._write_report([])
        pd.DataFrame([{
            "cleaned": "Isi data validation telah berubah.",
            "label": 0,
        }]).to_csv(self.raw / "combined_val.csv", index=False)
        with self.assertRaisesRegex(ValueError, "stale|different normalized dataset"):
            prepare_data_main(self.root)
        self.assertFalse((self.root / "data/processed").exists())

    def test_report_tampering_is_rejected(self):
        self._write_report([])
        self.report_path.write_bytes(self.report_path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "does not match its manifest"):
            prepare_data_main(self.root)

    def test_out_of_range_candidate_index_is_rejected(self):
        candidate = self._candidate()
        candidate["right_index"] = 99
        self._write_report([candidate])
        with self.assertRaisesRegex(ValueError, "invalid document indices"):
            prepare_data_main(self.root)

    def test_candidate_label_mismatch_is_rejected(self):
        self._write_report([self._candidate(left_label=1)])
        with self.assertRaisesRegex(ValueError, "labels do not match"):
            prepare_data_main(self.root)

    def test_candidate_source_split_mismatch_is_rejected(self):
        self._write_report([self._candidate(right_split="test")])
        with self.assertRaisesRegex(ValueError, "source splits do not match"):
            prepare_data_main(self.root)

    def test_candidate_text_mismatch_is_rejected(self):
        self._write_report([self._candidate(right_text="different source text")])
        with self.assertRaisesRegex(ValueError, "text does not match"):
            prepare_data_main(self.root)

    def test_duplicate_candidate_pairs_are_rejected(self):
        candidate = self._candidate()
        self._write_report([candidate, candidate])
        with self.assertRaisesRegex(ValueError, "duplicate candidate pairs"):
            prepare_data_main(self.root)

    def test_report_from_previous_algorithm_version_is_rejected(self):
        self._write_report([])
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["algorithm"] = "older-algorithm"
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unsupported algorithm"):
            prepare_data_main(self.root)

    def test_candidate_similarity_below_threshold_is_rejected(self):
        self._write_report([self._candidate(similarity=0.90)])
        with self.assertRaisesRegex(ValueError, "similarity outside"):
            prepare_data_main(self.root)

    def test_candidate_report_with_unexpected_schema_is_rejected(self):
        self._write_report([])
        malformed = b"left_index,right_index\n"
        self.report_path.write_bytes(malformed)
        self._write_manifest_for_bytes(malformed)
        with self.assertRaisesRegex(ValueError, "Unexpected near-duplicate report columns"):
            prepare_data_main(self.root)


if __name__ == "__main__":
    unittest.main()

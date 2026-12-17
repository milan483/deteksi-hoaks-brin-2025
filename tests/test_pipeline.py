import sys
import unittest
from pathlib import Path

import joblib
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hoax_pipeline import (
    preprocess_text, _FAST_STEMMER, SastrawiPreprocessor, preprocessing_metadata
)

class PreprocessingTests(unittest.TestCase):
    def test_stemming_runs(self):
        result = preprocess_text("Perekonomian masyarakat sedang berkembang")
        self.assertIn("ekonomi", result.split())
        self.assertIn("kembang", result.split())
        self.assertNotIn("perekonomian", result.split())

    def test_negations_are_preserved(self):
        result = preprocess_text("Berita ini tidak benar dan belum terbukti")
        self.assertIn("tidak", result.split())
        self.assertIn("belum", result.split())

    def test_numbers_and_percentages_are_preserved(self):
        result = preprocess_text("Rp.35.000.000 sebesar 50% pada tahun 2024")
        self.assertIn("35.000.000", result.split())
        self.assertIn("50%", result.split())
        self.assertIn("2024", result.split())

    def test_url_is_removed(self):
        result = preprocess_text("Baca berita di https://example.org/artikel sekarang")
        self.assertNotIn("https", result)
        self.assertNotIn("example", result)

    def test_optimized_stemmer_matches_official_sastrawi(self):
        official = StemmerFactory().create_stemmer()
        words = [
            "perekonomian", "membagikan", "dilakukan", "menyesatkan",
            "berdasarkan", "perubahan", "mengonfirmasi", "berita",
            "masyarakat", "mengecek", "dipertanggungjawabkan",
            "membahayakan", "penyebaran", "memperlihatkan",
            "pemerintahan", "ketidakpastian", "menyampaikan",
            "berkesinambungan", "diperlukan", "penyalahgunaan",
        ]
        mismatches = [
            (word, official.stem(word), _FAST_STEMMER.stem_word(word))
            for word in words
            if official.stem(word) != _FAST_STEMMER.stem_word(word)
        ]
        self.assertEqual(mismatches, [])

    def test_preprocessor_metadata_reports_sastrawi(self):
        metadata = preprocessing_metadata()
        self.assertEqual(metadata["sastrawi_version"], "1.0.1")
        self.assertTrue(metadata["numeric_tokens_preserved"])

class DatasetAndModelTests(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "data/processed/dataset_deduplicated_grouped.csv").is_file(),
        "requires the downloaded dataset and completed preparation pipeline",
    )
    def test_labels_and_grouped_splits_are_valid(self):
        data = pd.read_csv(ROOT / "data/processed/dataset_deduplicated_grouped.csv")
        self.assertTrue(set(data["label"].unique()).issubset({0, 1}))
        for left_name, right_name in [
            ("train", "validation"), ("train", "test"), ("validation", "test")
        ]:
            left = data[data["split"] == left_name]
            right = data[data["split"] == right_name]
            self.assertTrue(set(left["text"]).isdisjoint(set(right["text"])))
            self.assertTrue(set(left["group_id"]).isdisjoint(set(right["group_id"])))

    def test_saved_model_loads_and_predicts(self):
        model_path = ROOT / "models/best_model_pipeline.joblib"
        model = joblib.load(model_path)
        predictions = model.predict([
            "Informasi ini tidak benar dan belum terbukti pada tahun 2024",
            "Pemerintah mengumumkan kebijakan baru kepada masyarakat",
        ])
        self.assertEqual(len(predictions), 2)
        self.assertTrue(set(predictions).issubset({0, 1}))

if __name__ == "__main__":
    unittest.main()

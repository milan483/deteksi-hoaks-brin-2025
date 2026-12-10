import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cue_ablation import CueAblationTransformer


class CueAblationTransformerTests(unittest.TestCase):
    def test_baseline_is_a_no_op(self):
        values = ["Kompas.com  memberitakan   hal ini", "Berita kedua"]
        transformer = CueAblationTransformer().fit(values)
        result = transformer.transform(values)
        self.assertEqual(result.tolist(), values)

    def test_domain_ablation_removes_bare_domains_and_urls(self):
        transformer = CueAblationTransformer(groups=("domains",)).fit([
            "Baca berita di kompas.com dan https://example.org/artikel sekarang"
        ])
        result = transformer.transform([
            "Baca berita di kompas.com dan https://example.org/artikel sekarang"
        ])[0]
        self.assertNotIn("kompas.com", result)
        self.assertNotIn("example.org", result)
        self.assertIn("Baca berita", result)

    def test_domain_ablation_removes_query_and_fragment_urls(self):
        values = [
            "Lihat https://example.com?utm_source=foo untuk detail",
            "Lihat https://example.com#section untuk detail",
            "Lihat https://example.com/path?utm_source=foo#section untuk detail",
        ]
        transformer = CueAblationTransformer(groups=("domains",)).fit(values)
        result = transformer.transform(values).tolist()
        for cleaned in result:
            self.assertNotIn("example.com", cleaned)
            self.assertNotIn("utm_source", cleaned)
            self.assertNotIn("section", cleaned)
        self.assertTrue(all("Lihat" in cleaned and "untuk detail" in cleaned for cleaned in result))

    def test_domain_ablation_preserves_email_addresses(self):
        value = "Kontak redaksi" + "@" + "example.invalid untuk informasi"
        transformer = CueAblationTransformer(groups=("domains",)).fit([value])
        self.assertEqual(transformer.transform([value]).tolist(), [value])

    def test_domain_ablation_preserves_email_addresses_with_subdomains(self):
        values = [
            "Kontak user@mail.example.com",
            "Kontak user@sub.mail.example.com",
            "Kontak user@sub.mail.example.co.id",
            "Kontak redaksi+arsip@news.example.co.id",
        ]
        transformer = CueAblationTransformer(groups=("domains",)).fit(values)
        self.assertEqual(transformer.transform(values).tolist(), values)

    def test_domain_ablation_preserves_dotted_email_local_parts(self):
        values = [
            "Kontak administrasi.kredit@example.co.id",
            "Kontak penerimaan.rsui@news.example.co.id",
            "Kontak first.last+tag@sub.mail.example.com",
            "Kontak admin.user@mail.example.com",
        ]
        transformer = CueAblationTransformer(groups=("domains",)).fit(values)
        self.assertEqual(transformer.transform(values).tolist(), values)

    def test_publisher_ablation_preserves_email_addresses(self):
        training = [
            "Kompas.com melaporkan kebijakan terbaru",
            "Menurut Kompas, keputusan tersebut berlaku",
            "TurnBackHoax memeriksa klaim yang beredar",
            "Tim Turn Back Hoax menerbitkan hasil pemeriksaan",
        ]
        values = [
            "Kontak kompas@example.com",
            "Kontak admin.kompas+arsip@sub.example.co.id",
            "Kontak turnbackhoax@news.example.com",
        ]
        transformer = CueAblationTransformer(groups=("publishers",)).fit(training)
        self.assertIn("kompas", transformer.active_publishers_)
        self.assertIn("turnbackhoax", transformer.active_publishers_)
        self.assertEqual(transformer.transform(values).tolist(), values)

    def test_combined_ablation_preserves_email_addresses(self):
        training = [
            "Kompas.com berdasarkan hasil penelusuran berita hoaks",
            "TurnBackHoax menguji klaim dan menerbitkan klarifikasi hoaks",
        ]
        values = [
            "Kontak hoax.report@news.example.com",
            "Kontak kompas.news@sub.example.co.id",
        ]
        transformer = CueAblationTransformer(groups=(
            "domains", "publishers", "fact_check", "hoax_terms", "editorial_metadata"
        )).fit(training)
        self.assertEqual(transformer.transform(values).tolist(), values)

    def test_publisher_aliases_are_activated_from_fit_documents_only(self):
        transformer = CueAblationTransformer(groups=("publishers",)).fit([
            "Kompas.com melaporkan perkembangan terbaru",
            "Menurut Kompas, kebijakan tersebut berubah",
            "Detik menyebutkan hal yang sama",
        ])
        self.assertIn("kompas", transformer.active_publishers_)
        self.assertNotIn("detik", transformer.active_publishers_)
        result = transformer.transform(["Kompas dan Detik mengutip sumber lain"])[0]
        self.assertNotIn("Kompas", result)
        self.assertIn("Detik", result)

    def test_fact_check_ablation_removes_templates_not_conclusions(self):
        transformer = CueAblationTransformer(groups=("fact_check",)).fit([
            "Berdasarkan hasil penelusuran tim cek fakta, klaim ini tidak benar."
        ])
        result = transformer.transform([
            "Berdasarkan hasil penelusuran tim cek fakta, klaim ini tidak benar."
        ])[0]
        self.assertNotIn("penelusuran", result)
        self.assertNotIn("cek fakta", result)
        self.assertIn("tidak benar", result)

    def test_hoax_ablation_removes_whole_terms_only(self):
        transformer = CueAblationTransformer(groups=("hoax_terms",)).fit([
            "Berita hoaks dan hoax tersebar luas"
        ])
        result = transformer.transform(["Berita hoaks dan hoax tersebar luas"])[0]
        self.assertNotIn("hoaks", result)
        self.assertNotIn("hoax", result)
        self.assertIn("tersebar", result)

    def test_editorial_ablation_removes_only_trailing_metadata(self):
        body = "Isi berita ini membahas kebijakan dan dampaknya kepada masyarakat secara luas. "
        transformer = CueAblationTransformer(groups=("editorial_metadata",)).fit([body + "referensi: https://example.org editor: redaksi"])
        result = transformer.transform([body + "referensi: https://example.org editor: redaksi"])[0]
        self.assertEqual(result, body.strip())

        early_marker = "Referensi: istilah ini digunakan dalam pembahasan utama berita dan dijelaskan lebih lanjut pada paragraf berikutnya. " * 2
        early_result = transformer.transform([early_marker])[0]
        self.assertIn("Referensi:", early_result)

    def test_editorial_cut_diagnostics_ignore_whitespace_only_changes(self):
        text = "Isi berita dengan   spasi   berulang. " * 4
        self.assertIsNone(CueAblationTransformer._editorial_cut_position(text))

        with_marker = text + "referensi: https://example.org"
        cut = CueAblationTransformer._editorial_cut_position(with_marker)
        self.assertIsNotNone(cut)
        self.assertEqual(with_marker[cut:], "referensi: https://example.org")

    def test_combined_ablation_uses_editorial_boundary_from_original_text(self):
        text = (
            "https://example.com " * 5
            + "berdasarkan hasil penelusuran " * 5
            + "isi berita referensi: https://example.org/sumber"
        )
        transformer = CueAblationTransformer(
            groups=("domains", "fact_check", "editorial_metadata")
        ).fit([text])
        result = transformer.transform([text])[0]
        self.assertNotIn("referensi", result)
        self.assertNotIn("example.org", result)

    def test_unknown_group_is_rejected(self):
        with self.assertRaises(ValueError):
            CueAblationTransformer(groups=("publisher_magic",)).fit(["teks"])

    def test_transform_requires_fit(self):
        with self.assertRaises(RuntimeError):
            CueAblationTransformer(groups=("domains",)).transform(["kompas.com"])

    def test_empty_documents_remain_valid(self):
        transformer = CueAblationTransformer(groups=("domains", "hoax_terms")).fit([
            "kompas.com hoaks", "facebook.com hoax"
        ])
        result = transformer.transform(["kompas.com hoaks", "facebook.com hoax"])
        self.assertTrue(np.all(result == ""))


if __name__ == "__main__":
    unittest.main()

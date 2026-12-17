#!/usr/bin/env python3
"""Local demonstration of the saved political-news label classifier.

The model predicts the dataset label only. It does not verify whether a claim is true.
No input text is sent over the network or stored by this script.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
MODEL_PATH = PROJECT_ROOT / "models" / "best_model_pipeline.joblib"
LABELS = {
    0: "FAKTA / NON-HOAKS (menurut label dataset)",
    1: "HOAKS (menurut label dataset)",
}


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}. Pastikan folder project/models tersedia."
        )
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "predict"):
        raise TypeError("Artefak model tidak menyediakan method predict().")
    return model


def predict_text(model, text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Teks input tidak boleh kosong.")
    prediction = int(model.predict([cleaned])[0])
    if prediction not in LABELS:
        raise ValueError(f"Label model tidak dikenali: {prediction}")
    return prediction


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Demo lokal klasifikasi label berita politik Indonesia."
    )
    parser.add_argument(
        "--text",
        help="Teks berita yang ingin diuji. Jika tidak diberikan, input diminta secara interaktif.",
    )
    args = parser.parse_args()

    text = args.text if args.text is not None else input("Masukkan teks berita: ")
    try:
        model = load_model()
        prediction = predict_text(model, text)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print()
    print("Prediksi label dataset:")
    print(LABELS[prediction])
    print()
    print(
        "PENTING: keluaran ini bukan verifikasi fakta. Periksa sumber, tanggal, "
        "konteks, dan bukti primer secara independen sebelum mengambil kesimpulan."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

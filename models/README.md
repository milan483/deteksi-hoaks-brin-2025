# Artefak model

`best_model_pipeline.joblib` adalah pipeline LinearSVC terpilih berdasarkan mean macro-F1 pada 5-fold StratifiedGroupKFold di training split. Pipeline mencakup preprocessing Sastrawi dan TF-IDF. `model_metadata.json` mencatat versi perangkat lunak, pembagian data, konfigurasi, dan metrik eksperimen.

Gunakan versi dependensi pada `requirements.txt` saat memuat artefak. Pipeline mengimpor `hoax_pipeline` dari direktori `src/`; demo dan unit test mengatur import path tersebut. Model memprediksi label dataset, bukan kebenaran objektif berita.

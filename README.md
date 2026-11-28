# PCD-Final-Project — Deteksi Jalan Berlubang Berbasis Pengolahan Citra Digital & Machine Learning Klasik

Repositori ini merupakan proyek akhir mata kuliah **Pengolahan Citra Digital (PCD)** yang merancang, mengimplementasikan, dan mengevaluasi secara kuantitatif pipeline **100% Pengolahan Citra Digital (PCD) Klasik + Machine Learning Klasik (tanpa Deep Learning)** untuk skrining dan lokalisasi jalan berlubang (*pothole detection*).

> **Kepatuhan Non-DL:** Seluruh kode di `src/` dan `notebooks/PCD_Final_Project.ipynb` bebas dari library Deep Learning (`torch`, `tensorflow`, `keras`, `ultralytics`, `timm`) dan berjalan sepenuhnya di **CPU**.

---

## Ringkasan Hasil Utama

| Track & Metode | Dataset Publik (`SEED=42`) | Hasil Utama | Latensi CPU | Ukuran Model |
|---|---|---|---|---|
| **Track A (Image Screening):** `SVM (RBF)` + 448 fitur PCD | `taroii/pothole-detection` (437 citra bersih) | **Test F1 = 0.8358**, Precision = **0.9333**, PR-AUC = **0.9102** | **15.66 ms/img** | **407.3 KB** |
| **Track B (Patch Verification):** `HistGradientBoosting` / `SVM (RBF)+HNM` | `Pothole_VOC` (1.603 patch uji) | **Test F1 = 0.8566** (HGB) / **ROC-AUC = 0.9735** (SVM) | — | 7.74 MB |
| **Track B — B1 (Zero-ML):** `Black-Hat + Otsu + Morphology` | `Pothole_VOC` Test (100 citra, 255 GT) | mAP@0.50 = 0.0099, mAP@0.25 = 0.0311 | **9.10 ms/img** | 0 MB |
| **Track B — B2 (PCD Proposals + ML + HNM):** | `Pothole_VOC` Test (100 citra, 255 GT) | **mAP@0.50 = 0.1613**, **mAP@0.25 = 0.3992**, **F1 = 0.2670** | **429.28 ms/img** | 7.74 MB |
| **Track B — B3 (Sliding Window + ML + HNM):** | `Pothole_VOC` Test (100 citra, 255 GT) | mAP@0.50 = 0.1337, mAP@0.25 = 0.3623, F1 = 0.2202 | 6103.46 ms/img | 7.74 MB |

**Kesimpulan Inti:**
- **Cukup dengan PCD + ML Klasik** untuk **skrining citra** (`F1 = 0.8358`, `15.66 ms/img` CPU) dan **verifikasi kandidat wilayah** (`ROC-AUC = 0.9735`).
- **Terbatas tanpa regresi kotak terpelajar** pada **lokalisasi multi-objek ketat (`IoU ≥ 0.50`)** di latar belakang jalan kompleks (`mAP@0.25 = 0.3992` vs `mAP@0.50 = 0.1613`), meskipun proposal multi-cue PCD jauh lebih cepat (**14,2×**) dan lebih akurat daripada *sliding window* konvensional.
- **Pra-pemrosesan PCD (`CLAHE Lab-L + Bilateral`)** terbukti krusial pada kondisi gelap (`low_light` mAP@0.50 naik **2,36×**, `0.0441 → 0.1039`) dan sudut kamera miring (`cctv_oblique` mAP@0.25 naik **+58%**, `0.1822 → 0.2881`).

---

## Visualisasi Hasil

![Pipeline PCD](results/figures/fig01_pcd_pipeline_stages.png)
![Perbandingan Model Track A](results/figures/fig02_track_a_model_comparison.png)
![Ablasi Fitur Track A](results/figures/fig03_track_a_ablation.png)
![Perbandingan Deteksi Track B](results/figures/fig04_track_b_detection_comparison.png)
![Analisis Kualitatif Deteksi](results/figures/fig05_qualitative_detections.png)
![Uji Stres Degradasi Domain](results/figures/fig06_robustness_stress_test.png)

---

## Struktur Repositori

```text
PCD-Final-Project/
├── notebooks/
│   └── PCD_Final_Project.ipynb   # Notebook interaktif lengkap & tereksekusi (Colab-ready)
├── report/
│   └── REPORT.md                 # Laporan akademik lengkap analisis PCD + ML klasik
├── results/
│   ├── figures/                  # 6 grafik & visualisasi hasil eksperimen (180 DPI)
│   ├── dataset_summary.json
│   ├── track_a_models.csv
│   ├── track_a_ablation.csv
│   ├── track_a_feature_importance.csv
│   ├── track_b_proposal_recall.json
│   ├── track_b_patch_models.csv
│   ├── track_b_detection.csv
│   ├── robustness_stress_test.csv
│   └── method_summary.csv
├── src/
│   ├── download_data.py          # Unduh 2 dataset publik + deduplikasi MD5 + split 70/15/15
│   ├── preprocessing.py          # CLAHE (CIE Lab), Bilateral filter, simulasi degradasi kamera
│   ├── features.py               # HSV, Lab, LBP, GLCM, HOG, Sobel/Canny, Black-Hat, 2D FFT
│   ├── proposals.py              # Black-Hat+Otsu, Multi-Cue PCD Proposals, Sliding Window, NMS
│   ├── train_classify.py         # Track A: benchmark 6 model ML, ablasi, feature importance
│   ├── train_detect.py           # Track B: proposal recall, patch verification, HNM, B1/B2/B3
│   ├── evaluate_robustness.py    # Uji stres degradasi (Clean, Blur, Low-Light, Weather, Oblique)
│   ├── visualize.py              # Generator 6 grafik & tabel ringkasan
│   └── run_all.py                # Orkestrator penuh end-to-end
└── requirements.txt              # Dependensi murni PCD & ML klasik (tanpa DL)
```

---

## Cara Reproduksi Lokal

```bash
git clone https://github.com/jettapindika/PCD-Final-Project.git
cd PCD-Final-Project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Jalankan seluruh pipeline (unduh data, latih, evaluasi, stress test, visualisasi)
python -m src.run_all
```

Atau jalankan secara bertahap:
```bash
python -m src.download_data
python -m src.train_classify
python -m src.train_detect
python -m src.evaluate_robustness
python -m src.visualize
```

---

## Sumber Dataset Publik

- **Track A (Klasifikasi Citra):** [`taroii/pothole-detection`](https://huggingface.co/datasets/taroii/pothole-detection) (HuggingFace Datasets)
- **Track B (Lokalisasi Objek):** [`bmohanprakash/Pothole_Detection_Dataset`](https://github.com/bmohanprakash/Pothole_Detection_Dataset) (`Pothole_VOC`)

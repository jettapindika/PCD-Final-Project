# Laporan Akhir — Pengolahan Citra Digital: Evaluasi Deteksi Jalan Berlubang Berbasis PCD & Classical Machine Learning

**Mata Kuliah:** Pengolahan Citra Digital (PCD)

---

## 1. Latar Belakang & Pernyataan Masalah

Deteksi kerusakan jalan berlubang (*pothole detection*) merupakan masalah klasik visi komputer yang sering langsung diarahkan ke model Deep Learning berskala besar. Namun pada konteks tugas **Pengolahan Citra Digital (PCD)**, sistem deteksi perlu menekankan pemahaman operasi domain spasial, frekuensi, morfologi matematis, dan ekstraksi fitur eksplisit yang efisien di perangkat CPU tanpa ketergantungan GPU.

Proyek ini merancang, mengimplementasikan, dan mengevaluasi secara kuantitatif pipeline **100% Pengolahan Citra Digital (PCD) Klasik + Machine Learning Klasik (nol Deep Learning)** pada dua skenario uji dengan dataset publik yang sepenuhnya dapat direproduksi, ditambah uji stres degradasi kamera jalan (kabur, minim cahaya, hujan/kabut, dan sudut miring CCTV).

Pertanyaan utama yang dijawab secara empiris adalah: **Sejauh mana Pengolahan Citra Digital klasik + Machine Learning sudah cukup (*sufficient*) untuk deteksi jalan berlubang, dan di mana batas alaminya pada tugas lokalisasi?**

---

## 2. Dataset Publik & Protokol Eksperimen Bebas Kebocoran

Seluruh eksperimen menggunakan dua dataset publik dengan **deduplikasi MD5 eksak** dan **split deterministik 70/15/15 (`SEED = 42`)** tanpa kebocoran antar split:

| Track | Sumber Publik | Jumlah Citra Bersih | Pembagian (Train / Val / Test) | Fokus Evaluasi |
|---|---|---|---|---|
| **Track A** | HuggingFace `taroii/pothole-detection` | 437 citra (246 pothole, 191 normal) | 305 / 66 / 66 (stratified) | Skrining jalan berlubang level citra |
| **Track B** | GitHub `bmohanprakash/Pothole_Detection_Dataset` (`Pothole_VOC`) | 665 citra (1.706 bbox valid, 34 box <8 px dibuang) | 465 / 100 / 100 (image-level stratified) | Verifikasi *patch* & lokalisasi *bounding box* |

---

## 3. Metodologi Pengolahan Citra Digital (PCD) & ML Klasik

### 3.1 Pra-Pemrosesan Citra PCD
Setiap citra melalui restorasi kontras & reduksi derau berbasis domain spasial:
1. **CLAHE pada Kanal Luminansi CIE $L^*a^*b^*$:** Citra BGR dikonversi ke ruang warna $L^*a^*b^*$, lalu *Contrast Limited Adaptive Histogram Equalization* (`clipLimit=2.5`, grid $8 \times 8$) diterapkan hanya pada kanal $L^*$ agar kontras rongga lubang meningkat tanpa mendistorsi warna aspal.
2. **Bilateral Filtering:** Penapisan *edge-preserving* ($d=5, \sigma_{\text{color}}=40, \sigma_{\text{space}}=40$) menekan derau sensor/kompresi JPEG sembari mempertahankan ketajaman tepi retakan lubang.

### 3.2 Ekstraksi Fitur PCD Terstruktur
- **Track A (448 dimensi, citra $128\times128$):**
  1. **Color & Luminance (42d):** Histogram 8-bin HSV (24d), statistik kuantil $L^*a^*b^*$ (`mean, std, p10, p50, p90`, 15d), rasio piksel rongga gelap ($L^* < 76$) global & separuh bawah serta gradien luminansi atas-bawah (3d).
  2. **Texture (60d):** *Uniform Local Binary Pattern* (LBP) multi-skala $(P=8, R=1)$ (10d) dan $(P=16, R=2)$ (18d), LBP spasial kuadran bawah-kiri & bawah-kanan (20d), serta **GLCM** 32-level pada jarak $d \in \{1, 3\}$ rata-rata 4 sudut (6 properti $\times 2 = 12$d).
  3. **Shape / Gradient (324d):** *Histogram of Oriented Gradients* (HOG) dengan sel $32\times32$, blok $2\times2$, 9 bin orientasi.
  4. **Edge, Morphology & Frequency (22d):** Statistik gradien **Sobel**, kerapatan tepi **Canny** (global, separuh bawah, maks sel $4\times4$), varians **Laplacian**, respon **Black-Hat Morphology** elips $15\times15$ & $25\times25$, serta rasio energi spektral radial **2D FFT** (frekuensi rendah, menengah, tinggi).
- **Track B Patch Descriptor (365 dimensi, $64\times64$ + Context Ring):**
  - HOG $64\times64$ (324d) + Uniform LBP (10d) + GLCM $32\times32$ (6d) + statistik internal $L^*a^*b^*$/HSV dan **Context Ring** (margin $+35\%$ di luar kotak) untuk mengukur kontras rongga lubang terhadap aspal sekitarnya (25d).

### 3.3 Tiga Metode Lokalisasi Klasik (Track B)
1. **B1 — Pure PCD Heuristic (Zero-ML):** Multi-scale Black-Hat ($21\times21, 41\times41$) pada kanal $L^* \rightarrow$ Otsu thresholding $\rightarrow$ Morphological Opening ($5\times5$) & Closing ($11\times11$) $\rightarrow$ penyaringan kontur (luas, aspek rasio, *solidity*) $\rightarrow$ NMS.
2. **B2 — 2-Stage Classical PCD Proposals + ML (+ Hard Negative Mining):** Proposal wilayah multi-cue (Black-Hat persentil multi-skala, Adaptive Gaussian Thresholding, Canny edge blobs, dan grid kasar) menghasilkan maks 135 proposal/citra (`34,07 ms/img`), lalu diverifikasi oleh pengklasifikasi ML terlatih (dengan 1 putaran *Hard Negative Mining* sebanyak `2.000` sampel negatif tersulit dari split `train`) + NMS.
3. **B3 — Multi-Scale Sliding Window + ML (+ HNM):** Grid jendela geser 4 skala $\times$ 2 aspek rasio (`1.3`, `2.2`) dengan *stride* `0.35`, diklasifikasikan oleh model ML yang sama + NMS.

---

## 4. Hasil Kuantitatif Eksperimen

### 4.1 Track A — Skrining Jalan Berlubang Level Citra (Test Set, $n = 66$)

| Model ML Klasik | 5-Fold CV F1 | Val F1 | Test Acc | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Latih (s) | Infer CPU (ms/img) | Ukuran (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SVM (RBF)** | **0.8647 ± 0.0262** | **0.8615** | **0.8333** | **0.9333** | **0.7568** | **0.8358** | 0.8341 | **0.9102** | 1.227 | 15.66 | 407.3 |
| Random Forest | 0.8594 ± 0.0139 | 0.8235 | 0.7879 | 0.8710 | 0.7297 | 0.7941 | 0.8346 | 0.9079 | 1.566 | 39.42 | 258.0 |
| k-NN ($k=15$) | 0.8547 ± 0.0124 | 0.8529 | 0.7727 | 0.8235 | 0.7568 | 0.7887 | 0.8346 | 0.9050 | 0.059 | 21.95 | 502.7 |
| HistGradientBoosting | 0.8408 ± 0.0397 | 0.8378 | 0.7576 | 0.8182 | 0.7297 | 0.7714 | **0.8350** | 0.9014 | 4.911 | 16.39 | 469.0 |
| Logistic Regression | 0.8548 ± 0.0177 | 0.8333 | 0.7424 | 0.7941 | 0.7297 | 0.7606 | 0.8108 | 0.8908 | 0.052 | **14.99** | **12.3** |
| SVM (Linear) | 0.8440 ± 0.0094 | 0.8333 | 0.7121 | 0.7500 | 0.7297 | 0.7397 | 0.8043 | 0.8861 | 0.125 | 16.22 | 21.2 |

Pada citra uji Track A (`n=66`), **SVM (RBF)** menghasilkan *confusion matrix* `TN=27, FP=2, FN=9, TP=28` (**presisi 93,33%**, hanya **15,66 ms/citra** di CPU tanpa GPU, ukuran model **407,3 KB**).

### 4.2 Studi Ablasi Fitur & Enhancement PCD (Track A, SVM RBF)

| Konfigurasi Fitur | Dimensi | Val F1 | Test Acc | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Color only (HSV + Lab) | 42 | 0.7945 | 0.7121 | 0.7246 | 0.7763 |
| Edge + BlackHat + FFT only | 22 | 0.7463 | 0.6970 | 0.7222 | 0.7642 |
| Texture (LBP + GLCM) only | 60 | 0.8308 | 0.8030 | 0.8060 | 0.8295 |
| HOG only | 324 | 0.8182 | 0.8333 | 0.8308 | 0.8276 |
| Full Fusion (Raw / Tanpa Enhancement) | 448 | 0.8615 | 0.8333 | 0.8358 | 0.8332 |
| **Full Fusion + PCD Enhancement (CLAHE+Bilateral)** | **448** | **0.8615** | **0.8333** | **0.8358** | **0.8341** |

**Temuan:** Gradien bentuk (**HOG**, F1=0.8308) dan tekstur lokal (**LBP+GLCM**, F1=0.8060) adalah kontributor tunggal terkuat, dan fusi keempat keluarga fitur PCD memberi performa tertinggi (**0.8358**). Pada citra bersih, *enhancement* tidak mengubah F1; dampaknya justru terlihat dramatis pada uji degradasi (Bagian 4.4).

### 4.3 Track B — Verifikasi Patch & Lokalisasi Objek End-to-End

1. **Stage-1 Proposal Recall (Val, 100 citra, 260 kotak GT):** Proposal PCD multi-cue mencapai **Recall@IoU≥0.25 = 0.8115** dan **Recall@IoU≥0.50 = 0.4462** dengan rata-rata **135 proposal/citra** dalam **34,07 ms/citra**.
2. **Stage-2 Patch Classification (Test, 1.603 patch, 255 positif):**
   - `SVM (RBF)`: Val F1 = **0.8242**, Test F1 = 0.8282, **Test ROC-AUC = 0.9735**.
   - `HistGradientBoosting`: Val F1 = 0.8119, Test F1 = **0.8566**, Test ROC-AUC = 0.9712 (latih hanya `1,573 s`).
   - `SVM (RBF) + HNM` (+2.000 *hard negatives*): menaikkan **Test Precision dari 0.8067 → 0.9463** (+13,96 poin) dan Test F1 dari 0.8282 → **0.8435**.
3. **End-to-End Classical Object Localization (Test, 100 citra, 255 kotak GT):**

| Metode | Conf | mAP@0.50 | mAP@0.25 | Precision | Recall | F1 | Mean IoU (TP) | Latensi CPU (ms/img) | Ukuran |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1: Pure PCD (`Black-Hat + Otsu`) | 0.40 | 0.0099 | 0.0311 | 0.0500 | 0.1020 | 0.0671 | **0.7130** | **9.10** | 0 MB |
| **B2: PCD Proposals + SVM (RBF) + HNM** | **0.60** | **0.1613** | **0.3992** | **0.3020** | 0.2392 | **0.2670** | 0.6617 | **429.28** | 7.74 MB |
| B3: Sliding Window + SVM (RBF) + HNM | 0.70 | 0.1337 | 0.3623 | 0.1821 | **0.2784** | 0.2202 | 0.6297 | 6103.46 | 7.74 MB |

**Analisis Kritis Track B:**
- **B1 (Pure PCD)** terlalu rapuh terhadap bayangan jalan, tambalan aspal gelap, dan genangan air terang (`mAP@0.50 = 0.0099`).
- **B2 (PCD Proposals + ML)** mengungguli **B3 (Sliding Window)** di seluruh metrik utama (**mAP@0.50: 0.1613 vs 0.1337**, **mAP@0.25: 0.3992 vs 0.3623**, **F1: 0.2670 vs 0.2202**) sekaligus **14,2× lebih cepat** (`429 ms` vs `6.103 ms`).
- Selisih lebar antara **mAP@0.25 (0.3992)** dan **mAP@0.50 (0.1613)**—meski akurasi klasifikasi *patch* mencapai **ROC-AUC 0.9735**—membuktikan hambatan utama detektor klasik terletak pada **ketiadaan *bounding-box regression* terpelajar** dan kegagalan proposal morfologi gelap pada lubang berisi air/pantulan cahaya (`fig05_qualitative_detections.png` pada citra `000412` dan `000523`).

### 4.4 Uji Stres Degradasi Domain CCTV & Cuaca (Raw vs PCD Enhanced)

| Kondisi Uji | Track A (F1 Raw → Enhanced) | Track A (AUC Raw → Enh) | Track B B2 (mAP@0.50 Raw → Enh) | Track B B2 (mAP@0.25 Raw → Enh) |
|---|---|---|---|---|
| `clean` | 0.8358 → **0.8358** | 0.8332 → 0.8341 | 0.1248 → **0.1623** (+30.0%) | 0.2696 → **0.3825** (+41.9%) |
| `blur` (CCTV 0.5x + Gauss) | 0.0000 → **0.5769** | 0.8583 → 0.8397 | 0.1932 → 0.1782 | 0.2680 → **0.3004** |
| `low_light` (Gamma 2.4 + Noise) | 0.7536 → **0.7778** | 0.8201 → 0.8276 | 0.0441 → **0.1039** (+135.6%) | 0.1693 → **0.2806** (+65.7%) |
| `weather` (Kabut + Hujan) | 0.8116 → **0.8358** | 0.8313 → 0.8406 | — | — |
| `cctv_oblique` (Squash $0.55y$) | 0.0000 → **0.0526** | 0.8220 → **0.8313** | 0.0738 → **0.1024** (+38.8%) | 0.1822 → **0.2881** (+58.1%) |

**Temuan Penting:**
1. **CLAHE + Bilateral Filter terbukti esensial di kondisi buruk:** Pada Track B `low_light`, *enhancement* menggandakan **mAP@0.50 lebih dari 2×** (`0.0441 → 0.1039`) dan pada `cctv_oblique` menaikkan mAP@0.25 dari `0.1822 → 0.2881`. Pada Track A `weather`, performa pulih penuh ke `F1 = 0.8358`.
2. **Pergeseran Kalibrasi pada Blur & Oblique:** Pada Track A `blur` dan `cctv_oblique`, **ROC-AUC tetap tinggi (`0.8313–0.8583`)**, artinya SVM masih mengurutkan citra berlubang vs normal dengan baik, tetapi pergeseran skala fitur menggeser probabilitas ke bawah ambang `0.50` sehingga F1 turun drastis kecuali dilakukan kalibrasi ambang atau *enhancement*.

---

## 5. Kesimpulan Ilmiah: Kapan ML Klasik Cukup vs Kapan Pendekatan Lain Dibutuhkan?

Berdasarkan evaluasi empiris di atas, pendekatan **PCD + Classical ML sudah memadai** untuk skrining dan verifikasi, namun **memiliki batas alami pada lokalisasi multi-objek yang rapat/kompleks**:

| Tugas / Skenario | Apakah PCD + ML Klasik Cukup? | Bukti Empiris |
|---|---|---|
| **Skrining Jalan Berlubang (Image-Level / Dashcam Triage)** | **YA — Sangat Cukup** | `SVM (RBF)` + 448 fitur PCD mencapai **F1 = 0.8358, Precision = 0.9333, PR-AUC = 0.9102**, ukuran **407 KB**, latih **1,23 s**, inferensi **15,66 ms/img di CPU** (tanpa GPU). |
| **Verifikasi Kandidat Wilayah (Patch Verification)** | **YA — Sangat Cukup** | `HistGradientBoosting` mencapai **Test F1 = 0.8566**, dan `SVM (RBF) + HNM` mencapai **ROC-AUC = 0.9715, Precision = 0.9463**. |
| **Lokalisasi Bounding Box Ketat (IoU ≥ 0.50) Multi-Objek** | **TERBATAS tanpa Regresi Kotak** | Tanpa *bounding-box regression* terpelajar dan fitur konteks semantik dalam, B2 berhenti di **mAP@0.50 = 0.1613** (mAP@0.25 = 0.3992). |

### Rekomendasi Desain Sistem Praktis
Untuk implementasi lapangan hemat komputasi, rancangan optimal adalah **Two-Stage Gatekeeper**:
1. Terapkan **PCD Preprocessing (CLAHE Lab-L + Bilateral)** untuk menormalkan kondisi malam/kabut.
2. Gunakan **Track A SVM-RBF (`15,66 ms/img` CPU)** sebagai penyaring awal berkecepatan tinggi guna membuang frame jalan mulus.
3. Jalankan lokalisasi lebih lanjut hanya pada frame yang terindikasi positif oleh tahap skrining.

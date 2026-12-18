# 🎓 Klasifikasi Tingkat Kelulusan Perguruan Tinggi (U.S. College Scorecard)

Proyek akhir mata kuliah Machine Learning (2025B), Universitas Negeri Surabaya. Pipeline klasifikasi empat kelas untuk memprediksi tingkat kelulusan kampus di Amerika Serikat, dengan seleksi fitur untuk data berdimensi tinggi. Dibangun dengan scikit-learn dan XGBoost.

> **Judul proposal:** Klasifikasi Tingkat Kelulusan Tepat Waktu Perguruan Tinggi Menggunakan Random Forest dengan Seleksi Fitur Dimensi Tinggi pada Data U.S. College Scorecard

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-green?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

## 🖼️ Visualisasi

| Perbandingan model | Metrik per kelas | 10 fitur terpenting |
|---|---|---|
| ![Perbandingan model](images/perbandingan_model.png) | ![Metrik per kelas](images/metrik_per_kelas.png) | ![Fitur terpenting](images/fitur_terpenting.png) |

## ⚡ Hasil Utama

| Item | Nilai |
|---|---|
| Model akhir | XGBoost (hasil tuning) |
| Akurasi data uji | 67,54% |
| Macro F1 data uji | 67,32% |
| Macro F1 validasi silang | 68,03% |
| Jumlah fitur setelah seleksi | 30 (dari 1.458) |
| Data | 2.278 institusi (1.822 latih, 456 uji) |

### Perbandingan model

| Model | Macro F1 default (uji) | Macro F1 CV (tuning) | Akurasi uji (tuning) | Macro F1 uji (tuning) |
|---|---|---|---|---|
| Decision Tree | 0,5488 | 0,6046 | 0,5855 | 0,5890 |
| Logistic Regression | 0,6007 | 0,6029 | 0,5943 | 0,5939 |
| Random Forest | 0,6685 | 0,6713 | 0,6579 | 0,6576 |
| **XGBoost** | 0,6631 | **0,6803** | **0,6754** | **0,6732** |

### Perbandingan reduksi fitur (XGBoost)

| Metode | Jumlah fitur | Akurasi | Macro F1 |
|---|---|---|---|
| **SelectFromModel (RF)** | 30 | 0,6645 | 0,6631 |
| PCA (95% varians) | 304 | 0,6360 | 0,6363 |

## 📌 Gambaran Proyek

Data College Scorecard memuat ribuan kolom tentang kampus, tapi banyak yang kosong dan saling berkaitan. Target kami berasal dari `C150_4`, yaitu persentase mahasiswa baru yang lulus dalam 150% waktu normal (enam tahun untuk program sarjana empat tahun). Nilainya dipotong dengan kuartil menjadi empat kelas seimbang:

| Kelas | Rentang `C150_4` | Jumlah |
|---|---|---|
| Rendah | sampai 36,92% | 571 |
| Sedang | 36,92% sampai 51,29% | 568 |
| Tinggi | 51,29% sampai 66,27% | 569 |
| Sangat Tinggi | di atas 66,27% | 570 |

Catatan: istilah "tepat waktu" di judul dipakai dalam arti kelulusan dalam batas 150% waktu normal, bukan lulus persis empat tahun.

## 🧠 Alur Kerja

```
Data mentah (6.272 baris x 3.379 kolom)
  -> Ambil baris dengan C150_4 terisi (2.278) -> bentuk 4 kelas (kuartil)
  -> Buang 264 kolom berpotensi bocor (C150, C200, C100, OMAWDP, OMENRAP, RET_*, ID, dst.)
  -> Split stratified 80/20 (random_state=42)
  -> Prapemrosesan (fit di data latih saja):
       buang kolom numerik kosong > 50% -> imputasi (median / modus)
       -> one-hot (CONTROL, REGION, HIGHDEG) -> buang kolom konstan -> StandardScaler
  -> Reduksi fitur: SelectFromModel (RF) vs PCA 95%
  -> Model default: Decision Tree, Logistic Regression, Random Forest, XGBoost
  -> Tuning: RandomizedSearchCV (cv=3, scoring f1_macro, maks. 8 kandidat)
  -> Evaluasi: akurasi, Macro F1, laporan per kelas, feature importance
```

## 📊 Hasil per Kelas (XGBoost terpilih)

| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| Rendah | 0,73 | 0,72 | 0,73 |
| Sedang | 0,57 | 0,54 | 0,56 |
| Tinggi | 0,61 | 0,60 | 0,60 |
| Sangat Tinggi | 0,77 | 0,84 | 0,81 |

Kelas Sedang paling sulit dikenali. Dugaan kami, kampus di dekat titik potong kuartil secara praktis mirip satu sama lain.

## ⚠️ Keterbatasan (baca ini)

- **Kemungkinan kebocoran data.** Fitur keluarga `OMENRU*` (sekitar 27% dari total importance) kami duga merupakan pelengkap hitung-hitungan dari angka kelulusan (persentase kohort dengan status tidak diketahui pada 8 tahun). Filter anti-bocor di notebook hanya membuang `OMAWDP` dan `OMENRAP`. Fitur progres kohort seperti `*_ORIG_YR*`, `WDRAW_*`, dan `TRANS_4` juga dekat secara konsep dengan kelulusan. Jadi skor sekitar 67% sebaiknya dibaca sebagai taksiran dari indikator hasil studi, bukan prediksi murni dari ciri kampus.
- **Langkah lanjutan:** jalankan ulang tanpa `OMENRU*`, `*_ORIG_YR*`, dan `TRANS*`, lalu bandingkan skornya.
- Data uji hanya 456 baris, jadi selisih 1 sampai 2 poin antar model belum tentu bermakna.
- Pencarian hyperparameter hanya mencoba paling banyak 8 kandidat acak.
- Seleksi fitur dijalankan di luar validasi silang, sehingga skor CV sedikit optimistis.
- Titik potong kuartil dihitung sebelum pembagian latih dan uji.
- Judul proposal menyebut Random Forest, sedangkan model akhir adalah XGBoost (menang di validasi silang). Random Forest tetap dibandingkan dan hasilnya hanya sedikit di bawahnya.

## ⚙️ Cara Menjalankan

1. Clone repo
   ```bash
   git clone https://github.com/<username>/college-scorecard-graduation-classification
   cd college-scorecard-graduation-classification
   ```
2. Buat virtual environment (disarankan)
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate
   # macOS / Linux: source venv/bin/activate
   ```
3. Pasang dependensi
   ```bash
   pip install -r requirements.txt
   ```
4. Siapkan dataset sesuai petunjuk di [dataset/README.md](dataset/README.md).
5. Buka notebook
   ```bash
   jupyter notebook notebook/klasifikasi_kelulusan.ipynb
   ```

> Notebook aslinya dikerjakan di Google Colab dan memuat data lewat `google.colab.drive`. Kalau dijalankan lokal, ganti bagian itu dengan path ke berkas CSV di folder `dataset/`. Alternatifnya, buka langsung di Colab dan sesuaikan path Drive-nya.

## 🗂️ Struktur Proyek

```
college-scorecard-graduation-classification/
├── notebook/
│   └── klasifikasi_kelulusan.ipynb   <- seluruh pipeline dan eksperimen
├── dataset/
│   └── README.md                     <- cara mengunduh data (CSV tidak diunggah)
├── images/                           <- grafik hasil
├── laporan/
│   ├── Laporan Akhir Machine Learning.docx
│   └── Laporan Akhir Machine Learning.pdf
├── requirements.txt
├── LICENSE
└── README.md
```

## 🛠️ Teknologi

| Tool | Fungsi |
|---|---|
| pandas, NumPy | Pengolahan data |
| scikit-learn | Prapemrosesan, SelectFromModel, PCA, model, tuning, metrik |
| XGBoost | Model gradient boosting |
| matplotlib, seaborn | Visualisasi |

## 📚 Sumber Data

U.S. Department of Education, *College Scorecard* (Most-Recent-Cohorts-Institution): https://collegescorecard.ed.gov/data

## 🙋 Tim

- Ridho Aryo Ramadhan (25032014069)
- Raffi Khairan Hidayat (25032014040)

Mata kuliah Machine Learning (2025B), Universitas Negeri Surabaya.

## 📄 Lisensi

Proyek ini memakai lisensi MIT. Lihat berkas [LICENSE](LICENSE).

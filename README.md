# Skripsi V3 — Analisis Sentimen Berita Keuangan & Prediksi Harga Saham LQ45

## Deskripsi Proyek

Proyek ini merupakan penelitian skripsi yang mengeksplorasi hubungan antara **sentimen berita keuangan berbahasa Indonesia** dengan **pergerakan harga saham** di Bursa Efek Indonesia, khususnya saham-saham yang tergabung dalam indeks **LQ45**.

Pendekatan yang digunakan adalah **dua tahap pipeline**:

1. **Tahap 1 (Notebook 1)** — Fine-tuning model **IndoBERT** untuk menganalisis sentimen judul berita keuangan, kemudian mengekstrak skor sentimen numerik untuk setiap berita.
2. **Tahap 2 (Notebook 2)** — Membangun model **LSTM** dan **Hybrid** yang menggabungkan data harga saham historis dengan skor sentimen berita untuk memprediksi pergerakan harga saham.

Dengan menggabungkan dua sumber informasi ini (data kuantitatif harga dan data kualitatif sentimen), penelitian ini bertujuan untuk menunjukkan bahwa sentimen berita dapat meningkatkan akurasi prediksi harga saham dibandingkan model yang hanya menggunakan data harga saja.

---

## Struktur Folder

```
Skripsi V3/
│
├── Notebook_1_Sentiment_Analysis_Skripsi_V3.ipynb   # Pipeline analisis sentimen (IndoBERT)
├── Notebook_2_LSTM&Hybrid_Model_V3.ipynb            # Pipeline prediksi harga saham (LSTM & Hybrid)
├── dataset.csv                                       # Dataset mentah: ~9.819 judul berita keuangan
├── dataset_final_with_scores.csv                     # Dataset + skor sentimen (output Notebook 1)
├── requirements.txt                                  # Dependensi Python
├── README.md                                         # Dokumentasi proyek (file ini)
└── docs/
    └── images/                                       # Folder untuk gambar visualisasi
        ├── 01_distribusi_label_training.png
        ├── 02_prediksi_sebelum_finetuning.png
        ├── 03_training_progress.png
        ├── 04_prediksi_sesudah_finetuning.png
        ├── 05_cumulative_return_lq45.png
        ├── 06_gaining_ranking.png
        ├── 07_news_volume_vs_gain.png
        ├── 08_tren_harga_emiten.png
        ├── 09_lstm_training_results.png
        └── 10_hybrid_model_results.png
```

> **Catatan untuk pengguna:** Folder `docs/images/` telah disediakan. Anda perlu mengambil screenshot dari output setiap notebook dan menyimpannya dengan nama file yang sesuai di atas. Panduan lengkap ada di bagian [Panduan Pengisian Gambar](#panduan-pengisian-gambar) di bawah.

---

## Alur Kerja Proyek (Pipeline)

Berikut adalah diagram alur kerja keseluruhan proyek:

```
┌─────────────────────────────────────────────────────────────────┐
│                        TAHAP 1 (Notebook 1)                     │
│                                                                  │
│  dataset.csv ──► Preprocessing ──► Fine-tune IndoBERT            │
│       │              │                    │                       │
│  ~9.819 berita   Cleaning teks      3 epoch training             │
│  keuangan        Stratified Split   AdamW optimizer              │
│                  (80/10/10)         Val Acc: ~90.7%              │
│                                         │                        │
│                              Ekstraksi Sentiment Score           │
│                              (P_positif - P_negatif)             │
│                                         │                        │
│                          dataset_final_with_scores.csv           │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                        TAHAP 2 (Notebook 2)                     │
│                                                                  │
│  dataset_final_with_scores.csv + Yahoo Finance (yfinance)       │
│       │                               │                          │
│  Skor sentimen berita            Harga saham LQ45               │
│  per tanggal                     (Jan 2024 – Mar 2025)          │
│       │                               │                          │
│       └───────────┬───────────────────┘                          │
│                   ▼                                              │
│         ┌─────────────────┐                                      │
│         │  Model LSTM     │  ← Harga saja                       │
│         │  Model Hybrid   │  ← Harga + Sentimen                 │
│         └─────────────────┘                                      │
│                   │                                              │
│         Perbandingan performa                                    │
│         & analisis hasil                                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## Notebook 1: Analisis Sentimen dengan IndoBERT

### Tujuan
Membangun model analisis sentimen yang mampu mengklasifikasikan judul berita keuangan Indonesia ke dalam tiga kategori: **negatif**, **netral**, dan **positif**, kemudian mengekstrak skor sentimen kontinu untuk setiap berita.

### Tahap 1: Inisialisasi & Preprocessing

Dataset `dataset.csv` berisi **~9.819 baris** judul berita keuangan Indonesia beserta label sentimennya. Proses preprocessing meliputi:

- **Pembersihan teks khusus finansial**: menghapus URL, karakter non-alfanumerik (kecuali spasi, persen, titik/koma yang penting untuk angka finansial), dan spasi berlebih.
- **Standarisasi label**: negatif → 0, netral → 1, positif → 2 (sesuai format IndoNLU).
- **Stratified Shuffle Split**: membagi data menjadi Train (80%), Validation (10%), Test (10%) dengan proporsi label yang seimbang di setiap split.

Hasil split data:

| Split      | Jumlah | Negatif | Netral | Positif |
|------------|--------|---------|--------|---------|
| Training   | 7.855  | 2.061   | 3.485  | 2.309   |
| Validation | 982    | 257     | 436    | 289     |
| Testing    | 982    | –       | –      | –       |

<!-- GAMBAR: Screenshot distribusi label training -->
![Distribusi Label Training](docs/images/01_distribusi_label_training.png)

### Tahap 2: Setup & Inisialisasi IndoBERT

Model yang digunakan adalah **`indobenchmark/indobert-large-p2`** — model BERT yang telah di-pretrain pada corpus bahasa Indonesia oleh tim IndoNLU. Model ini di-load sebagai `BertForSequenceClassification` dengan 3 label output.

Konfigurasi:
- **Tokenizer**: BertTokenizer dari `indobenchmark/indobert-large-p2`
- **Max Length**: 128 token
- **Device**: CUDA (GPU T4 di Google Colab)
- **Random Seed**: 42 (untuk reproduktibilitas)

### Tahap 3A: Uji Coba Sebelum Fine-Tuning

Sebelum fine-tuning, model diuji pada 5 sampel data test untuk melihat baseline performa. Hasilnya menunjukkan bahwa model pre-trained **belum mampu** mengklasifikasikan sentimen berita keuangan dengan baik — hampir semua prediksi menghasilkan "negative" dengan confidence rendah (~39-48%).

<!-- GAMBAR: Screenshot hasil prediksi sebelum fine-tuning -->
![Prediksi Sebelum Fine-Tuning](docs/images/02_prediksi_sebelum_finetuning.png)

### Tahap 3B-3C: Fine-Tuning IndoBERT

Fine-tuning dilakukan menggunakan **Native PyTorch** (bukan library IndoNLU) dengan konfigurasi:

| Parameter       | Nilai          |
|-----------------|----------------|
| Batch Size      | 16             |
| Learning Rate   | 2e-5           |
| Optimizer       | AdamW          |
| Epochs          | 3              |
| Max Token Length | 128           |

Hasil training menunjukkan penurunan loss yang konsisten dan akurasi validasi yang meningkat:

| Epoch | Train Loss | Val Accuracy |
|-------|------------|--------------|
| 1     | 0.3689     | 90.22%       |
| 2     | 0.1266     | 89.92%       |
| 3     | 0.0649     | **90.73%**   |

<!-- GAMBAR: Screenshot progress training (output cell) -->
![Training Progress](docs/images/03_training_progress.png)

### Tahap 3D: Prediksi Setelah Fine-Tuning

Setelah fine-tuning, model diuji kembali pada 5 sampel yang sama. Hasilnya menunjukkan **peningkatan drastis** — model kini mampu mengklasifikasikan sentimen dengan confidence tinggi (95-99%):

| Judul Berita | Label Asli | Prediksi | Confidence |
|---|---|---|---|
| IHSG Melesat Sehari Setelah Pengurus Danantara Diumumkan | positif | positive | **99.43%** |
| APBN Terakhir Jokowi Tekor, Defisit Diramal Rp609 T... | negatif | negative | **99.82%** |
| Dolar Tembus Level Rp15200, Rupiah Siap Happy Weekend! | positif | negative | 95.44% |
| Harga Saham Volatilitas, Ini Penjelasan Manajemen... | negatif | negative | **96.21%** |
| Rupiah Dapat 2 Booster, Dolar Lanjut Turun ke Rp 16.235 | positif | positive | **98.57%** |

<!-- GAMBAR: Screenshot hasil prediksi setelah fine-tuning -->
![Prediksi Setelah Fine-Tuning](docs/images/04_prediksi_sesudah_finetuning.png)

### Tahap 3E: Ekstraksi Sentiment Score

Langkah terakhir Notebook 1 adalah mengekstrak **skor sentimen kontinu** untuk seluruh 9.819 data. Rumus yang digunakan:

```
sentiment_score = P(positif) - P(negatif)
```

Skor ini menghasilkan nilai antara **-1.0** (sangat negatif) hingga **+1.0** (sangat positif), yang lebih informatif dibandingkan label diskrit karena menangkap intensitas sentimen.

Hasil disimpan ke **`dataset_final_with_scores.csv`**, yang menjadi input untuk Notebook 2.

---

## Notebook 2: Prediksi Harga Saham dengan LSTM & Hybrid Model

### Tujuan
Membangun model prediksi harga saham yang memanfaatkan kombinasi data harga historis dan skor sentimen berita, lalu membandingkan performanya dengan model yang hanya menggunakan data harga.

### Cell 1: Setup & Load Data Sentimen

Memuat `dataset_final_with_scores.csv` yang berisi skor sentimen dari setiap berita. Data tanggal dikonversi dan di-localize untuk memudahkan penggabungan dengan data harga saham.

### Definisi Saham LQ45 & Sektor

Penelitian ini memantau **13 emiten LQ45** dari berbagai sektor:

| Ticker  | Sektor                  | Nama Perusahaan         |
|---------|-------------------------|-------------------------|
| BBRI.JK | Finance                 | Bank BRI                |
| BMRI.JK | Finance                 | Bank Mandiri            |
| BBNI.JK | Finance                 | Bank BNI                |
| BBCA.JK | Finance                 | Bank BCA                |
| TLKM.JK | Infrastruktur          | Telkom Indonesia        |
| GOTO.JK | Technology              | GoTo Gojek Tokopedia    |
| ASII.JK | Industrials             | Astra International     |
| UNTR.JK | Industrials             | United Tractors         |
| ANTM.JK | Basic Materials         | Aneka Tambang           |
| ADRO.JK | Energy                  | Adaro Energy            |
| PTBA.JK | Energy                  | Bukit Asam              |
| KLBF.JK | Healthcare              | Kalbe Farma             |
| UNVR.JK | Consumer Non-Cyclicals  | Unilever Indonesia      |

Periode data: **Januari 2024 – Maret 2025** (295 hari trading).

### Analisis Cumulative Return

Dihitung menggunakan rumus: `((Harga Akhir / Harga Awal) - 1) × 100%`

Hasil analisis menunjukkan variasi performa yang signifikan antar emiten:

| Peringkat | Ticker  | Sektor                  | Return (%)   |
|-----------|---------|-------------------------|-------------|
| 1         | ADRO.JK | Energy                  | **+32.43%** |
| 2         | PTBA.JK | Energy                  | +15.25%     |
| 3         | UNTR.JK | Industrials             | +10.06%     |
| 4         | ANTM.JK | Basic Materials         | +2.14%      |
| 5         | ASII.JK | Industrials             | -4.02%      |
| ...       | ...     | ...                     | ...         |
| 11        | KLBF.JK | Healthcare              | -28.51%     |
| 12        | TLKM.JK | Infrastruktur           | -35.91%     |
| 13        | UNVR.JK | Consumer Non-Cyclicals  | **-62.63%** |

**Insight**: Sektor **Energy** mendominasi sebagai top gainer, sementara sektor **Consumer Non-Cyclicals** (UNVR) mengalami penurunan terbesar.

<!-- GAMBAR: Screenshot grafik cumulative return LQ45 -->
![Cumulative Return LQ45](docs/images/05_cumulative_return_lq45.png)

### Analisis Gaining & Sektor

Visualisasi dibuat dalam dua panel:
1. **Panel Kiri**: Peringkat gain keseluruhan per emiten
2. **Panel Kanan**: Top gainer di masing-masing sektor

<!-- GAMBAR: Screenshot grafik gaining ranking -->
![Gaining Ranking](docs/images/06_gaining_ranking.png)

### Analisis Volume Berita & Pemilihan Subjek

Untuk memastikan model LSTM memiliki cukup data sentimen untuk belajar, dilakukan analisis volume berita per emiten. Emiten dengan volume berita terlalu sedikit (<50) akan menghadapi masalah *data sparsity*.

Hasil analisis menunjukkan bahwa emiten sektor **Finance** mendominasi volume berita (BBRI: 375, BBNI: 227, BMRI: 219), sementara emiten sektor **Industrials** memiliki volume berita paling sedikit (UNTR: 4).

**Rekomendasi subjek penelitian**: Emiten yang memenuhi kriteria gain positif DAN volume berita > 50 adalah **ANTM.JK** (53 berita, gain +2.14%).

<!-- GAMBAR: Screenshot scatter plot news volume vs gain -->
![News Volume vs Gain](docs/images/07_news_volume_vs_gain.png)

### Tren Harga Emiten Terpilih

Visualisasi tren harga penutupan untuk 5 emiten terpilih (BBRI, BBNI, BBCA, BMRI, GOTO) selama periode penelitian.

<!-- GAMBAR: Screenshot grafik tren harga emiten -->
![Tren Harga Emiten](docs/images/08_tren_harga_emiten.png)

### Model LSTM & Hybrid

Notebook 2 membangun dan membandingkan dua pendekatan model:

1. **Model LSTM (Baseline)**: Hanya menggunakan fitur harga saham historis
2. **Model Hybrid (LSTM + Sentimen)**: Menggabungkan fitur harga saham dengan skor sentimen dari IndoBERT

<!-- GAMBAR: Screenshot hasil training LSTM -->
![LSTM Training Results](docs/images/09_lstm_training_results.png)

<!-- GAMBAR: Screenshot hasil model hybrid -->
![Hybrid Model Results](docs/images/10_hybrid_model_results.png)

---

## Dataset

### `dataset.csv` (Input Awal)
| Kolom     | Tipe     | Deskripsi                                            |
|-----------|----------|------------------------------------------------------|
| judul     | string   | Judul berita keuangan dalam bahasa Indonesia         |
| tanggal   | datetime | Tanggal publikasi berita                             |
| sentimen  | string   | Label sentimen: `negatif`, `netral`, atau `positif`  |

### `dataset_final_with_scores.csv` (Output Notebook 1 → Input Notebook 2)
| Kolom                      | Tipe     | Deskripsi                                                    |
|----------------------------|----------|--------------------------------------------------------------|
| judul                      | string   | Judul berita asli                                            |
| tanggal                    | datetime | Tanggal publikasi                                            |
| sentimen                   | string   | Label sentimen asli                                          |
| teks_bersih                | string   | Judul setelah preprocessing (lowercase, bersih URL, dll.)    |
| label                      | int      | Label numerik: 0 (negatif), 1 (netral), 2 (positif)         |
| sentiment_score_indobert   | float    | Skor sentimen kontinu: -1.0 (negatif) s/d +1.0 (positif)   |

---

## Teknologi & Library

| Kategori               | Library/Tool                                                      |
|------------------------|-------------------------------------------------------------------|
| Bahasa Pemrograman     | Python 3.x                                                        |
| Deep Learning          | PyTorch (`torch`)                                                 |
| NLP / Pre-trained Model | HuggingFace `transformers`, IndoBERT (`indobenchmark/indobert-large-p2`) |
| Data Science           | `pandas`, `numpy`, `scikit-learn`                                 |
| Data Keuangan          | Yahoo Finance API (`yfinance`)                                    |
| Visualisasi            | `matplotlib`, `seaborn`                                           |
| Environment            | Google Colab (GPU T4)                                             |

---

## Cara Menjalankan

### Prasyarat
- Python 3.8+
- GPU disarankan (proyek dikembangkan dengan Google Colab GPU T4)

### Langkah-langkah

```bash
# 1. Masuk ke folder proyek
cd "Skripsi V3"

# 2. Install dependensi
pip install -r requirements.txt

# 3. Jalankan Notebook 1 (Sentiment Analysis) terlebih dahulu
#    Output: dataset_final_with_scores.csv

# 4. Setelah Notebook 1 selesai, jalankan Notebook 2 (LSTM & Hybrid)
#    Input: dataset_final_with_scores.csv + data harga dari Yahoo Finance
```

> **Penting:** Notebook harus dijalankan **berurutan** — Notebook 1 menghasilkan file yang dibutuhkan oleh Notebook 2.

---

## Hasil Utama

| Metrik                                    | Nilai           |
|-------------------------------------------|-----------------|
| Akurasi Sentimen IndoBERT (Validasi)      | **~90.7%**      |
| Top Gainer (Jan 2024 – Mar 2025)          | ADRO.JK (+32.4%) |
| Top Loser                                  | UNVR.JK (-62.6%) |
| Rekomendasi Subjek Penelitian             | ANTM.JK         |

---

## Panduan Pengisian Gambar

Folder `docs/images/` telah disediakan. Berikut panduan untuk mengisi setiap gambar:

| No | Nama File | Sumber | Cara Mendapatkan |
|----|-----------|--------|------------------|
| 1 | `01_distribusi_label_training.png` | Notebook 1, Cell 1 | Screenshot output distribusi label (Train/Val/Test) |
| 2 | `02_prediksi_sebelum_finetuning.png` | Notebook 1, Tahap 3A | Screenshot tabel prediksi **sebelum** fine-tuning |
| 3 | `03_training_progress.png` | Notebook 1, Fine-Tuning Cell | Screenshot output training (Epoch, Train Loss, Val Acc) |
| 4 | `04_prediksi_sesudah_finetuning.png` | Notebook 1, Tahap 3D | Screenshot tabel prediksi **setelah** fine-tuning |
| 5 | `05_cumulative_return_lq45.png` | Notebook 2, Visualisasi Return | Screenshot grafik bar cumulative return |
| 6 | `06_gaining_ranking.png` | Notebook 2, Visualisasi Gaining | Screenshot grafik 2-panel (ranking + top per sektor) |
| 7 | `07_news_volume_vs_gain.png` | Notebook 2, Sweet Spot | Screenshot grafik 2-panel (bar berita + scatter quadrant) |
| 8 | `08_tren_harga_emiten.png` | Notebook 2, Tren Harga | Screenshot line chart harga penutupan 5 emiten |
| 9 | `09_lstm_training_results.png` | Notebook 2, Model LSTM | Screenshot hasil training/evaluasi model LSTM |
| 10 | `10_hybrid_model_results.png` | Notebook 2, Model Hybrid | Screenshot hasil model Hybrid (LSTM + Sentimen) |

**Cara mengambil screenshot dari Google Colab:**
1. Jalankan cell yang menghasilkan output/grafik
2. Klik kanan pada output → *Save image as...* (untuk grafik), atau screenshot manual (untuk teks output)
3. Simpan ke folder `docs/images/` dengan nama file yang sesuai

---

## Catatan Penting

- Proyek ini dirancang untuk dijalankan **berurutan**: Notebook 1 → Notebook 2.
- File `dataset_final_with_scores.csv` adalah **output** Notebook 1 dan **input** Notebook 2.
- Model IndoBERT memerlukan **GPU** untuk fine-tuning yang efisien.
- Data harga saham diambil *real-time* dari Yahoo Finance — hasil mungkin sedikit berbeda jika dijalankan pada waktu berbeda.

---

## Informasi

- **Tipe Proyek:** Skripsi (Versi 3)
- **Topik:** Analisis Sentimen Berita Keuangan & Prediksi Harga Saham Menggunakan IndoBERT + LSTM
- **Platform Pengembangan:** Google Colab

# 📊 ML Dashboard — Panduan Penggunaan

Dashboard analisis data dengan Machine Learning berbasis Python + Streamlit.
Mendukung Klasifikasi, Prediksi/Regresi, dan Clustering.

---

## ⚙️ Cara Install & Jalankan

### 1. Pastikan Python sudah terinstall
```
python --version   # minimal Python 3.9
```

### 2. Install library yang dibutuhkan
Buka terminal, masuk ke folder project, lalu:
```
pip install -r requirements.txt
```

### 3. Jalankan dashboard
```
streamlit run app.py
```

Dashboard akan otomatis terbuka di browser: http://localhost:8501

---

## 📁 Struktur File

```
ml_dashboard/
├── app.py              ← File utama dashboard (jalankan ini)
├── ml_engine.py        ← Logika Machine Learning
├── data_handler.py     ← Import & preprocessing data
├── requirements.txt    ← Daftar library Python
└── README.md           ← Panduan ini
```

---

## 🚀 Cara Pakai

1. **Upload data** — drag & drop file Excel (.xlsx) atau CSV di sidebar kiri
2. **Filter data** — gunakan checkbox dan slider untuk menyaring data
3. **Pilih jenis ML** — Klasifikasi, Prediksi, atau Clustering
4. **Pilih target** — kolom yang ingin diprediksi/diklasifikasikan
5. **Klik Jalankan** — sistem akan melatih model dan tampilkan grafik hasil

---

## 🤖 Jenis ML yang Tersedia

| Jenis | Kapan dipakai | Contoh |
|---|---|---|
| Klasifikasi | Prediksi kategori/label | Aktif/Tidak Aktif |
| Prediksi (Regresi) | Prediksi nilai angka | Harga, Pendapatan |
| Clustering | Pengelompokan data | Segmentasi pelanggan |

---

## 📌 Format Excel yang Didukung

- File: `.xlsx`, `.xls`, `.csv`
- Ukuran: hingga 100.000+ baris
- Kolom: numerik dan kategorik (otomatis diproses)
- Missing values: ditangani otomatis (isi dengan median/modus)

---

## 💡 Tips

- Untuk **klasifikasi**, pastikan kolom target berisi nilai kategori (0/1, A/B, dll.)
- Untuk **prediksi**, pilih kolom numerik sebagai target
- Untuk **clustering**, pilih minimal 2 kolom numerik sebagai fitur
- Gunakan tab **Eksplorasi Data** dulu sebelum jalankan ML

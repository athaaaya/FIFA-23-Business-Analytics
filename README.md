# ML Dashboard — Panduan Penggunaan

Dashboard analisis data dengan Machine Learning berbasis Python + Streamlit.
Mendukung Klasifikasi, Prediksi/Regresi, dan Clustering.

---

## How to Run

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

## Struktur File

```
ml_dashboard/
├── app.py              ← File utama dashboard (jalankan ini)
├── ml_engine.py        ← Logika Machine Learning
├── data_handler.py     ← Import & preprocessing data
├── requirements.txt    ← Daftar library Python
└── README.md           ← Panduan ini
```

---



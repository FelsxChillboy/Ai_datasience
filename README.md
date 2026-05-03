# E-Commerce AI Data Science Project

Proyek ini membangun sistem analisis data e-commerce lengkap dari data understanding, preprocessing, EDA, hingga model regresi dan dashboard Streamlit.

## Struktur Project

- `dataset/` : raw CSV data
- `src/data_science_project.py` : modul utama untuk load, preprocess, EDA, dan modeling
- `app.py` : Streamlit dashboard entry-point
- `requirements.txt` : daftar dependensi
- `analysis.ipynb` : notebook analisis profesional

## Cara Jalankan

1. Aktifkan lingkungan Python:
   ```bash
   "c:/Users/Ahmad Azaruddin/Downloads/data_sience/myenv/Scripts/python.exe" -m pip install -r requirements.txt
   ```
2. Jalankan dashboard:
   ```bash
   streamlit run app.py
   ```

## Ringkasan Fitur

- Pembersihan data dan feature engineering
- EDA dengan metrik bisnis dan visualisasi
- Model regresi untuk prediksi sales
- Dashboard interaktif dengan filter kota dan kategori
- Perbandingan target vs realisasi

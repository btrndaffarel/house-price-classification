# 🏡 Prediksi Kategori Harga Rumah

Proyek ini merupakan implementasi **end-to-end machine learning pipeline** untuk mengklasifikasikan harga rumah ke dalam tiga kategori, yaitu **Murah, Sedang, dan Mahal**, berdasarkan berbagai fitur atau karakteristik rumah yang tersedia pada dataset.

---

## 🚀 Ringkasan Proyek

Pipeline ini mencakup tahapan utama dalam proses pembelajaran mesin, mulai dari **pra-pemrosesan data (data preprocessing)**, **pelatihan model (model training)**, **evaluasi performa model (model evaluation)**, hingga **pembuatan file submission akhir (final submission)**.  
Model utama yang digunakan dalam proyek ini adalah *Logistic Regression* dengan pendekatan *multinomial classification*.

---

## 🧩 Fitur Utama

✅ Pra-pemrosesan data otomatis menggunakan:
- **Imputer** untuk menangani nilai kosong (missing values).  
- **StandardScaler** untuk menormalisasi fitur numerik.  
- **OneHotEncoder** untuk mengubah variabel kategorikal menjadi numerik.  

✅ Pelatihan model menggunakan:
- **Logistic Regression** dengan `class_weight='balanced'` untuk menangani distribusi kelas yang tidak seimbang.  

✅ Evaluasi model mencakup:
- Akurasi (*Accuracy*)  
- Nilai F1-Macro  
- *Classification Report*  
- *Confusion Matrix*  

✅ Pipeline terintegrasi dengan **joblib** untuk penyimpanan dan pemuatan model dengan mudah.  

---

## 🧠 Teknologi yang Digunakan

| Komponen | Teknologi |
|-----------|------------|
| Bahasa Pemrograman | Python 3.10+ |
| Library Utama | pandas, scikit-learn, joblib |
| Model | Logistic Regression (multinomial) |
| Framework | scikit-learn Pipeline |

---

## ⚙️ Cara Menjalankan Proyek

1. Pastikan semua dependensi sudah terinstal:
   
    ```bash
   pip install pandas scikit-learn joblib
    
2. Pastikan semua dependensi sudah terinstal:
   
    ```bash
    TRAIN_PATH = r"d:\Project\Machine Learning\Prediksi Harga Rumah\Data\train.csv"
    TEST_PATH = r"d:\Project\Machine Learning\Prediksi Harga Rumah\Data\test.csv"
    SAMPLE_SUB_PATH = r"d:\Project\Machine Learning\Prediksi Harga Rumah\Data\sample_submission.csv"

3. Jalankan proyek:

    ```bash
    python main.py

4. Setelah eksekusi selesai, file submission (submission.csv) akan otomatis dibuat di direktori kerja Anda.

---

## 📊 Hasil Evaluasi

Model dievaluasi menggunakan data validasi sebesar 20% dari dataset pelatihan.
Metode stratified sampling digunakan agar proporsi kelas tetap seimbang.
Berikut metrik utama yang digunakan:

- Accuracy: Mengukur proporsi prediksi yang benar.
- Macro F1-Score: Rata-rata harmonik antara presisi dan recall untuk setiap kelas.
- Classification Report: Menampilkan metrik presisi, recall, dan F1 tiap kelas.
- Confusion Matrix: Menunjukkan distribusi kesalahan prediksi antar kelas.

---

## 📁 Output

| File                 | Deskripsi                                                                 |
| -------------------- | ------------------------------------------------------------------------- |
| `final_model.joblib` | Model akhir yang telah dilatih dengan seluruh data train                  |
| `submission.csv`     | File hasil prediksi untuk data test sesuai format `sample_submission.csv` |

---

## 🏁 Catatan Tambahan

Proyek ini dirancang agar mudah dikembangkan lebih lanjut, misalnya dengan:

- Menambahkan model lain seperti Random Forest atau XGBoost.
- Menggunakan hyperparameter tuning untuk meningkatkan akurasi.
- Menerapkan metode feature selection agar model lebih efisien.

---

## 👨‍💻 Pengembang
Betrand Daffarel | betrandfrl@gmail.com

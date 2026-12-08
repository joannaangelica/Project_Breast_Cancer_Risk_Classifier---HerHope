# Project_Breast_Cancer_Risk_Classifier---HerHope

## Dataset

HER HOPE menggunakan **Breast Cancer Wisconsin (Diagnostic) Dataset** yang tersedia melalui library Scikit-learn. Dataset ini digunakan untuk melatih model Artificial Neural Network (ANN) dalam mengklasifikasikan tumor payudara menjadi kategori jinak (Benign) dan ganas (Malignant).

### Informasi Dataset

| Keterangan | Detail |
|---|---|
| Nama Dataset | Breast Cancer Wisconsin (Diagnostic) |
| Sumber | Scikit-learn |
| Jumlah Data | 569 sampel |
| Jumlah Fitur | 30 fitur numerik |
| Kelas Target | Benign dan Malignant |
| Data Benign | 357 sampel |
| Data Malignant | 212 sampel |

Dataset berisi fitur numerik yang diperoleh dari citra Fine Needle Aspirate (FNA) jaringan payudara. Fitur-fitur tersebut menggambarkan karakteristik sel, seperti radius, tekstur, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, dan fractal dimension.

Dalam aplikasi HER HOPE, model menggunakan **15 fitur terpilih** sebagai input untuk menghasilkan klasifikasi.

## Cara Menjalankan Aplikasi

1. Pastikan Python telah terinstal pada perangkat.
2. Pastikan seluruh library yang digunakan telah terinstal, seperti Streamlit, Pandas, NumPy, Scikit-learn, TensorFlow, serta library pendukung lainnya.
3. Jalankan aplikasi melalui terminal atau Command Prompt menggunakan perintah berikut:

   ```bash
   py -m streamlit run app.py
   ```

4. Buka browser dan akses alamat berikut:

   ```text
   http://localhost:8501
   ```

5. Pilih tab **Prediksi**, lalu masukkan nilai 15 fitur yang diperlukan atau gunakan data sampel preset.
6. Klik tombol **Prediksi Sekarang** untuk mendapatkan hasil klasifikasi.
7. Baca hasil prediksi beserta probabilitas dan saran kesehatan yang ditampilkan.
8. Eksplorasi tab lainnya untuk melihat informasi dataset, visualisasi data, dan performa model.

## Disclaimer

HER HOPE merupakan aplikasi berbasis Artificial Intelligence yang dikembangkan untuk tujuan edukasi dan pembelajaran.

Hasil klasifikasi yang diberikan bukan merupakan diagnosis medis dan tidak dapat menggantikan pemeriksaan, konsultasi, maupun saran dari tenaga medis profesional.

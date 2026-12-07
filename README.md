# P01 – Deteksi Hoaks Berbahasa Indonesia (UAS Kecerdasan Buatan, UKWMS)

Alur: dataset teks berlabel → pembersihan + TF-IDF → **SVM (LinearSVC) vs Logistic Regression** → evaluasi + penjelasan kata (SHAP linear) → aplikasi Streamlit (input teks → label + kata berpengaruh).

Kontribusi yang dikerjakan: (1) perbandingan SVM vs Logistic Regression untuk hoaks Bahasa Indonesia, (2) analisis fitur linguistik paling prediktif, (3) evaluasi pada dua subdomain (kesehatan vs politik).

## Struktur
| File | Fungsi |
|---|---|
| `data/` | 5 CSV: antaranews, detik, kompas = bukan hoaks; turnbackhoax = hoaks; `idhoax.csv` = tweet IDNHoaxCorpus (hoaks + valid) |
| `preprocess.py` | Pembersihan teks (dipakai training & app) |
| `subdomain.py` | Aturan kata kunci penanda subdomain (kesehatan/politik), satu sumber untuk semua skrip |
| `cek_shap.py` | Membandingkan rumus penjelasan kata dengan `shap.LinearExplainer` (tanpa training ulang) |
| `validasi_subdomain.py` | Membuat sampel ±100 artikel untuk label manual, lalu menghitung kecocokan + Cohen's kappa |
| `train.py` | Penyeimbangan kelas, deteksi artikel kembar, split berbasis grup, 2 baseline + LR + SVM, evaluasi, subdomain, fitur, simpan |
| `hoax_core.py` | Prediksi + penjelasan kata untuk model `svm` atau `lr` |
| `app.py` | Antarmuka Streamlit (pilih model di sidebar) |
| `models/` | svm.pkl, lr.pkl, vectorizer.pkl, metrics.json, hasil_evaluasi.csv, train_log.txt |
| `figures/` | 01 distribusi kelas, 02 confusion matrix, 03 fitur teratas, 04 perbandingan model, 05 subdomain |
| `PENJELASAN.md` | Panduan memahami program + bahan tanya-jawab dosen |

## Menjalankan (Windows)
```bash
py -m pip install -r requirements.txt
py train.py                    # opsional; model hasil training sudah disertakan
py -m streamlit run app.py
py -m pip install shap && py cek_shap.py   # opsional: cek penjelasan kata vs pustaka SHAP
```
Jika versi scikit-learn berbeda dari `requirements.txt`, jalankan ulang `py train.py`.

## Baseline & metrik
Baseline: tebakan kelas mayoritas dan Logistic Regression dengan TF-IDF default. Metrik: accuracy, precision, recall, F1 per kelas (`models/hasil_evaluasi.csv`).

## Pengendalian kebocoran data
Artikel duplikat persis dibuang; artikel nyaris sama (kosinus TF-IDF ≥ 0,80) dikelompokkan dan **tidak pernah terpisah** antara data latih dan uji. Dateline, nama media, dan kata template cek-fakta dibuang di `preprocess.py`.

## Keterbatasan & etika (masukkan ke Bab 4.6)
- Hoaks terutama dari turnbackhoax.id dan tweet IDNHoaxCorpus, bukan-hoaks terutama dari 3 portal berita, sehingga model sebagian mengenali **gaya penulisan**. Uji pada sumber yang disembunyikan menurun (recall bukan-hoaks Detik ±0,85; pada tweet model hampir tidak lebih baik daripada menebak kelas mayoritas).
- Subdomain ditandai dengan kata kunci (heuristik), bukan label manual. Validasi pada 102 artikel yang dilabel manual oleh satu penilai (Claude, bukan anggota tim): kecocokan 72,5%, Cohen's kappa 0,588. Heuristik terlalu sering menandai "kesehatan" (presisi 0,59), sehingga angka subdomain kesehatan perlu dibaca hati-hati. Angkanya muncul di tab Evaluasi setelah `py validasi_subdomain.py hitung` dijalankan.
- Label 'hoaks' bisa subjektif atau bermuatan politik; salah melabeli berita benar berdampak pada reputasi. Aplikasi ini **alat bantu, bukan vonis** dan bukan pemeriksa fakta.
- Ukuran data: panduan menyebut ±3.000 artikel turnbackhoax; proyek ini memakai lebih banyak (turnbackhoax + IDNHoaxCorpus). `train.py` tetap menjalankan eksperimen sampel 3.000 hoaks + 3.000 bukan hoaks (`eksperimen_3000` di metrics.json) agar sebanding dengan panduan.
- IDNHoaxCorpus berisi tweet pendek; jumlah tweet valid (716) jauh lebih sedikit daripada tweet hoaks (3.041), dan label `?` (845 baris) dibuang. Ada 23 grup nyaris kembar yang berlabel berbeda (kemungkinan derau label).

## Dataset dan penyeimbangan kelas
- Sumber tambahan: **IDNHoaxCorpus** (https://github.com/9uz/IDNHoaxCorpus), tweet berbahasa Indonesia dari Universitas Muhammadiyah Ponorogo (2020), lisensi MIT. Label `hoax` → 1, `valid` → 0, `?` dibuang; disimpan sebagai `data/idhoax.csv`.
- Setelah penggabungan: 14.565 hoaks vs 12.808 bukan hoaks. Kelas hoaks dikurangi acak (`random_state=42`) menjadi 12.808, jadi total 25.616 artikel seimbang 50 : 50 (latih 20.492, uji 5.124). Rincian ada di `models/metrics.json` (kunci `penyeimbangan`).
- Hasil SVM (uji): accuracy 0,958, F1-macro 0,958; Logistic Regression 0,956. Baseline mayoritas 0,500, LR default 0,953.
- Uji McNemar SVM vs LR: p = 0,047, selisih akurasi 0,25 poin (CI 95% 0,04 sampai 0,49 poin). SVM sedikit lebih baik, tetapi selisihnya sangat kecil.
- **Evaluasi khusus tweet** (`evaluasi_tweet` di metrics.json): akurasi SVM 0,77 pada tweet di data uji, hampir sama dengan menebak "hoaks" terus (0,76); jika IDNHoaxCorpus disembunyikan saat training, 0,78 vs 0,78. Artinya akurasi tinggi pada data utama sebagian berasal dari gaya sumber, bukan isi hoaks.
- Sitasi: Arifin, R. dkk. (2023). *Hoax Identification of Indonesian Tweeters using Ensemble Classifier*. Journal of Information Systems and Telecommunication 11(2), 94-101. doi:10.52547/jist.33532.11.42.94

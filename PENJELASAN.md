# Panduan Memahami Program – Deteksi Hoaks (SVM vs Logistic Regression)

## 1. Fungsi tiap file
| File | Fungsi singkat |
|---|---|
| `data/*.csv` | Data latih. `tbh_cleaned_v3.csv` (turnbackhoax.id) = hoaks (label 1). `antaranews`, `detik`, `kompas` = bukan hoaks (label 0). `idhoax.csv` = tweet dari korpus IDNHoaxCorpus (hoaks 1 / valid 0; label `?` dibuang). Kolom dipakai: `judul`, `narasi`, dan label (`hoax`/`label`). |
| `preprocess.py` | Fungsi `clean_text()`: membersihkan teks. Dipakai **sama persis** saat training dan saat prediksi, supaya input model konsisten. |
| `train.py` | Dijalankan sekali: memuat data → preprocessing → membagi data → TF-IDF → tuning → melatih SVM → evaluasi → menyimpan model dan grafik. |
| `hoax_core.py` | Kelas `HoaxDetector`: memuat model tersimpan, lalu `predict()` (satu teks + penjelasan kata) dan `predict_batch()` (banyak teks untuk CSV). |
| `app.py` | Tampilan Streamlit. Hanya antarmuka; semua perhitungan dipanggil dari `hoax_core.py`. |
| `models/model.pkl` | SVM yang sudah dilatih (bobot tiap kata). |
| `models/vectorizer.pkl` | TF-IDF yang sudah di-fit (kamus 50.000 kata/bigram + bobot IDF). |
| `models/shap_background_mean.npy` | Rata-rata nilai tiap fitur di data latih, untuk menghitung kontribusi kata. |
| `models/metrics.json` | Semua angka evaluasi yang ditampilkan di tab "Evaluasi model". |
| `figures/` | Grafik untuk laporan. |

## 2. Alur dari awal sampai prediksi
**Saat training (`train.py`, sekali):**
1. Baca 5 CSV (termasuk `idhoax.csv`), gabung `judul + narasi` jadi satu teks.
2. `clean_text()` lalu buang teks <5 kata dan duplikat persis.
3. **Seimbangkan kelas**: kelas mayoritas (hoaks) diambil acak sampai jumlahnya sama dengan bukan hoaks → 12.808 + 12.808 = 25.616 artikel.
4. Bagi 80% latih (20.492) / 20% uji (5.124), berbasis grup artikel kembar, `random_state=42`.
5. `TfidfVectorizer` di-fit **hanya pada data latih**, lalu dipakai mengubah data uji.
6. Tuning C ∈ {0,1; 0,5; 1; 2} dengan 5-fold CV → C = 0,5.
7. Latih `LinearSVC(C=0.5, class_weight="balanced")`.
8. Evaluasi di data uji + cross-validation + uji sumber tersembunyi, simpan semuanya.

**Saat aplikasi dipakai (`app.py` → `hoax_core.py`):**
1. Pengguna menempel teks → klik *Analisis*.
2. `clean_text()` membersihkan teks.
3. `vectorizer.transform()` mengubahnya jadi vektor TF-IDF.
4. `margin = model.decision_function(x)`. Margin > 0 → **HOAKS**, selain itu **BUKAN HOAKS**.
5. Skor % = sigmoid(margin). Kata penjelas dihitung dari bobot × nilai fitur.
6. `app.py` menggambar kartu hasil dan grafik.

## 3. Cara SVM bekerja di program ini
- Setiap teks menjadi titik di ruang 50.000 dimensi (satu dimensi per kata/bigram).
- SVM linear mencari **satu bidang pemisah** `w·x + b = 0` yang memisahkan hoaks dan bukan hoaks dengan **margin (jarak) selebar mungkin**.
- `w` = bobot tiap kata (`model.coef_`). Bobot positif → condong hoaks (mis. *beredar, facebook, diklaim*), negatif → condong bukan hoaks (mis. *ujar, mengatakan, dikutip*).
- Parameter **C** mengatur kompromi: C kecil = margin lebar tapi toleran kesalahan; C besar = berusaha benar di semua data latih (risiko overfitting). C = 0,5 terpilih lewat CV.
- `class_weight="balanced"` menyeimbangkan bobot kelas.
- Mengapa linear? Teks TF-IDF berdimensi sangat tinggi dan biasanya sudah terpisah baik secara linear → cepat dan mudah dijelaskan.

## 4. Preprocessing, ekstraksi fitur, training, testing, evaluasi
- **Preprocessing** (`preprocess.py`): hapus URL (dihapus **lebih dulu**, sebelum nama portal, supaya tautan seperti `detik.id/...` tidak menyisakan potongan), dateline kantor berita ("Jakarta (ANTARA) -"), nama portal, iklan; huruf kecil; hapus tag `[SALAH]`, URL, @/#, angka dan tanda baca; buang stopword, kata template cek-fakta (*hoaks, salah, klarifikasi…*) dan penanda sumber (*kompas, detik, nama hari…*). Tujuannya agar model tidak "curang" mengenali media.
- **Ekstraksi fitur (TF-IDF)**: TF = seberapa sering kata muncul di teks; IDF = seberapa jarang kata muncul di seluruh dokumen. Kata khas dapat bobot tinggi. Pengaturan: unigram + bigram, `min_df=2`, `max_df=0.9`, 50.000 fitur, `sublinear_tf` (memakai log(TF) agar kata yang diulang-ulang tidak mendominasi).
- **Training**: SVM belajar bobot `w` dan bias `b` dari data latih saja.
- **Testing**: model memprediksi 5.124 data uji yang belum pernah dilihat.
- **Evaluasi**: akurasi 95,82%; precision hoaks 0,950; recall hoaks 0,968; F1-macro 0,958; CV 5-fold 0,963 ± 0,004. Confusion matrix: 2.430 benar bukan-hoaks, 132 bukan-hoaks salah dikira hoaks, 82 hoaks lolos, 2.480 hoaks terdeteksi.
- **Uji sumber tersembunyi (leave-one-source-out)**: satu portal berita dikeluarkan dari training lalu diuji. Recall bukan-hoaks: Antara 95,3%, Kompas 97,8%, Detik 85,0%.

## 5. Bagian kode penting (bahasa sederhana)
- `TfidfVectorizer(ngram_range=(1,2), …)` → mengubah teks jadi angka; (1,2) artinya satu kata dan pasangan dua kata ("video viral").
- `LinearSVC(class_weight="balanced", C=1)` → modelnya.
- `GridSearchCV(..., {"C": [...]}, cv=skf, scoring="f1_macro")` → mencoba beberapa nilai C, memilih yang F1-nya terbaik di validasi silang.
- `model.decision_function(x)` → margin: jarak titik ke bidang pemisah, bertanda (+ hoaks, − bukan).
- `1/(1+exp(-margin))` → mengubah margin jadi skor 0–1. **Ini bukan probabilitas asli**: LinearSVC memang tidak punya probabilitas.
- `coef * (x - rata_rata)` → kontribusi tiap kata (setara SHAP untuk model linear). Positif = mendorong ke hoaks.
- `predict_batch()` → memproses seluruh CSV sekaligus; hasilnya sama dengan `predict()` tetapi jauh lebih cepat.

## 6. Perubahan pada revisi ini (disesuaikan dengan panduan P01)
- **Dua model dibandingkan**: SVM (LinearSVC) dan Logistic Regression, fitur TF-IDF sama, `C` masing-masing di-tuning (SVM C=0,5, LR C=10).
- **Baseline** dikembalikan: tebakan kelas mayoritas (akurasi 0,500, recall satu kelas 0) dan LR + TF-IDF default (akurasi 0,953).
- **Anti-kebocoran data**: 213 duplikat persis dibuang; 2.428 artikel masuk grup nyaris kembar (kosinus ≥ 0,80). Split 80/20 dan cross-validation memakai `StratifiedGroupKFold` sehingga kembaran tidak terpisah. Pada split acak biasa, 426 dari 5.124 artikel uji punya kembaran di data latih (akurasi SVM tampak 0,965 vs 0,958 pada split grup). Pemeriksaan 100 fitur terkuat tidak menemukan sisa nama sumber atau kata template cek-fakta.
- **Dua subdomain** (kesehatan vs politik) dievaluasi pada data uji dan lintas domain.
- **Analisis fitur linguistik**: fitur teratas kedua model (14 dari 15 fitur hoaks beririsan), plus statistik gaya penulisan.
- **Aplikasi**: pilihan model di sidebar, tab perbandingan, label hasil diganti "TERINDIKASI HOAKS / BUKAN HOAKS", peringatan "alat bantu, bukan vonis".
- **IDNHoaxCorpus ditambahkan** (`data/idhoax.csv`, 3.041 tweet hoaks + 716 valid; label `?` dibuang). **Kelas diseimbangkan** 50 : 50 lewat undersampling acak kelas mayoritas.
- Akurasi turun dari 0,988 ke 0,958 karena (a) tweet pendek lebih sulit dibedakan dan (b) split berbasis grup; ini lebih jujur, bukan penurunan kualitas model.
- Perbaikan `preprocess.py`: URL dihapus sebelum nama portal (sebelumnya `detik.id/...` menyisakan token "http" yang menjadi fitur); kata "via" (dari pola "via @detikinet" di tweet) ditambahkan ke daftar penanda sumber.
- **Uji McNemar SVM vs LR** dan **evaluasi khusus tweet** ditambahkan di `train.py` (hasil di bagian 7).
- **Ketentuan panduan = membandingkan SVM dan LR**, jadi aplikasi tetap memuat keduanya: SVM sebagai model utama (default), LR sebagai pembanding.

## 7. Hasil utama (data uji 5.124 artikel, seimbang)
| Model | Akurasi | F1 hoaks | F1 bukan | F1-macro |
|---|---|---|---|---|
| Baseline: kelas mayoritas | 0,500 | 0,000 | 0,667 | 0,333 |
| Baseline: LR + TF-IDF default | 0,953 | 0,953 | 0,952 | 0,953 |
| Logistic Regression (tuned) | 0,956 | 0,956 | 0,955 | 0,956 |
| **SVM (tuned)** | **0,958** | 0,959 | 0,958 | 0,958 |

CV 5-fold grup F1-macro: SVM 0,963 ± 0,004; LR 0,960 ± 0,004.

**Uji signifikansi SVM vs LR (McNemar, data uji yang sama):** SVM benar & LR salah pada 25 artikel, SVM salah & LR benar pada 12 artikel; p = 0,047 (< 0,05). Selisih akurasi SVM − LR = 0,0025 (interval kepercayaan 95% bootstrap 0,0004 sampai 0,0049). Jadi SVM unggul secara statistik, tetapi selisihnya sangat kecil (±0,25 poin) dan p-value-nya mepet; tulis keduanya "sebanding, SVM sedikit lebih baik".

Subdomain (F1-macro, uji): kesehatan SVM 0,911 / LR 0,906 (n=903); politik SVM 0,987 / LR 0,986 (n=1.322). Lintas domain: latih kesehatan → uji politik SVM 0,955 / LR 0,955; latih politik → uji kesehatan SVM 0,869 / LR 0,868.

Uji sumber tersembunyi (recall bukan-hoaks): Antara 0,953 / 0,958, Detik 0,850 / 0,861, Kompas 0,978 / 0,978 (SVM / LR).

**Evaluasi khusus tweet IDNHoaxCorpus** (hoaks dan valid sama-sama dari X, jadi gaya sumber tidak membantu model). Pembanding: menebak "hoaks" terus = akurasi 0,76–0,78.

| Skenario | n uji | Akurasi mayoritas | Akurasi SVM / LR | Recall "valid" SVM / LR | F1-macro SVM / LR |
|---|---|---|---|---|---|
| Bagian tweet pada data uji utama (model utama) | 642 | 0,762 | 0,774 / 0,762 | 0,261 / 0,294 | 0,609 / 0,612 |
| Latih dan uji hanya pada tweet | 642 | 0,762 | 0,732 / 0,734 | 0,484 / 0,484 | 0,642 / 0,643 |
| IDNHoaxCorpus disembunyikan saat training | 3.124 | 0,780 | 0,778 / 0,778 | 0,127 / 0,166 | 0,536 / 0,559 |

Kesimpulan: **pada tweet, model hampir tidak lebih baik daripada menebak kelas mayoritas.** Akurasi tinggi pada data utama (0,958) sebagian besar berasal dari perbedaan gaya sumber (artikel turnbackhoax vs portal berita), bukan dari kemampuan mengenali isi hoaks. Ini temuan penting untuk Bab 4.6; tetap tulis sebagai keterbatasan, bukan disembunyikan.

## 8. Bahan tanya-jawab dosen
**Mengapa SVM dan LR?** Keduanya linear, cepat, dan cocok untuk TF-IDF berdimensi tinggi; bobotnya bisa dibaca per kata sehingga penjelasan SHAP mudah. SVM sedikit lebih unggul, selisihnya kecil.

**Mengapa akurasi 96% bukan overfitting?** CV grup (0,963) hampir sama dengan hasil uji. Tetapi sebagian akurasi berasal dari perbedaan **gaya penulisan** hoaks vs portal berita (hoaks lebih pendek, lebih banyak huruf kapital dan tanda seru); ketika Detik disembunyikan, recall turun ke 0,85. Model belajar pola bahasa, bukan memeriksa fakta.

**Apa itu kebocoran data di proyek ini?** Artikel yang sama/hampir sama muncul di latih dan uji, atau nama sumber menjadi jalan pintas. Ditangani dengan pengelompokan kembaran, split berbasis grup, dan pembuangan dateline/nama media.

**Apakah skor 93% berarti 93% pasti hoaks?** Tidak. Pada SVM itu sigmoid dari margin (skor relatif). Pada LR itu probabilitas model, tetapi C besar membuatnya terlalu yakin (sering mendekati 0 atau 1) dan tidak terkalibrasi.

**Bagaimana penjelasan kata dihitung?** Kontribusi = bobot × (nilai TF-IDF − rata-rata di data latih). Untuk model linear ini adalah rumus SHAP. Sudah dibuktikan dengan pustaka `shap` 0.54.1 (`py cek_shap.py`): selisih maksimum dengan `shap.LinearExplainer` = 0,0 untuk SVM dan LR pada 40 artikel (kunci `shap_check` di metrics.json).

**Etika?** Label hoaks bisa subjektif/politis, salah label merugikan reputasi, sehingga aplikasi diposisikan sebagai alat bantu dan menampilkan peringatan pada setiap hasil.

**Mengapa dataset tidak persis seperti panduan?** Panduan menyebut IDHoax + sampel ±3.000 artikel turnbackhoax. Proyek ini memakai data lebih banyak: 10.370 artikel turnbackhoax + 2.438 tweet hoaks IDNHoaxCorpus (hoaks), dan 12.122 berita dari tiga portal + 686 tweet valid IDNHoaxCorpus (bukan hoaks), total 25.616 artikel dengan kelas seimbang 50 : 50. Sebelum diseimbangkan ada 14.565 hoaks vs 12.808 bukan hoaks; kelas hoaks dikurangi secara acak (`random_state=42`). IDNHoaxCorpus (Univ. Muhammadiyah Ponorogo, 2020, lisensi MIT) berisi tweet; label `?` (belum pasti, 845 baris) dibuang. Sebagai pembanding dengan panduan, `train.py` juga melatih ulang pada sampel 3.000 hoaks + 3.000 bukan hoaks (data latih saja) dan menguji pada data uji yang sama: SVM akurasi 0,950, LR 0,949 (hasil utama dengan seluruh data: SVM 0,958, LR 0,956). Jadi mengurangi data ke ±3.000 hanya menurunkan akurasi sekitar 0,8 poin.

**Apa dampak menambah IDNHoaxCorpus?** Isinya tweet pendek (±19 kata), jauh berbeda dari artikel berita (±80–110 kata), sehingga akurasi turun (0,988 → 0,958) tetapi model lebih realistis. Tweet valid hanya 716, jauh lebih sedikit daripada tweet hoaks (3.041), jadi di dalam tweet pun masih ada kecenderungan "tweet = hoaks". Ada juga 23 grup nyaris kembar yang labelnya berbeda (teks sama dengan label hoax dan valid), kemungkinan derau label di korpus.

**Apakah subdomain dilabel manual?** Subdomain pada seluruh data ditandai dengan kata kunci (`subdomain.py`), jadi artikel bisa salah kelompok. Untuk mengukurnya, 102 artikel sampel dilabel manual oleh **satu penilai (Claude, bukan anggota tim)** berdasarkan judul dan cuplikan, tanpa melihat label kata kunci. Hasil (`py validasi_subdomain.py hitung`): kecocokan 72,5%, Cohen's kappa 0,588 (sedang). Heuristik terlalu sering menandai "kesehatan" (presisi 0,59, recall 0,91; 11 artikel yang dinilai "lain" ikut ditandai kesehatan), sedangkan "politik" lebih akurat (presisi 0,76, recall 0,79). Karena penilainya satu dan beberapa artikel ambigu, ini bukan kesepakatan antarpenilai; tulis sebagai keterbatasan.

"""Aplikasi Streamlit - Deteksi Hoaks Berbahasa Indonesia (P01): SVM vs Logistic Regression.

Jalankan:  py -m streamlit run app.py
"""
import ast
import html

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Deteksi Hoaks · SVM vs LR", page_icon="🔎", layout="wide",
                   initial_sidebar_state="expanded")

# ======================================================================================
# Gaya tampilan (CSS)
# ======================================================================================
CSS = """
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1180px;}
footer {visibility: hidden;}

/* ---------- Hero ---------- */
.hero {background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #0EA5E9 100%);
       padding: 28px 34px; border-radius: 18px; margin-bottom: 20px;
       box-shadow: 0 10px 28px rgba(79,70,229,.25);}
.hero-title {color: #fff; font-size: 2.05rem; font-weight: 800; letter-spacing: -.01em; line-height: 1.2;}
.hero-sub {color: rgba(255,255,255,.92); font-size: 1.02rem; margin-top: 6px;}
.chip {display: inline-block; background: rgba(255,255,255,.18); color: #fff;
       border: 1px solid rgba(255,255,255,.38); padding: 3px 13px; border-radius: 999px;
       font-size: .78rem; margin: 14px 8px 0 0;}

/* ---------- Kartu hasil ---------- */
.result {border-radius: 16px; padding: 22px 24px; border: 1px solid;}
.result.hoax {background: #FEF2F2; border-color: #FECACA; color: #B91C1C;}
.result.safe {background: #ECFDF5; border-color: #A7F3D0; color: #047857;}
.result .tag {font-size: .78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; opacity: .8;}
.result .lbl {font-size: 2rem; font-weight: 800; line-height: 1.15; margin-top: 2px;}
.result .sub {font-size: .92rem; margin-top: 4px; color: #374151;}
.meter {height: 10px; background: rgba(17,24,39,.09); border-radius: 999px; margin: 16px 0 6px; overflow: hidden;}
.meter > span {display: block; height: 100%; border-radius: 999px; background: currentColor;}
.meter-scale {display: flex; justify-content: space-between; font-size: .72rem; color: #6B7280;}

/* ---------- Kartu statistik & langkah ---------- */
.stat {background: #fff; border: 1px solid #E5E7EB; border-radius: 14px; padding: 14px 16px; min-height: 92px;}
.stat .k {font-size: .72rem; color: #6B7280; text-transform: uppercase; letter-spacing: .05em; font-weight: 600;}
.stat .v {font-size: 1.55rem; font-weight: 800; color: #111827; margin-top: 2px; line-height: 1.2;}
.stat .d {font-size: .78rem; color: #6B7280; margin-top: 2px;}
.step {background: #fff; border: 1px solid #E5E7EB; border-radius: 14px; padding: 16px 18px; min-height: 170px;}
.step .n {width: 28px; height: 28px; border-radius: 50%; background: #EEF2FF; color: #4F46E5; font-weight: 800;
          display: inline-flex; align-items: center; justify-content: center; margin-bottom: 8px;}
.step .t {font-weight: 700; color: #111827; margin-bottom: 4px;}
.step .b {font-size: .88rem; color: #4B5563; line-height: 1.5;}
.kw {display: inline-block; padding: 2px 11px; margin: 3px 5px 3px 0; border-radius: 999px; font-size: .82rem; font-weight: 600;}
.kw.h {background: #FEE2E2; color: #B91C1C;}
.kw.s {background: #D1FAE5; color: #047857;}
.section-title {font-size: 1.05rem; font-weight: 700; color: #111827; margin: 6px 0 8px;}

/* ---------- Komponen bawaan Streamlit ---------- */
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {padding: 8px 18px; font-weight: 600;}
.stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 600; padding: .5rem 1.3rem;}
[data-testid="stSidebar"] .stButton > button {width: 100%; text-align: left; justify-content: flex-start;}
[data-testid="stSidebar"] {border-right: 1px solid #E5E7EB;}
textarea {font-size: 1rem !important; line-height: 1.55 !important;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def H(s):
    """Rapatkan HTML satu baris supaya tidak dianggap blok kode oleh Markdown."""
    return "".join(line.strip() for line in s.splitlines())


def stat(label, value, desc=""):
    d = f'<div class="d">{desc}</div>' if desc else ""
    return H(f'<div class="stat"><div class="k">{label}</div><div class="v">{value}</div>{d}</div>')


# ======================================================================================
# Pilih & muat model (SVM atau Logistic Regression)
# ======================================================================================
PILIHAN = {"SVM (Linear SVM)": "svm", "Logistic Regression": "lr"}
with st.sidebar:
    st.markdown("### 🔎 Deteksi Hoaks")
    pilih_model = st.selectbox("Model (SVM utama, LR pembanding)", list(PILIHAN), help="Dua model memakai TF-IDF yang sama. "
                               "SVM adalah model utama; Logistic Regression dipakai sebagai pembanding. "
                               "Perbandingan lengkapnya ada di tab Evaluasi model.")
MK = PILIHAN[pilih_model]


@st.cache_resource
def load(key):
    from hoax_core import HoaxDetector
    return HoaxDetector(key)


try:
    det = load(MK)
except Exception as e:  # model belum dilatih / versi scikit-learn berbeda
    st.error(f"Model gagal dimuat: {e}\n\nJalankan `py train.py` lebih dulu "
             "(versi scikit-learn harus sama dengan di requirements.txt).")
    st.stop()

M = det.metrics
TM = M["all_models"][det.name]
CM = M["all_confusion"][det.name]
TUNE = M["tuning"] if MK == "svm" else M["tuning_lr"]
LOSO = M["loso_semua_model"][det.name]

CONTOH = {
    "🚩 Contoh klaim viral": "Beredar video di Facebook yang diklaim menunjukkan bantuan sosial Rp 5 juta untuk semua warga, klik tautan berikut untuk pendaftaran.",
    "📰 Contoh berita": "Menteri Pertahanan mengatakan pembangunan markas batalyon di Lamongan akan membantu masyarakat sekitar, ujarnya saat meninjau lokasi pada Selasa.",
    "💊 Contoh kesehatan": "Minum air rebusan daun sirsak setiap pagi terbukti menyembuhkan kanker dalam 3 hari, sebarkan!",
}

st.session_state.setdefault("input_teks", "")
st.session_state.setdefault("teks_dianalisis", None)


def pakai_contoh(nama):
    st.session_state["input_teks"] = CONTOH[nama]
    st.session_state["teks_dianalisis"] = None


def bersihkan():
    st.session_state["input_teks"] = ""
    st.session_state["teks_dianalisis"] = None


# ======================================================================================
# Sidebar
# ======================================================================================
with st.sidebar:
    st.caption(f"Klasifikasi teks Bahasa Indonesia dengan **{pilih_model}**.")
    st.markdown("**Contoh cepat**")
    for nama in CONTOH:
        st.button(nama, key=f"ex_{nama}", on_click=pakai_contoh, args=(nama,))
    st.markdown("---")
    st.markdown("**Pengaturan**")
    top_k = st.slider("Jumlah kata penjelas", 5, 15, 10,
                      help="Berapa kata yang ditampilkan pada grafik penjelasan.")
    st.markdown("---")
    st.markdown("**Ringkasan model**")
    st.markdown(
        f"- Algoritma: **{pilih_model}**\n"
        f"- Akurasi uji: **{TM['Accuracy']:.1%}**\n"
        f"- F1-macro: **{TM['F1_macro']:.3f}**\n"
        f"- Data latih / uji: **{M['n_train']:,} / {M['n_test']:,}**"
    )
    st.caption("⚠️ **Alat bantu, bukan vonis.** Hasil adalah indikasi pola bahasa, bukan bukti kebenaran fakta. "
               "Label 'hoaks' bisa subjektif, dan model bisa salah. Verifikasi ke turnbackhoax.id atau cekfakta.com.")

# ======================================================================================
# Header
# ======================================================================================
st.markdown(H("""
<div class="hero">
  <div class="hero-title">Deteksi Hoaks Berbahasa Indonesia</div>
  <div class="hero-sub">Memeriksa apakah sebuah teks berpola seperti hoaks atau berita biasa, lengkap dengan kata-kata yang memengaruhi keputusan model. Ini alat bantu, bukan vonis.</div>
  <span class="chip">TF-IDF</span><span class="chip">SVM vs Logistic Regression</span>
  <span class="chip">Penjelasan per kata (SHAP linear)</span><span class="chip">UAS Kecerdasan Buatan</span>
</div>
"""), unsafe_allow_html=True)


# ======================================================================================
# Fungsi gambar
# ======================================================================================
RED, GREEN, GREY = "#DC2626", "#059669", "#6B7280"


def style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#D1D5DB")
    ax.tick_params(colors="#374151", labelsize=10)


def fig_penjelasan(res):
    e = res["explanation"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.6, max(2.9, 0.42 * len(e) + 1.2)))
    ax.barh(e["kata"], e["shap"], color=[RED if v > 0 else GREEN for v in e["shap"]], height=.62)
    ax.axvline(0, color="#111827", lw=.9)
    span = float(np.abs(e["shap"]).max()) or 1.0
    for y, v in enumerate(e["shap"]):
        ax.text(v + (span * .02 if v >= 0 else -span * .02), y, f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color=GREY)
    ax.set_xlim(-span * 1.25, span * 1.25)
    ax.set_xlabel("← mendorong BUKAN HOAKS        mendorong HOAKS →", fontsize=9.5, color=GREY)
    ax.set_title(f"{len(e)} kata paling berpengaruh pada teks ini", fontsize=12, fontweight="bold",
                 color="#111827", loc="left")
    style_ax(ax)
    fig.tight_layout()
    return fig


def fig_confusion(cm):
    arr = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.imshow(arr, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{arr[i, j]:,}", ha="center", va="center", fontsize=16, fontweight="bold",
                    color="white" if arr[i, j] > arr.max() / 2 else "#111827")
    names = ["Bukan hoaks", "Hoaks"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(names); ax.set_yticks([0, 1]); ax.set_yticklabels(names)
    ax.set_xlabel("Prediksi model", color=GREY); ax.set_ylabel("Label sebenarnya", color=GREY)
    ax.set_title("Confusion matrix (data uji)", fontsize=12, fontweight="bold", color="#111827")
    ax.tick_params(colors="#374151", labelsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


# ======================================================================================
# Halaman
# ======================================================================================
tab1, tab2, tab3, tab4 = st.tabs(["🔎  Cek satu teks", "📄  Cek banyak teks (CSV)",
                                  "📊  Evaluasi model", "🧠  Cara kerja"])

# --------------------------------------------------------------------------- Tab 1
with tab1:
    with st.container(border=True):
        st.markdown('<div class="section-title">Masukkan teks yang ingin diperiksa</div>', unsafe_allow_html=True)
        st.text_area("Teks", key="input_teks", height=170, label_visibility="collapsed",
                     placeholder="Tempel berita, artikel, atau pesan berantai di sini (minimal 5 kata)…")
        b1, b2, _ = st.columns([1, 1, 4])
        analisis = b1.button("Analisis teks", type="primary")
        b2.button("Bersihkan", on_click=bersihkan)

    if analisis:
        if len(st.session_state["input_teks"].split()) < 5:
            st.session_state["teks_dianalisis"] = None
            st.warning("Masukkan minimal 5 kata.")
        else:
            st.session_state["teks_dianalisis"] = st.session_state["input_teks"]

    teks = st.session_state["teks_dianalisis"]
    if teks:
        res = det.predict(teks, top_k)
        if res is None:
            st.warning("Tidak ada kata yang dikenali model. Coba teks Bahasa Indonesia yang lebih panjang.")
        else:
            is_hoax = res["label"] == "HOAKS"
            pct = res["p_hoax"]
            st.write("")
            c1, c2 = st.columns([1, 1.5], gap="large")
            with c1:
                st.markdown(H(f"""
                <div class="result {'hoax' if is_hoax else 'safe'}">
                  <div class="tag">Indikasi model · bukan vonis</div>
                  <div class="lbl">{'🚩 TERINDIKASI HOAKS' if is_hoax else '✅ TERINDIKASI BUKAN HOAKS'}</div>
                  <div class="sub">Skor hoaks model ({pilih_model.split(" (")[0]}): <b>{pct:.0%}</b></div>
                  <div class="meter"><span style="width:{pct * 100:.0f}%"></span></div>
                  <div class="meter-scale"><span>0% · bukan hoaks</span><span>100% · hoaks</span></div>
                </div>"""), unsafe_allow_html=True)
                st.write("")
                m1, m2 = st.columns(2)
                m1.markdown(stat("Margin model", f"{res['margin']:+.2f}", "&gt; 0 → hoaks"), unsafe_allow_html=True)
                m2.markdown(stat("Kata dikenali", f"{res['n_token']}", "unigram + bigram"), unsafe_allow_html=True)
                if res["n_token"] < 8:
                    st.info("Teks sangat pendek, hasil kurang andal. Gunakan teks yang lebih lengkap.")
                st.caption("Skor adalah keyakinan model terhadap *gaya bahasa*, bukan bukti kebenaran fakta. "
                           "Jangan dipakai sendirian untuk menuduh atau memberi label pada suatu pihak; cek ke sumber resmi.")
            with c2:
                with st.container(border=True):
                    fig = fig_penjelasan(res)
                    st.pyplot(fig)
                    plt.close(fig)
                    st.caption("Angka = kontribusi kata (nilai SHAP linear). Merah mendorong ke HOAKS, hijau ke BUKAN HOAKS.")
            with st.expander("Lihat teks setelah preprocessing"):
                st.code(res["clean"], language=None)
    else:
        st.info("Tulis atau tempel teks di atas lalu klik **Analisis teks**, atau pilih contoh dari sidebar.")

# --------------------------------------------------------------------------- Tab 2
with tab2:
    with st.container(border=True):
        st.markdown('<div class="section-title">Periksa banyak teks sekaligus</div>', unsafe_allow_html=True)
        st.write("Unggah file CSV dengan kolom **teks** (atau `judul` / `narasi` / `text`). "
                 "Setiap baris akan diklasifikasikan oleh model yang dipilih di sidebar.")
        contoh_csv = pd.DataFrame({"teks": [CONTOH[k] for k in CONTOH]}).to_csv(index=False).encode("utf-8")
        st.download_button("Unduh contoh format CSV", contoh_csv, "contoh_input.csv", "text/csv")
        f = st.file_uploader("File CSV", type="csv", label_visibility="collapsed")

    if f:
        try:
            d = pd.read_csv(f)
        except Exception:
            f.seek(0)
            try:
                d = pd.read_csv(f, sep=None, engine="python", encoding_errors="ignore")
            except Exception as e:
                d = None
                st.error(f"File tidak bisa dibaca: {e}")
        if d is not None:
            cols = [c for c in ("judul", "narasi", "teks", "text") if c in d.columns]
            if not cols:
                pilih = st.selectbox("Kolom teks tidak dikenali otomatis. Pilih kolom yang berisi teks:", list(d.columns))
                cols = [pilih]
            src = d[cols].fillna("").astype(str).agg(" ".join, axis=1)
            with st.spinner(f"Memproses {len(d):,} baris…"):
                hasil = det.predict_batch(src.tolist())
            d["prediksi"] = hasil["prediksi"].values
            d["skor_hoaks"] = hasil["skor_hoaks"].values

            n_h = int((d["prediksi"] == "HOAKS").sum())
            n_b = int((d["prediksi"] == "BUKAN HOAKS").sum())
            n_x = int(d["prediksi"].isna().sum())
            st.write("")
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(stat("Total baris", f"{len(d):,}"), unsafe_allow_html=True)
            k2.markdown(stat("Diprediksi hoaks", f"{n_h:,}", f"{n_h / len(d):.0%} dari total"), unsafe_allow_html=True)
            k3.markdown(stat("Bukan hoaks", f"{n_b:,}", f"{n_b / len(d):.0%} dari total"), unsafe_allow_html=True)
            k4.markdown(stat("Tidak bisa dinilai", f"{n_x:,}", "teks terlalu pendek"), unsafe_allow_html=True)
            st.write("")
            st.markdown('<div class="section-title">Hasil (200 baris pertama)</div>', unsafe_allow_html=True)
            st.dataframe(d.head(200), column_config={
                "skor_hoaks": st.column_config.ProgressColumn("skor_hoaks", min_value=0.0, max_value=1.0, format="%.2f")})
            st.download_button("Unduh hasil lengkap (CSV)", d.to_csv(index=False).encode("utf-8"),
                               "hasil_prediksi.csv", "text/csv", type="primary")

# --------------------------------------------------------------------------- Tab 3
with tab3:
    st.markdown('<div class="section-title">Perbandingan model pada data uji (split berbasis grup, tanpa kembaran)</div>', unsafe_allow_html=True)
    comp = pd.DataFrame(M["all_models"]).T
    comp.index.name = "Model"
    show = comp[["Accuracy", "Precision_Hoaks", "Recall_Hoaks", "F1_Hoaks", "Precision_Bukan", "Recall_Bukan", "F1_Bukan", "F1_macro"]]
    show.columns = ["Akurasi", "Prec. hoaks", "Recall hoaks", "F1 hoaks", "Prec. bukan", "Recall bukan", "F1 bukan", "F1-macro"]
    st.dataframe(show.style.format("{:.3f}").highlight_max(axis=0, color="#E0E7FF"))
    st.caption("Dua baseline: tebakan kelas mayoritas (tidak pernah mendeteksi hoaks) dan Logistic Regression dengan TF-IDF default.")

    st.markdown(f'<div class="section-title">Detail model terpilih: {pilih_model}</div>', unsafe_allow_html=True)
    cols5 = st.columns(5)
    items = [("Akurasi", f"{TM['Accuracy']:.1%}", "data uji"),
             ("F1-macro", f"{TM['F1_macro']:.3f}", "rata-rata 2 kelas"),
             ("Precision hoaks", f"{TM['Precision_Hoaks']:.3f}", "prediksi hoaks yang benar"),
             ("Recall hoaks", f"{TM['Recall_Hoaks']:.3f}", "hoaks yang berhasil terdeteksi"),
             ("CV F1-macro", f"{TM['CV_F1_macro_mean']:.3f}", f"± {TM['CV_F1_macro_std']:.3f} (5-fold grup)")]
    for c, (k, v, dsc) in zip(cols5, items):
        c.markdown(stat(k, v, dsc), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        with st.container(border=True):
            fig = fig_confusion(CM)
            st.pyplot(fig)
            plt.close(fig)
    with right:
        st.markdown('<div class="section-title">Metrik per kelas</div>', unsafe_allow_html=True)
        per = pd.DataFrame({
            "Kelas": ["Hoaks", "Bukan hoaks"],
            "Precision": [TM["Precision_Hoaks"], TM["Precision_Bukan"]],
            "Recall": [TM["Recall_Hoaks"], TM["Recall_Bukan"]],
            "F1-score": [TM["F1_Hoaks"], TM["F1_Bukan"]],
            "Jumlah data uji": [CM["TP"] + CM["FN"], CM["TN"] + CM["FP"]],
        })
        st.dataframe(per.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}",
                                       "Jumlah data uji": "{:,}"}), hide_index=True)
        st.markdown('<div class="section-title">Tuning parameter C (cross-validation 5-fold)</div>', unsafe_allow_html=True)
        grid = TUNE["grid"]
        best_c = TUNE["best_params"]["C"]
        tune = pd.DataFrame({"C": [ast.literal_eval(k)["C"] for k in grid],
                             "CV F1-macro": list(grid.values())})
        tune["Dipilih"] = np.where(tune["C"] == best_c, "✔ terbaik", "")
        st.dataframe(tune.style.format({"CV F1-macro": "{:.4f}"}), hide_index=True)

    st.write("")
    st.markdown('<div class="section-title">Data</div>', unsafe_allow_html=True)
    cc = M["class_counts"]
    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(stat("Total artikel", f"{M['n_total']:,}", f"hoaks {cc['Hoaks']:,} · bukan {cc['Bukan hoaks']:,}"), unsafe_allow_html=True)
    d2.markdown(stat("Data latih", f"{M['n_train']:,}", "80%"), unsafe_allow_html=True)
    d3.markdown(stat("Data uji", f"{M['n_test']:,}", "20%"), unsafe_allow_html=True)
    d4.markdown(stat("Fitur TF-IDF", f"{M['n_features']:,}", "unigram + bigram"), unsafe_allow_html=True)

    TF = M["top_features_all"][MK]
    st.write("")
    st.markdown('<div class="section-title">Fitur paling prediktif</div>', unsafe_allow_html=True)
    f1, f2 = st.columns(2, gap="large")
    with f1:
        st.markdown("**Mendorong ke HOAKS**")
        st.markdown("".join(f'<span class="kw h">{html.escape(w)}</span>' for w in TF["hoaks"]), unsafe_allow_html=True)
    with f2:
        st.markdown("**Mendorong ke BUKAN HOAKS**")
        st.markdown("".join(f'<span class="kw s">{html.escape(w)}</span>' for w in TF["bukan_hoaks"]), unsafe_allow_html=True)
    TA = M["top_features_all"]
    st.caption(f"Irisan fitur teratas SVM dan LR: {len(TA['irisan_hoaks'])} dari 15 untuk hoaks, "
               f"{len(TA['irisan_bukan_hoaks'])} dari 15 untuk bukan hoaks. Pola umum: hoaks bercirikan kata penyebaran/klaim "
               "(beredar, narasi, diklaim, tautan, akun facebook); berita biasa bercirikan kata atribusi narasumber "
               "(kata, ujar, mengatakan, dikutip, menjelaskan).")
    sty = pd.DataFrame(M["gaya_penulisan"]).set_index("kelas")
    sty.columns = ["Rata-rata jumlah kata", "Tanda seru /1000 huruf", "Tanda tanya /1000 huruf",
                   "Huruf kapital (%)", "Angka (%)", "Tautan /artikel"]
    st.dataframe(sty.style.format("{:.2f}"))

    st.write("")
    st.markdown('<div class="section-title">Dua subdomain: kesehatan vs politik (data uji)</div>', unsafe_allow_html=True)
    SB = M["subdomain"]
    rows = []
    for d in ("kesehatan", "politik"):
        u = SB["uji_per_subdomain"][d]
        for m in ("SVM", "LR"):
            x = u[m]
            rows.append({"Subdomain": d.capitalize(), "Model": m, "n uji": u["n_uji"], "Akurasi": x["Accuracy"],
                         "Recall hoaks": x["Recall_Hoaks"], "Precision hoaks": x["Precision_Hoaks"], "F1-macro": x["F1_macro"]})
    st.dataframe(pd.DataFrame(rows).style.format({"Akurasi": "{:.3f}", "Recall hoaks": "{:.3f}",
                                                  "Precision hoaks": "{:.3f}", "F1-macro": "{:.3f}"}), hide_index=True)
    lt = SB["lintas_domain"]
    st.caption("Subdomain ditandai otomatis dengan kata kunci (heuristik, bukan label manual; ini keterbatasan). Latih di kesehatan lalu uji di politik: "
               f"SVM F1-macro {lt['latih_kesehatan_uji_politik']['SVM']['F1_macro']:.3f}, LR {lt['latih_kesehatan_uji_politik']['LR']['F1_macro']:.3f}. "
               f"Latih di politik lalu uji di kesehatan: SVM {lt['latih_politik_uji_kesehatan']['SVM']['F1_macro']:.3f}, "
               f"LR {lt['latih_politik_uji_kesehatan']['LR']['F1_macro']:.3f}. Performa turun saat berpindah domain.")

    VS = M.get("validasi_subdomain")
    if VS:
        st.caption(f"Validasi penandaan kata kunci terhadap label manual (n = {VS['n']}): kecocokan {VS['kecocokan']:.1%}, "
                   f"Cohen's kappa {VS['cohen_kappa']:.2f}.")

    MC = M.get("uji_mcnemar")
    if MC:
        st.write("")
        st.markdown('<div class="section-title">Apakah SVM benar-benar lebih baik dari Logistic Regression?</div>', unsafe_allow_html=True)
        st.caption(f"Uji McNemar pada data uji yang sama: SVM benar & LR salah pada {MC['svm_benar_lr_salah']} artikel, "
                   f"SVM salah & LR benar pada {MC['svm_salah_lr_benar']} artikel; p = {MC['p_value']:.3f}. "
                   f"Selisih akurasi {MC['selisih_akurasi_svm_minus_lr']*100:.2f} poin (CI 95% {MC['ci95_selisih'][0]*100:.2f} sampai {MC['ci95_selisih'][1]*100:.2f} poin). "
                   + ("Secara statistik SVM unggul, tetapi selisihnya sangat kecil." if MC["signifikan_0_05"]
                      else "Selisihnya tidak signifikan: kedua model sebanding."))

    ET = M.get("evaluasi_tweet")
    if ET:
        st.write("")
        st.markdown('<div class="section-title">Evaluasi khusus tweet (IDNHoaxCorpus)</div>', unsafe_allow_html=True)
        nama = {"bagian_uji_utama": "Tweet pada data uji utama", "hanya_tweet": "Latih & uji hanya pada tweet",
                "idhoax_disembunyikan": "IDNHoaxCorpus disembunyikan saat training"}
        rows = []
        for k, lbl in nama.items():
            if k in ET:
                e = ET[k]
                rows.append({"Skenario": lbl, "n uji": e["n_uji"], "Akurasi mayoritas": e["akurasi_mayoritas"],
                             "Akurasi SVM": e["SVM"]["Accuracy"], "Akurasi LR": e["LR"]["Accuracy"],
                             "Recall valid SVM": e["SVM"]["Recall_Bukan"], "F1-macro SVM": e["SVM"]["F1_macro"]})
        st.dataframe(pd.DataFrame(rows).style.format({c: "{:.3f}" for c in ["Akurasi mayoritas", "Akurasi SVM", "Akurasi LR", "Recall valid SVM", "F1-macro SVM"]}), hide_index=True)
        st.caption("Pada tweet, hoaks dan valid sama-sama dari X sehingga gaya sumber tidak membantu. Akurasi model hanya sedikit di atas "
                   "menebak kelas mayoritas, jadi akurasi tinggi pada data utama sebagian berasal dari perbedaan gaya sumber, bukan isi hoaks.")

    E3 = M.get("eksperimen_3000")
    if E3:
        st.write("")
        st.markdown('<div class="section-title">Eksperimen dengan ukuran data seperti panduan (±3.000 hoaks)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{"Model": m, "Data latih": f"{E3['n_hoaks_latih']:,} hoaks + {E3['n_bukan_latih']:,} bukan",
                                    "Akurasi": E3[m]["Accuracy"], "F1-macro": E3[m]["F1_macro"]} for m in ("SVM", "LR")]
                                  ).style.format({"Akurasi": "{:.3f}", "F1-macro": "{:.3f}"}), hide_index=True)
        st.caption("Sampel acak dari data latih, diuji pada data uji yang sama dengan hasil utama. Hasil utama tetap memakai seluruh data.")

    st.write("")
    st.markdown('<div class="section-title">Pengendalian kebocoran data</div>', unsafe_allow_html=True)
    ND, LK = M["near_duplicate"], M["kebocoran_split"]
    k1, k2, k3 = st.columns(3)
    k1.markdown(stat("Artikel nyaris kembar", f"{ND['artikel_dalam_grup_kembar']:,}", f"kemiripan kosinus ≥ {ND['ambang_kosinus']}"), unsafe_allow_html=True)
    k2.markdown(stat("Bocor di split acak", f"{LK['split_acak_artikel_uji_punya_kembaran']:,}", f"dari {LK['n_uji_split_acak']:,} artikel uji"), unsafe_allow_html=True)
    k3.markdown(stat("Akurasi SVM", f"{LK['akurasi_svm_split_grup']:.1%}", f"split grup (acak: {LK['akurasi_svm_split_acak']:.1%})"), unsafe_allow_html=True)
    sc = M["top_features_all"]["jalan_pintas_di_top100"]
    st.caption("Kembaran selalu berada di sisi yang sama (latih atau uji). Nama media, dateline, dan kata template cek-fakta dibuang "
               "saat preprocessing; pemeriksaan 100 fitur terkuat tidak menemukan sisa nama sumber: "
               f"SVM {sc['svm'] or 'tidak ada'}, LR {sc['lr'] or 'tidak ada'}.")

    st.write("")
    lo = LOSO
    st.warning(
        "**Keterbatasan penting.** Kelas hoaks terutama dari turnbackhoax.id dan tweet IDNHoaxCorpus, kelas bukan hoaks terutama dari 3 portal berita (plus 686 tweet valid), "
        "sehingga model sebagian mengenali *gaya penulisan*, bukan kebenaran fakta. Pada uji dengan sumber berita yang "
        "disembunyikan saat training, recall kelas bukan-hoaks turun menjadi: "
        + ", ".join(f"**{k}** {v:.1%}" for k, v in lo.items()) + "."
    )
    st.info("**Etika.** Label 'hoaks' bisa subjektif atau bermuatan politik, dan salah melabeli berita yang benar dapat merugikan "
            "reputasi pihak tertentu. Hasil aplikasi ini adalah alat bantu untuk menandai teks yang perlu diperiksa, bukan vonis.")

# --------------------------------------------------------------------------- Tab 4
with tab4:
    st.markdown('<div class="section-title">Alur program dari teks sampai prediksi</div>', unsafe_allow_html=True)
    langkah = [
        ("Preprocessing", "Teks diubah ke huruf kecil; tautan, @mention, #hashtag, angka, dan tanda baca dibuang. "
                          "Stopword, kata template cek-fakta, dan penanda sumber berita juga dihapus agar model tidak "
                          "sekadar menghafal nama media."),
        ("TF-IDF", "Teks diubah menjadi angka. Tiap kata/pasangan kata (unigram + bigram) diberi bobot: tinggi bila "
                   "sering di teks ini tetapi jarang di teks lain. Hasilnya vektor 50.000 dimensi."),
        ("SVM atau Logistic Regression", "SVM mencari garis pemisah dengan margin selebar mungkin; Logistic Regression "
                       "memodelkan peluang kelas dengan fungsi sigmoid. Keduanya linear: tiap kata punya bobot, "
                       "positif → condong hoaks, negatif → bukan hoaks."),
        ("Keputusan", "Hitung margin = jumlah (bobot × nilai TF-IDF) + bias. Margin &gt; 0 → terindikasi hoaks. "
                      "Skor 0–100% adalah sigmoid dari margin (probabilitas pada LR; skor relatif pada SVM)."),
        ("Penjelasan kata", "Kontribusi tiap kata = bobot × (nilai kata − rata-rata kata di data latih). Itu setara SHAP "
                            "untuk model linear, jadi kita bisa menunjukkan kata mana yang mendorong keputusan."),
        ("Evaluasi", "Diuji pada 20% data (kembaran tidak terpisah), dibandingkan dengan 2 baseline, lalu dicek per subdomain "
                     "(kesehatan vs politik) dan pada sumber berita yang disembunyikan."),
    ]
    for baris in (langkah[:3], langkah[3:]):
        cs = st.columns(3, gap="medium")
        for c, (judul, isi) in zip(cs, baris):
            no = langkah.index((judul, isi)) + 1
            c.markdown(H(f'<div class="step"><div class="n">{no}</div><div class="t">{judul}</div>'
                         f'<div class="b">{isi}</div></div>'), unsafe_allow_html=True)
        st.write("")

    with st.expander("Apa itu SVM dan Logistic Regression, dan mana yang dipilih?"):
        st.markdown(
            "**SVM linear (LinearSVC)** mencari batas keputusan dengan margin terbesar; **Logistic Regression** "
            "memperkirakan peluang tiap kelas. Pada TF-IDF berdimensi tinggi keduanya cepat dan bobotnya bisa dibaca per kata. "
            "Hasil uji menunjukkan SVM sedikit lebih unggul, tetapi selisihnya kecil; lihat tabel di tab Evaluasi model. "
            "Aplikasi memakai SVM sebagai pilihan awal dan LR sebagai pembanding."
        )
    with st.expander("Batasan dan etika penggunaan"):
        st.markdown(
            "- Ini **alat bantu**, bukan pemeriksa fakta dan bukan vonis.\n"
            "- Label hoaks berasal dari satu situs cek-fakta, dan bisa subjektif atau bermuatan politik.\n"
            "- Salah melabeli berita yang benar bisa merugikan reputasi; jangan dipakai untuk menuduh pihak tertentu.\n"
            "- Performa turun pada sumber berita dan topik yang tidak terlihat saat training."
        )
    with st.expander("Detail teknis model"):
        e = M["env"]
        st.markdown(
            f"- SVM: `LinearSVC(C={M['tuning']['best_params']['C']}, class_weight='balanced')`\n"
            f"- LR: `LogisticRegression(C={M['tuning_lr']['best_params']['C']}, class_weight='balanced')`\n"
            f"- TF-IDF: n-gram (1,2), min_df=2, max_df=0.9, max_features=50.000, sublinear_tf=True\n"
            f"- Pembagian data: 80% latih / 20% uji, stratified dan berbasis grup artikel kembar (random_state=42)\n"
            f"- Lingkungan training: Python {e['python']}, scikit-learn {e['sklearn']}"
        )

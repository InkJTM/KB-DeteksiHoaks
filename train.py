"""Training P01 - Deteksi Hoaks Berbahasa Indonesia: SVM (LinearSVC) vs Logistic Regression.

Jalankan :  py train.py
Output   :  models/*  (svm.pkl, lr.pkl, vectorizer.pkl, metrics.json, hasil_evaluasi.csv, ...)
            figures/* (distribusi kelas, confusion matrix, fitur teratas, perbandingan model, subdomain)

Alur (sesuai panduan P01):
  data berlabel -> pembersihan -> deteksi artikel kembar/nyaris sama (anti kebocoran) -> split 80/20 berbasis grup
  -> TF-IDF -> baseline (mayoritas, LR default) + LR tuned + SVM tuned -> evaluasi (accuracy, precision, recall, F1 per kelas)
  -> uji sumber tersembunyi -> evaluasi subdomain kesehatan vs politik -> analisis fitur -> simpan.
"""
import json, re, time, platform, sys
import numpy as np, pandas as pd, joblib, sklearn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import (train_test_split, StratifiedGroupKFold, GridSearchCV, cross_val_score)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, ConfusionMatrixDisplay,
                             confusion_matrix, classification_report)
from preprocess import clean_text, STOPWORDS, FACTCHECK_WORDS, SOURCE_WORDS
from subdomain import domain as tandai_domain   # heuristik kata kunci (lihat subdomain.py)

RS = 42
NEAR_DUP_THR = 0.80   # kemiripan kosinus TF-IDF >= 0.80 dianggap artikel nyaris sama
SOURCES = {"antaranews": "data/antaranews_cleaned_v3.csv", "detik": "data/detik_cleaned_v3.csv",
           "kompas": "data/kompas_cleaned_v3.csv", "turnbackhoax": "data/tbh_cleaned_v3.csv"}
TFIDF = dict(ngram_range=(1, 2), min_df=2, max_df=0.9, max_features=50000, sublinear_tf=True)
NAMES = ["Bukan hoaks", "Hoaks"]

def metrics_of(y, yp):
    p, r, f, _ = precision_recall_fscore_support(y, yp, labels=[0, 1], zero_division=0)
    return {"Accuracy": accuracy_score(y, yp),
            "Precision_Hoaks": p[1], "Recall_Hoaks": r[1], "F1_Hoaks": f[1],
            "Precision_Bukan": p[0], "Recall_Bukan": r[0], "F1_Bukan": f[0], "F1_macro": f.mean()}


def rnd(d, k=4):
    return {a: round(float(b), k) for a, b in d.items()}


# ---------- 1. Load + pembersihan ----------
# IDHoax (opsional): letakkan CSV di data/idhoax.csv dengan kolom judul, narasi, label (1 = hoaks, 0 = bukan).
# Jika file tidak ada, training berjalan seperti biasa tanpa IDHoax.
import os
if os.path.exists("data/idhoax.csv"):
    SOURCES["idhoax"] = "data/idhoax.csv"
    print("IDHoax ditemukan dan dimasukkan ke training.")
frames = []
for src, path in SOURCES.items():
    d = pd.read_csv(path)
    lab = d["hoax"] if "hoax" in d.columns else d["label"]
    if "narasi" not in d.columns: d["narasi"] = ""
    raw = d["judul"].fillna("") + ". " + d["narasi"].fillna("")
    frames.append(pd.DataFrame({"src": src, "raw": raw, "label": lab.astype(int)}))
df = pd.concat(frames, ignore_index=True)
n_raw = len(df)
df["text"] = df["raw"].map(clean_text)
df = df[df["text"].str.split().str.len() >= 5].reset_index(drop=True)
n_short = n_raw - len(df)
df = df.drop_duplicates("text").reset_index(drop=True)
n_exact = n_raw - n_short - len(df)

# ---------- 1b. Penyeimbangan kelas (undersampling kelas mayoritas) ----------
# Setelah IDHoax ditambahkan, hoaks lebih banyak daripada bukan hoaks. Kelas mayoritas diambil acak
# (random_state tetap) sampai jumlahnya sama dengan kelas minoritas, jadi data latih dan uji 50 : 50.
sebelum = {NAMES[k]: int(v) for k, v in df["label"].value_counts().items()}
n_min = int(df["label"].value_counts().min())
kelas_mayor = int(df["label"].value_counts().idxmax())
if df["label"].value_counts().nunique() > 1:
    keep = pd.concat([df[df["label"] != kelas_mayor],
                      df[df["label"] == kelas_mayor].sample(n=n_min, random_state=RS)]).sort_index()
    df = keep.reset_index(drop=True)
seimbang = {"sebelum": sebelum, "sesudah": {NAMES[k]: int(v) for k, v in df["label"].value_counts().items()},
            "metode": "undersampling acak kelas mayoritas (random_state=42)",
            "komposisi_sumber_sesudah": {f"{s}|{NAMES[l]}": int(v) for (s, l), v in df.groupby(["src", "label"]).size().items()}}
print("Penyeimbangan kelas:", seimbang)
df["n_kata"] = df["text"].str.split().str.len()
print(f"Baris awal {n_raw} -> buang <5 kata: {n_short}, duplikat persis: {n_exact} -> seimbang {len(df)}")
print(df.groupby(["src", "label"]).size())

# ---------- 2. Artikel nyaris sama (anti kebocoran data) ----------
V = TfidfVectorizer(min_df=2, sublinear_tf=True).fit_transform(df["text"])   # hanya untuk mengelompokkan
rows, cols = [], []
for s in range(0, V.shape[0], 1500):
    S = (V[s:s + 1500] @ V.T).tocoo()
    m = (S.data >= NEAR_DUP_THR) & (S.row + s < S.col)
    rows.append(S.row[m] + s); cols.append(S.col[m])
rows, cols = np.concatenate(rows), np.concatenate(cols)
G = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(df), len(df)))
n_groups, groups = connected_components(G, directed=False)
df["grup"] = groups
gsize = df.groupby("grup")["grup"].transform("size")
cross_label = int(df.groupby("grup")["label"].nunique().gt(1).sum())
dup = {"ambang_kosinus": NEAR_DUP_THR, "pasangan_nyaris_sama": int(len(rows)),
       "artikel_dalam_grup_kembar": int((gsize > 1).sum()), "jumlah_grup": int(n_groups),
       "grup_lintas_label": cross_label}
print("Near-duplicate:", dup)

# ---------- 3. EDA ----------
dist = df["label"].map(dict(enumerate(NAMES))).value_counts()
ax = dist.plot(kind="bar", color=["#2ecc71", "#e74c3c"], rot=0)
for i, v in enumerate(dist.values): ax.text(i, v, str(v), ha="center", va="bottom")
plt.title("Distribusi kelas"); plt.ylabel("Jumlah artikel"); plt.tight_layout()
plt.savefig("figures/01_distribusi_kelas.png", dpi=150); plt.close()
stat = df.groupby("label")["n_kata"].agg(["count", "mean", "std", "min", "max"]).round(1)
stat.index = NAMES; print(stat)

# ---------- 4. Split 80/20 berbasis grup (grup kembar tidak terpisah) ----------
sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)
tr_idx, te_idx = next(sgk.split(df["text"], df["label"], df["grup"]))
tr, te = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
Xtr_t, Xte_t, ytr, yte, gtr = tr["text"], te["text"], tr["label"], te["label"], tr["grup"]
assert not set(tr["grup"]) & set(te["grup"])

# pembanding: split acak biasa -> berapa artikel uji punya "kembaran" di data latih?
ntr_i, nte_i = train_test_split(np.arange(len(df)), test_size=0.2, stratify=df["label"], random_state=RS)
bocor = int(pd.Series(df["grup"].values[nte_i]).isin(set(df["grup"].values[ntr_i])).sum())
print(f"Split acak biasa: {bocor} dari {len(nte_i)} artikel uji punya kembaran di data latih")

vec = TfidfVectorizer(**TFIDF)
Xtr = vec.fit_transform(Xtr_t); Xte = vec.transform(Xte_t)
print("Train", Xtr.shape, "Test", Xte.shape)
cv = StratifiedGroupKFold(5, shuffle=True, random_state=RS)


def tune(est, grid, name):
    gs = GridSearchCV(est, grid, cv=cv, scoring="f1_macro", n_jobs=-1).fit(Xtr, ytr, groups=gtr)
    print(name, gs.best_params_, round(gs.best_score_, 4))
    return gs, {"best_params": gs.best_params_, "cv_f1_macro": round(gs.best_score_, 4),
                "grid": {str(p): round(s, 4) for p, s in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"])}}


# ---------- 5. Model: baseline + LR + SVM ----------
gs_svm, tune_svm = tune(LinearSVC(class_weight="balanced"), {"C": [0.1, 0.5, 1, 2]}, "SVM")
gs_lr, tune_lr = tune(LogisticRegression(class_weight="balanced", max_iter=2000),
                      {"C": [1, 5, 10, 20, 50]}, "LogReg")
svm = LinearSVC(class_weight="balanced", **gs_svm.best_params_).fit(Xtr, ytr)
lr = LogisticRegression(class_weight="balanced", max_iter=2000, **gs_lr.best_params_).fit(Xtr, ytr)

# Baseline 1: tebakan kelas mayoritas.  Baseline 2: LR + TF-IDF pengaturan default (tanpa tuning).
maj = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
vec_def = TfidfVectorizer()
lr_def = LogisticRegression().fit(vec_def.fit_transform(Xtr_t), ytr)

preds = {"Baseline: kelas mayoritas": maj.predict(Xte),
         "Baseline: LR + TF-IDF default": lr_def.predict(vec_def.transform(Xte_t)),
         "Logistic Regression (tuned)": lr.predict(Xte),
         "SVM (LinearSVC, tuned)": svm.predict(Xte)}


def cv_f1(make_model):
    pipe = make_pipeline(TfidfVectorizer(**TFIDF), make_model())
    s = cross_val_score(pipe, Xtr_t, ytr, cv=cv, groups=gtr, scoring="f1_macro", n_jobs=-1)
    return s.mean(), s.std()


cvs = {"Logistic Regression (tuned)": cv_f1(lambda: LogisticRegression(class_weight="balanced", max_iter=2000, **gs_lr.best_params_)),
       "SVM (LinearSVC, tuned)": cv_f1(lambda: LinearSVC(class_weight="balanced", **gs_svm.best_params_))}
t0 = time.time(); LinearSVC(class_weight="balanced", **gs_svm.best_params_).fit(Xtr, ytr); t_svm = time.time() - t0
t0 = time.time(); LogisticRegression(class_weight="balanced", max_iter=2000, **gs_lr.best_params_).fit(Xtr, ytr); t_lr = time.time() - t0
times = {"Logistic Regression (tuned)": t_lr, "SVM (LinearSVC, tuned)": t_svm}

all_metrics, cms = {}, {}
for name, yp in preds.items():
    m = metrics_of(yte, yp)
    if name in cvs: m.update({"CV_F1_macro_mean": cvs[name][0], "CV_F1_macro_std": cvs[name][1], "Waktu_train_detik": times[name]})
    all_metrics[name] = rnd(m)
    tn, fp, fn, tp = confusion_matrix(yte, yp, labels=[0, 1]).ravel()
    cms[name] = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
    print("=" * 60, name); print(classification_report(yte, yp, target_names=NAMES, digits=3, zero_division=0))
pd.DataFrame(all_metrics).T.rename_axis("Model").to_csv("models/hasil_evaluasi.csv")
SVM_N, LR_N = "SVM (LinearSVC, tuned)", "Logistic Regression (tuned)"

# Dampak kebocoran: SVM yang sama pada split acak biasa
vn = TfidfVectorizer(**TFIDF)
mn = LinearSVC(class_weight="balanced", **gs_svm.best_params_).fit(vn.fit_transform(df["text"].iloc[ntr_i]), df["label"].iloc[ntr_i])
acc_naive = float(accuracy_score(df["label"].iloc[nte_i], mn.predict(vn.transform(df["text"].iloc[nte_i]))))
leak = {"split_acak_artikel_uji_punya_kembaran": bocor, "n_uji_split_acak": int(len(nte_i)),
        "akurasi_svm_split_acak": round(acc_naive, 4), "akurasi_svm_split_grup": all_metrics[SVM_N]["Accuracy"]}
print("Kebocoran:", leak)

# ---------- 5b. Eksperimen skala panduan: ~3.000 artikel hoaks (+ jumlah sama bukan hoaks) ----------
# Panduan P01 menyebut sekitar 3.000 artikel turnbackhoax. Data penuh tetap dipakai sebagai hasil utama;
# di sini model dilatih ulang pada sampel acak data LATIH saja, lalu diuji pada data uji yang SAMA (4.783 artikel).
N_SAMPEL = 3000
rng = np.random.RandomState(RS)
idx_h = rng.choice(np.where(ytr.values == 1)[0], N_SAMPEL, replace=False)
idx_b = rng.choice(np.where(ytr.values == 0)[0], N_SAMPEL, replace=False)
idx_s = np.sort(np.concatenate([idx_h, idx_b]))
vec_s = TfidfVectorizer(**TFIDF)
Xs = vec_s.fit_transform(Xtr_t.iloc[idx_s]); Xs_te = vec_s.transform(Xte_t)
eks3000 = {"n_hoaks_latih": N_SAMPEL, "n_bukan_latih": N_SAMPEL, "n_uji": int(len(yte)),
           "catatan": "sampel acak dari data latih; uji pada data uji yang sama dengan hasil utama"}
for nm, mdl in [("SVM", LinearSVC(class_weight="balanced", **gs_svm.best_params_)),
                ("LR", LogisticRegression(class_weight="balanced", max_iter=2000, **gs_lr.best_params_))]:
    eks3000[nm] = rnd(metrics_of(yte, mdl.fit(Xs, ytr.iloc[idx_s]).predict(Xs_te)))
print("Eksperimen ~3.000 hoaks:", json.dumps(eks3000, ensure_ascii=False))

# Confusion matrix 2 model
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
for a, n in zip(axs, [SVM_N, LR_N]):
    ConfusionMatrixDisplay.from_predictions(yte, preds[n], display_labels=NAMES, cmap="Blues", ax=a, colorbar=False)
    a.set_title(n, fontsize=10)
plt.tight_layout(); plt.savefig("figures/02_confusion_matrix.png", dpi=150); plt.close()

# Grafik perbandingan model
fig, ax = plt.subplots(figsize=(9, 4))
comp = pd.DataFrame(all_metrics).T[["Accuracy", "F1_Hoaks", "F1_Bukan", "F1_macro"]]
comp.plot(kind="bar", ax=ax, rot=12); ax.set_ylim(0, 1.05); ax.set_title("Perbandingan model (data uji)")
plt.tight_layout(); plt.savefig("figures/04_perbandingan_model.png", dpi=150); plt.close()

# ---------- 6. Fitur paling prediktif ----------
fn_names = np.array(vec.get_feature_names_out())
def top_feats(coef, k=15):
    hi, lo = np.argsort(-coef)[:k], np.argsort(coef)[:k]
    return hi, lo
c_svm, c_lr = svm.coef_.ravel(), lr.coef_.ravel()
hi, lo = top_feats(c_svm)
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
axs[0].barh(fn_names[hi][::-1], c_svm[hi][::-1], color="#e74c3c"); axs[0].set_title("15 fitur terkuat -> HOAKS (SVM)")
axs[1].barh(fn_names[lo][::-1], c_svm[lo][::-1], color="#2ecc71"); axs[1].set_title("15 fitur terkuat -> BUKAN HOAKS (SVM)")
plt.tight_layout(); plt.savefig("figures/03_fitur_teratas.png", dpi=150); plt.close()
hi2, lo2 = top_feats(c_lr)
top = {"svm": {"hoaks": fn_names[hi].tolist(), "bukan_hoaks": fn_names[lo].tolist()},
       "lr": {"hoaks": fn_names[hi2].tolist(), "bukan_hoaks": fn_names[lo2].tolist()}}
top["irisan_hoaks"] = sorted(set(top["svm"]["hoaks"]) & set(top["lr"]["hoaks"]))
top["irisan_bukan_hoaks"] = sorted(set(top["svm"]["bukan_hoaks"]) & set(top["lr"]["bukan_hoaks"]))
# pemeriksaan jalan pintas: adakah nama sumber / kata template cek-fakta di 100 fitur teratas?
banned = SOURCE_WORDS | FACTCHECK_WORDS
def shortcut(coef):
    idx = np.argsort(-np.abs(coef))[:100]
    return sorted({t for f in fn_names[idx] for t in f.split() if t in banned})
top["jalan_pintas_di_top100"] = {"svm": shortcut(c_svm), "lr": shortcut(c_lr)}
print("Fitur teratas:", top)

# statistik linguistik gaya penulisan (dari teks mentah)
def stylo(s):
    n = max(len(s), 1); w = max(len(s.split()), 1)
    return pd.Series({"kata": w, "seru_per_1000_huruf": 1000 * s.count("!") / n, "tanya_per_1000_huruf": 1000 * s.count("?") / n,
                      "huruf_kapital_%": 100 * sum(c.isupper() for c in s) / n, "angka_%": 100 * sum(c.isdigit() for c in s) / n,
                      "tautan_per_artikel": len(re.findall(r"https?://", s))})
sty = df["raw"].sample(6000, random_state=RS).to_frame().join(df["label"]).pipe(lambda d: d["raw"].apply(stylo).join(d["label"]))
sty = sty.groupby("label").mean().round(2); sty.index = NAMES
print(sty)

# ---------- 7. Generalisasi sumber (leave-one-source-out) ----------
loso = {SVM_N: {}, LR_N: {}}
for held in ["antaranews", "detik", "kompas"]:
    a, b = df[df.src != held], df[df.src == held]
    v = TfidfVectorizer(**TFIDF); Xa = v.fit_transform(a["text"]); Xb = v.transform(b["text"])
    for n, mdl in [(SVM_N, LinearSVC(class_weight="balanced", **gs_svm.best_params_)),
                   (LR_N, LogisticRegression(class_weight="balanced", max_iter=2000, **gs_lr.best_params_))]:
        loso[n][held] = round(float((mdl.fit(Xa, a["label"]).predict(Xb) == 0).mean()), 4)
print("Recall 'bukan hoaks' pada sumber tersembunyi:", loso)

# ---------- 8. Subdomain: kesehatan vs politik ----------
df["domain"] = df["raw"].map(tandai_domain)
tr, te = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
sub = {"jumlah_artikel": {d: {NAMES[k]: int(v) for k, v in df[df.domain == d]["label"].value_counts().items()}
                          for d in ["kesehatan", "politik", "lain"]},
       "uji_per_subdomain": {}, "lintas_domain": {}}
for d in ["kesehatan", "politik"]:
    mask = (te["domain"] == d).values
    sub["uji_per_subdomain"][d] = {"n_uji": int(mask.sum())}
    for n, mdl in [("SVM", svm), ("LR", lr)]:
        sub["uji_per_subdomain"][d][n] = rnd(metrics_of(yte[mask], mdl.predict(Xte[mask])))
for a_, b_ in [("kesehatan", "politik"), ("politik", "kesehatan")]:    # latih di satu domain, uji di domain lain
    ta, tb = tr[tr.domain == a_], te[te.domain == b_]
    v = TfidfVectorizer(**{**TFIDF, "min_df": 2}); Xa = v.fit_transform(ta["text"]); Xb = v.transform(tb["text"])
    key = f"latih_{a_}_uji_{b_}"; sub["lintas_domain"][key] = {"n_latih": int(len(ta)), "n_uji": int(len(tb))}
    for n, mdl in [("SVM", LinearSVC(class_weight="balanced", **gs_svm.best_params_)),
                   ("LR", LogisticRegression(class_weight="balanced", max_iter=2000, **gs_lr.best_params_))]:
        sub["lintas_domain"][key][n] = rnd(metrics_of(tb["label"], mdl.fit(Xa, ta["label"]).predict(Xb)))
print(json.dumps(sub, indent=1, ensure_ascii=False))
fig, ax = plt.subplots(figsize=(7, 4))
bar = pd.DataFrame({m: [sub["uji_per_subdomain"][d][m]["F1_macro"] for d in ["kesehatan", "politik"]] for m in ["SVM", "LR"]},
                   index=["Kesehatan", "Politik"])
bar.plot(kind="bar", ax=ax, rot=0); ax.set_ylim(0.8, 1.0); ax.set_ylabel("F1-macro"); ax.set_title("F1-macro per subdomain (data uji)")
plt.tight_layout(); plt.savefig("figures/05_subdomain.png", dpi=150); plt.close()

# ---------- 8b. Uji signifikansi SVM vs LR (McNemar + bootstrap) ----------
# Kedua model diuji pada data uji yang sama. McNemar memeriksa apakah selisih jumlah kesalahan mereka
# lebih besar daripada kebetulan (b = SVM benar & LR salah, c = SVM salah & LR benar).
from scipy.stats import binomtest
ok_s, ok_l = (preds[SVM_N] == yte.values), (preds[LR_N] == yte.values)
b_, c_ = int((ok_s & ~ok_l).sum()), int((~ok_s & ok_l).sum())
p_mc = float(binomtest(b_, b_ + c_, 0.5).pvalue) if (b_ + c_) else 1.0
rs_ = np.random.RandomState(RS); n_te = len(yte); selisih = []
for _ in range(2000):
    ix = rs_.randint(0, n_te, n_te)
    selisih.append(ok_s[ix].mean() - ok_l[ix].mean())
mcnemar = {"svm_benar_lr_salah": b_, "svm_salah_lr_benar": c_, "p_value": round(p_mc, 4),
           "selisih_akurasi_svm_minus_lr": round(float(ok_s.mean() - ok_l.mean()), 4),
           "ci95_selisih": [round(float(np.percentile(selisih, 2.5)), 4), round(float(np.percentile(selisih, 97.5)), 4)],
           "signifikan_0_05": bool(p_mc < 0.05)}
print("McNemar SVM vs LR:", mcnemar)

# ---------- 8c. Evaluasi khusus tweet IDNHoaxCorpus ----------
# Di tweet, hoaks dan valid sama-sama berasal dari X, jadi perbedaan gaya sumber (portal vs situs cek-fakta) hilang.
def maj_acc(y):
    return round(float(max(np.mean(y == 1), np.mean(y == 0))), 4)

def eval2(Xa, ya, Xb, yb):
    out = {}
    for n, mdl in [("SVM", LinearSVC(class_weight="balanced", **gs_svm.best_params_)),
                   ("LR", LogisticRegression(class_weight="balanced", max_iter=2000, **gs_lr.best_params_))]:
        out[n] = rnd(metrics_of(yb, mdl.fit(Xa, ya).predict(Xb)))
    return out

tw = {}
if (df["src"] == "idhoax").any():
    m_tw = (te["src"] == "idhoax").values                      # (a) bagian tweet pada data uji utama
    tw["bagian_uji_utama"] = {"n_uji": int(m_tw.sum()), "n_hoaks": int(yte[m_tw].sum()), "akurasi_mayoritas": maj_acc(yte[m_tw].values),
                              "SVM": rnd(metrics_of(yte[m_tw], svm.predict(Xte[m_tw]))), "LR": rnd(metrics_of(yte[m_tw], lr.predict(Xte[m_tw])))}
    ttr, tte = tr[tr["src"] == "idhoax"], te[te["src"] == "idhoax"]   # (b) latih dan uji hanya pada tweet
    v_tw = TfidfVectorizer(**TFIDF)
    r_b = eval2(v_tw.fit_transform(ttr["text"]), ttr["label"], v_tw.transform(tte["text"]), tte["label"])
    tw["hanya_tweet"] = {"n_latih": int(len(ttr)), "n_uji": int(len(tte)), "n_hoaks_uji": int(tte["label"].sum()),
                         "akurasi_mayoritas": maj_acc(tte["label"].values), **r_b}
    rest, tw_all = df[df["src"] != "idhoax"], df[df["src"] == "idhoax"]  # (c) IDNHoaxCorpus disembunyikan saat training
    v_h = TfidfVectorizer(**TFIDF)
    r_c = eval2(v_h.fit_transform(rest["text"]), rest["label"], v_h.transform(tw_all["text"]), tw_all["label"])
    tw["idhoax_disembunyikan"] = {"n_latih": int(len(rest)), "n_uji": int(len(tw_all)), "n_hoaks_uji": int(tw_all["label"].sum()),
                                  "akurasi_mayoritas": maj_acc(tw_all["label"].values), **r_c}
    print("Evaluasi tweet:", json.dumps(tw, indent=1, ensure_ascii=False))

# ---------- 9. SHAP: uji kesetaraan rumus linear dengan shap.LinearExplainer (bila shap terpasang) ----------
mean_vec = np.asarray(Xtr.mean(axis=0)).ravel()
shap_check = None
try:
    import shap
    xs = Xte[:20]
    ex = shap.LinearExplainer(svm, mean_vec.reshape(1, -1) * np.ones((1, Xtr.shape[1])))
    sv_lib = np.asarray(ex.shap_values(xs.toarray()))
    sv_man = c_svm * (xs.toarray() - mean_vec)
    shap_check = {"shap_version": shap.__version__, "max_abs_selisih": float(np.abs(sv_lib - sv_man).max())}
except Exception as e:
    shap_check = {"catatan": f"shap tidak dijalankan: {type(e).__name__}"}
print("Cek SHAP:", shap_check)

# ---------- 10. Simpan ----------
joblib.dump(vec, "models/vectorizer.pkl")
joblib.dump(svm, "models/svm.pkl"); joblib.dump(lr, "models/lr.pkl")
joblib.dump(svm, "models/model.pkl")          # kompatibilitas lama (= SVM)
np.save("models/shap_background_mean.npy", mean_vec)
metrics = {
    "model": SVM_N, "n_total": int(len(df)), "n_train": int(Xtr.shape[0]), "n_test": int(Xte.shape[0]),
    "n_features": int(Xtr.shape[1]), "class_counts": {NAMES[k]: int(v) for k, v in df["label"].value_counts().items()},
    "pembersihan": {"baris_awal": int(n_raw), "dibuang_pendek": int(n_short), "duplikat_persis": int(n_exact)},
    "penyeimbangan": seimbang, "uji_mcnemar": mcnemar, "evaluasi_tweet": tw, "near_duplicate": dup, "kebocoran_split": leak,
    "test_metrics": all_metrics[SVM_N], "confusion_matrix": cms[SVM_N],
    "all_models": all_metrics, "all_confusion": cms,
    "tuning": tune_svm, "tuning_lr": tune_lr,
    "leave_one_source_out_recall_bukan_hoaks": loso[SVM_N], "loso_semua_model": loso,
    "top_features": top["svm"], "top_features_all": top, "gaya_penulisan": sty.reset_index(names="kelas").to_dict("records"),
    "subdomain": sub, "eksperimen_3000": eks3000, "shap_check": shap_check,
    "env": {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "os": platform.platform()},
}
with open("models/metrics.json", "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, indent=2, ensure_ascii=False)
print("Tersimpan di models/")

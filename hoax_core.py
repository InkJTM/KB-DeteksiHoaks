"""Logika inti prediksi + penjelasan per kata (tanpa dependensi Streamlit).

Dua model yang dibandingkan (fitur TF-IDF sama): SVM linear (LinearSVC) dan Logistic Regression.
Penjelasan kata: kontribusi linear = koefisien_i * (x_i - rata-rata_i), identik dengan shap.LinearExplainer
(pada fitur independen) untuk kedua model.
"""
import os, json
import numpy as np, pandas as pd, joblib
from preprocess import clean_text

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "models")
MODEL_FILES = {"svm": "svm.pkl", "lr": "lr.pkl"}
MODEL_LABEL = {"svm": "SVM (LinearSVC, tuned)", "lr": "Logistic Regression (tuned)"}
MIN_TOKEN = 3  # teks dengan < 3 kata yang dikenali TF-IDF dianggap tidak bisa dinilai


def margin_to_score(margin):
    """Ubah jarak ke garis pemisah (margin) menjadi skor 0-1 (fungsi sigmoid).
    Untuk Logistic Regression ini sama dengan probabilitas model; untuk LinearSVC hanya skor keyakinan
    relatif (LinearSVC tidak punya probabilitas asli). Keduanya bukan probabilitas bahwa klaim itu benar/salah."""
    return 1.0 / (1.0 + np.exp(-np.asarray(margin, dtype=float)))


class HoaxDetector:
    def __init__(self, model="svm"):
        self.key = model
        self.vec = joblib.load(os.path.join(M, "vectorizer.pkl"))      # TF-IDF yang sudah di-fit
        self.model = joblib.load(os.path.join(M, MODEL_FILES[model]))  # model linear yang sudah dilatih
        self.bg = np.load(os.path.join(M, "shap_background_mean.npy")) # rata-rata fitur data latih
        self.name = MODEL_LABEL[model]
        self.coef = self.model.coef_.ravel()                           # bobot tiap kata/bigram
        self.features = np.array(self.vec.get_feature_names_out())
        with open(os.path.join(M, "metrics.json"), encoding="utf-8") as f:
            self.metrics = json.load(f)

    def predict(self, text, top_k=10):
        """Prediksi satu teks + kata-kata yang paling berpengaruh. None bila teks tak bisa dinilai."""
        clean = clean_text(text)
        x = self.vec.transform([clean])
        if x.nnz < MIN_TOKEN:
            return None
        margin = float(self.model.decision_function(x)[0])
        # Untuk model linear: SHAP_i = koefisien_i * (x_i - rata-rata_i)  (identik LinearExplainer)
        sv = self.coef * (x.toarray().ravel() - self.bg)
        idx = x.nonzero()[1]
        top = idx[np.argsort(-np.abs(sv[idx]))[:top_k]]
        expl = pd.DataFrame({"kata": self.features[top], "shap": sv[top]})
        expl["arah"] = np.where(expl["shap"] > 0, "→ hoaks", "→ bukan hoaks")
        return {"label": "HOAKS" if margin > 0 else "BUKAN HOAKS", "p_hoax": float(margin_to_score(margin)),
                "margin": margin, "n_token": int(x.nnz), "explanation": expl, "clean": clean}

    def predict_batch(self, texts):
        """Prediksi banyak teks sekaligus (jauh lebih cepat daripada memanggil predict() berulang).
        Hasil sama dengan predict(): label, skor, margin. Baris yang tak bisa dinilai berisi None."""
        clean = [clean_text(t) for t in texts]
        X = self.vec.transform(clean)
        margin = self.model.decision_function(X)
        ok = np.asarray(X.getnnz(axis=1)) >= MIN_TOKEN
        label = np.where(margin > 0, "HOAKS", "BUKAN HOAKS").astype(object)
        score = np.round(margin_to_score(margin), 3).astype(object)
        label[~ok] = None
        score[~ok] = None
        return pd.DataFrame({"prediksi": label, "skor_hoaks": score, "margin": np.round(margin, 3)})

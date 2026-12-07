"""Cek apakah rumus penjelasan kata di hoax_core.py sama dengan shap.LinearExplainer.

Tidak perlu training ulang. Jalankan:
    py -m pip install shap
    py cek_shap.py
Hasilnya ditulis ke models/metrics.json (kunci "shap_check") dan dicetak di layar.
Selisih maksimum mendekati 0 (mis. < 1e-6) berarti rumus manual = SHAP.
"""
import json
import numpy as np, pandas as pd, joblib
from preprocess import clean_text

try:
    import shap
except ImportError:
    raise SystemExit("Paket shap belum terpasang. Jalankan:  py -m pip install shap")

vec = joblib.load("models/vectorizer.pkl")
bg = np.load("models/shap_background_mean.npy")          # rata-rata fitur data latih
frames = [pd.read_csv(f"data/{n}_cleaned_v3.csv") for n in ["antaranews", "detik", "kompas", "tbh"]]
raw = pd.concat([(d["judul"].fillna("") + ". " + d["narasi"].fillna("")) for d in frames], ignore_index=True)
X = vec.transform(raw.sample(40, random_state=42).map(clean_text)).toarray()

hasil = {"shap_version": shap.__version__, "jumlah_artikel": int(X.shape[0])}
for nama, berkas in [("svm", "models/svm.pkl"), ("lr", "models/lr.pkl")]:
    model = joblib.load(berkas)
    manual = model.coef_.ravel() * (X - bg)                                  # rumus di hoax_core.py
    pustaka = np.asarray(shap.LinearExplainer(model, bg.reshape(1, -1)).shap_values(X))
    if pustaka.ndim == 3:                                                    # versi shap tertentu mengembalikan dimensi kelas
        pustaka = pustaka[..., -1]
    hasil[nama] = {"max_abs_selisih": float(np.abs(pustaka - manual).max()),
                   "sama": bool(np.allclose(pustaka, manual, atol=1e-6))}
print(json.dumps(hasil, indent=2))

with open("models/metrics.json", encoding="utf-8") as f:
    m = json.load(f)
m["shap_check"] = hasil
with open("models/metrics.json", "w", encoding="utf-8") as f:
    json.dump(m, f, indent=2, ensure_ascii=False)
print("Disimpan ke models/metrics.json (shap_check).")

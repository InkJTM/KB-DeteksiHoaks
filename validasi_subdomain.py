"""Validasi penandaan subdomain (kata kunci) terhadap label manual.

Langkah 1:  py validasi_subdomain.py buat
            -> membuat data/sampel_subdomain_manual.csv (sekitar 100 artikel acak).
Langkah 2:  buka CSV itu di Excel, isi kolom `label_manual` dengan: kesehatan / politik / lain
            (nilai dari kolom `label_kata_kunci` sengaja disembunyikan di berkas terpisah
             agar penilaian tidak terpengaruh; lihat data/sampel_subdomain_kunci.csv hanya setelah selesai).
Langkah 3:  py validasi_subdomain.py hitung
            -> menghitung kecocokan dan Cohen's kappa, disimpan di models/metrics.json ("validasi_subdomain").
"""
import sys, json
import pandas as pd
from subdomain import domain

SAMPEL, KUNCI = "data/sampel_subdomain_manual.csv", "data/sampel_subdomain_kunci.csv"
LABEL = ["kesehatan", "politik", "lain"]


def buat():
    frames = []
    for n in ["antaranews", "detik", "kompas", "tbh"]:
        d = pd.read_csv(f"data/{n}_cleaned_v3.csv")
        frames.append(pd.DataFrame({"sumber": n, "judul": d["judul"].fillna(""),
                                    "teks": (d["judul"].fillna("") + ". " + d["narasi"].fillna(""))}))
    df = pd.concat(frames, ignore_index=True)
    df["label_kata_kunci"] = df["teks"].map(domain)
    # sampel berlapis: sebanyak mungkin seimbang antar tiga label heuristik
    s = pd.concat([g.sample(min(len(g), 34), random_state=42) for _, g in df.groupby("label_kata_kunci")])
    s = s.sample(frac=1, random_state=42).reset_index(drop=True)
    s.insert(0, "id", range(1, len(s) + 1))
    s["cuplikan"] = s["teks"].str.slice(0, 400)
    s[["id", "sumber", "judul", "cuplikan"]].assign(label_manual="").to_csv(SAMPEL, index=False, encoding="utf-8-sig")
    s[["id", "label_kata_kunci"]].to_csv(KUNCI, index=False)
    print(f"{len(s)} artikel disimpan di {SAMPEL}. Isi kolom label_manual (kesehatan/politik/lain).")


def hitung():
    a = pd.read_csv(SAMPEL).merge(pd.read_csv(KUNCI), on="id")
    a["label_manual"] = a["label_manual"].astype(str).str.strip().str.lower()
    a = a[a["label_manual"].isin(LABEL)]
    if len(a) < 30:
        raise SystemExit(f"Baru {len(a)} baris terisi benar. Isi label_manual dengan: {LABEL}")
    from sklearn.metrics import cohen_kappa_score, classification_report
    acc = float((a["label_manual"] == a["label_kata_kunci"]).mean())
    kappa = float(cohen_kappa_score(a["label_manual"], a["label_kata_kunci"]))
    print(classification_report(a["label_manual"], a["label_kata_kunci"], labels=LABEL, zero_division=0))
    print(pd.crosstab(a["label_manual"], a["label_kata_kunci"], rownames=["manual"], colnames=["kata kunci"]))
    print(f"Kecocokan {acc:.3f} | Cohen's kappa {kappa:.3f} | n = {len(a)}")
    with open("models/metrics.json", encoding="utf-8") as f:
        m = json.load(f)
    m["validasi_subdomain"] = {"n": int(len(a)), "kecocokan": round(acc, 4), "cohen_kappa": round(kappa, 4)}
    with open("models/metrics.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    {"buat": buat, "hitung": hitung}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()

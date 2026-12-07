"""Preprocessing teks - dipakai SAMA PERSIS oleh train.py dan app.py.

Versi ini menambah penghapusan "bocoran sumber" (dateline kantor berita, nama media,
iklan detik, nama hari) dan kata template cek-fakta, supaya model belajar pola
bahasa hoaks, bukan sekadar mengenali gaya penulisan media.
"""
import re

STOPWORDS = set("""
yang dan di ke dari ini itu untuk dengan pada adalah dalam akan atau juga karena oleh saya kami kita
mereka dia anda ada tidak bisa sudah telah lebih sebagai tersebut para saat jika agar namun serta hingga
bahwa dapat sangat masih harus lagi hanya seperti kalau mau baru sebuah yaitu yakni
""".split())

# Kata template situs cek-fakta (muncul karena label hoaks berasal dari turnbackhoax.id)
FACTCHECK_WORDS = {"hoax", "hoaks", "salah", "disinformasi", "misinformasi", "klarifikasi",
                   "turnbackhoax", "fakta", "cek", "benarkah", "keliru", "menyesatkan",
                   "penelusuran", "tirto", "mafindo", "faktanya", "kategori"}

# Penanda sumber berita (muncul di kelas "bukan hoaks" karena berasal dari 4 portal berita)
SOURCE_WORDS = {"antara", "antaranews", "kompas", "kompascom", "detik", "detikcom", "detikhealth",
                "detikfinance", "detiknews", "com", "scroll", "continue", "content", "with",
                "advertisement", "baca", "juga", "simak", "selengkapnya", "redaksi", "via",
                "senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "minggu"}

_DATELINE = re.compile(r"^\s*[^\n(]{2,40}\((?:antara|[a-z]+)\)\s*[-–—]\s*", re.I)
_PORTAL = re.compile(r"\b(kompas\.com|detik\.com|detik\w*|antaranews\.com|tribunnews\.com)\b", re.I)
_ADS = re.compile(r"scroll to continue with content", re.I)


def clean_text(text):
    text = str(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)   # tautan dibuang DULU (sebelum nama portal)
    text = _DATELINE.sub(" ", text)          # "Jakarta (ANTARA) - ..."
    text = re.sub(r"^\s*KOMPAS\.com\s*[-–—]\s*", " ", text, flags=re.I)
    text = _ADS.sub(" ", text)
    text = _PORTAL.sub(" ", text)
    text = text.lower()
    text = re.sub(r"\[[^\]]{0,40}\]", " ", text)        # tag [SALAH], [HOAKS], ...
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    bad = STOPWORDS | FACTCHECK_WORDS | SOURCE_WORDS
    return " ".join(t for t in text.split() if len(t) > 2 and t not in bad)

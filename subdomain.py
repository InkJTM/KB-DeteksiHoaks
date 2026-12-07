"""Penandaan subdomain (kesehatan / politik / lain) berbasis kata kunci.

Ini HEURISTIK, bukan label manual. Dipakai oleh train.py dan validasi_subdomain.py
supaya aturannya satu sumber (tidak bisa berbeda antar file).
"""
import re

HEALTH_RE = re.compile(r"\b(?:kesehatan|dokter|penyakit|obat|vaksin|virus|covid|kanker|diabetes|rumah sakit|pasien|"
                       r"gejala|medis|imunisasi|bpom|kemenkes|terapi|infeksi|vitamin|herbal|gizi|stroke|jantung|demam)\b")
POLITIC_RE = re.compile(r"\b(?:presiden|pemilu|pilpres|pilkada|partai|capres|cawapres|dpr|menteri|politik|kpu|bawaslu|"
                        r"jokowi|prabowo|anies|ganjar|gubernur|koalisi|kampanye|pemerintah|mpr|caleg|dprd|bupati|wali kota)\b")


def domain(teks_mentah: str) -> str:
    """Kembalikan 'kesehatan', 'politik', atau 'lain' (jumlah kata kunci terbanyak menang)."""
    s = teks_mentah.lower()
    h, p = len(HEALTH_RE.findall(s)), len(POLITIC_RE.findall(s))
    return "kesehatan" if h > p else ("politik" if p > h else "lain")

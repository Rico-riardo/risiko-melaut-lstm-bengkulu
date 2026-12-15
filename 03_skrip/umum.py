"""Fungsi bersama yang dipakai lebih dari satu skrip.

Isi:
  siapkan_konsol()        agar huruf dan tanda baca tampil benar di Windows
  file_era5()             letak file NetCDF hasil unduhan per tahun dan paruh tahun
  tahun_lengkap()         tahun yang keempat file ERA5-nya sudah ada
  baca_harian()           membaca harian_3lokasi.csv dan menambah fitur musim
  status_risiko()         menerapkan kriteria gabungan BMKG
  metrik_peringatan()     TP, FN, FP, TN, recall, precision, FAR, akurasi, CSI
  buat_jendela()          memotong data harian menjadi pasangan masukan-target untuk LSTM
"""
import sys

import numpy as np
import pandas as pd

import pengaturan as P


def siapkan_konsol():
    """Mencegah galat 'UnicodeEncodeError' saat mencetak teks di Command Prompt Windows."""
    for aliran in (sys.stdout, sys.stderr):
        try:
            aliran.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def file_era5(tahun, paruh, jenis):
    """Letak satu file ERA5.

    tahun : 2016 ... 2025
    paruh : "jan-jun" atau "jul-des"
    jenis : "angin" (u10, v10) atau "gelombang" (swh)
    Contoh: 01_data_mentah/ERA5_2024/era5_angin_2024_jan-jun.nc
    """
    return P.FOLDER_MENTAH / f"ERA5_{tahun}" / f"era5_{jenis}_{tahun}_{paruh}.nc"


def tahun_lengkap(tampilkan=True):
    """Daftar tahun yang keempat filenya (angin dan gelombang, dua paruh) sudah ada."""
    hasil = []
    for tahun in P.TAHUN:
        ada = all(file_era5(tahun, p, j).exists() for j in ("angin", "gelombang") for p in P.PARUH_TAHUN)
        if ada:
            hasil.append(tahun)
        elif tampilkan:
            print(f"  lewati {tahun}: file ERA5 belum lengkap")
    return hasil


def baca_harian():
    """Membaca data harian dan menambah dua fitur musim (sinus dan kosinus hari dalam tahun).

    Fitur musim membantu LSTM mengenali pola musim barat dan musim timur.
    Berhenti dengan pesan yang jelas kalau file belum dibuat.
    """
    if not P.FILE_HARIAN.exists():
        sys.exit(f"File {P.FILE_HARIAN.name} belum ada.\n"
                 "Jalankan dulu: python 03_skrip/praproses_3lokasi.py")
    data = pd.read_csv(P.FILE_HARIAN, parse_dates=["tanggal"])
    hari_ke = data["tanggal"].dt.day_of_year
    data["musim_sin"] = np.sin(2 * np.pi * hari_ke / 365.25)
    data["musim_cos"] = np.cos(2 * np.pi * hari_ke / 365.25)
    return data


def status_risiko(angin, gelombang, batas_angin=P.BATAS_ANGIN, batas_gelombang=P.BATAS_GELOMBANG):
    """1 jika angin > batas DAN gelombang > batas (kriteria gabungan BMKG), selain itu 0."""
    return ((angin > batas_angin) & (gelombang > batas_gelombang)).astype(int)


def metrik_peringatan(aktual, ramalan):
    """Membandingkan status sebenarnya dengan status hasil ramalan.

    TP: hari berisiko yang diperingatkan     FN: hari berisiko yang terlewat
    FP: peringatan pada hari aman            TN: hari aman yang diramal aman
    recall    = TP / (TP + FN)   bagian hari berbahaya yang tertangkap
    precision = TP / (TP + FP)   bagian peringatan yang benar
    FAR       = FP / (TP + FP)   bagian peringatan yang keliru
    CSI       = TP / (TP + FN + FP)
    Nilai NaN berarti pembaginya nol (misalnya model tidak pernah memberi peringatan).
    """
    tp = int(((aktual == 1) & (ramalan == 1)).sum())
    fn = int(((aktual == 1) & (ramalan == 0)).sum())
    fp = int(((aktual == 0) & (ramalan == 1)).sum())
    tn = int(((aktual == 0) & (ramalan == 0)).sum())
    bagi = lambda a, b: round(a / b, 3) if b else float("nan")
    return dict(TP=tp, FN=fn, FP=fp, TN=tn,
                recall=bagi(tp, tp + fn), precision=bagi(tp, tp + fp),
                false_alarm_ratio=bagi(fp, tp + fp), akurasi=bagi(tp + tn, tp + tn + fp + fn),
                CSI=bagi(tp, tp + fn + fp))


def buat_jendela(df, fitur, tahun_target):
    """Memotong data harian satu lokasi menjadi jendela geser untuk LSTM.

    Setiap jendela berisi JENDELA hari masukan (14 hari) dan HORIZON hari target (3 hari).
    Jendela hanya dipakai jika ketiga hari targetnya jatuh di tahun_target dan tidak ada
    hari yang hilang. Hari masukan boleh berasal dari tahun sebelumnya karena data itu
    sudah diketahui saat ramalan dibuat.

    Hasil (array numpy):
      X  : masukan,           bentuk (n, 14, jumlah fitur)
      Y  : target sebenarnya, bentuk (n, 3, 2)  -> angin maks dan gelombang maks
      C  : status risiko sebenarnya, bentuk (n, 3)
      H  : nilai hari ini (untuk ramalan persistensi), bentuk (n, 2)
      TG : tanggal ketiga hari target, bentuk (n, 3)
    """
    tanggal = df["tanggal"].values
    nilai_fitur = df[fitur].values
    nilai_target = df[P.TARGET].values
    status = df["status_dan"].values
    X, Y, C, H, TG = [], [], [], [], []
    for t in range(P.JENDELA - 1, len(df) - P.HORIZON):
        awal, akhir = t - P.JENDELA + 1, t + P.HORIZON
        if (tanggal[akhir] - tanggal[awal]) / np.timedelta64(1, "D") != P.JENDELA + P.HORIZON - 1:
            continue                                          # ada hari yang hilang
        if not np.all(np.isin(pd.DatetimeIndex(tanggal[t + 1:akhir + 1]).year, tahun_target)):
            continue                                          # hari target di luar tahun yang diminta
        X.append(nilai_fitur[awal:t + 1])
        Y.append(nilai_target[t + 1:akhir + 1])
        C.append(status[t + 1:akhir + 1])
        H.append(nilai_target[t])
        TG.append(tanggal[t + 1:akhir + 1])
    return (np.array(X, dtype="float32"), np.array(Y), np.array(C), np.array(H), np.array(TG))

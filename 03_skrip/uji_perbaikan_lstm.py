"""Langkah 5: uji perbaikan LSTM (Tabel 10 artikel).

Cara pakai (dari folder utama repositori, setelah praproses):
    python 03_skrip/uji_perbaikan_lstm.py

Butuh file ERA5 mentah di 01_data_mentah/ karena memakai seluruh grid wilayah.
Waktu proses sekitar 5-30 menit di CPU (18 kali pelatihan: 3 lokasi x 2 varian x 3 benih).

Yang diuji:
  varian  : LSTM lokal (8 fitur titik)  dan  LSTM spasial (8 fitur titik + 24 komponen PCA grid ERA5)
  keluaran: dua kepala, yaitu nilai angin/gelombang (MSE) dan peluang hari berisiko (binary crossentropy)
  keputusan:
    (a) aturan BMKG           : nilai ramalan dibandingkan langsung dengan 15 knot dan 1,25 m
    (b) aturan terkalibrasi   : ambang angin dan gelombang dicari ulang pada data validasi 2024 (CSI terbaik)
    (c) peluang               : ambang peluang dicari pada data validasi 2024 (CSI terbaik)
  pembanding: persistensi dengan aturan BMKG dan dengan aturan terkalibrasi
  benih acak: 42, 7, 2026 (hasil dirata-ratakan)

Keluaran: 04_hasil/uji_perbaikan/
    hasil_per_benih.csv   semua hasil untuk setiap benih
    ringkasan.csv         rata-rata dan simpangan baku per lokasi, varian, keputusan, horizon
    grid_harian.npz       simpanan sementara fitur grid (dipakai ulang agar lebih cepat)
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import tensorflow as tf
import xarray as xr
from sklearn.decomposition import PCA

import pengaturan as P
from umum import baca_harian, buat_jendela, file_era5, siapkan_konsol

KELUAR = P.FOLDER_HASIL / "uji_perbaikan"
LATIH, VALID, UJI = P.PEMBAGIAN["latih"], P.PEMBAGIAN["validasi"], P.PEMBAGIAN["uji"]
BA, BG = P.BATAS_ANGIN, P.BATAS_GELOMBANG


# ------------------------------------------------------------ fitur spasial harian (WIB)
def grid_harian():
    """Ringkasan harian (WIB) di seluruh sel grid: angin maks, u dan v rata-rata, gelombang maks.

    Sel darat (gelombang kosong) dibuang. Hasil disimpan di grid_harian.npz agar
    pemanggilan berikutnya tidak perlu membaca ulang 40 file NetCDF.
    """
    cache = KELUAR / "grid_harian.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return pd.to_datetime(z["tanggal"]), {k: z[k] for k in P.N_KOMPONEN_PCA}
    kurang = [str(file_era5(t, p, j).relative_to(P.AKAR)) for t in P.TAHUN for p in P.PARUH_TAHUN
              for j in ("angin", "gelombang") if not file_era5(t, p, j).exists()]
    if kurang:
        sys.exit(f"Uji perbaikan butuh semua file ERA5; {len(kurang)} file belum ada, misalnya {kurang[0]}.\n"
                 "Jalankan dulu: python 03_skrip/unduh_era5.py")
    W, G = [], []
    for th in P.TAHUN:
        for p in P.PARUH_TAHUN:
            W.append(xr.open_dataset(file_era5(th, p, "angin"))[["u10", "v10"]])
            G.append(xr.open_dataset(file_era5(th, p, "gelombang"))[["swh"]])
    w, g = xr.concat(W, "valid_time"), xr.concat(G, "valid_time")
    geser = pd.Timedelta(hours=P.ZONA_WAKTU_JAM)
    w = w.assign_coords(valid_time=w.valid_time + geser)
    g = g.assign_coords(valid_time=g.valid_time + geser)
    ws = np.hypot(w.u10, w.v10) * P.MS_KE_KNOT
    hasil = {
        "ws_maks": ws.resample(valid_time="1D").max(),
        "u_rata": w.u10.resample(valid_time="1D").mean(),
        "v_rata": w.v10.resample(valid_time="1D").mean(),
        "swh_maks": g.swh.resample(valid_time="1D").max(),
    }
    n_jam = ws.resample(valid_time="1D").count().isel(latitude=0, longitude=0).values
    lengkap = n_jam == 24
    tanggal = pd.to_datetime(hasil["ws_maks"].valid_time.values)[lengkap]
    arr = {}
    for k, da in hasil.items():
        a = da.values[lengkap].reshape(lengkap.sum(), -1)
        a = a[:, ~np.isnan(a).any(axis=0)]          # buang sel darat (gelombang)
        arr[k] = a.astype("float32")
    np.savez(cache, tanggal=tanggal.values, **arr)
    return tanggal, arr


def fitur_pca(tanggal, arr):
    """Meringkas setiap variabel grid menjadi beberapa komponen utama (PCA dilatih pada data latih)."""
    latih = tanggal.year.isin(LATIH)
    kolom = {}
    for k, a in arr.items():
        mu, sd = a[latih].mean(0), a[latih].std(0) + 1e-6
        z = (a - mu) / sd
        pca = PCA(P.N_KOMPONEN_PCA[k], random_state=0).fit(z[latih])
        skor = pca.transform(z)
        print(f"  PCA {k:9s}: {a.shape[1]:3d} sel -> {P.N_KOMPONEN_PCA[k]} komponen, "
              f"varians terjelaskan {pca.explained_variance_ratio_.sum():.1%}")
        for i in range(P.N_KOMPONEN_PCA[k]):
            kolom[f"{k}_pc{i + 1}"] = skor[:, i]
    return pd.DataFrame(kolom, index=tanggal)


# ------------------------------------------------------------ model
def model_dua_keluaran(n_fitur):
    """LSTM 64 unit dengan dua keluaran: nilai (3 horizon x 2 variabel) dan peluang berisiko (3 horizon)."""
    x = tf.keras.Input((P.JENDELA, n_fitur))
    h = tf.keras.layers.LSTM(P.PARAM_LSTM["unit_lstm"])(x)
    h = tf.keras.layers.Dropout(P.PARAM_LSTM["dropout"])(h)
    nilai = tf.keras.layers.Reshape((P.HORIZON, 2), name="nilai")(tf.keras.layers.Dense(P.HORIZON * 2)(h))
    peluang = tf.keras.layers.Dense(P.HORIZON, activation="sigmoid", name="peluang")(h)
    m = tf.keras.Model(x, [nilai, peluang])
    m.compile(tf.keras.optimizers.Adam(P.PARAM_LSTM["laju_belajar"]),
              loss={"nilai": "mse", "peluang": "binary_crossentropy"})
    return m


# ------------------------------------------------------------ metrik dan kalibrasi
def hitung(a, p):
    """TP, FN, FP, recall, precision, dan CSI (CSI = 0 jika tidak ada kejadian maupun peringatan)."""
    tp = int(((a == 1) & (p == 1)).sum())
    fn = int(((a == 1) & (p == 0)).sum())
    fp = int(((a == 0) & (p == 1)).sum())
    return dict(TP=tp, FN=fn, FP=fp,
                recall=tp / (tp + fn) if tp + fn else np.nan,
                precision=tp / (tp + fp) if tp + fp else np.nan,
                CSI=tp / (tp + fn + fp) if tp + fn + fp else 0.0)


def csi(a, p):
    return hitung(a, p)["CSI"]


def ambang_aturan(Pv, Av):
    """Mencari pasangan ambang angin (8-15 knot) dan gelombang (0,8-1,25 m) dengan CSI terbaik di data validasi."""
    terbaik = (-1, BA, BG)
    for ta in np.arange(8, 15.01, 0.25):
        for tg in np.arange(0.8, 1.2501, 0.025):
            c = csi(Av, ((Pv[:, 0] > ta) & (Pv[:, 1] > tg)).astype(int))
            if c > terbaik[0] + 1e-9:
                terbaik = (c, ta, tg)
    return terbaik[1], terbaik[2]


def ambang_peluang(pv, av):
    """Mencari ambang peluang (0,05-0,95) dengan CSI terbaik di data validasi."""
    terbaik = (-1, 0.5)
    for th in np.arange(0.05, 0.951, 0.01):
        c = csi(av, (pv > th).astype(int))
        if c > terbaik[0] + 1e-9:
            terbaik = (c, th)
    return terbaik[1]


# ------------------------------------------------------------ utama
def uji_varian(df, varian, fitur, mulai):
    """Melatih satu varian dengan tiga benih acak dan menilai tiga cara keputusan."""
    baris = []
    lok = df["lokasi"].iloc[0]
    latih = df.tanggal.dt.year.isin(LATIH)
    mu, sd = df.loc[latih, fitur].mean(), df.loc[latih, fitur].std()
    dz = df.copy()
    dz[fitur] = (df[fitur] - mu) / sd
    tm, ts = df.loc[latih, P.TARGET].mean().values, df.loc[latih, P.TARGET].std().values
    # X dari data baku; target, status, dan persistensi dari data asli (knot dan meter)
    Xl = buat_jendela(dz, fitur, LATIH)[0]
    _, Yl, Cl, _, _ = buat_jendela(df, fitur, LATIH)
    Xv = buat_jendela(dz, fitur, VALID)[0]
    _, Yv, Cv, Hv, _ = buat_jendela(df, fitur, VALID)
    Xu = buat_jendela(dz, fitur, UJI)[0]
    _, Yu, Cu, Hu, _ = buat_jendela(df, fitur, UJI)
    Yl_, Yv_ = (Yl - tm) / ts, (Yv - tm) / ts
    for benih in P.BENIH_UJI_PERBAIKAN:
        tf.keras.utils.set_random_seed(benih)
        m = model_dua_keluaran(len(fitur))
        m.fit(Xl, {"nilai": Yl_, "peluang": Cl}, validation_data=(Xv, {"nilai": Yv_, "peluang": Cv}),
              epochs=P.PARAM_LSTM["epoch_maks"], batch_size=P.PARAM_LSTM["batch"], verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=P.PARAM_LSTM["sabar"], restore_best_weights=True)])
        nv, pv = m.predict(Xv, verbose=0)
        nu, pu = m.predict(Xu, verbose=0)
        nv, nu = nv * ts + tm, nu * ts + tm
        for h in range(P.HORIZON):
            umum = dict(lokasi=lok, varian=varian, benih=benih, hari_ke=h + 1,
                        RMSE_angin=float(np.sqrt(np.mean((nu[:, h, 0] - Yu[:, h, 0]) ** 2))),
                        RMSE_gel=float(np.sqrt(np.mean((nu[:, h, 1] - Yu[:, h, 1]) ** 2))))
            # (a) nilai ramalan + aturan BMKG asli
            k = hitung(Cu[:, h], ((nu[:, h, 0] > BA) & (nu[:, h, 1] > BG)).astype(int))
            baris.append(dict(umum, keputusan="aturan BMKG", **k))
            # (b) nilai ramalan + ambang terkalibrasi pada data validasi
            ta, tg = ambang_aturan(nv[:, h], Cv[:, h])
            k = hitung(Cu[:, h], ((nu[:, h, 0] > ta) & (nu[:, h, 1] > tg)).astype(int))
            baris.append(dict(umum, keputusan="aturan terkalibrasi", **k))
            # (c) keluaran peluang + ambang terkalibrasi pada data validasi
            th = ambang_peluang(pv[:, h], Cv[:, h])
            k = hitung(Cu[:, h], (pu[:, h] > th).astype(int))
            baris.append(dict(umum, keputusan="peluang", **k))
        print(f"  {lok:6s} {varian:13s} benih {benih:4d} selesai ({time.time() - mulai:.0f} detik)", flush=True)
    if varian == "LSTM lokal":           # persistensi cukup dihitung sekali per lokasi
        for h in range(P.HORIZON):
            k = hitung(Cu[:, h], ((Hu[:, 0] > BA) & (Hu[:, 1] > BG)).astype(int))
            baris.append(dict(lokasi=lok, varian="Persistence", benih=0, hari_ke=h + 1,
                              RMSE_angin=float(np.sqrt(np.mean((Hu[:, 0] - Yu[:, h, 0]) ** 2))),
                              RMSE_gel=float(np.sqrt(np.mean((Hu[:, 1] - Yu[:, h, 1]) ** 2))),
                              keputusan="aturan BMKG", **k))
            ta, tg = ambang_aturan(np.repeat(Hv[:, None, :], P.HORIZON, 1)[:, h], Cv[:, h])
            k = hitung(Cu[:, h], ((Hu[:, 0] > ta) & (Hu[:, 1] > tg)).astype(int))
            baris.append(dict(lokasi=lok, varian="Persistence", benih=0, hari_ke=h + 1,
                              RMSE_angin=np.nan, RMSE_gel=np.nan, keputusan="aturan terkalibrasi", **k))
    return baris


def main():
    global KELUAR
    siapkan_konsol()
    if len(sys.argv) > 2:                # kompatibel dengan cara lama: <folder_akar> <folder_keluaran>
        KELUAR = Path(sys.argv[2]).resolve()
    KELUAR.mkdir(parents=True, exist_ok=True)
    mulai = time.time()
    harian = baca_harian()
    print("Membangun fitur spasial harian ...", flush=True)
    spasial = fitur_pca(*grid_harian())
    fitur_lokal, fitur_spasial = P.FITUR, P.FITUR + list(spasial.columns)

    baris = []
    for lok in P.LOKASI:
        df = harian[harian.lokasi == lok].sort_values("tanggal").reset_index(drop=True)
        df = df.merge(spasial, left_on="tanggal", right_index=True, how="inner")
        for varian, fitur in [("LSTM lokal", fitur_lokal), ("LSTM spasial", fitur_spasial)]:
            baris += uji_varian(df, varian, fitur, mulai)

    kolom = ["lokasi", "varian", "keputusan", "benih", "hari_ke", "RMSE_angin", "RMSE_gel",
             "TP", "FN", "FP", "recall", "precision", "CSI"]
    hasil = pd.DataFrame(baris)[kolom]
    hasil.to_csv(KELUAR / "hasil_per_benih.csv", index=False)
    ring = (hasil.groupby(["lokasi", "varian", "keputusan", "hari_ke"])
            [["RMSE_angin", "RMSE_gel", "recall", "precision", "CSI"]].agg(["mean", "std"]).round(3))
    ring.to_csv(KELUAR / "ringkasan.csv")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(hasil.groupby(["lokasi", "hari_ke", "varian", "keputusan"])
          [["RMSE_angin", "recall", "precision", "CSI"]].mean().round(3).to_string())
    print(f"\nSelesai {(time.time() - mulai) / 60:.1f} menit. Keluaran: {KELUAR}")


if __name__ == "__main__":
    main()

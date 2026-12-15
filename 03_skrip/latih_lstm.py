"""Langkah 4: melatih LSTM, meramal angin dan gelombang 1-3 hari, lalu menilai peringatan.

Cara pakai (dari folder utama repositori, setelah praproses):
    python 03_skrip/latih_lstm.py

Masukan : 02_data_olahan/harian_3lokasi.csv   (hanya dibaca)
Keluaran: 04_hasil/lstm/
    metrik_regresi.csv         RMSE dan MAE LSTM dan persistensi (Tabel 7 artikel)
    metrik_peringatan.csv      TP, FN, FP, TN, recall, precision, FAR, CSI (Tabel 8 artikel)
    ramalan_uji_<lokasi>.csv   ramalan harian H+1 pada data uji 2025 (Tabel 9 artikel)
    grafik_ramalan_<lokasi>.png  ramalan H+1 dibanding nilai sebenarnya (Gambar 3 artikel)
    grafik_kurva_latih.png     rugi latih dan validasi per epoch (Gambar 2 artikel)
    riwayat_latih.csv          nilai rugi setiap epoch
    pengaturan.json            konfigurasi yang dipakai
    model_<lokasi>.keras       model terlatih

Rancangan (lihat pengaturan.py):
  - satu model per lokasi (utara, kota, kaur)
  - masukan 14 hari x 8 fitur, keluaran angin maks dan gelombang maks untuk H+1, H+2, H+3
  - fitur dan target distandarkan dengan rata-rata dan simpangan baku data latih saja
  - latih 2016-2023, validasi 2024 (untuk penghentian dini), uji 2025
  - status risiko ramalan: angin > 15 knot DAN gelombang > 1,25 m
  - pembanding: persistensi (nilai hari ini dipakai untuk ketiga horizon)
"""
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # sembunyikan log TensorFlow yang tidak perlu

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error

import pengaturan as P
from umum import baca_harian, buat_jendela, metrik_peringatan, siapkan_konsol, status_risiko

KELUAR = P.FOLDER_HASIL / "lstm"
PARAM = P.PARAM_LSTM


def buat_model(n_fitur):
    """LSTM 64 unit -> dropout 0,2 -> Dense 6 -> disusun menjadi 3 horizon x 2 variabel."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(P.JENDELA, n_fitur)),
        tf.keras.layers.LSTM(PARAM["unit_lstm"]),
        tf.keras.layers.Dropout(PARAM["dropout"]),
        tf.keras.layers.Dense(P.HORIZON * len(P.TARGET)),
        tf.keras.layers.Reshape((P.HORIZON, len(P.TARGET))),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(PARAM["laju_belajar"]), loss="mse")
    return model


def nilai_metrik(lokasi, metode, Y, Pr, status_aktual):
    """RMSE dan MAE untuk ramalan nilai, serta metrik peringatan, untuk setiap horizon."""
    regresi, peringatan = [], []
    for h in range(P.HORIZON):
        baris = dict(lokasi=lokasi, metode=metode, hari_ke=h + 1)
        for j, nama in enumerate(P.TARGET):
            baris[f"RMSE_{nama}"] = round(float(np.sqrt(mean_squared_error(Y[:, h, j], Pr[:, h, j]))), 3)
            baris[f"MAE_{nama}"] = round(float(mean_absolute_error(Y[:, h, j], Pr[:, h, j])), 3)
        regresi.append(baris)
        ramalan = status_risiko(Pr[:, h, 0], Pr[:, h, 1])
        peringatan.append(dict(lokasi=lokasi, metode=metode, hari_ke=h + 1,
                               **metrik_peringatan(status_aktual[:, h], ramalan)))
    return regresi, peringatan


def latih_satu_lokasi(data, lokasi):
    """Melatih model untuk satu lokasi dan mengembalikan metrik, tabel ramalan, dan riwayat."""
    tf.keras.utils.set_random_seed(PARAM["benih"])
    bagian = P.PEMBAGIAN
    df = data[data.lokasi == lokasi].sort_values("tanggal").reset_index(drop=True)

    # Standardisasi memakai statistik data latih saja (mencegah kebocoran informasi data uji)
    latih = df["tanggal"].dt.year.isin(bagian["latih"])
    rata, simpang = df.loc[latih, P.FITUR].mean(), df.loc[latih, P.FITUR].std()
    df_baku = df.copy()
    df_baku[P.FITUR] = (df[P.FITUR] - rata) / simpang

    # X dari data baku; target, status, dan nilai hari ini dari data asli (knot dan meter)
    Xl = buat_jendela(df_baku, P.FITUR, bagian["latih"])[0]
    Xv = buat_jendela(df_baku, P.FITUR, bagian["validasi"])[0]
    Xu = buat_jendela(df_baku, P.FITUR, bagian["uji"])[0]
    _, Yl, _, _, _ = buat_jendela(df, P.FITUR, bagian["latih"])
    _, Yv, _, _, _ = buat_jendela(df, P.FITUR, bagian["validasi"])
    _, Yu, status_aktual, hari_ini_u, tgl_u = buat_jendela(df, P.FITUR, bagian["uji"])

    t_rata, t_simpang = rata[P.TARGET].values, simpang[P.TARGET].values
    baku_y = lambda Y: (Y - t_rata) / t_simpang

    model = buat_model(len(P.FITUR))
    henti = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PARAM["sabar"], restore_best_weights=True)
    mulai = time.time()
    riwayat = model.fit(Xl, baku_y(Yl), validation_data=(Xv, baku_y(Yv)), epochs=PARAM["epoch_maks"],
                        batch_size=PARAM["batch"], callbacks=[henti], verbose=0)
    n_epoch = len(riwayat.history["loss"])
    print(f"  {lokasi:6s}: latih {len(Xl)} jendela, validasi {len(Xv)}, uji {len(Xu)} | "
          f"{n_epoch} epoch, {time.time() - mulai:.0f} detik", flush=True)
    model.save(KELUAR / f"model_{lokasi}.keras")

    P_lstm = model.predict(Xu, verbose=0) * t_simpang + t_rata               # kembali ke knot dan meter
    P_pers = np.repeat(hari_ini_u[:, None, :], P.HORIZON, axis=1)            # persistensi: besok = hari ini

    regresi, peringatan = [], []
    for metode, Pr in [("LSTM", P_lstm), ("Persistence", P_pers)]:
        r, p = nilai_metrik(lokasi, metode, Yu, Pr, status_aktual)
        regresi += r
        peringatan += p

    ramalan = pd.DataFrame({
        "tanggal": tgl_u[:, 0],
        "angin_aktual": Yu[:, 0, 0].round(2), "angin_lstm": P_lstm[:, 0, 0].round(2),
        "angin_persistence": P_pers[:, 0, 0].round(2),
        "gelombang_aktual": Yu[:, 0, 1].round(3), "gelombang_lstm": P_lstm[:, 0, 1].round(3),
        "gelombang_persistence": P_pers[:, 0, 1].round(3),
        "status_aktual": status_aktual[:, 0],
        "status_lstm": status_risiko(P_lstm[:, 0, 0], P_lstm[:, 0, 1]),
        "status_persistence": status_risiko(P_pers[:, 0, 0], P_pers[:, 0, 1]),
    })
    sejarah = pd.DataFrame(riwayat.history).assign(lokasi=lokasi, epoch=range(1, n_epoch + 1))
    return regresi, peringatan, ramalan, sejarah


def grafik_ramalan(tabel, lokasi):
    """Grafik ramalan H+1 dibanding nilai sebenarnya, dengan garis batas BMKG."""
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for a, kol, satuan, batas in [(ax[0], "angin", "knot", P.BATAS_ANGIN),
                                  (ax[1], "gelombang", "m", P.BATAS_GELOMBANG)]:
        a.plot(tabel.tanggal, tabel[f"{kol}_aktual"], color="#333333", lw=1.2, label="Aktual (ERA5)")
        a.plot(tabel.tanggal, tabel[f"{kol}_lstm"], color="#1f77b4", lw=1.0, label="Ramalan LSTM (H+1)")
        a.axhline(batas, color="#d62728", ls="--", lw=0.9, label=f"Batas BMKG {batas:g} {satuan}")
        a.set_ylabel(f"{kol.capitalize()} maks. ({satuan})")
        a.grid(alpha=0.3)
    ax[0].legend(loc="upper left", fontsize=8, ncol=3)
    ax[0].set_title(f"{P.NAMA_LOKASI[lokasi]} - data uji {P.PEMBAGIAN['uji'][0]}")
    fig.tight_layout()
    fig.savefig(KELUAR / f"grafik_ramalan_{lokasi}.png", dpi=200)
    plt.close(fig)


def grafik_kurva_latih(riwayat):
    """Gambar 2 artikel: rugi data latih dan validasi; garis putus-putus = epoch terbaik."""
    fig, ax = plt.subplots(1, len(P.LOKASI), figsize=(11, 3.4), sharey=True)
    for a, lokasi in zip(ax, P.LOKASI):
        d = riwayat[riwayat.lokasi == lokasi]
        terbaik = d.loc[d.val_loss.idxmin()]
        a.plot(d.epoch, d.loss, color="#1f77b4", lw=1.6, label="Rugi data latih")
        a.plot(d.epoch, d.val_loss, color="#d62728", lw=1.6, label="Rugi data validasi")
        a.axvline(terbaik.epoch, color="#555", ls="--", lw=1, label="Epoch terbaik (bobot dipakai)")
        a.set_title(P.NAMA_LOKASI[lokasi].split(" (")[0], fontsize=10)
        a.set_xlabel("Epoch")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Rugi MSE (skala baku)")
    h, lb = ax[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(KELUAR / "grafik_kurva_latih.png", dpi=220)
    plt.close(fig)


def main():
    siapkan_konsol()
    data = baca_harian()
    tersedia = set(data["tanggal"].dt.year)
    kurang = [t for daftar in P.PEMBAGIAN.values() for t in daftar if t not in tersedia]
    if kurang:
        raise SystemExit(f"Tahun berikut belum ada di harian_3lokasi.csv: {kurang}. "
                         "Lengkapi unduhan, lalu jalankan praproses lagi.")

    KELUAR.mkdir(parents=True, exist_ok=True)
    print(f"Pelatihan LSTM (TensorFlow {tf.__version__})")
    print("  latih   :", P.PEMBAGIAN["latih"][0], "-", P.PEMBAGIAN["latih"][-1])
    print("  validasi:", P.PEMBAGIAN["validasi"], "  uji:", P.PEMBAGIAN["uji"])
    print("  keluaran:", KELUAR.relative_to(P.AKAR), "\n", flush=True)

    semua_regresi, semua_peringatan, semua_riwayat = [], [], []
    mulai = time.time()
    for lokasi in P.LOKASI:
        r, p, ramalan, sejarah = latih_satu_lokasi(data, lokasi)
        semua_regresi += r
        semua_peringatan += p
        semua_riwayat.append(sejarah)
        ramalan.to_csv(KELUAR / f"ramalan_uji_{lokasi}.csv", index=False, date_format="%Y-%m-%d")
        grafik_ramalan(ramalan, lokasi)

    regresi, peringatan = pd.DataFrame(semua_regresi), pd.DataFrame(semua_peringatan)
    riwayat = pd.concat(semua_riwayat)
    regresi.to_csv(KELUAR / "metrik_regresi.csv", index=False)
    peringatan.to_csv(KELUAR / "metrik_peringatan.csv", index=False)
    riwayat.to_csv(KELUAR / "riwayat_latih.csv", index=False)
    grafik_kurva_latih(riwayat)
    with open(KELUAR / "pengaturan.json", "w", encoding="utf-8") as f:
        json.dump(dict(pembagian=P.PEMBAGIAN, fitur=P.FITUR, target=P.TARGET, jendela=P.JENDELA, horizon=P.HORIZON,
                       batas_angin_knot=P.BATAS_ANGIN, batas_gelombang_m=P.BATAS_GELOMBANG,
                       tensorflow=tf.__version__, **PARAM), f, indent=2)

    pd.set_option("display.width", 160)
    print(f"\nSelesai dalam {(time.time() - mulai) / 60:.1f} menit.\n")
    print("Ketepatan nilai (RMSE, data uji):")
    print(regresi.pivot_table(index=["lokasi", "hari_ke"], columns="metode",
                              values=["RMSE_angin_maks", "RMSE_gelombang_maks"]).round(3).to_string())
    print("\nKetepatan peringatan (data uji):")
    print(peringatan[["lokasi", "metode", "hari_ke", "TP", "FN", "FP", "recall", "precision",
                      "false_alarm_ratio"]].to_string(index=False))


if __name__ == "__main__":
    main()

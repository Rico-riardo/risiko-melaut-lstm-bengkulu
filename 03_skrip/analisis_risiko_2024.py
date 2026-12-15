"""Langkah 3: karakteristik risiko melaut tahun 2024 di lima titik (Tabel 6 dan Gambar 1 artikel).

Cara pakai (dari folder utama repositori):
    python 03_skrip/analisis_risiko_2024.py

Masukan : 01_data_mentah/ (file ERA5 tahun 2024, ditambah akhir 2023 untuk 7 jam pertama WIB)
          02_data_olahan/harian_3lokasi.csv (untuk Gambar 1)
Keluaran: 04_hasil/risiko_2024/hari_berisiko_5_titik.csv     Tabel 6: tiga aturan di lima titik
          04_hasil/risiko_2024/kategori_kapal_5_titik.csv    hari berisiko per jenis kapal (Tabel 2)
          04_hasil/risiko_2024/gambar1_risiko_kota_bengkulu_2024.png

Tiga aturan yang dibandingkan (hari WIB, berisiko jika minimal satu jam memenuhi aturan):
  kriteria gabungan    : angin > 15 knot DAN gelombang > 1,25 m   (BMKG, perahu nelayan)
  angin saja           : angin > 15 knot
  salah satu ambang    : angin > 15 knot ATAU gelombang > 1,25 m
"""
import sys

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

import pengaturan as P
from umum import file_era5, siapkan_konsol

KELUAR = P.FOLDER_HASIL / "risiko_2024"


def baca_perjam_titik(tahun):
    """Data per jam (WIB) di lima titik untuk satu tahun.

    File tahun sebelumnya ikut dibaca karena tanggal 1 Januari pukul 00.00-06.59 WIB
    masih tercatat sebagai 31 Desember tahun sebelumnya dalam UTC.
    """
    daftar_tahun = [t for t in (tahun - 1, tahun) if all(file_era5(t, p, "angin").exists() for p in P.PARUH_TAHUN)]
    if tahun not in daftar_tahun:
        sys.exit(f"File ERA5 tahun {tahun} belum lengkap. Jalankan dulu: python 03_skrip/unduh_era5.py --tahun {tahun}")
    buka = lambda jenis: xr.concat([xr.open_dataset(file_era5(t, p, jenis))
                                    for t in daftar_tahun for p in P.PARUH_TAHUN], dim="valid_time")
    angin, gelombang = buka("angin"), buka("gelombang")
    waktu_wib = pd.to_datetime(angin.valid_time.values) + pd.Timedelta(hours=P.ZONA_WAKTU_JAM)
    tabel = {}
    for nama, (lat, lon) in P.TITIK_ANALISIS.items():
        u = angin.u10.sel(latitude=lat, longitude=lon).values
        v = angin.v10.sel(latitude=lat, longitude=lon).values
        df = pd.DataFrame({"angin_knot": np.hypot(u, v) * P.MS_KE_KNOT,
                           "gelombang_m": gelombang.swh.sel(latitude=lat, longitude=lon).values},
                          index=waktu_wib)
        tabel[nama] = df[df.index.year == tahun]
    angin.close()
    gelombang.close()
    return tabel


def hitung_hari(df, syarat):
    """Jumlah hari (WIB) yang memiliki minimal satu jam memenuhi syarat."""
    return int(syarat.groupby(df.index.normalize()).any().sum())


def tabel_aturan(perjam):
    """Tabel 6 artikel: jumlah hari berisiko menurut tiga aturan di lima titik."""
    baris = []
    for nama, df in perjam.items():
        lat, lon = P.TITIK_ANALISIS[nama]
        angin_lebih = df.angin_knot > P.BATAS_ANGIN
        gel_lebih = df.gelombang_m > P.BATAS_GELOMBANG
        baris.append(dict(titik=nama, lintang=lat, bujur=lon,
                          jumlah_hari=df.index.normalize().nunique(),
                          gelombang_rata_m=round(df.gelombang_m.mean(), 2),
                          kriteria_gabungan=hitung_hari(df, angin_lebih & gel_lebih),
                          angin_saja=hitung_hari(df, angin_lebih),
                          salah_satu_ambang=hitung_hari(df, angin_lebih | gel_lebih)))
    return pd.DataFrame(baris)


def tabel_kapal(perjam):
    """Jumlah hari berisiko untuk setiap jenis kapal pada kriteria BMKG (Tabel 2 artikel)."""
    baris = []
    for nama, df in perjam.items():
        for kapal, (batas_a, batas_g) in P.KATEGORI_KAPAL.items():
            baris.append(dict(titik=nama, jenis_kapal=kapal, batas_angin_knot=batas_a, batas_gelombang_m=batas_g,
                              hari_berisiko=hitung_hari(df, (df.angin_knot > batas_a) & (df.gelombang_m > batas_g))))
    return pd.DataFrame(baris)


def gambar_kota(tahun):
    """Gambar 1 artikel: angin dan gelombang maksimum harian di perairan Kota Bengkulu."""
    if not P.FILE_HARIAN.exists():
        print("  Gambar 1 dilewati: harian_3lokasi.csv belum ada (jalankan praproses dulu).")
        return
    hari = pd.read_csv(P.FILE_HARIAN, parse_dates=["tanggal"])
    hari = hari[(hari.lokasi == "kota") & (hari.tahun == tahun)].set_index("tanggal")
    n_hari, n_risiko = len(hari), int(hari.status_dan.sum())

    BIRU, MERAH, TINTA, REDUP, KISI = "#2a78d6", "#d03b3b", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": REDUP, "axes.labelcolor": TINTA,
                         "xtick.color": REDUP, "ytick.color": REDUP})
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, facecolor="#fcfcfb")
    panel = [("gelombang_maks", P.BATAS_GELOMBANG, "Gelombang maks. harian (m)", "batas BMKG 1,25 m"),
             ("angin_maks", P.BATAS_ANGIN, "Angin maks. harian (knot)", "batas BMKG 15 knot")]
    for ax, (kol, batas, label_y, label_batas) in zip(axes, panel):
        ax.set_facecolor("#fcfcfb")
        for d in hari.index[hari.status_dan == 1]:
            ax.axvspan(d, d + pd.Timedelta(days=1), color=MERAH, alpha=0.18, lw=0)
        ax.plot(hari.index, hari[kol], color=BIRU, lw=1.6)
        ax.axhline(batas, color=TINTA, lw=1, ls=(0, (4, 3)))
        ax.set_title(f"garis putus-putus = {label_batas}", loc="right", fontsize=9, color=TINTA)
        ax.set_ylabel(label_y)
        ax.grid(axis="y", color=KISI, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.suptitle(f"Hari berisiko melaut: {n_risiko} dari {n_hari} hari ({100 * n_risiko / n_hari:.0f}%)",
                 x=0.07, ha="left", fontsize=14, fontweight="bold", color=TINTA)
    fig.text(0.07, 0.885, f"Perairan Kota Bengkulu (4,0° LS; 102,0° BT), ERA5 per jam, tahun {tahun} (hari menurut WIB).\n"
             "Arsiran merah = ada jam dengan angin > 15 knot DAN gelombang > 1,25 m.", fontsize=9.5, color=REDUP)
    fig.text(0.07, 0.015, "Sumber: Copernicus Climate Data Store, ERA5 hourly data on single levels. "
             "Kriteria: BMKG untuk perahu nelayan.", fontsize=8, color=REDUP)
    fig.tight_layout(rect=(0.02, 0.03, 1, 0.89))
    fig.savefig(KELUAR / f"gambar1_risiko_kota_bengkulu_{tahun}.png", dpi=170)
    plt.close(fig)


def main():
    siapkan_konsol()
    tahun = P.TAHUN_ANALISIS
    print(f"Analisis risiko melaut tahun {tahun} di lima titik perairan Bengkulu")
    KELUAR.mkdir(parents=True, exist_ok=True)
    perjam = baca_perjam_titik(tahun)

    aturan = tabel_aturan(perjam)
    kapal = tabel_kapal(perjam)
    aturan.to_csv(KELUAR / "hari_berisiko_5_titik.csv", index=False)
    kapal.to_csv(KELUAR / "kategori_kapal_5_titik.csv", index=False)
    gambar_kota(tahun)

    pd.set_option("display.width", 160)
    print("\nTabel 6 - jumlah hari berisiko menurut aturan:")
    print(aturan.drop(columns=["lintang", "bujur"]).to_string(index=False))
    print("\nHari berisiko per jenis kapal:")
    print(kapal.pivot(index="titik", columns="jenis_kapal", values="hari_berisiko")
          .reindex(index=list(P.TITIK_ANALISIS), columns=list(P.KATEGORI_KAPAL)).to_string())
    print(f"\nKeluaran tersimpan di {KELUAR.relative_to(P.AKAR)}")


if __name__ == "__main__":
    main()

"""Langkah 2: mengubah file ERA5 menjadi data per jam dan data harian di tiga titik.

Cara pakai (dari folder utama repositori):
    python 03_skrip/praproses_3lokasi.py

Masukan : 01_data_mentah/ERA5_<tahun>/era5_{angin,gelombang}_<tahun>_{jan-jun,jul-des}.nc
Keluaran: 02_data_olahan/perjam_3lokasi.csv    data per jam (UTC dan WIB) dan label risiko per jam
          02_data_olahan/harian_3lokasi.csv    data harian (WIB): fitur LSTM dan status risiko harian
          04_hasil/ringkasan_praproses.csv     jumlah hari berisiko per tahun dan lokasi

Urutan pengolahan:
  1. ambil nilai u10, v10, dan swh di titik grid terdekat untuk setiap lokasi
  2. hitung kecepatan angin = akar(u10^2 + v10^2), ubah m/s ke knot
  3. beri label setiap jam: berisiko jika angin > 15 knot DAN gelombang > 1,25 m
  4. geser waktu UTC ke WIB (+7 jam), lalu ringkas per hari (hanya hari yang lengkap 24 jam)
  5. hari berstatus berisiko jika minimal satu jam berlabel berisiko
  6. periksa mutu: jam hilang, jam dobel, nilai kosong

Tahun yang filenya belum lengkap dilewati, jadi skrip bisa dijalankan sebelum unduhan selesai.
"""
import sys

import numpy as np
import pandas as pd
import xarray as xr

import pengaturan as P
from umum import file_era5, siapkan_konsol, tahun_lengkap


def bagian_data(tahun):
    """Nama bagian data (latih, validasi, uji) untuk sebuah tahun."""
    for nama, daftar in P.PEMBAGIAN.items():
        if tahun in daftar:
            return nama
    return "lain"


def ambil_titik(ds, var, lat, lon):
    """Nilai satu variabel di satu titik grid; berhenti jika titik itu tidak ada di grid."""
    titik = ds[var].sel(latitude=lat, longitude=lon, method="nearest")
    if abs(float(titik.latitude) - lat) > 1e-6 or abs(float(titik.longitude) - lon) > 1e-6:
        sys.exit(f"Titik {lat}, {lon} tidak ada di grid {var}. Periksa LOKASI di pengaturan.py.")
    return titik.values


def baca_tahun(tahun):
    """Membaca dua paruh satu tahun lalu mengambil nilai per jam di setiap lokasi."""
    buka = lambda jenis: xr.concat([xr.open_dataset(file_era5(tahun, p, jenis)) for p in P.PARUH_TAHUN],
                                   dim="valid_time")
    angin, gelombang = buka("angin"), buka("gelombang")
    waktu = pd.to_datetime(angin.valid_time.values)
    if not np.array_equal(angin.valid_time.values, gelombang.valid_time.values):
        sys.exit(f"{tahun}: waktu file angin dan gelombang tidak sama.")

    tabel = []
    for nama, (lat, lon) in P.LOKASI.items():
        u = ambil_titik(angin, "u10", lat, lon)
        v = ambil_titik(angin, "v10", lat, lon)
        kec = np.hypot(u, v) * P.MS_KE_KNOT                     # nilai penuh, belum dibulatkan
        gel = ambil_titik(gelombang, "swh", lat, lon)
        tabel.append(pd.DataFrame({
            "waktu_utc": waktu,
            "lokasi": nama,
            "u10_ms": u.round(3),
            "v10_ms": v.round(3),
            "angin_knot": kec.round(2),
            "gelombang_m": gel.round(3),
            # status dihitung dari nilai penuh supaya pembulatan tidak menggeser batas 15 knot / 1,25 m
            "berisiko_dan": ((kec > P.BATAS_ANGIN) & (gel > P.BATAS_GELOMBANG)).astype(int),
            "berisiko_atau": ((kec > P.BATAS_ANGIN) | (gel > P.BATAS_GELOMBANG)).astype(int),
        }))
    angin.close()
    gelombang.close()
    return pd.concat(tabel, ignore_index=True)


def periksa_mutu(perjam):
    """Mencari jam dobel, celah waktu, dan nilai kosong; mengembalikan daftar masalah."""
    masalah = []
    for nama, g in perjam.groupby("lokasi"):
        selisih = g["waktu_utc"].diff().dropna().dt.total_seconds().div(3600)
        if g["waktu_utc"].duplicated().any():
            masalah.append(f"{nama}: ada jam dobel")
        celah = selisih[selisih > 1]
        if len(celah):
            masalah.append(f"{nama}: {len(celah)} celah waktu (tahun yang belum diunduh ikut terhitung)")
        if g[["angin_knot", "gelombang_m"]].isna().any().any():
            masalah.append(f"{nama}: ada nilai kosong")
    return masalah


def ringkas_harian(perjam):
    """Ringkasan per hari WIB; hari di tepi data yang kurang dari 24 jam dibuang."""
    perjam["tanggal"] = perjam["waktu_wib"].dt.normalize()
    harian = (perjam.groupby(["lokasi", "tanggal"])
              .agg(jumlah_jam=("angin_knot", "size"),
                   angin_maks=("angin_knot", "max"),
                   angin_rata=("angin_knot", "mean"),
                   u10_rata=("u10_ms", "mean"),
                   v10_rata=("v10_ms", "mean"),
                   gelombang_maks=("gelombang_m", "max"),
                   gelombang_rata=("gelombang_m", "mean"),
                   jam_berisiko=("berisiko_dan", "sum"),
                   jam_berisiko_atau=("berisiko_atau", "sum"))
              .reset_index())
    tidak_lengkap = int((harian.jumlah_jam < 24).sum())
    harian = harian[harian.jumlah_jam == 24].drop(columns="jumlah_jam")
    harian["status_dan"] = (harian.jam_berisiko > 0).astype(int)         # kriteria gabungan BMKG
    harian["status_atau"] = (harian.jam_berisiko_atau > 0).astype(int)   # pembanding: salah satu ambang
    harian["tahun"] = harian.tanggal.dt.year
    harian["bagian"] = harian.tahun.map(bagian_data)
    for kol in ["angin_maks", "angin_rata", "gelombang_maks", "gelombang_rata"]:
        harian[kol] = harian[kol].round(2)
    for kol in ["u10_rata", "v10_rata"]:
        harian[kol] = harian[kol].round(3)
    return harian, tidak_lengkap


def main():
    siapkan_konsol()
    print("Praproses ERA5 tiga titik perairan Bengkulu")
    daftar = tahun_lengkap()
    if not daftar:
        sys.exit("Belum ada tahun yang lengkap di 01_data_mentah. Jalankan dulu: python 03_skrip/unduh_era5.py")
    print("  tahun diproses:", ", ".join(map(str, daftar)))

    perjam = pd.concat([baca_tahun(t) for t in daftar], ignore_index=True)
    perjam = perjam.sort_values(["lokasi", "waktu_utc"]).reset_index(drop=True)
    masalah = periksa_mutu(perjam)
    perjam["waktu_wib"] = perjam["waktu_utc"] + pd.Timedelta(hours=P.ZONA_WAKTU_JAM)
    harian, tidak_lengkap = ringkas_harian(perjam)

    P.FOLDER_OLAHAN.mkdir(parents=True, exist_ok=True)
    P.FOLDER_HASIL.mkdir(parents=True, exist_ok=True)
    perjam.drop(columns="tanggal").to_csv(P.FILE_PERJAM, index=False)
    harian.to_csv(P.FILE_HARIAN, index=False, date_format="%Y-%m-%d")
    ringkas = (harian.groupby(["tahun", "lokasi"])
               .agg(hari=("status_dan", "size"), hari_berisiko=("status_dan", "sum"),
                    hari_berisiko_atau=("status_atau", "sum"),
                    angin_maks=("angin_maks", "max"), gelombang_maks=("gelombang_maks", "max"))
               .reset_index())
    ringkas.to_csv(P.FOLDER_HASIL / "ringkasan_praproses.csv", index=False)

    print(f"\n  data per jam : {len(perjam):,} baris  -> {P.FILE_PERJAM.relative_to(P.AKAR)}")
    print(f"  data harian  : {len(harian):,} baris  -> {P.FILE_HARIAN.relative_to(P.AKAR)}")
    print(f"  hari tepi yang dibuang (kurang dari 24 jam WIB): {tidak_lengkap}")
    print("\n  Hari berisiko (kriteria gabungan BMKG) per tahun:")
    print(ringkas.pivot(index="tahun", columns="lokasi", values="hari_berisiko")[list(P.LOKASI)].to_string())
    print("\n  Pemeriksaan mutu:", "tidak ada masalah" if not masalah else "")
    for m in masalah:
        print("   -", m)


if __name__ == "__main__":
    main()

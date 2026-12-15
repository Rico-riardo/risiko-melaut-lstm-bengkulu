"""Semua pengaturan penelitian di satu tempat.

Penelitian: Evaluasi Peringatan Dini Risiko Melaut Berbasis Ramalan LSTM
Data Klimatologi dan Kriteria Gabungan BMKG (Rico Riardo, Universitas
Muhammadiyah Bengkulu).

Semua skrip lain mengambil nilai dari file ini. Kalau ingin mengubah tahun,
titik lokasi, ambang BMKG, atau pengaturan LSTM, cukup ubah di sini.

Folder ditentukan otomatis dari letak file ini, sehingga repositori boleh
disimpan di mana saja (C:\\, D:\\, /home/..., /Users/...) tanpa mengubah kode.
"""
from pathlib import Path

# ------------------------------------------------------------------ folder
AKAR = Path(__file__).resolve().parent.parent          # folder utama repositori
FOLDER_MENTAH = AKAR / "01_data_mentah"                 # file NetCDF hasil unduhan ERA5
FOLDER_OLAHAN = AKAR / "02_data_olahan"                 # data per jam dan harian (CSV)
FOLDER_HASIL = AKAR / "04_hasil"                        # tabel, grafik, dan model
FILE_PERJAM = FOLDER_OLAHAN / "perjam_3lokasi.csv"
FILE_HARIAN = FOLDER_OLAHAN / "harian_3lokasi.csv"

# ------------------------------------------------------------------ data ERA5
DATASET_ERA5 = "reanalysis-era5-single-levels"
VARIABEL_ERA5 = [
    "10m_u_component_of_wind",                              # u10: angin arah barat-timur (m/s)
    "10m_v_component_of_wind",                              # v10: angin arah selatan-utara (m/s)
    "significant_height_of_combined_wind_waves_and_swell",  # swh: tinggi gelombang signifikan (m)
]
TAHUN = list(range(2016, 2026))                         # 2016 sampai 2025
PARUH_TAHUN = {"jan-jun": range(1, 7), "jul-des": range(7, 13)}
WILAYAH = [-2.0, 100.5, -5.5, 103.5]                    # batas utara, barat, selatan, timur (derajat)

# ------------------------------------------------------------------ lokasi
# Tiga titik pemodelan LSTM (titik grid ERA5 di laut lepas pantai)
LOKASI = {
    "utara": (-2.5, 100.5),    # perairan utara (lepas Mukomuko)
    "kota": (-4.0, 102.0),     # perairan Kota Bengkulu
    "kaur": (-5.0, 103.0),     # perairan Kaur
}
NAMA_LOKASI = {
    "utara": "Perairan utara (2,5 LS; 100,5 BT)",
    "kota": "Perairan Kota Bengkulu (4,0 LS; 102,0 BT)",
    "kaur": "Perairan Kaur (5,0 LS; 103,0 BT)",
}
# Lima titik untuk analisis karakteristik risiko tahun 2024 (Tabel 6 artikel)
TITIK_ANALISIS = {
    "Utara": (-2.5, 100.5),
    "Bengkulu Utara": (-3.0, 101.0),
    "Kota Bengkulu": (-4.0, 102.0),
    "Seluma": (-4.5, 102.5),
    "Kaur": (-5.0, 103.0),
}
TAHUN_ANALISIS = 2024

# ------------------------------------------------------------------ satuan dan waktu
MS_KE_KNOT = 1.943844      # 1 m/s = 1,943844 knot
ZONA_WAKTU_JAM = 7         # ERA5 memakai UTC; hari dihitung dalam WIB (UTC+7)

# ------------------------------------------------------------------ kriteria BMKG
# Berisiko bila angin > ambang DAN gelombang > ambang (dikonfirmasi BMKG
# Stasiun Meteorologi Fatmawati Soekarno, 14 Desember 2026, untuk perahu nelayan).
BATAS_ANGIN = 15.0         # knot, perahu nelayan
BATAS_GELOMBANG = 1.25     # meter, perahu nelayan
KATEGORI_KAPAL = {         # (angin knot, gelombang m)
    "Perahu nelayan": (15.0, 1.25),
    "Kapal tongkang": (16.0, 1.5),
    "Kapal ferry": (21.0, 2.5),
    "Kapal ukuran besar": (27.0, 4.0),
}

# ------------------------------------------------------------------ pembagian data
PEMBAGIAN = {"latih": list(range(2016, 2024)), "validasi": [2024], "uji": [2025]}

# ------------------------------------------------------------------ model LSTM
FITUR = ["angin_maks", "angin_rata", "u10_rata", "v10_rata",
         "gelombang_maks", "gelombang_rata", "musim_sin", "musim_cos"]
TARGET = ["angin_maks", "gelombang_maks"]
JENDELA = 14               # hari masukan
HORIZON = 3                # hari yang diramal (H+1, H+2, H+3)
PARAM_LSTM = dict(unit_lstm=64, dropout=0.2, laju_belajar=1e-3, batch=32,
                  epoch_maks=200, sabar=20, benih=42)

# ------------------------------------------------------------------ uji perbaikan
BENIH_UJI_PERBAIKAN = [42, 7, 2026]
N_KOMPONEN_PCA = {"ws_maks": 8, "swh_maks": 8, "u_rata": 4, "v_rata": 4}

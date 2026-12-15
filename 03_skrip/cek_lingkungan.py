"""Langkah 0: memeriksa apakah laptop sudah siap menjalankan semua skrip.

Cara pakai (dari folder utama repositori):
    python 03_skrip/cek_lingkungan.py

Yang diperiksa:
  1. versi Python (disarankan 3.10 sampai 3.13)
  2. pustaka di requirements.txt sudah terpasang
  3. file kunci API Copernicus (.cdsapirc) ada; ISINYA TIDAK DIBACA
  4. file ERA5 mentah, data olahan, dan hasil yang sudah ada

Skrip ini tidak mengubah apa pun. Setiap baris diberi tanda [OK], [!!] (harus
diperbaiki), atau [--] (belum ada, tetapi belum tentu diperlukan).
"""
import importlib
import os
import platform
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")     # sembunyikan log TensorFlow saat diperiksa

import pengaturan as P
from umum import file_era5, siapkan_konsol

PUSTAKA = {                      # nama impor: nama paket di pip
    "numpy": "numpy", "pandas": "pandas", "xarray": "xarray", "netCDF4": "netCDF4",
    "sklearn": "scikit-learn", "matplotlib": "matplotlib", "tensorflow": "tensorflow", "cdsapi": "cdsapi",
}


def tanda(ok, wajib=True):
    return "[OK]" if ok else ("[!!]" if wajib else "[--]")


def main():
    siapkan_konsol()
    perlu_perbaikan = 0
    print(f"Folder repositori : {P.AKAR}")
    print(f"Sistem operasi    : {platform.system()} {platform.release()}\n")

    versi = sys.version_info
    ok = (3, 10) <= versi[:2] <= (3, 13)
    print(f"{tanda(ok, False)} Python {versi.major}.{versi.minor}.{versi.micro}"
          + ("" if ok else "  (disarankan 3.10-3.13; hasil artikel memakai 3.11)"))

    print("\nPustaka:")
    for modul, paket in PUSTAKA.items():
        try:
            m = importlib.import_module(modul)
            print(f"  [OK] {paket:13s} {getattr(m, '__version__', '')}")
        except ImportError:
            wajib = paket != "cdsapi"          # cdsapi hanya perlu untuk mengunduh ulang ERA5
            perlu_perbaikan += wajib
            print(f"  {tanda(False, wajib)} {paket:13s} belum terpasang -> pip install -r requirements.txt")

    print("\nKunci API Copernicus (hanya untuk mengunduh ulang data ERA5):")
    rc = Path(os.environ.get("CDSAPI_RC", Path.home() / ".cdsapirc"))
    ada_rc = rc.exists() or bool(os.environ.get("CDSAPI_KEY"))
    print(f"  {tanda(ada_rc, False)} {rc}" + ("" if ada_rc else "  belum ada (lihat README bagian 'Akun Copernicus')"))

    print("\nData:")
    jumlah = sum(file_era5(t, p, j).exists() for t in P.TAHUN for p in P.PARUH_TAHUN for j in ("angin", "gelombang"))
    total = len(P.TAHUN) * len(P.PARUH_TAHUN) * 2
    print(f"  {tanda(jumlah == total, False)} file ERA5 mentah     : {jumlah} dari {total}"
          + ("" if jumlah == total else "  -> python 03_skrip/unduh_era5.py"))
    for f in (P.FILE_PERJAM, P.FILE_HARIAN):
        print(f"  {tanda(f.exists(), False)} {f.relative_to(P.AKAR)}")
    for f in (P.FOLDER_HASIL / "lstm" / "metrik_regresi.csv", P.FOLDER_HASIL / "uji_perbaikan" / "ringkasan.csv"):
        print(f"  {tanda(f.exists(), False)} {f.relative_to(P.AKAR)}")

    print()
    if perlu_perbaikan:
        print(f"Ada {perlu_perbaikan} hal yang harus diperbaiki (tanda [!!]) sebelum menjalankan skrip.")
        sys.exit(1)
    print("Lingkungan siap. Langkah berikutnya: python 03_skrip/jalankan_semua.py")


if __name__ == "__main__":
    main()

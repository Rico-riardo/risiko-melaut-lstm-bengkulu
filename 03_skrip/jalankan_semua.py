"""Menjalankan seluruh langkah penelitian secara berurutan dengan satu perintah.

Cara pakai (dari folder utama repositori):
    python 03_skrip/jalankan_semua.py                    # semua langkah, mulai dari unduh ERA5
    python 03_skrip/jalankan_semua.py --tanpa-unduh      # pakai data olahan yang sudah ada di repositori
    python 03_skrip/jalankan_semua.py --mulai-dari 4     # mulai dari langkah tertentu
    python 03_skrip/jalankan_semua.py --hanya 4          # satu langkah saja

Langkah:
  0  cek_lingkungan.py          memeriksa Python, pustaka, kunci API, dan data
  1  unduh_era5.py              mengunduh ERA5 dari Copernicus (butuh akun dan .cdsapirc)
  2  praproses_3lokasi.py       membuat data per jam dan harian
  3  analisis_risiko_2024.py    Tabel 6 dan Gambar 1 artikel
  4  latih_lstm.py              LSTM vs persistensi (Tabel 7-9, Gambar 2-3)
  5  uji_perbaikan_lstm.py      uji perbaikan (Tabel 10), sekitar 5-30 menit

Dengan --tanpa-unduh, langkah 1, 2, 3, dan 5 dilewati karena butuh file ERA5
mentah; langkah 4 tetap berjalan memakai 02_data_olahan/harian_3lokasi.csv
yang sudah disertakan di repositori.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
LANGKAH = [
    (0, "cek_lingkungan.py", "Memeriksa lingkungan", False),
    (1, "unduh_era5.py", "Mengunduh ERA5 dari Copernicus", True),
    (2, "praproses_3lokasi.py", "Praproses data per jam dan harian", True),
    (3, "analisis_risiko_2024.py", "Analisis risiko 2024 di lima titik", True),
    (4, "latih_lstm.py", "Pelatihan LSTM dan evaluasi", False),
    (5, "uji_perbaikan_lstm.py", "Uji perbaikan LSTM", True),
]


def main():
    parser = argparse.ArgumentParser(description="Jalankan semua langkah penelitian berurutan.")
    parser.add_argument("--tanpa-unduh", action="store_true",
                        help="lewati langkah yang butuh file ERA5 mentah (1, 2, 3, 5)")
    parser.add_argument("--mulai-dari", type=int, default=0, help="nomor langkah awal (0-5)")
    parser.add_argument("--hanya", type=int, help="jalankan satu langkah saja (0-5)")
    args = parser.parse_args()

    mulai_total = time.time()
    for nomor, skrip, judul, butuh_mentah in LANGKAH:
        if args.hanya is not None and nomor != args.hanya:
            continue
        if nomor < args.mulai_dari or (args.tanpa_unduh and butuh_mentah):
            print(f"\n=== Langkah {nomor}: {judul} (dilewati)")
            continue
        print(f"\n=== Langkah {nomor}: {judul}  [{skrip}]", flush=True)
        mulai = time.time()
        hasil = subprocess.run([sys.executable, str(FOLDER / skrip)], cwd=FOLDER.parent)
        if hasil.returncode != 0:
            sys.exit(f"\nLangkah {nomor} berhenti dengan galat. Perbaiki pesan di atas, lalu lanjutkan dengan:\n"
                     f"    python 03_skrip/jalankan_semua.py --mulai-dari {nomor}")
        print(f"--- Langkah {nomor} selesai ({(time.time() - mulai) / 60:.1f} menit)")
    print(f"\nSemua langkah selesai dalam {(time.time() - mulai_total) / 60:.1f} menit. Hasil ada di folder 04_hasil.")


if __name__ == "__main__":
    main()

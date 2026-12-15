"""Langkah 1: mengunduh data ERA5 (angin u10, v10 dan gelombang swh) perairan Bengkulu.

Cara pakai (dari folder utama repositori):
    python 03_skrip/unduh_era5.py                 # semua tahun 2016-2025
    python 03_skrip/unduh_era5.py --tahun 2024    # satu tahun saja
    python 03_skrip/unduh_era5.py --tahun 2024 2025

Syarat (dilakukan sekali, lihat README bagian "Akun Copernicus"):
    1. Akun Copernicus Climate Data Store (https://cds.climate.copernicus.eu).
    2. Lisensi dataset "ERA5 hourly data on single levels" sudah disetujui.
    3. File .cdsapirc di folder pengguna berisi:
           url: https://cds.climate.copernicus.eu/api
           key: <Personal Access Token dari halaman profil Copernicus>
       File ini RAHASIA: jangan dibagikan dan jangan diunggah ke GitHub.

Hasil: 01_data_mentah/ERA5_<tahun>/era5_{angin,gelombang}_<tahun>_{jan-jun,jul-des}.nc
       (40 file, sekitar 104 MB untuk 2016-2025)

Setiap tahun dipecah menjadi dua permintaan (Januari-Juni dan Juli-Desember) agar
ukurannya di bawah batas CDS. File yang sudah ada dilewati, jadi skrip aman
dijalankan ulang kalau koneksi terputus atau dihentikan dengan Ctrl+C.
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import pengaturan as P
from umum import file_era5, siapkan_konsol

UKURAN_MINIMUM = 100_000      # byte; file lebih kecil dari ini dianggap rusak


def lokasi_cdsapirc():
    """Letak file kunci API Copernicus (boleh diganti lewat variabel lingkungan CDSAPI_RC)."""
    return Path(os.environ.get("CDSAPI_RC", Path.home() / ".cdsapirc"))


def periksa_syarat():
    """Memastikan pustaka cdsapi terpasang dan kunci API tersedia, sebelum mengirim permintaan.

    Isi kunci tidak pernah dibaca atau ditampilkan; yang diperiksa hanya keberadaannya.
    """
    try:
        import cdsapi  # noqa: F401
    except ImportError:
        sys.exit("Pustaka cdsapi belum terpasang. Jalankan: pip install -r requirements.txt")
    ada_variabel = os.environ.get("CDSAPI_URL") and os.environ.get("CDSAPI_KEY")
    if not lokasi_cdsapirc().exists() and not ada_variabel:
        sys.exit(f"Kunci API Copernicus tidak ditemukan di {lokasi_cdsapirc()}.\n"
                 "Buat file .cdsapirc seperti petunjuk di README bagian 'Akun Copernicus'.")


def sudah_ada(tahun, paruh):
    """True jika file angin dan gelombang untuk tahun dan paruh ini sudah ada dan tidak rusak."""
    return all(file_era5(tahun, paruh, j).exists() and file_era5(tahun, paruh, j).stat().st_size > UKURAN_MINIMUM
               for j in ("angin", "gelombang"))


def susun_ulang(file_unduhan, tahun, paruh):
    """Mengekstrak zip dari CDS dan memberi nama yang rapi.

    CDS mengirim satu zip berisi dua file: '...oper...' (atmosfer: u10, v10) dan
    '...wave...' (gelombang: swh). Keduanya dipindah ke folder ERA5_<tahun>.
    """
    file_era5(tahun, paruh, "angin").parent.mkdir(parents=True, exist_ok=True)
    if not zipfile.is_zipfile(file_unduhan):
        raise RuntimeError(f"{tahun} {paruh}: file unduhan bukan zip, periksa manual: {file_unduhan}")
    with zipfile.ZipFile(file_unduhan) as z, tempfile.TemporaryDirectory() as tmp:
        z.extractall(tmp)
        for nama in os.listdir(tmp):
            if "oper" in nama:
                shutil.move(os.path.join(tmp, nama), file_era5(tahun, paruh, "angin"))
            elif "wave" in nama:
                shutil.move(os.path.join(tmp, nama), file_era5(tahun, paruh, "gelombang"))
    os.remove(file_unduhan)
    if not sudah_ada(tahun, paruh):
        raise RuntimeError(f"{tahun} {paruh}: isi zip tidak lengkap")


def permintaan(tahun, bulan):
    """Isi permintaan ke CDS: variabel, tahun, bulan, semua hari dan jam, wilayah, format NetCDF."""
    return {
        "product_type": ["reanalysis"],
        "variable": P.VARIABEL_ERA5,
        "year": [str(tahun)],
        "month": [f"{m:02d}" for m in bulan],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": P.WILAYAH,
    }


def unduh(tahun, paruh, bulan, percobaan=6):
    """Mengirim satu permintaan dan menunggu sampai selesai; diulang otomatis jika gagal."""
    import cdsapi
    sementara = P.FOLDER_MENTAH / f"_unduhan_{tahun}_{paruh}.zip"
    for ke in range(1, percobaan + 1):
        try:
            mulai = time.time()
            cdsapi.Client(quiet=True).retrieve(P.DATASET_ERA5, permintaan(tahun, bulan)).download(str(sementara))
            susun_ulang(sementara, tahun, paruh)
            return f"SELESAI  {tahun} {paruh}  ({(time.time() - mulai) / 60:.0f} menit)"
        except Exception as e:  # antrean penuh, koneksi putus, dsb.
            pesan = str(e).splitlines()[-1] if str(e) else repr(e)
            print(f"  gagal {tahun} {paruh} percobaan {ke}: {pesan}", flush=True)
            if "licence" in str(e).lower() or "license" in str(e).lower():
                return f"GAGAL    {tahun} {paruh}  (setujui dulu lisensi ERA5 di situs Copernicus)"
            # Antrean akun masih penuh: tunggu lebih lama sebelum mencoba lagi
            time.sleep(300 if "queued" in str(e).lower() else 60 * ke)
    return f"GAGAL    {tahun} {paruh}  (jalankan ulang skrip nanti)"


def main():
    siapkan_konsol()
    parser = argparse.ArgumentParser(description="Unduh ERA5 perairan Bengkulu dari Copernicus.")
    parser.add_argument("--tahun", type=int, nargs="+", default=P.TAHUN,
                        help="tahun yang diunduh (bawaan: 2016-2025)")
    args = parser.parse_args()

    tugas = [(t, p, b) for t in args.tahun for p, b in P.PARUH_TAHUN.items() if not sudah_ada(t, p)]
    if not tugas:
        print("Semua file ERA5 yang diminta sudah ada. Lanjut ke praproses.")
        return
    periksa_syarat()                     # akun dan kunci API hanya diperlukan jika masih ada yang diunduh
    P.FOLDER_MENTAH.mkdir(parents=True, exist_ok=True)
    print(f"{len(tugas)} permintaan akan dikirim ke Copernicus satu per satu.")
    print("Antrean Copernicus bisa memakan beberapa menit sampai beberapa jam per permintaan.")
    print("Biarkan laptop menyala dan terhubung internet. Tekan Ctrl+C untuk berhenti.\n", flush=True)
    for i, (tahun, paruh, bulan) in enumerate(tugas, 1):
        print(f"[{i}/{len(tugas)}] mengirim {tahun} {paruh} ...", flush=True)
        print(f"[{i}/{len(tugas)}] {unduh(tahun, paruh, bulan)}", flush=True)
    sisa = [(t, p) for t in args.tahun for p in P.PARUH_TAHUN if not sudah_ada(t, p)]
    print("\nBelum lengkap:" if sisa else "\nSemua data yang diminta sudah lengkap.", sisa or "")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDihentikan. Jalankan ulang perintah yang sama untuk melanjutkan; "
              "file yang sudah selesai tidak diunduh ulang.")

# Peringatan Dini Risiko Melaut Berbasis Ramalan LSTM dan Kriteria Gabungan BMKG

Kode dan data pendukung artikel:

> Rico Riardo, Harry Witriyono, dan Muntahanah. *Evaluasi Peringatan Dini Risiko Melaut Berbasis Ramalan LSTM Data Klimatologi dan Kriteria Gabungan BMKG.* Program Studi Teknik Informatika, Fakultas Teknik, Universitas Muhammadiyah Bengkulu (draf, 2026).

Repositori ini berisi seluruh langkah penelitian. Langkahnya dimulai dari mengunduh data ERA5 dari Copernicus, lalu mengolahnya menjadi data harian di perairan Bengkulu, memberi label risiko menurut kriteria BMKG untuk perahu nelayan, melatih LSTM, dan menilai ketepatan peringatannya. Semua skrip bisa dijalankan di laptop Windows, macOS, atau Linux tanpa GPU.

---

## Daftar isi

1. [Cara cepat (sekitar 10 menit)](#1-cara-cepat-sekitar-10-menit)
2. [Memasang Python dan pustaka](#2-memasang-python-dan-pustaka)
3. [Akun Copernicus (untuk mengunduh ulang data)](#3-akun-copernicus-untuk-mengunduh-ulang-data)
4. [Menjalankan semua langkah](#4-menjalankan-semua-langkah)
5. [Penjelasan setiap skrip](#5-penjelasan-setiap-skrip)
6. [Struktur folder dan berkas hasil](#6-struktur-folder-dan-berkas-hasil)
7. [Mengubah pengaturan](#7-mengubah-pengaturan)
8. [Masalah yang sering muncul](#8-masalah-yang-sering-muncul)
9. [Catatan hasil, data, dan lisensi](#9-catatan-hasil-data-dan-lisensi)

---

## 1. Cara cepat (sekitar 10 menit)

Data olahan sudah disertakan di repositori. Jadi model LSTM bisa langsung dilatih ulang tanpa akun Copernicus dan tanpa mengunduh data mentah.

```
git clone https://github.com/Rico-riardo/risiko-melaut-lstm-bengkulu.git
cd risiko-melaut-lstm-bengkulu
pip install -r requirements.txt
python 03_skrip/cek_lingkungan.py
python 03_skrip/jalankan_semua.py --tanpa-unduh
```

Tidak punya Git? Buka halaman repositori, klik **Code → Download ZIP**, ekstrak, lalu buka terminal di folder hasil ekstrak dan jalankan tiga perintah terakhir.

Hasil pelatihan muncul di folder `04_hasil/lstm/`.

---

## 2. Memasang Python dan pustaka

Skrip membutuhkan **Python 3.10 sampai 3.13**. Hasil di artikel diperoleh dengan Python 3.11.

### Windows

Pilih salah satu cara berikut.

**a. Python biasa (python.org)**
1. Unduh Python 3.11 dari https://www.python.org/downloads/. Saat memasang, centang **Add python.exe to PATH**.
2. Buka **Command Prompt** di folder repositori. Caranya: buka folder di File Explorer, ketik `cmd` di kolom alamat, lalu tekan Enter.
3. Buat lingkungan terpisah supaya pustaka tidak bercampur dengan proyek lain (disarankan, tidak wajib):
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Pasang pustaka:
   ```
   pip install -r requirements.txt
   ```

**b. Anaconda**
```
conda create -n lstm python=3.11
conda activate lstm
cd /d D:\lokasi\risiko-melaut-lstm-bengkulu
pip install -r requirements.txt
```

### macOS dan Linux

```
cd risiko-melaut-lstm-bengkulu
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Di macOS dan Linux, ganti `python` dengan `python3` jika perintah `python` tidak dikenali.

### Memeriksa hasil pemasangan

```
python 03_skrip/cek_lingkungan.py
```

Skrip ini memeriksa versi Python, pustaka, kunci API Copernicus, dan data yang sudah ada, tanpa mengubah apa pun. Tanda `[OK]` berarti siap. `[!!]` berarti harus diperbaiki. `[--]` berarti belum ada, tetapi belum tentu diperlukan.

---

## 3. Akun Copernicus (untuk mengunduh ulang data)

Langkah ini hanya diperlukan jika ingin mengunduh ulang data mentah ERA5 (40 file, sekitar 104 MB) atau menjalankan uji perbaikan, yang memakai seluruh grid.

1. Daftar akun gratis di https://cds.climate.copernicus.eu (menu **Login/register**).
2. Buka halaman dataset **ERA5 hourly data on single levels from 1940 to present**. Masuk ke tab **Download**, gulir ke bawah, lalu setujui **Terms of use** (lisensi CC-BY 4.0).
3. Buka halaman profil akun dan salin **Personal Access Token**.
4. Buat file teks bernama `.cdsapirc` di folder pengguna:
   - Windows: `C:\Users\<nama_pengguna>\.cdsapirc`
   - macOS/Linux: `~/.cdsapirc`

   Isi file:
   ```
   url: https://cds.climate.copernicus.eu/api
   key: <tempel Personal Access Token di sini>
   ```
   Di Windows, simpan lewat Notepad dengan pilihan **Save as type: All files** supaya namanya tidak berubah menjadi `.cdsapirc.txt`.

> **Penting:** isi `.cdsapirc` adalah kunci pribadi. Jangan dibagikan, jangan dimasukkan ke folder repositori, dan jangan diunggah ke GitHub. File ini sudah tercantum di `.gitignore`.

Antrean Copernicus bisa memakan beberapa menit sampai beberapa jam per permintaan. Skrip unduh melewati file yang sudah ada, jadi aman dihentikan (Ctrl+C) dan dijalankan ulang.

---

## 4. Menjalankan semua langkah

Semua perintah dijalankan dari **folder utama repositori**.

```
python 03_skrip/jalankan_semua.py                   # langkah 0 sampai 5, termasuk unduh ERA5
python 03_skrip/jalankan_semua.py --tanpa-unduh     # hanya langkah yang tidak butuh data mentah
python 03_skrip/jalankan_semua.py --mulai-dari 2    # lanjut dari langkah 2
python 03_skrip/jalankan_semua.py --hanya 3         # satu langkah saja
```

Setiap skrip juga bisa dijalankan sendiri, misalnya `python 03_skrip/latih_lstm.py`.

Menjalankan skrip akan **menimpa** berkas di `04_hasil/` dengan hasil dari laptop Anda. Hasil asli artikel tetap tersimpan di GitHub dan bisa diunduh ulang kapan saja. Lihat [bagian 9](#9-catatan-hasil-data-dan-lisensi) tentang selisih kecil antarlaptop.

| No. | Skrip | Butuh data mentah? | Perkiraan waktu (CPU) |
|---|---|---|---|
| 0 | `cek_lingkungan.py` | tidak | beberapa detik |
| 1 | `unduh_era5.py` | (mengunduh) | menit sampai jam, tergantung antrean Copernicus |
| 2 | `praproses_3lokasi.py` | ya | kurang dari 1 menit |
| 3 | `analisis_risiko_2024.py` | ya | kurang dari 1 menit |
| 4 | `latih_lstm.py` | tidak (memakai data olahan) | 1 sampai 5 menit |
| 5 | `uji_perbaikan_lstm.py` | ya | 5 sampai 30 menit |

---

## 5. Penjelasan setiap skrip

| Skrip | Fungsi | Keluaran | Bagian artikel |
|---|---|---|---|
| `pengaturan.py` | semua pengaturan: folder, tahun, wilayah, titik, ambang BMKG, pembagian data, parameter LSTM | – | Tabel 3, Tabel 5 |
| `umum.py` | fungsi bersama: letak file ERA5, pembacaan data harian, kriteria BMKG, metrik peringatan, pembuatan jendela LSTM | – | persamaan (11)–(14) |
| `cek_lingkungan.py` | memeriksa Python, pustaka, `.cdsapirc`, dan data | tampilan di layar | – |
| `unduh_era5.py` | mengunduh u10, v10, dan swh per paruh tahun, lalu mengekstrak dan menamai file | `01_data_mentah/` | Tabel 4 langkah 1–5 |
| `praproses_3lokasi.py` | mengambil titik grid, mengubah m/s ke knot, memberi label per jam, merangkum per hari WIB, memeriksa mutu | `02_data_olahan/*.csv` | Tabel 4 langkah 6–7, persamaan (15) |
| `analisis_risiko_2024.py` | hari berisiko 2024 di lima titik menurut tiga aturan dan empat jenis kapal | `04_hasil/risiko_2024/` | Tabel 6, Gambar 1 |
| `latih_lstm.py` | LSTM per lokasi (14 hari → H+1 sampai H+3) dibanding persistensi | `04_hasil/lstm/` | Tabel 7–9, Gambar 2–3 |
| `uji_perbaikan_lstm.py` | LSTM lokal dan spasial (PCA), keluaran nilai dan peluang, kalibrasi ambang, tiga benih acak | `04_hasil/uji_perbaikan/` | Tabel 10 |
| `jalankan_semua.py` | menjalankan langkah 0–5 berurutan | – | – |

Setiap fungsi di dalam skrip diberi penjelasan singkat dalam bahasa Indonesia. Buka file `.py` dengan editor apa pun (Notepad++, VS Code, IDLE) untuk membacanya.

---

## 6. Struktur folder dan berkas hasil

```
01_data_mentah/    file ERA5 hasil unduhan (tidak disimpan di GitHub)
                   ERA5_<tahun>/era5_{angin,gelombang}_<tahun>_{jan-jun,jul-des}.nc
02_data_olahan/    perjam_3lokasi.csv, harian_3lokasi.csv
03_skrip/          skrip Python
04_hasil/          tabel, grafik, dan model
```

| Berkas | Isi |
|---|---|
| `02_data_olahan/perjam_3lokasi.csv` | data per jam 2016–2025 di tiga titik: u10, v10, kecepatan angin (knot), tinggi gelombang (m), label risiko (aturan *dan* dan *atau*), waktu UTC dan WIB |
| `02_data_olahan/harian_3lokasi.csv` | data harian (WIB): fitur LSTM, jumlah jam berisiko, status risiko, tahun, dan bagian data (latih/validasi/uji) |
| `04_hasil/ringkasan_praproses.csv` | jumlah hari berisiko per tahun dan lokasi |
| `04_hasil/risiko_2024/hari_berisiko_5_titik.csv` | Tabel 6: kriteria gabungan, angin saja, dan salah satu ambang di lima titik |
| `04_hasil/risiko_2024/kategori_kapal_5_titik.csv` | hari berisiko untuk perahu nelayan, kapal tongkang, kapal ferry, dan kapal ukuran besar |
| `04_hasil/lstm/metrik_regresi.csv` | RMSE dan MAE LSTM dan persistensi (Tabel 7) |
| `04_hasil/lstm/metrik_peringatan.csv` | TP, FN, FP, TN, recall, precision, FAR, CSI (Tabel 8) |
| `04_hasil/lstm/ramalan_uji_*.csv` | ramalan harian H+1 pada data uji 2025 (Tabel 9) |
| `04_hasil/lstm/riwayat_latih.csv`, `grafik_kurva_latih.png` | rugi latih dan validasi per epoch (Gambar 2) |
| `04_hasil/lstm/grafik_ramalan_*.png` | ramalan dibanding nilai sebenarnya (Gambar 3) |
| `04_hasil/lstm/pengaturan.json` | konfigurasi model yang dipakai |
| `04_hasil/uji_perbaikan/ringkasan.csv`, `hasil_per_benih.csv` | hasil uji perbaikan (Tabel 10) |
| `04_hasil/gambar_artikel/` | Gambar 1–3 seperti yang dimuat di artikel |

Model terlatih (`*.keras`) tidak disimpan di GitHub. Jalankan `latih_lstm.py` untuk membuatnya ulang.

---

## 7. Mengubah pengaturan

Semua angka penting ada di `03_skrip/pengaturan.py`, misalnya:

```python
TAHUN = list(range(2016, 2026))          # tahun data
LOKASI = {"kota": (-4.0, 102.0), ...}    # titik pemodelan (lintang, bujur)
BATAS_ANGIN = 15.0                       # knot, perahu nelayan
BATAS_GELOMBANG = 1.25                   # meter, perahu nelayan
PEMBAGIAN = {"latih": [...], "validasi": [2024], "uji": [2025]}
PARAM_LSTM = dict(unit_lstm=64, dropout=0.2, ...)
```

Folder dihitung otomatis dari letak skrip, jadi repositori boleh disimpan di mana saja. Titik baru harus berada di grid ERA5 (kelipatan 0,25° untuk angin dan 0,5° untuk gelombang) dan di laut.

---

## 8. Masalah yang sering muncul

| Pesan atau gejala | Penyebab | Penyelesaian |
|---|---|---|
| `'python' is not recognized` | Python belum masuk PATH | pasang ulang Python dengan centang *Add to PATH*, atau pakai Anaconda Prompt |
| `ModuleNotFoundError: No module named ...` | pustaka belum terpasang atau lingkungan belum aktif | aktifkan `.venv`/conda, lalu `pip install -r requirements.txt` |
| `No matching distribution found for tensorflow==2.21.0` | versi Python di luar 3.10–3.13 | pasang Python 3.11 |
| `Kunci API Copernicus tidak ditemukan` | `.cdsapirc` belum ada atau namanya berakhiran `.txt` | lihat [bagian 3](#3-akun-copernicus-untuk-mengunduh-ulang-data) |
| `required licences not accepted` | lisensi ERA5 belum disetujui | setujui *Terms of use* di halaman dataset |
| unduhan lama dan berstatus *queued* | antrean Copernicus sedang penuh | biarkan berjalan, atau hentikan dan jalankan ulang nanti |
| `harian_3lokasi.csv belum ada` | praproses belum dijalankan | `python 03_skrip/praproses_3lokasi.py` |
| `Uji perbaikan butuh semua file ERA5` | data mentah belum diunduh | jalankan `unduh_era5.py` lebih dulu |
| banyak baris log TensorFlow (`oneDNN`, `cpu_feature_guard`) | informasi biasa dari TensorFlow | abaikan, bukan galat |

---

## 9. Catatan hasil, data, dan lisensi

**Kriteria risiko.** Untuk perahu nelayan, BMKG menyatakan risiko tinggi bila kecepatan angin > 15 knot **dan** tinggi gelombang > 1,25 m. Ambang ini telah dikonfirmasi oleh prakirawan cuaca Stasiun Meteorologi Kelas II Fatmawati Soekarno Bengkulu pada 14 Desember 2026. Suatu jam berisiko bila memenuhi kedua syarat. Suatu hari (WIB) berisiko bila ada minimal satu jam berisiko.

**Kesamaan hasil.** Praproses dan analisis risiko 2024 memberi angka yang sama persis di komputer mana pun, kecuali kadang selisih 0,01 pada digit terakhir nilai rata-rata harian karena urutan penjumlahan bilangan desimal. Pelatihan LSTM memakai benih acak 42, tetapi TensorFlow menghitung sedikit berbeda antarprosesor dan sistem operasi, sehingga hasil di laptop lain tidak akan persis sama. Pada uji ulang di Linux, RMSE berbeda paling banyak sekitar 0,1 knot dan 0,005 m. Hasil peringatan H+1 tetap dekat, dengan TP/FP bergeser satu sampai dua hari. Hasil H+2 dan H+3 jauh lebih peka. Contohnya, TP Kaur H+3 berubah dari 17 menjadi 2, karena ramalan LSTM untuk hari-hari itu berada tepat di sekitar batas 15 knot dan 1,25 m. Kepekaan ini sejalan dengan temuan artikel bahwa ramalan LSTM cenderung berada di sekitar atau di bawah batas, dan menjadi alasan uji perbaikan memakai tiga benih acak. Kesimpulan artikel tidak berubah: recall LSTM tetap di bawah persistensi untuk horizon 2 dan 3 hari. Ramalan persistensi tidak memakai bilangan acak, jadi nilainya selalu sama. Berkas di `04_hasil/lstm/` dan `04_hasil/uji_perbaikan/` adalah hasil yang dipakai di artikel (Python 3.11, TensorFlow 2.21.0, CPU, Windows).

**Sitasi data.** Hersbach, H. dkk. (2023). *ERA5 hourly data on single levels from 1940 to present.* Copernicus Climate Change Service (C3S) Climate Data Store. doi:10.24381/cds.adbb2d47. Data ERA5 tunduk pada lisensi CC-BY 4.0 dari Copernicus.

**Lisensi kode.** MIT (lihat `LICENSE`).

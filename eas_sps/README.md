# EAS SPS 2026/2027 – PINN untuk Larik Sensor Gas

Kode untuk tugas EAS Sistem Pengolahan Sinyal (Physics-Informed Neural Network, UCI 322/308/270).
Semua algoritma Materi 1–3 ditulis sendiri di `sps_dsp.py`; SciPy hanya dipakai untuk verifikasi.

## 1. Persiapan

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Unduh data dari UCI (DOI ada di soal) dan susun seperti ini:

```
data/
  uci322/ethylene_CO.txt   ethylene_methane.txt
  uci308/rawdata.csv.gz    features.csv
  uci270/batch1.dat ... batch10.dat
```

Lalu `export EAS_DATA=data` (Windows PowerShell: `$env:EAS_DATA="data"`).

## 2. Menjalankan

| Perintah | Isi | Keluaran utama |
|---|---|---|
| `python test_dsp.py` | Verifikasi 34 fungsi DSP vs SciPy | `dsp_verification.json` |
| `python data_uci.py` | Cek ukuran ketiga dataset | teks di terminal |
| `python part1.py` | 1.1–1.6, sekaligus membangun cache 1 Hz | `results/part1_metrics.json`, `figs/p1_*.png`, `cache/` |
| `python part2.py` | 2.1–2.5 identifikasi + ablasi | `results/part2_metrics.json`, `results/part2_model.pt` |
| `python part3.py` | 3.1–3.6 grid fraksi label × λ × 3 seed + baseline | `results/part3_results.json`, heatmap |
| `python part4.py` | 4.1–4.6 PINN autograd, ≥3 sampel | `results/part4_results.json` |
| `python bonus.py` | B.1–B.3 | `results/bonus_results.json` |

Atau semuanya: `./run_all.sh`. Urutan penting: Bagian 3 memakai model Bagian 2,
dan Bagian 2 memakai tunda dari Bagian 1.

## 3. Uji tanpa data UCI (data sintetis)

```bash
python make_synthetic.py
EAS_DATA=data_synth EAS_CACHE=cache_synth python part1.py --skip-raw
EAS_DATA=data_synth EAS_CACHE=cache_synth python part2.py
...
```

Data sintetis dibuat dari model fisika yang sama dengan parameter yang diketahui
(`data_synth/TRUE_PARAMS.json`), sehingga Anda dapat memeriksa apakah kode menemukan kembali
τ, K, dsb. **Jangan laporkan angka dari data sintetis.** Catatan: `part1.py` tanpa `--skip-raw`
pada data sintetis akan menimpa cache dengan rekaman 100 Hz yang pendek (4000 s).

## 4. Isi berkas

| Berkas | Isi |
|---|---|
| `sps_dsp.py` | convolve, savgol, xcorr, median, window, FFT radix-2, DFT, Welch, fir_design, butter (bilinear+prewarp), lfilter (DF-II-T), lfilter_zi, filtfilt, decimate_fir |
| `data_uci.py` | pembaca UCI 322/308/270, grid seragam 100 Hz, desimasi dua tahap, cache 1 Hz |
| `physics.py` | `chamber_response` (pers. 2), `MOXArray.simulate` (pers. 3), `MOXArray.residual` (pers. 5) |
| `common.py` | pemisahan latih/uji, normalisasi ln G, konsentrasi chamber |
| `part1.py` … `bonus.py` | satu skrip per bagian |
| `make_synthetic.py` | data uji sintetis |

## 5. WAJIB diperiksa saat memakai data asli

1. **Kit starter resmi.** Nama fungsi di kit (`eas_data.py`, `eas_physics.py`, `eas_pinn.py`) tidak boleh
   diubah karena diimpor penilai. Salin isi fungsi dari kode ini ke TODO kit, pertahankan tanda tangan resmi.
2. **Urutan kolom UCI 322.** `load_322` menganggap kolom = waktu, gas X (CO/CH4), etilena, 16 sensor.
   Periksa baris judul berkas (dicetak oleh `python data_uci.py`).
3. **Format UCI 308.** `load_308` mendeteksi otomatis kolom metadata dan 7500 kolom deret. Pastikan
   hasilnya 58 sampel dengan Y berukuran (7500, 16). Definisi Alf/Ahf di `part1.py` harus dicocokkan
   dengan kolom `features.csv` (nama kolomnya dicetak); sesuaikan bila definisinya berbeda.
4. **Pemetaan gas UCI 270** (1–6 = etanol, etilena, amonia, asetaldehida, aseton, toluena) harus
   dibuktikan di laporan dengan menghitung jumlah sampel per kelas dan membandingkannya dengan artikel Vergara dkk.
5. **Kanal rusak.** Kanal 2 dikeluarkan (`BAD_CH`). Untuk berkas etilena–metana periksa ulang kanal mana yang rusak.
6. **Waktu komputasi.** Bagian 2 ±1–2 menit, Bagian 3 ±10–20 s per konfigurasi, Bagian 4 ±2–5 menit per sampel (CPU).

## 6. Catatan untuk analisis (temuan dari uji sintetis)

* **Bagian 1.5:** fit orde satu + tunda pada respons tangga menghasilkan td dan τ yang *lebih besar*
  daripada nilai sensor sebenarnya, karena chamber (τc = 12 s) dan sensor berderet. Ini bahan diskusi
  "apakah konsisten dengan τc = V/Q". Tunda korelasi silang lebih besar lagi (≈ td + τc + τ).
* **Bagian 2:** pada data sintetis R² ≈ 0,998 dan τ± kembali mendekati nilai sebenarnya; ablasi τ simetris
  dan tanpa chamber menurunkan R². Pada data asli R² akan lebih rendah (drift, kanal buruk) – jelaskan.
* **Bagian 3:** suku fisika sangat membantu saat label sedikit (fraksi 0,03), hampir netral saat label penuh.
  Pada data asli model fisika tidak sempurna, jadi λ besar bisa *merugikan* – itu inti diskusi 3.6.
  Bendera `--residual-on-test` menguji residual pada masukan uji tanpa label (nyatakan di laporan).
* **Bagian 4:** τ hasil PINN cenderung lebih kecil daripada τ sebenarnya dan rasio amplitudo terukur
  lebih besar daripada teori: u(t) "menyerap" sebagian lag bersama (ambiguitas sensor tercepat).
  Bandingkan hasil untuk beberapa `--tau-min` (mis. 1, 5, 10 s) dan laporkan CV τ antar-sampel.
* **Bonus:** decoder fisika hanya sedikit lebih baik daripada data-saja di batch akhir; offset drift
  δ_s(b) dan β_s·ln c saling menggantikan (ambiguitas drift vs konsentrasi) – bahas di B.3.

## 7. Deklarasi alat bantu AI (contoh paragraf untuk laporan)

> Kami memakai Claude (Anthropic) untuk membantu menyusun kerangka kode Python (pustaka DSP, model fisika,
> dan skrip pelatihan) serta menyunting bahasa. Seluruh kode telah kami baca, jalankan, dan uji
> (test_dsp.py), dan setiap anggota dapat menjelaskannya. Semua angka di laporan dihasilkan oleh kode
> yang dikumpulkan.

Sesuaikan paragraf ini dengan pemakaian Anda yang sebenarnya.

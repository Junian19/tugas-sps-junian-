#!/usr/bin/env bash
# Satu perintah per bagian (syarat luaran EAS). Set EAS_DATA ke folder berisi uci322/, uci308/, uci270/.
set -e
export EAS_DATA=${EAS_DATA:-data}
export EAS_CACHE=${EAS_CACHE:-cache}
python test_dsp.py                 # verifikasi DSP buatan sendiri vs SciPy
python data_uci.py                 # cek ukuran ketiga dataset
python part1.py                    # Bagian 1 (+ membangun cache 1 Hz)
python part2.py                    # Bagian 2
python part3.py                    # Bagian 3 (grid 3 x 5 x 3 seed + baseline)
python part4.py                    # Bagian 4 (3 sampel berbeda kelas)
python bonus.py                    # Bonus UCI 270

"""Verifikasi sps_dsp terhadap SciPy/NumPy (wajib dilaporkan di Bagian 1).
Jalankan: python test_dsp.py  -> mencetak galat maksimum tiap fungsi dan menyimpan dsp_verification.json"""
import json
import numpy as np
from scipy import signal
import sps_dsp as d

rng = np.random.default_rng(2026)
x = np.cumsum(rng.normal(size=3000)) + rng.normal(size=3000)
res = {}

def chk(name, a, b, tol=1e-8):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    res[name] = err
    print(f"{'OK ' if err < tol else 'GAGAL'} {name:38s} galat maks = {err:.2e}")
    return err < tol

h = rng.normal(size=31)
for m in ("full", "same", "valid"):
    chk(f"convolve {m}", d.convolve(x, h, m), np.convolve(x, h, m))
chk("fft (N=1024)", d.fft(x[:1024]), np.fft.fft(x[:1024]), 1e-7)
chk("fft zero-pad (N=1000->1024)", d.fft(x[:1000], 1024), np.fft.fft(x[:1000], 1024), 1e-7)
chk("ifft", d.ifft(np.fft.fft(x[:512])), x[:512])
for w in ("hann", "hamming", "blackman"):
    chk(f"window {w}", d.window(w, 101), signal.get_window(w, 101, fftbins=False))
f1, p1 = d.welch(x, fs=10, nperseg=256)
f2, p2 = signal.welch(x, fs=10, nperseg=256)
chk("welch (relatif)", p1 / p2, np.ones_like(p2), 1e-8)
for args in ((101, 2.0, 100.0, "lowpass"), (51, 0.2, 10.0, "lowpass"), (61, 0.07, 1.0, "highpass")):
    chk(f"fir_design {args}", d.fir_design(*args), signal.firwin(args[0], args[1], fs=args[2], pass_zero=args[3]))
for order in (1, 2, 3, 4, 5):
    for kind in ("lowpass", "highpass"):
        b1, a1 = d.butter(order, 0.07, 25.0, kind)
        b2, a2 = signal.butter(order, 0.07, btype=kind, fs=25.0)
        chk(f"butter o{order} {kind}", np.r_[b1, a1], np.r_[b2, a2], 1e-9)
b, a = signal.butter(3, 0.5, fs=25.0)
chk("lfilter IIR", d.lfilter(b, a, x)[0], signal.lfilter(b, a, x))
chk("lfilter_zi", d.lfilter_zi(b, a), signal.lfilter_zi(b, a))
chk("filtfilt IIR", d.filtfilt(b, a, x), signal.filtfilt(b, a, x), 1e-7)
for w, p, dv in ((11, 2, 0), (11, 2, 1), (31, 3, 1)):
    chk(f"savgol_coeffs ({w},{p},d={dv})", d.savgol_coeffs(w, p, dv, 0.5), signal.savgol_coeffs(w, p, dv, 0.5))
    chk(f"savgol_filter ({w},{p},d={dv})", d.savgol_filter(x, w, p, dv, 0.5),
        signal.savgol_filter(x, w, p, dv, 0.5), 1e-6)
chk("median_filter k=7", d.median_filter(x, 7)[3:-3], signal.medfilt(x, 7)[3:-3])
xw = rng.normal(size=3000); y = np.roll(xw, 17); x_ = xw
lags, r = d.xcorr(y[100:-100], x_[100:-100], 50)
res["xcorr lag terdeteksi (harus 17)"] = int(lags[np.argmax(r)])
print("xcorr lag terdeteksi:", lags[np.argmax(r)], "(harus 17)")
f, H = d.freqz(b, a, 512, 25.0)
f2, H2 = signal.freqz(b, a, 512, fs=25.0)
chk("freqz", H, H2)
json.dump(res, open("dsp_verification.json", "w"), indent=1)

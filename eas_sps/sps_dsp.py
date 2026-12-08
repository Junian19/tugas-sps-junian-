"""
sps_dsp.py - Implementasi sendiri algoritma Materi 1-3 SPS (EAS PINN).

Semua fungsi ditulis dari definisinya (mengikuti Modul SPS Lanjut, Lampiran B).
SciPy TIDAK dipakai di berkas ini; SciPy hanya dipakai di test_dsp.py untuk verifikasi.

Materi 1 (konvolusi): convolve, savgol_coeffs, savgol_filter, xcorr, median_filter
Materi 2 (DFT)      : window, fft, dft_at, welch
Materi 3 (filter)   : fir_design, freqz, lfilter, lfilter_zi, filtfilt, butter, decimate_fir
"""
import math
import numpy as np


# ---------------------------------------------------------------- Materi 1
def convolve(x, h, mode="full"):
    """Konvolusi linear langsung (shift-and-add), Algoritma 1 modul."""
    x = np.asarray(x, float)
    h = np.asarray(h, float)
    n, m = len(x), len(h)
    y = np.zeros(n + m - 1)
    for k in range(m):
        y[k:k + n] += h[k] * x
    if mode == "same":
        s = (m - 1) // 2
        return y[s:s + n]
    if mode == "valid":
        return y[m - 1:n]
    return y


def fftconvolve(x, h):
    """Konvolusi penuh lewat FFT buatan sendiri (untuk kernel/sinyal panjang)."""
    x = np.asarray(x, float)
    h = np.asarray(h, float)
    L = len(x) + len(h) - 1
    nfft = 1 << (L - 1).bit_length()
    X = fft(x, nfft)
    H = fft(h, nfft)
    return np.real(ifft(X * H))[:L]


def _odd_ext(x, n):
    """Perpanjangan simetris ganjil x[-k] = 2x[0] - x[k] (dipakai SG & filtfilt)."""
    if n < 1:
        return x
    left = 2 * x[0] - x[n:0:-1]
    right = 2 * x[-1] - x[-2:-n - 2:-1]
    return np.concatenate([left, x, right])


def savgol_coeffs(window, polyorder, deriv=0, delta=1.0):
    """Kernel Savitzky-Golay (pers. 2.3-2.4 modul), urutan KONVOLUSI (sudah dibalik)."""
    if window % 2 == 0:
        raise ValueError("window harus ganjil")
    m = window // 2
    k = np.arange(-m, m + 1, dtype=float)
    A = np.vander(k, polyorder + 1, increasing=True)      # A_ij = k_i^j
    Ap = np.linalg.pinv(A)                                # (A^T A)^-1 A^T
    h_corr = math.factorial(deriv) / delta ** deriv * Ap[deriv]
    return h_corr[::-1].copy()


def savgol_filter(x, window, polyorder, deriv=0, delta=1.0):
    """Filter SG; bagian tepi memakai polinomial yang dicocokkan (mode 'interp' SciPy)."""
    x = np.asarray(x, float)
    n = len(x)
    m = window // 2
    h = savgol_coeffs(window, polyorder, deriv, delta)
    y = np.empty(n)
    y[m:n - m] = fftconvolve(x, h)[window - 1:n] if n > 4096 else convolve(x, h, "valid")
    # tepi: fit polinomial di window pertama/terakhir, evaluasi turunannya
    t = np.arange(window, dtype=float)
    for seg, idx in ((x[:window], slice(0, m)), (x[-window:], slice(n - m, n))):
        p = np.polyfit(t, seg, polyorder)
        if deriv:
            p = np.polyder(p, deriv)
        tt = t[:m] if idx.start == 0 else t[window - m:]
        y[idx] = np.polyval(p, tt) / delta ** deriv
    return y


def xcorr(x, y, maxlag=None):
    """Korelasi silang ternormalisasi r[l] = sum x[n+l] y[n] / (|x||y|), rerata dibuang.
    Puncak pada lag l > 0 berarti x TERTUNDA l sampel terhadap y."""
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float) - np.mean(y)
    n = len(x)
    full = fftconvolve(x, y[::-1])                       # lag -(n-1) .. (n-1)
    lags = np.arange(-(n - 1), n)
    r = full / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-300)
    if maxlag is not None:
        keep = np.abs(lags) <= maxlag
        lags, r = lags[keep], r[keep]
    return lags, r


def median_filter(x, k):
    """Filter median jendela k (ganjil); tepi diperpanjang dengan nilai ujung."""
    x = np.asarray(x, float)
    m = k // 2
    xp = np.concatenate([np.full(m, x[0]), x, np.full(m, x[-1])])
    win = np.lib.stride_tricks.sliding_window_view(xp, k)
    return np.median(win, axis=1)


# ---------------------------------------------------------------- Materi 2
def window(name, N, sym=True):
    """Jendela rect/hann/hamming/blackman (pers. 3.6-3.8). sym=False -> periodik (Welch)."""
    if N == 1:
        return np.ones(1)
    M = N if sym else N + 1
    n = np.arange(M)
    d = M - 1
    if name in ("rect", "boxcar"):
        w = np.ones(M)
    elif name == "hann":
        w = 0.5 - 0.5 * np.cos(2 * np.pi * n / d)
    elif name == "hamming":
        w = 0.54 - 0.46 * np.cos(2 * np.pi * n / d)
    elif name == "blackman":
        w = 0.42 - 0.5 * np.cos(2 * np.pi * n / d) + 0.08 * np.cos(4 * np.pi * n / d)
    else:
        raise ValueError(name)
    return w[:N]


def _fft_pow2(a):
    """FFT radix-2 Cooley-Tukey rekursif, divektorkan pada sumbu terakhir (pers. 3.3-3.4)."""
    n = a.shape[-1]
    if n == 1:
        return a
    # genap & ganjil ditumpuk dalam satu panggilan -> hanya log2(N) tingkat rekursi
    sub = _fft_pow2(np.stack([a[..., 0::2], a[..., 1::2]], axis=-2))
    E, O = sub[..., 0, :], sub[..., 1, :]
    w = np.exp(-2j * np.pi * np.arange(n // 2) / n)
    return np.concatenate([E + w * O, E - w * O], axis=-1)


def fft(x, nfft=None):
    """FFT radix-2; jika panjang bukan 2^v, zero padding ke 2^v berikutnya."""
    x = np.asarray(x)
    n = x.shape[-1]
    if nfft is None:
        nfft = 1 << (n - 1).bit_length()
    if nfft & (nfft - 1):
        raise ValueError("nfft harus pangkat 2")
    if n < nfft:
        pad = [(0, 0)] * (x.ndim - 1) + [(0, nfft - n)]
        x = np.pad(x, pad)
    else:
        x = x[..., :nfft]
    return _fft_pow2(x.astype(complex))


def ifft(X):
    X = np.asarray(X, complex)
    return np.conj(_fft_pow2(np.conj(X))) / X.shape[-1]


def dft_at(x, freqs, fs):
    """DFT langsung yang dievaluasi pada frekuensi sembarang (Hz): X(f) = sum x[n] e^{-j2pi f n/fs}."""
    x = np.asarray(x, float)
    n = np.arange(x.shape[-1])
    E = np.exp(-2j * np.pi * np.outer(np.atleast_1d(freqs), n) / fs)
    return x @ E.T


def welch(x, fs=1.0, nperseg=256, noverlap=None, win="hann"):
    """PSD Welch satu sisi, densitas (satuan^2/Hz), detrend konstan per segmen (pers. 3.9)."""
    x = np.asarray(x, float)
    if noverlap is None:
        noverlap = nperseg // 2
    step = nperseg - noverlap
    w = window(win, nperseg, sym=False)
    nseg = 1 + (len(x) - nperseg) // step
    idx = np.arange(nperseg)[None, :] + step * np.arange(nseg)[:, None]
    seg = x[idx]
    seg = (seg - seg.mean(axis=1, keepdims=True)) * w
    nfft = 1 << (nperseg - 1).bit_length()
    if nfft != nperseg:
        raise ValueError("nperseg harus pangkat 2 untuk FFT radix-2")
    X = fft(seg, nfft)[:, :nfft // 2 + 1]
    P = (np.abs(X) ** 2).mean(axis=0) / (fs * np.sum(w ** 2))
    P[1:-1] *= 2
    f = np.arange(nfft // 2 + 1) * fs / nfft
    return f, P


# ---------------------------------------------------------------- Materi 3
def fir_design(numtaps, cutoff, fs=2.0, kind="lowpass", win="hamming"):
    """FIR metode jendela (pers. 4.2); identik dengan scipy.signal.firwin."""
    M = numtaps - 1
    n = np.arange(numtaps) - M / 2

    def lp(fc):
        return 2 * fc / fs * np.sinc(2 * fc / fs * n)

    if kind == "lowpass":
        h = lp(cutoff)
    elif kind == "highpass":
        if numtaps % 2 == 0:
            raise ValueError("HP butuh numtaps ganjil")
        h = np.where(n == 0, 1.0, 0.0) - lp(cutoff)
    elif kind == "bandpass":
        h = lp(cutoff[1]) - lp(cutoff[0])
    else:
        raise ValueError(kind)
    h = h * window(win, numtaps, sym=True)
    # normalisasi penguatan: DC (LP), Nyquist (HP), pusat pita (BP)
    if kind == "lowpass":
        f0 = 0.0
    elif kind == "highpass":
        f0 = fs / 2
    else:
        f0 = (cutoff[0] + cutoff[1]) / 2
    g = np.abs(np.sum(h * np.exp(-2j * np.pi * f0 / fs * np.arange(numtaps))))
    return h / g


def freqz(b, a=(1.0,), n=1024, fs=2.0):
    """Respons frekuensi H(e^jw) pada n titik di [0, fs/2)."""
    f = np.arange(n) * fs / (2 * n)
    z = np.exp(-2j * np.pi * f / fs)
    B = np.polyval(np.asarray(b)[::-1], z)
    A = np.polyval(np.asarray(a)[::-1], z)
    return f, B / A


def butter(order, cutoff, fs=2.0, kind="lowpass"):
    """Butterworth via transformasi bilinear berprewarping (pers. 4.3-4.5)."""
    k2 = 2.0 * fs
    wc = k2 * math.tan(math.pi * cutoff / fs)                       # prewarp
    proto = np.exp(1j * np.pi * (2 * np.arange(1, order + 1) + order - 1) / (2 * order))
    if kind == "lowpass":
        p = wc * proto
        z_d = -np.ones(order)                                       # nol di z=-1
    elif kind == "highpass":
        p = wc / proto
        z_d = np.ones(order)                                        # nol di z=+1
    else:
        raise ValueError(kind)
    p_d = (k2 + p) / (k2 - p)
    b = np.real(np.poly(z_d))
    a = np.real(np.poly(p_d))
    # normalisasi penguatan: 1 pada DC (LP) atau Nyquist (HP)
    z0 = 1.0 if kind == "lowpass" else -1.0
    g = np.polyval(a, z0) / np.polyval(b, z0)
    b = b * np.real(g)
    return b, a


def lfilter(b, a, x, zi=None):
    """Persamaan beda bentuk langsung II tertransposisi (pers. 4.6-4.8).
    x boleh (N,) atau (N, C); loop pada waktu, vektor pada kanal."""
    b = np.asarray(b, float)
    a = np.asarray(a, float)
    b, a = b / a[0], a / a[0]
    n = max(len(a), len(b))
    b = np.pad(b, (0, n - len(b)))
    a = np.pad(a, (0, n - len(a)))
    x = np.asarray(x, float)
    if n == 1:
        return b[0] * x, None
    if np.all(a[1:] == 0) and zi is None and x.ndim == 1:           # FIR cepat
        return convolve(x, b)[:len(x)] if len(b) < 64 else fftconvolve(x, b)[:len(x)], None
    shape_c = x.shape[1:]
    z = np.zeros((n - 1,) + shape_c) if zi is None else np.array(zi, float).copy()
    y = np.empty_like(x)
    for i in range(len(x)):
        xi = x[i]
        yi = b[0] * xi + z[0]
        for k in range(1, n - 1):
            z[k - 1] = b[k] * xi + z[k] - a[k] * yi
        z[n - 2] = b[n - 1] * xi - a[n - 1] * yi
        y[i] = yi
    return y, z


def lfilter_zi(b, a):
    """Keadaan awal tunak untuk masukan tangga: (I - A^T) zi = b[1:] - a[1:] b0."""
    b = np.asarray(b, float)
    a = np.asarray(a, float)
    b, a = b / a[0], a / a[0]
    n = max(len(a), len(b))
    b = np.pad(b, (0, n - len(b)))
    a = np.pad(a, (0, n - len(a)))
    IminusA = np.eye(n - 1)
    IminusA[:, 0] += a[1:]
    IminusA[np.arange(n - 2), np.arange(1, n - 1)] -= 1.0
    rhs = b[1:] - a[1:] * b[0]
    return np.linalg.solve(IminusA, rhs)


def filtfilt(b, a, x, padlen=None):
    """Filter fasa nol: maju-mundur, perpanjangan ganjil, kondisi awal tunak (4.5.1)."""
    x = np.asarray(x, float)
    if padlen is None:
        padlen = 3 * max(len(a), len(b))
    zi = lfilter_zi(b, a)
    single = x.ndim == 1
    X = x[:, None] if single else x
    out = np.empty_like(X)
    for c in range(X.shape[1]):
        ext = _odd_ext(X[:, c], padlen)
        y, _ = lfilter(b, a, ext, zi * ext[0])
        y = y[::-1]
        y, _ = lfilter(b, a, y, zi * y[0])
        out[:, c] = y[::-1][padlen:len(ext) - padlen]
    return out[:, 0] if single else out


def decimate_fir(x, q, h):
    """Desimasi faktor q: FIR anti-aliasing simetris (delay M/2 dikompensasi) lalu ambil tiap q.
    Tepi memakai perpanjangan ganjil agar tidak 'jatuh' ke nol."""
    x = np.asarray(x, float)
    m = len(h) // 2
    ext = _odd_ext(x, m)
    y = convolve(ext, h)[2 * m:2 * m + len(x)]                      # setara mode "same"
    return y[::q]

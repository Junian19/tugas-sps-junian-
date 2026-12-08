"""
part1.py - Bagian 1 EAS: prapemrosesan dan analisis sinyal (semua algoritma dari sps_dsp).

    python part1.py                 # semua sub-bagian, figur ke figs/, metrik ke results/part1_metrics.json
    python part1.py --skip-raw      # lewati 1.1-1.3 (butuh berkas 100 Hz yang besar), pakai cache yang ada
    python part1.py --sample308 0   # indeks sampel UCI 308 untuk 1.6
"""
import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sps_dsp as d
import data_uci as du

FIG, RES = "figs", "results"
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
BAD_CH = [1]                          # kanal 2 (indeks 0-based 1) rusak pada berkas etilena-CO
T_WARM = 1200.0


def f_below(f, P, frac=0.99):
    c = np.cumsum(P)
    return float(f[np.searchsorted(c, frac * c[-1])])


def find_lines(f, P, fmin=1.0, factor=20.0):
    """Garis interferensi: bin di atas fmin yang > factor x median PSD lokal."""
    sel = f >= fmin
    med = np.median(P[sel])
    idx = np.where(sel & (P > factor * med))[0]
    lines = []
    for i in idx:
        if not lines or f[i] - lines[-1] > 0.5:
            lines.append(float(f[i]))
    return lines


def alias_of(f, fs_new):
    """Frekuensi tempat komponen f terlipat setelah dicuplik ulang pada fs_new."""
    r = f % fs_new
    return float(min(r, fs_new - r))


# ------------------------------------------------------------ 1.1 - 1.3
def part_raw(gas, M):
    D = du.load_322(gas)
    t = D["t"]
    # 1.1 grid seragam
    tg, x0, info = du.uniform_grid(t, D["S"][:, 0].astype(float))
    M["1.1_grid"] = info
    print("[1.1]", {k: v for k, v in info.items() if k != "dt_hist_first_200k"})
    dt = np.diff(t[t < t[0] + 2000])
    vals, cnt = np.unique(np.round(dt, 2), return_counts=True)
    plt.figure(figsize=(5, 3))
    plt.bar([f"{v:.2f}" for v in vals], 100 * cnt / cnt.sum())
    for i, c in enumerate(cnt):
        plt.text(i, 100 * c / cnt.sum(), str(c), ha="center", va="bottom", fontsize=8)
    plt.xlabel("selisih cap waktu (s)")
    plt.ylabel("% interval (2000 s pertama)")
    plt.tight_layout()
    plt.savefig(f"{FIG}/p1_1_jitter.png", dpi=150)
    plt.close()

    # 1.2 PSD Welch 100 Hz (setelah pemanasan) untuk beberapa kanal
    chans = [0, 3, 4, 8]
    M["1.2_psd"] = {}
    plt.figure(figsize=(6, 3.5))
    for c in chans:
        _, xg, _ = du.uniform_grid(t, D["S"][:, c].astype(float))
        xg = xg[tg >= T_WARM]
        nper = min(1 << 17, 1 << (len(xg).bit_length() - 2))
        f, P = d.welch(xg, fs=100.0, nperseg=nper)
        f99 = f_below(f, P, 0.99)
        lines = find_lines(f, P)
        frac005 = float(P[f < 0.05].sum() / P.sum())
        M["1.2_psd"][f"ch{c + 1}"] = dict(f99_Hz=f99, frac_power_below_0p05Hz=frac005,
                                         lines_Hz=lines,
                                         lines_alias_at_1Hz=[alias_of(l, 1.0) for l in lines],
                                         nperseg=nper, df_Hz=100.0 / nper)
        plt.loglog(f[1:], P[1:], lw=0.8, label=f"ch{c + 1}")
        print(f"[1.2] ch{c + 1}: f99={f99:.4f} Hz, daya<0,05Hz={100 * frac005:.2f}%, garis={lines}")
    plt.axvline(0.5, ls=":", c="k")
    plt.text(0.55, plt.ylim()[1] / 10, "Nyquist\nsetelah 1 Hz", fontsize=8)
    plt.xlabel("frekuensi (Hz)")
    plt.ylabel("PSD")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG}/p1_2_psd100hz.png", dpi=150)
    plt.close()

    # 1.3 respons filter anti-aliasing dua tahap
    h1, h2 = du.aa_filters()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    att = {}
    for a, h, fs, fn, name in ((ax[0], h1, 100.0, 5.0, "tahap 1: 100->10 Hz"),
                               (ax[1], h2, 10.0, 0.5, "tahap 2: 10->1 Hz")):
        f, H = d.freqz(h, [1.0], 4096, fs)
        HdB = 20 * np.log10(np.abs(H) + 1e-12)
        a.plot(f, HdB)
        a.axvline(fn, c="r", ls="--", label="Nyquist baru")
        a.set_ylim(-120, 5)
        a.set_title(f"{name}, {len(h)} tap Hamming")
        a.set_xlabel("frekuensi (Hz)")
        a.set_ylabel("|H| (dB)")
        a.legend()
        att[name] = dict(numtaps=len(h), max_gain_above_new_nyquist_dB=float(HdB[f >= fn].max()),
                         gain_at_0p05Hz_dB=float(HdB[np.argmin(np.abs(f - 0.05))]),
                         group_delay_s=float((len(h) - 1) / 2 / fs))
    plt.tight_layout()
    plt.savefig(f"{FIG}/p1_3_aa_filters.png", dpi=150)
    plt.close()
    M["1.3_filters"] = att
    print("[1.3]", att)

    # bandingkan dengan scipy.signal.decimate (hanya verifikasi)
    from scipy import signal
    y_own = d.decimate_fir(d.decimate_fir(x0, 10, h1), 10, h2)
    y_sp = signal.decimate(signal.decimate(x0, 10, ftype=signal.dlti(h1, [1.0]), zero_phase=True),
                           10, ftype=signal.dlti(h2, [1.0]), zero_phase=True)
    n = min(len(y_own), len(y_sp))
    err = np.abs(y_own[:n] - y_sp[:n])
    edge = 200
    M["1.3_vs_scipy"] = dict(max_abs_err_all=float(err.max()),
                            max_abs_err_interior=float(err[edge:-edge].max()),
                            rel_err_interior=float(err[edge:-edge].max() / np.abs(y_sp).max()),
                            note="perbedaan di tepi karena SciPy memakai padding nol, kode ini perpanjangan ganjil")
    print("[1.3] vs scipy.decimate:", M["1.3_vs_scipy"])
    del D
    du.cache_322(gas)


# ------------------------------------------------------------ 1.4 - 1.5
def load_y(gas):
    C = du.load_cache_322(gas)
    t, G = C["t"], C["G"]
    good = [c for c in range(G.shape[1]) if c not in BAD_CH]
    y = np.log(np.clip(G[:, good], 1e-6, None))
    return C, t, y, good


def part_deriv(t, y, M):
    t0 = min(5000.0, t[-1] - 1300)
    seg = (t >= t0) & (t < t0 + 1200)
    ys = y[seg, 0]
    fd = np.r_[np.nan, (ys[2:] - ys[:-2]) / 2.0, np.nan]
    out = {}
    fig, ax = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
    ax[0].plot(t[seg], ys, c="k", lw=0.8)
    ax[0].set_ylabel("ln G ch1")
    ax[1].plot(t[seg], fd, c="0.6", lw=0.7, label="beda pusat")
    ref = d.savgol_filter(ys, 61, 2, 1, 1.0)
    out["beda_pusat"] = float(np.nanstd(fd - ref))
    for w in (11, 31):
        ds = d.savgol_filter(ys, w, 2, 1, 1.0)
        out[f"savgol_w{w}_p2"] = float(np.std(ds - ref))
        ax[1].plot(t[seg], ds, lw=1, label=f"SG ({w}, 2)")
    ax[1].set_ylabel("dy/dt (1/s)")
    ax[1].set_xlabel("waktu (s)")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{FIG}/p1_4_derivative.png", dpi=150)
    plt.close()
    M["1.4_derivative_noise_rms"] = out
    M["1.4_note"] = "derau = RMS selisih terhadap turunan SG(61,2) sebagai acuan halus; satuan 1/s"
    print("[1.4]", out)


def fit_step(tt, yy, t0, td_grid, tau_grid):
    """Cocokkan y = y_inf + (y0 - y_inf) phi, phi = 1 (t < t0+td), exp(-(t-t0-td)/tau) sesudahnya.
    yy: (L, C). Pencarian grid (td, tau), koefisien linear diselesaikan tertutup. Vektor atas sensor."""
    TD, TAU = np.meshgrid(td_grid, tau_grid, indexing="ij")
    TD, TAU = TD.ravel(), TAU.ravel()
    s = tt[None, :] - t0 - TD[:, None]
    phi = np.where(s < 0, 1.0, np.exp(-np.clip(s, 0, None) / TAU[:, None]))   # (G, L)
    B0, B1 = 1 - phi, phi                                                      # koef y_inf, y0
    a11, a12, a22 = (B0 * B0).sum(1), (B0 * B1).sum(1), (B1 * B1).sum(1)
    r1, r2 = B0 @ yy, B1 @ yy                                                  # (G, C)
    det = a11 * a22 - a12 ** 2 + 1e-12
    yinf = (a22[:, None] * r1 - a12[:, None] * r2) / det[:, None]
    y0 = (a11[:, None] * r2 - a12[:, None] * r1) / det[:, None]
    sse = ((yy[None] - yinf[:, None, :] * B0[:, :, None] - y0[:, None, :] * B1[:, :, None]) ** 2).sum(1)
    g = sse.argmin(0)
    C = yy.shape[1]
    sst = ((yy - yy.mean(0)) ** 2).sum(0)
    return dict(td=TD[g], tau=TAU[g], y_inf=yinf[g, np.arange(C)], y0=y0[g, np.arange(C)],
                r2=1 - sse[g, np.arange(C)] / (sst + 1e-12))


def part_steps(C, t, y, good, M):
    cX, cE = C["cX"], C["cE"]
    sel = t >= T_WARM
    t, y, cX, cE = t[sel], y[sel], cX[sel], cE[sel]
    ch = np.where((np.diff(cX) != 0) | (np.diff(cE) != 0))[0] + 1
    M["1.5_n_changes"] = int(len(ch))
    bounds = np.r_[0, ch, len(t)]
    td_grid = np.arange(0, 41, 1.0)
    tau_grid = np.logspace(0, np.log10(300), 60)
    noise = np.std(np.diff(y, axis=0), axis=0)
    rec = {"tau_up": [[] for _ in good], "tau_down": [[] for _ in good], "td": [[] for _ in good]}
    n_iso = 0
    example = None
    for k in range(1, len(bounds) - 1):
        i0, i1, ip = bounds[k], bounds[k + 1], bounds[k - 1]
        if (t[i1 - 1] - t[i0] < 75) or (t[i0] - t[ip] < 75):
            continue
        n_iso += 1
        lo = max(i0 - 10, 0)
        fr = fit_step(t[lo:i1], y[lo:i1], t[i0], td_grid, tau_grid)
        amp = fr["y_inf"] - fr["y0"]
        ok = (np.abs(amp) > 10 * noise) & (fr["r2"] > 0.9) & (fr["tau"] < 299)
        for j in np.where(ok)[0]:
            rec["tau_up" if amp[j] > 0 else "tau_down"][j].append(fr["tau"][j])
            rec["td"][j].append(fr["td"][j])
        if example is None and ok.sum() > 5:
            example = (lo, i1, i0, fr)
    med = lambda L: float(np.median(L)) if L else None
    table = {f"ch{c + 1}": dict(tau_up=med(rec["tau_up"][j]), tau_down=med(rec["tau_down"][j]),
                               td=med(rec["td"][j]), n_up=len(rec["tau_up"][j]),
                               n_down=len(rec["tau_down"][j]))
             for j, c in enumerate(good)}
    M["1.5_n_isolated"] = n_iso
    M["1.5_step_table"] = table

    # tunda dari puncak korelasi silang (set point vs respons), lag positif = respons tertunda
    xc = {}
    for j, c in enumerate(good):
        best = None
        for name, ref in (("cX", cX), ("cE", cE)):
            if np.std(ref) == 0:
                continue
            lags, r = d.xcorr(y[:, j], ref, maxlag=150)
            pos = lags >= 0
            i = np.argmax(r[pos])
            if best is None or r[pos][i] > best[2]:
                best = (name, int(lags[pos][i]), float(r[pos][i]))
        xc[f"ch{c + 1}"] = dict(ref=best[0], lag_s=best[1], r=best[2])
    M["1.5_xcorr_delay"] = xc
    M["1.5_tau_c_theory_s"] = 60.0 / (300.0 / 60.0)
    print(f"[1.5] {len(ch)} perubahan set point, {n_iso} transisi terisolasi")
    for k, v in table.items():
        print(f"   {k}: tau+={v['tau_up']}, tau-={v['tau_down']}, td={v['td']} | xcorr lag={xc[k]['lag_s']} s")

    if example:
        lo, i1, i0, fr = example
        tt = t[lo:i1]
        plt.figure(figsize=(7, 3.5))
        for j in range(0, len(good), 4):
            s = tt - t[i0] - fr["td"][j]
            phi = np.where(s < 0, 1, np.exp(-np.clip(s, 0, None) / fr["tau"][j]))
            model = fr["y_inf"][j] * (1 - phi) + fr["y0"][j] * phi
            l, = plt.plot(tt, y[lo:i1, j], lw=1, label=f"ch{good[j] + 1} terukur")
            plt.plot(tt, model, "--", c=l.get_color(), label=f"model tau={fr['tau'][j]:.0f}s td={fr['td'][j]:.0f}s")
        plt.axvline(t[i0], c="k", ls=":")
        plt.xlabel("waktu (s)")
        plt.ylabel("ln G")
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(f"{FIG}/p1_5_step_fit.png", dpi=150)
        plt.close()


# ------------------------------------------------------------ 1.6 UCI 308
def part_308(idx, M):
    R = du.load_308()
    S = R["samples"][idx]
    Y, fs = S["Y"], R["fs"]
    t = np.arange(len(Y)) / fs
    w = (t >= 40) & (t < 170)
    N = int(w.sum())
    win = d.window("hann", N)
    seg = Y[w] - Y[w].mean(0)
    freqs = np.arange(0, 0.6, 0.0005)                       # rapat (setara zero padding)
    X = np.abs(d.dft_at((seg * win[:, None]).T, freqs, fs))  # (16, F)
    Xn = (X / X.max(1, keepdims=True)).mean(0)
    band = (freqs > 0.04) & (freqs < 0.12)
    fb = float(freqs[band][np.argmax(Xn[band])])
    harm = []
    for k in (2, 3):
        b = np.abs(freqs - k * fb) < 0.01
        harm.append(float(freqs[b][np.argmax(Xn[b])]))
    M["1.6_dft"] = dict(sample=S["key"], meta=S["meta"], window="hann", T_window_s=N / fs,
                        resolution_Hz=fs / N, fb_Hz=fb, harmonics_Hz=harm)
    print(f"[1.6] fb={fb:.4f} Hz, harmonik={harm}, resolusi={fs / N:.4f} Hz")
    plt.figure(figsize=(6, 3.2))
    plt.semilogy(freqs, Xn)
    for f0 in [fb] + harm:
        plt.axvline(f0, c="r", ls=":", lw=0.8)
    plt.xlabel("frekuensi (Hz)")
    plt.ylabel("rerata |X| ternormalisasi")
    plt.title(f"UCI 308 sampel {S['key']}: 40-170 s, Hann")
    plt.tight_layout()
    plt.savefig(f"{FIG}/p1_6_spectrum308.png", dpi=150)
    plt.close()

    # pemisahan lambat/cepat: median (spike) -> Butterworth orde 3 fasa nol
    bl, al = d.butter(3, 0.01, fs, "lowpass")
    bh, ah = d.butter(3, 0.07, fs, "highpass")
    Ym = np.stack([d.median_filter(Y[:, s], 25) for s in range(Y.shape[1])], 1)
    LF = d.filtfilt(bl, al, Ym)
    HF = d.filtfilt(bh, ah, Ym)
    onset = float(t[np.argmax(Ym.mean(1) > 0.02 * Ym.mean(1).max())])
    P = 1.0 / fb
    Alf, Ahf = [], []
    for k in range(13):
        m = (t >= onset + k * P) & (t < onset + (k + 1) * P)
        Alf.append(LF[m].max(0))
        Ahf.append((HF[m].max(0) - HF[m].min(0)) / 2)
    Alf, Ahf = np.array(Alf), np.array(Ahf)                  # (13, 16)
    M["1.6_features"] = dict(onset_s=onset, period_s=P, Alf=Alf.tolist(), Ahf=Ahf.tolist(),
                             definition="Alf_k = maks komponen LP pada siklus k; Ahf_k = setengah "
                                        "puncak-ke-puncak komponen HP pada siklus k")
    fig, ax = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True)
    ax[0].plot(t, Ym[:, 0], c="0.6", label="median")
    ax[0].plot(t, LF[:, 0], label="LP 0,01 Hz")
    ax[1].plot(t, HF[:, 0], c="C1", label="HP 0,07 Hz")
    for a in ax:
        a.legend(fontsize=8)
    ax[1].set_xlabel("waktu (s)")
    plt.tight_layout()
    plt.savefig(f"{FIG}/p1_6_lf_hf.png", dpi=150)
    plt.close()
    fpath = os.path.join(du.DATA, "uci308", "features.csv")
    if os.path.exists(fpath):
        F = du.load_308_features(fpath)
        cols = [c for c in F.columns if ("lf" in c.lower() or "hf" in c.lower())]
        M["1.6_features_csv_columns_lf_hf"] = cols[:40]
        print("[1.6] kolom features.csv yang mengandung lf/hf:", cols[:12], "...")
        print("      Cocokkan baris sampel", S["key"], "secara manual lalu bandingkan dengan Alf/Ahf di JSON.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gas", default="CO")
    ap.add_argument("--skip-raw", action="store_true")
    ap.add_argument("--sample308", type=int, default=0)
    a = ap.parse_args()
    M = {}
    raw = os.path.join(du.DATA, "uci322", du.FILES_322[a.gas])
    if not a.skip_raw and os.path.exists(raw):
        part_raw(a.gas, M)
    C, t, y, good = load_y(a.gas)
    M["channels_used"] = [f"ch{c + 1}" for c in good]
    part_deriv(t, y, M)
    part_steps(C, t, y, good, M)
    if os.path.exists(os.path.join(du.DATA, "uci308", "rawdata.csv.gz")):
        part_308(a.sample308, M)
    json.dump(M, open(f"{RES}/part1_metrics.json", "w"), indent=1, default=float)
    print("selesai ->", f"{RES}/part1_metrics.json")


if __name__ == "__main__":
    main()

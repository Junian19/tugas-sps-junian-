"""
make_synthetic.py - Data SINTETIS berformat sama dengan UCI 322/308/270.

TUJUAN HANYA UNTUK MENGUJI KODE (smoke test). Jangan pernah melaporkan angka dari data ini.
Karena parameter sebenarnya diketahui, data ini juga berguna untuk memeriksa apakah
identifikasi (Bagian 2) dan PINN (Bagian 4) dapat menemukan kembali tau, K, dsb.

    python make_synthetic.py            -> folder data_synth/ dan cache_synth/
    EAS_DATA=data_synth EAS_CACHE=cache_synth python part1.py   (dst.)
"""
import os
import gzip
import json
import numpy as np

rng = np.random.default_rng(2026)
OUT = "data_synth"
CACHE = "cache_synth"
TRUE = {}


def setpoints(T, fs):
    """Set point acak tiap 80-120 s: CO 0-600 ppm, etilena 0-20 ppm (sering nol)."""
    n = int(T * fs)
    cX = np.zeros(n)
    cE = np.zeros(n)
    t0 = 0.0
    while t0 < T:
        dur = rng.uniform(80, 120)
        i0, i1 = int(t0 * fs), int(min(T, t0 + dur) * fs)
        cX[i0:i1] = rng.choice([0, 0, rng.uniform(50, 600)])
        cE[i0:i1] = rng.choice([0, 0, rng.uniform(2, 20)])
        t0 += dur
    return cX, cE


def sensors_322(cX, cE, fs, tau_c=12.0, td=5.0):
    n = len(cX)
    Ts = 1.0 / fs
    a = np.exp(-Ts / tau_c)
    nd = int(round(td * fs))
    ch = np.zeros((n, 2))
    cin = np.stack([cX, cE], 1)
    for i in range(1, n):
        src = cin[max(i - nd, 0)]
        ch[i] = a * ch[i - 1] + (1 - a) * src
    P = TRUE.setdefault("322", dict(
        g0=rng.uniform(0.0, 1.5, 16), beta=rng.uniform(0.4, 1.0, 16),
        kX=rng.uniform(0.002, 0.02, 16), kE=rng.uniform(0.05, 0.4, 16),
        tau_up=rng.uniform(8, 25, 16), tau_down=rng.uniform(20, 60, 16),
        tau_c=tau_c, td=td))
    yeq = P["g0"] + P["beta"] * np.log1p(np.outer(ch[:, 0], P["kX"]) + np.outer(ch[:, 1], P["kE"]))
    y = np.zeros((n, 16))
    y[0] = yeq[0]
    for i in range(n - 1):
        tau = np.where(yeq[i] > y[i], P["tau_up"], P["tau_down"])
        y[i + 1] = y[i] + Ts / tau * (yeq[i] - y[i])
    drift = 0.02 * np.sin(2 * np.pi * np.arange(n) * Ts / 30000.0)[:, None]
    return np.exp(y + drift), ch


def make_322_raw(T=4000.0):
    """Berkas teks 100 Hz (dipersingkat T detik) dengan jitter, kanal 2 rusak, pemanasan, garis 40 Hz."""
    fs = 100.0
    cX, cE = setpoints(T, fs)
    G, _ = sensors_322(cX, cE, fs)
    n = len(cX)
    t = np.arange(n) / fs
    G = G * 1000.0 * (1 + 0.003 * rng.normal(size=G.shape))
    G += 30 * np.sin(2 * np.pi * 40.0 * t)[:, None]                    # interferensi 40 Hz
    warm = t < 300
    G[warm] *= np.linspace(-0.5, 1, warm.sum())[:, None]                # transien pemanasan
    bad = rng.random(n) < 0.2
    G[bad, 1] = -1.0
    G[rng.random(n) < 1e-4, 1] = 2.8e4                                   # kanal 2 rusak
    tj = t.copy()                                                        # jitter cap waktu
    j = rng.random(n) < 0.05
    tj[1:][j[1:]] = tj[:-1][j[1:]]
    os.makedirs(f"{OUT}/uci322", exist_ok=True)
    A = np.column_stack([tj, cX, cE, G])
    with open(f"{OUT}/uci322/ethylene_CO.txt", "w") as fh:
        fh.write("Time (seconds), CO conc (ppm), Ethylene conc (ppm), Sensor readings (16 channels)\n")
        np.savetxt(fh, A, fmt="%.2f", delimiter=" ")


def make_322_cache(T=42000.0):
    """Cache 1 Hz panjang penuh (langsung dari model) untuk Bagian 1.4-1.5, 2, dan 3."""
    fs = 1.0
    cX, cE = setpoints(T, fs)
    G, _ = sensors_322(cX, cE, fs)
    G = G * 1000.0 * (1 + 0.002 * rng.normal(size=G.shape))
    G[:, 1] = np.abs(G[:, 1]) * (rng.random(len(G)) > 0.2) - 0.5           # kanal 2 rusak
    os.makedirs(CACHE, exist_ok=True)
    info = dict(note="SINTETIS", n_duplicate=0, n_skipped=0)
    np.savez_compressed(f"{CACHE}/uci322_CO_1hz.npz", t=np.arange(len(cX)) / fs, cX=cX, cE=cE,
                        G=G, header="SINTETIS", info=json.dumps(info))


def make_308():
    """58 pengukuran x 16 sensor x 7500 titik (25 Hz). Masukan u: paparan ~3 menit dengan
    modulasi napas f_b = 0,075 Hz, lalu udara bersih. Sensor orde satu: tau_i y' = K_i u - y."""
    fs, N = 25.0, 7500
    t = np.arange(N) / fs
    tau = rng.uniform(15, 60, 16)
    K = rng.uniform(0.3, 2.0, 16)
    TRUE["308"] = dict(tau=tau.tolist(), K=K.tolist(), fb=0.075)
    rows, meta = [], []
    for e in range(58):
        conc = rng.choice([0.5, 1.0, 2.0])
        gas = rng.choice(["ethanol", "acetone", "mix"])
        start = 10.0
        pump = 0.5 * (1 + np.sign(np.sin(2 * np.pi * 0.075 * (t - start))))
        u = np.where((t > start) & (t < start + 180), pump, 0.0) * conc
        a = np.exp(-1 / (fs * 40))
        ch = np.zeros(N)
        for i in range(1, N):                                            # chamber 70 ml
            ch[i] = a * ch[i - 1] + (1 - a) * u[i] * 6
        Y = np.zeros((N, 16))
        for i in range(N - 1):
            Y[i + 1] = Y[i] + (1 / fs) / tau * (K * ch[i] - Y[i])
        Y += 0.003 * rng.normal(size=Y.shape)
        for s in range(16):
            meta.append((e + 1, gas, conc, s + 1))
            rows.append(Y[:, s])
    os.makedirs(f"{OUT}/uci308", exist_ok=True)
    with gzip.open(f"{OUT}/uci308/rawdata.csv.gz", "wt") as fh:
        fh.write("exp,gas,conc,sensor," + ",".join(f"dR_t{i + 1}" for i in range(N)) + "\n")
        for (e, g, c, s), r in zip(meta, rows):
            fh.write(f"{e},{g},{c},{s}," + ",".join(f"{v:.5f}" for v in r) + "\n")


def make_270():
    """10 batch, 6 gas, 16 sensor x 8 fitur; dR = a_s(b) c^beta_s dengan a_s bergeser (drift)."""
    os.makedirs(f"{OUT}/uci270", exist_ok=True)
    beta = rng.uniform(0.4, 0.9, (6, 16))
    alpha = rng.uniform(6, 9, (6, 16))
    for b in range(1, 11):
        drift = 0.08 * (b - 1) * rng.uniform(0.5, 1.5, 16) - 0.02 * (b - 1) ** 1.3
        with open(f"{OUT}/uci270/batch{b}.dat", "w") as fh:
            for _ in range(rng.integers(150, 300)):
                g = rng.integers(1, 7)
                c = float(rng.choice([2.5, 5, 10, 25, 50, 100, 200]))
                lnR = alpha[g - 1] + drift + beta[g - 1] * np.log(c) + 0.05 * rng.normal(size=16)
                dR = np.exp(lnR)
                feats = []
                for s in range(16):
                    f = [dR[s], dR[s] / 1e4, dR[s] * 1e-3, dR[s] * 1e-2, dR[s] * 1e-1,
                         -dR[s] * 1e-3, -dR[s] * 1e-2, -dR[s] * 1e-1]
                    feats += f
                fh.write(f"{g};{c:.6f} " + " ".join(f"{i + 1}:{v:.6f}" for i, v in enumerate(feats)) + "\n")


if __name__ == "__main__":
    make_322_raw()
    make_322_cache()
    make_308()
    make_270()
    json.dump({k: {kk: (np.asarray(vv).tolist() if not isinstance(vv, float) else vv)
                   for kk, vv in v.items()} for k, v in TRUE.items()},
              open(f"{OUT}/TRUE_PARAMS.json", "w"), indent=1)
    print("data sintetis dibuat di", OUT, "dan", CACHE)

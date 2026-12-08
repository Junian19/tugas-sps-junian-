"""
data_uci.py - Pembaca tiga dataset UCI untuk EAS + pembuatan cache 1 Hz UCI 322.

Struktur folder (variabel lingkungan EAS_DATA):
    $EAS_DATA/uci322/ethylene_CO.txt, ethylene_methane.txt
    $EAS_DATA/uci308/rawdata.csv.gz, features.csv
    $EAS_DATA/uci270/batch1.dat ... batch10.dat

Jika kit starter resmi (eas_data.py) tersedia, PAKAI pembaca resminya dan salin
hanya bagian yang belum ada (mis. grid seragam & desimasi) ke dalam fungsi TODO-nya.

Jalankan:  python data_uci.py           -> mencetak ukuran ketiga dataset
           python data_uci.py --cache   -> membangun cache 1 Hz UCI 322 (Bagian 1.3)
"""
import os
import sys
import glob
import json
import numpy as np
import sps_dsp as d

DATA = os.environ.get("EAS_DATA", "data")
CACHE_DIR = os.environ.get("EAS_CACHE", "cache")
FILES_322 = {"CO": "ethylene_CO.txt", "CH4": "ethylene_methane.txt"}

# Desain filter anti-aliasing dua tahap 100 -> 10 -> 1 Hz (dibenarkan di Bagian 1.3)
STAGE1 = dict(numtaps=121, cutoff=3.0, fs=100.0, q=10)   # pita henti mulai ~4,4 Hz < 5 Hz
STAGE2 = dict(numtaps=121, cutoff=0.3, fs=10.0, q=10)    # pita henti mulai ~0,44 Hz < 0,5 Hz


def aa_filters():
    h1 = d.fir_design(STAGE1["numtaps"], STAGE1["cutoff"], STAGE1["fs"])
    h2 = d.fir_design(STAGE2["numtaps"], STAGE2["cutoff"], STAGE2["fs"])
    return h1, h2


# ------------------------------------------------------------------ UCI 322
def load_322(gas="CO", path=None, nrows=None):
    """Kolom: waktu (s), set point gas X (CO/CH4, ppm), set point etilena (ppm), 16 konduktansi.
    PERIKSA baris judul berkas asli: jika urutan kolom berbeda, ubah indeks di bawah."""
    import pandas as pd
    path = path or os.path.join(DATA, "uci322", FILES_322[gas])
    with open(path) as fh:
        header = fh.readline().strip()
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, nrows=nrows, dtype=np.float64)
    A = df.to_numpy()
    return dict(header=header, t=A[:, 0], cX=A[:, 1], cE=A[:, 2],
                S=A[:, 3:19].astype(np.float32), gas=gas)


def uniform_grid(t, X, fs=100.0):
    """Bagian 1.1: buang cap waktu duplikat lalu interpolasi linear ke grid seragam.
    Mengembalikan (t_grid, X_grid, info) dengan jumlah duplikat dan cap waktu terlewat."""
    dt = np.diff(t)
    Ts = 1.0 / fs
    n_dup = int(np.sum(dt <= 0.25 * Ts))
    n_skip = int(np.sum(dt >= 1.5 * Ts))
    hist = {f"{v:.2f}": int(c) for v, c in zip(*np.unique(np.round(dt[:200000], 2), return_counts=True))}
    keep = np.r_[True, dt > 0.25 * Ts]
    t_u = t[keep]
    tg = np.arange(np.ceil(t_u[0] * fs) / fs, t_u[-1], Ts)
    Xg = np.empty((len(tg),) + X.shape[1:], dtype=np.float64)
    if X.ndim == 1:
        Xg[:] = np.interp(tg, t_u, X[keep])
    else:
        for c in range(X.shape[1]):
            Xg[:, c] = np.interp(tg, t_u, X[keep, c])
    info = dict(n_samples=int(len(t)), n_duplicate=n_dup, n_skipped=n_skip,
                n_grid=int(len(tg)), dt_hist_first_200k=hist)
    return tg, Xg, info


def hold_at(t_src, v_src, t_new):
    """Set point bersifat tangga: ambil nilai terakhir yang berlaku (bukan interpolasi/filter)."""
    idx = np.searchsorted(t_src, t_new, side="right") - 1
    return v_src[np.clip(idx, 0, len(v_src) - 1)]


def cache_322(gas="CO", out=None, verbose=True):
    """Bagian 1.3: grid 100 Hz -> FIR + desimasi 10 -> FIR + desimasi 10 -> cache 1 Hz (.npz)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    out = out or os.path.join(CACHE_DIR, f"uci322_{gas}_1hz.npz")
    D = load_322(gas)
    h1, h2 = aa_filters()
    t = D["t"]
    G1 = []
    info = None
    for c in range(16):
        tg, xg, inf_c = uniform_grid(t, D["S"][:, c].astype(np.float64))
        info = info or inf_c
        y10 = d.decimate_fir(xg, STAGE1["q"], h1)
        y1 = d.decimate_fir(y10, STAGE2["q"], h2)
        G1.append(y1)
        if verbose:
            print(f"  kanal {c + 1:2d}: {len(xg)} -> {len(y10)} -> {len(y1)} sampel")
    G1 = np.stack(G1, axis=1)
    t1 = tg[::100][:len(G1)]
    cX = hold_at(t, D["cX"], t1)
    cE = hold_at(t, D["cE"], t1)
    np.savez_compressed(out, t=t1, cX=cX, cE=cE, G=G1, header=D["header"],
                        info=json.dumps(info))
    if verbose:
        print("cache disimpan:", out, G1.shape, "| info grid:", info)
    return out


def load_cache_322(gas="CO", path=None):
    path = path or os.path.join(CACHE_DIR, f"uci322_{gas}_1hz.npz")
    Z = np.load(path, allow_pickle=False)
    return dict(t=Z["t"], cX=Z["cX"], cE=Z["cE"], G=Z["G"], info=json.loads(str(Z["info"])))


# ------------------------------------------------------------------ UCI 308
def load_308(path=None):
    """rawdata.csv.gz: 58 pengukuran x 16 sensor, deret dR/R0 7500 titik (25 Hz, 300 s).
    Pembaca ini fleksibel: kolom deret = kolom numerik terakhir sebanyak 7500; sisanya metadata.
    Mengembalikan dict: samples (list of dict: key, meta, Y (7500,16)), fs, columns."""
    import pandas as pd
    path = path or os.path.join(DATA, "uci308", "rawdata.csv.gz")
    df = pd.read_csv(path)
    ncol = df.shape[1]
    n_series = 7500 if ncol > 7500 else ncol
    meta_cols = list(df.columns[:ncol - n_series])
    series = df.iloc[:, ncol - n_series:].to_numpy(float)
    key_col = next((c for c in ("exp", "sample", "Sample", "measurement") if c in meta_cols),
                   meta_cols[0] if meta_cols else None)
    sens_col = next((c for c in ("sensor", "Sensor") if c in meta_cols), None)
    samples = []
    if key_col is None:                       # tanpa metadata: anggap tiap 16 baris = 1 sampel
        for i in range(0, len(series), 16):
            samples.append(dict(key=str(i // 16), meta={}, Y=series[i:i + 16].T))
    else:
        for key, grp in df.groupby(key_col, sort=False):
            g = grp.sort_values(sens_col) if sens_col else grp
            Y = series[g.index.to_numpy()].T
            meta = {c: (g[c].iloc[0].item() if hasattr(g[c].iloc[0], "item") else g[c].iloc[0])
                    for c in meta_cols if c != sens_col}
            samples.append(dict(key=str(key), meta=meta, Y=Y))
    return dict(samples=samples, fs=25.0, columns=meta_cols, path=path)


def load_308_features(path=None):
    import pandas as pd
    path = path or os.path.join(DATA, "uci308", "features.csv")
    return pd.read_csv(path)


# ------------------------------------------------------------------ UCI 270
def load_270(folder=None):
    """batchK.dat (libsvm): 'kelas;konsentrasi 1:v1 ... 128:v128'. 16 sensor x 8 fitur.
    Mengembalikan X (N,128), gas (N,), conc (N,), batch (N,)."""
    folder = folder or os.path.join(DATA, "uci270")
    X, gas, conc, batch = [], [], [], []
    files = sorted(glob.glob(os.path.join(folder, "batch*.dat")),
                   key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit())))
    for f in files:
        b = int("".join(ch for ch in os.path.basename(f) if ch.isdigit()))
        for line in open(f):
            parts = line.split()
            if not parts:
                continue
            g, c = parts[0].split(";")
            row = np.zeros(128)
            for kv in parts[1:]:
                k, v = kv.split(":")
                row[int(k) - 1] = float(v)
            X.append(row)
            gas.append(int(float(g)))
            conc.append(float(c))
            batch.append(b)
    return dict(X=np.array(X), gas=np.array(gas), conc=np.array(conc), batch=np.array(batch))


GAS_270 = {1: "etanol", 2: "etilena", 3: "amonia", 4: "asetaldehida", 5: "aseton", 6: "toluena"}


if __name__ == "__main__":
    if "--cache" in sys.argv:
        for g in ("CO", "CH4"):
            if os.path.exists(os.path.join(DATA, "uci322", FILES_322[g])):
                cache_322(g)
        sys.exit()
    for g, fn in FILES_322.items():
        p = os.path.join(DATA, "uci322", fn)
        if os.path.exists(p):
            D = load_322(g)
            print(f"UCI 322 {fn}: {len(D['t'])} baris, header: {D['header'][:90]}")
    if os.path.exists(os.path.join(DATA, "uci308", "rawdata.csv.gz")):
        R = load_308()
        print(f"UCI 308: {len(R['samples'])} pengukuran, Y {R['samples'][0]['Y'].shape}, "
              f"metadata: {R['columns']}")
    if glob.glob(os.path.join(DATA, "uci270", "batch*.dat")):
        B = load_270()
        print(f"UCI 270: {B['X'].shape[0]} sampel x {B['X'].shape[1]} fitur, "
              f"batch {sorted(set(B['batch'].tolist()))}, jumlah per kelas {np.bincount(B['gas'])[1:].tolist()}")

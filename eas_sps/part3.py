"""
part3.py - Bagian 3 (P2): menaksir konsentrasi chamber dari jendela respons sensor,
dengan residual fisika pers. (5) sebagai regularisasi (parameter Bagian 2 dibekukan).

    python part3.py                          # grid lengkap 3 fraksi x 5 lambda x 3 seed + baseline
    python part3.py --fracs 1 --lams 0 0.1 --seeds 2026   # uji cepat
    python part3.py --residual-on-test       # residual juga dievaluasi pada masukan uji (tanpa label)

Aturan kejujuran yang diterapkan:
  * label uji TIDAK dipakai untuk pelatihan, pemilihan lambda, atau early stopping;
  * validasi = 20 % terakhir rentang latih [1200, 24000) s;
  * label diambil sebagai blok 200 s berurutan, bukan titik acak.
"""
import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sps_dsp as d
from physics import MOXArray
import common as cm

FIG, RES = "figs", "results"
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


class Estimator(nn.Module):
    """f_phi: jendela 2H+1 detik x C sensor -> c_hat (2) >= 0 (ternormalisasi)."""

    def __init__(self, C, H, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear((2 * H + 1) * C, hidden), nn.GELU(),
                                 nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, xw):
        return nn.functional.softplus(self.net(xw))


def load_physics(C):
    ck = torch.load(f"{RES}/part2_model.pt", weights_only=False)
    m = MOXArray(C, tau_min=1.0, symmetric=ck["symmetric"])
    m.load_state_dict(ck["state"])
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


def label_blocks(idx, frac, rng, block=200):
    """Pilih blok 200 s berurutan secara acak sampai fraksi label tercapai."""
    if frac >= 1:
        return idx.copy()
    nb = len(idx) // block
    k = max(1, int(round(frac * nb)))
    chosen = rng.choice(nb, k, replace=False)
    return np.concatenate([idx[b * block:(b + 1) * block] for b in sorted(chosen)])


def windows(Y, centers, H):
    off = torch.arange(-H, H + 1)
    return Y[centers[:, None] + off[None, :]]                 # (B, 2H+1, C)


def lag_xcorr(true, est, maxlag=60):
    lags, r = d.xcorr(est, true, maxlag)
    return int(lags[np.argmax(r)])                             # > 0: estimasi tertunda


def metrics(c_true_ppm, c_est_ppm):
    rmse = np.sqrt(((c_true_ppm - c_est_ppm) ** 2).mean(0))
    r2 = cm.r2(c_true_ppm, c_est_ppm)
    lag = [lag_xcorr(c_true_ppm[:, g], c_est_ppm[:, g]) for g in range(2)]
    return rmse.tolist(), r2.tolist(), lag


def run_one(D, phys, ydot, frac, lam, seed, H, iters, res_on_test, verbose=False):
    cm.set_seed(seed)
    rng = np.random.default_rng(seed)
    Y = torch.tensor(D["y"], dtype=torch.float32)
    Yd = torch.tensor(ydot, dtype=torch.float32)
    Cn = torch.tensor(D["c"], dtype=torch.float32)
    n = len(Y)
    tr_idx = np.where(D["tr"])[0]
    tr_idx = tr_idx[(tr_idx >= H) & (tr_idx < n - H)]
    n_val = int(0.2 * len(tr_idx))
    fit_idx, val_idx = tr_idx[:-n_val], tr_idx[-n_val:]
    lab_idx = torch.tensor(label_blocks(fit_idx, frac, rng))
    col_pool = fit_idx
    if res_on_test:
        te = np.where(D["te"])[0]
        col_pool = np.r_[fit_idx, te[(te >= H) & (te < n - H)]]
    col_pool = torch.tensor(col_pool)
    val_t = torch.tensor(val_idx)
    ones = torch.ones(Y.shape[1])
    model = Estimator(Y.shape[1], H)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    best, best_state, hist = np.inf, None, []
    for it in range(iters):
        bl = lab_idx[torch.randint(len(lab_idx), (256,))]
        loss_d = ((model(windows(Y, bl, H)) - Cn[bl]) ** 2).mean()
        loss = loss_d
        loss_r = torch.tensor(0.0)
        if lam > 0:
            bc = col_pool[torch.randint(len(col_pool), (512,))]
            ch = model(windows(Y, bc, H))
            r = phys.residual(Y[bc], Yd[bc], ch[:, 0], ch[:, 1], y_scale=ones)
            loss_r = (r ** 2).mean()
            loss = loss_d + lam * loss_r
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0 or it == iters - 1:
            with torch.no_grad():
                v = ((model(windows(Y, val_t, H)) - Cn[val_t]) ** 2).mean().item()
            hist.append((it, loss_d.item(), loss_r.item(), v))
            if v < best:
                best, best_state = v, {k: x.clone() for k, x in model.state_dict().items()}
            if verbose:
                print(f"     it {it:4d} Ld={loss_d.item():.4f} Lr={loss_r.item():.4f} val={v:.4f}")
    model.load_state_dict(best_state)
    te = np.where(D["te"])[0]
    te = te[(te >= H) & (te < n - H)]
    with torch.no_grad():
        est = model(windows(Y, torch.tensor(te), H)).numpy() * D["scale"]
    return est, te, dict(val_mse=best, hist=hist)


def physics_only(D, phys, ydot, H):
    """Baseline (a): minimalkan sum_i r_i^2 terhadap c >= 0 titik demi titik, tanpa jaringan."""
    te = np.where(D["te"])[0]
    te = te[(te >= H) & (te < len(D["y"]) - H)]
    Y = torch.tensor(D["y"][te], dtype=torch.float32)
    Yd = torch.tensor(ydot[te], dtype=torch.float32)
    theta = torch.full((len(te), 2), -2.0, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.05)
    ones = torch.ones(Y.shape[1])
    for it in range(1500):
        c = nn.functional.softplus(theta)
        loss = (phys.residual(Y, Yd, c[:, 0], c[:, 1], y_scale=ones) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return nn.functional.softplus(theta).detach().numpy() * D["scale"], te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gas", default="CO")
    ap.add_argument("--fracs", type=float, nargs="+", default=[1.0, 0.1, 0.03])
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 1e-3, 1e-2, 1e-1, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    ap.add_argument("--H", type=int, default=20)
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--sg-window", type=int, default=21)
    ap.add_argument("--residual-on-test", action="store_true")
    a = ap.parse_args()

    D = cm.prepare(a.gas)
    phys, ck = load_physics(D["y"].shape[1])
    D = cm.prepare(a.gas, td=ck["td"], tau_c=ck["tau_c"])
    # turunan Savitzky-Golay dari data terukur (Materi 1), per sensor
    ydot = np.stack([d.savgol_filter(D["y"][:, j], a.sg_window, 2, 1, 1.0) for j in range(D["y"].shape[1])], 1)

    # cek skala suku rugi di awal (Lampiran C): L_data vs L_fisika dengan c = label benar
    with torch.no_grad():
        idx = np.where(D["tr"])[0]
        r0 = phys.residual(torch.tensor(D["y"][idx], dtype=torch.float32),
                           torch.tensor(ydot[idx], dtype=torch.float32),
                           torch.tensor(D["c"][idx, 0], dtype=torch.float32),
                           torch.tensor(D["c"][idx, 1], dtype=torch.float32),
                           y_scale=torch.ones(D["y"].shape[1]))
    scale_info = dict(L_phys_at_true_c=float((r0 ** 2).mean()), L_data_var_c=float(D["c"][idx].var(0).mean()))
    print("[3] skala rugi:", scale_info)

    results = {}
    best_key, best_rmse, best_est = None, np.inf, None
    for frac in a.fracs:
        for lam in a.lams:
            key = f"{frac:g}_{lam:g}"
            runs = []
            t0 = time.time()
            for s in a.seeds:
                est, te, info = run_one(D, phys, ydot, frac, lam, s, a.H, a.iters, a.residual_on_test)
                rm, r2, lag = metrics(D["c_ppm"][te], est)
                runs.append((rm, r2, lag, info["val_mse"]))
                if s == a.seeds[0] and info["val_mse"] < best_rmse:          # pilih via VALIDASI
                    best_key, best_rmse, best_est = key, info["val_mse"], (est, te)
            R = np.array([r[0] for r in runs])
            Q = np.array([r[1] for r in runs])
            L = np.array([r[2] for r in runs])
            results[key] = dict(rmse_ppm=R.mean(0).tolist(), rmse_ppm_std=R.std(0).tolist(),
                                r2=Q.mean(0).tolist(), r2_std=Q.std(0).tolist(),
                                lag_s=L.mean(0).tolist(), val_mse=[r[3] for r in runs], seeds=a.seeds)
            print(f"   frac={frac:<5g} lam={lam:<6g} RMSE CO={R[:, 0].mean():6.1f}±{R[:, 0].std():5.1f} "
                  f"C2H4={R[:, 1].mean():5.2f}±{R[:, 1].std():4.2f} ppm  R2={Q.mean(0).round(3)} "
                  f"lag={L.mean(0)} ({time.time() - t0:.0f} s)")
    est_p, te_p = physics_only(D, phys, ydot, a.H)
    rm, r2, lag = metrics(D["c_ppm"][te_p], est_p)
    results["physics_only"] = dict(rmse_ppm=rm, r2=r2, lag_s=lag)
    results["_meta"] = dict(gas=a.gas, H=a.H, sg_window=a.sg_window, residual_on_test=a.residual_on_test,
                            selected_by_validation=best_key, loss_scale=scale_info,
                            residual_normalization="r~_i = tau_i*r_i / s_i (y sudah dibagi s_i), tak berdimensi; "
                                                   "c dinormalisasi dengan skala gas sehingga L_data juga tak berdimensi")
    print(f"   physics_only RMSE={np.round(rm, 2)} R2={np.round(r2, 3)} lag={lag}")
    json.dump(results, open(f"{RES}/part3_results.json", "w"), indent=1)

    # heatmap RMSE (rerata seed) terhadap (fraksi label, lambda)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for g, name in enumerate([a.gas, "C2H4"]):
        Mx = np.array([[results[f"{f:g}_{l:g}"]["rmse_ppm"][g] for l in a.lams] for f in a.fracs])
        im = ax[g].imshow(Mx, cmap="viridis", aspect="auto")
        ax[g].set_xticks(range(len(a.lams)), [f"{l:g}" for l in a.lams])
        ax[g].set_yticks(range(len(a.fracs)), [f"{f:g}" for f in a.fracs])
        ax[g].set_xlabel("lambda")
        ax[g].set_ylabel("fraksi label")
        ax[g].set_title(f"RMSE {name} (ppm), baseline fisika={rm[g]:.1f}")
        for i in range(Mx.shape[0]):
            for j in range(Mx.shape[1]):
                ax[g].text(j, i, f"{Mx[i, j]:.1f}", ha="center", va="center", color="w", fontsize=8)
        plt.colorbar(im, ax=ax[g])
    plt.tight_layout()
    plt.savefig(f"{FIG}/p3_rmse_heatmap.png", dpi=150)
    plt.close()

    # plot 1200 s sebenarnya vs estimasi (konfigurasi terbaik menurut VALIDASI)
    est, te = best_est
    k0 = len(te) // 3
    sl = slice(k0, k0 + 1200)
    fig, ax = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
    for g, name in enumerate([a.gas, "C2H4"]):
        ax[g].plot(D["t"][te[sl]], D["c_ppm"][te[sl], g], "k", lw=1, label="sebenarnya (chamber)")
        ax[g].plot(D["t"][te[sl]], est[sl, g], "C1", lw=1, label=f"PINN {best_key}")
        ax[g].plot(D["t"][te_p[sl]], est_p[sl, g], "C2", lw=0.6, alpha=0.7, label="inversi fisika")
        ax[g].set_ylabel(f"{name} (ppm)")
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("waktu (s)")
    plt.tight_layout()
    plt.savefig(f"{FIG}/p3_true_vs_est.png", dpi=150)
    plt.close()
    print("selesai ->", f"{RES}/part3_results.json  (konfigurasi terpilih validasi: {best_key})")


if __name__ == "__main__":
    main()

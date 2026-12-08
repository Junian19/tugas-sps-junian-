"""
part4.py - Bagian 4 (P3): PINN waktu-kontinu untuk UCI 308 dengan masukan laten bersama u(t).

    python part4.py                       # 3 sampel berbeda kelas (otomatis), tau_min = 1 s
    python part4.py --samples 0 7 20 --tau-min 2 --iters 3000

Model (pers. 4):  tau_i dy_i/dt = K_i u(t) - y_i,  u >= 0 laten, sama untuk 16 sensor.
Turunan dy/dt dihitung EKSAK dengan torch.autograd.grad pada titik kolokasi acak (baru tiap iterasi).
Ambiguitas ditangani dengan: u = softplus(.) >= 0, K_1 = 1 saat latih lalu dilaporkan dengan
skala max u = 1, serta batas bawah tau_i >= tau_min.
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
import data_uci as du
import common as cm

FIG, RES = "figs", "results"
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
FS_IN, Q = 25.0, 5
FS = FS_IN / Q


def preprocess(Y):
    """4.1: FIR anti-aliasing (fc 1,5 Hz < Nyquist baru 2,5 Hz) lalu desimasi 25 -> 5 Hz,
    koreksi baseline (rerata 5 s awal) dan normalisasi per sensor dengan maks |y|
    (bukan z-score: model y' = (Ku - y)/tau mensyaratkan y = 0 saat u = 0)."""
    h = d.fir_design(101, 1.5, FS_IN)
    Z = np.stack([d.decimate_fir(Y[:, s], Q, h) for s in range(Y.shape[1])], 1)
    Z = Z - Z[:int(5 * FS)].mean(0)
    sc = np.abs(Z).max(0)
    return Z / sc, sc


class FourierNet(nn.Module):
    """t (detik) -> [y_1..y_16, u]. Embedding Fourier: harmonik f_b, frekuensi rendah, dan acak."""

    def __init__(self, T, fb, n_out=17, hidden=96, n_rand=16, seed=cm.SEED):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        cyc = [fb * T * k for k in (1, 2, 3)] + [0.5 * k for k in range(1, 13)]
        cyc += (torch.randn(n_rand, generator=g).abs() * 10).tolist()
        self.register_buffer("B", torch.tensor(cyc, dtype=torch.float32))
        self.T = T
        nf = 2 * len(cyc) + 1
        self.mlp = nn.Sequential(nn.Linear(nf, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, n_out))

    def forward(self, t):
        tn = t / self.T                                       # waktu dinormalisasi ke [0, 1]
        z = 2 * np.pi * tn * self.B
        return self.mlp(torch.cat([torch.sin(z), torch.cos(z), tn], dim=-1))


class PINN308(nn.Module):
    def __init__(self, T, fb, C=16, tau_min=1.0):
        super().__init__()
        self.net = FourierNet(T, fb, C + 1)
        self.tau_min = tau_min
        self.log_tau = nn.Parameter(torch.full((C,), np.log(20.0)))
        self.log_K_rest = nn.Parameter(torch.zeros(C - 1))    # K_1 = 1 tetap
        self.C = C

    def tau(self):
        return self.tau_min + torch.exp(self.log_tau)

    def K(self):
        return torch.exp(torch.cat([torch.zeros(1), self.log_K_rest]))

    def forward(self, t):
        o = self.net(t)
        return o[:, :self.C], nn.functional.softplus(o[:, self.C])

    def residual(self, tc):
        """r_i = tau_i dy_i/dt - (K_i u - y_i), dy/dt lewat torch.autograd.grad (satu panggilan
        ter-batch untuk ke-16 keluaran)."""
        tc = tc.requires_grad_(True)
        y, u = self.forward(tc)
        eye = torch.eye(self.C).unsqueeze(1).expand(self.C, len(tc), self.C)
        dy = torch.autograd.grad(y, tc, grad_outputs=eye, create_graph=True,
                                 is_grads_batched=True)[0][..., 0].T          # (Nc, C)
        return self.tau() * dy - (self.K() * u[:, None] - y)


def estimate_fb(Yn, t):
    sel = (t >= 40) & (t < 170)
    seg = Yn[sel] - Yn[sel].mean(0)
    w = d.window("hann", sel.sum())
    fr = np.arange(0.04, 0.12, 0.0005)
    X = np.abs(d.dft_at((seg * w[:, None]).T, fr, FS)).mean(0)
    return float(fr[np.argmax(X)])


def fit_sample(S, tau_min, iters, lam, seed, verbose=True):
    cm.set_seed(seed)
    Yn, sc = preprocess(S["Y"])
    t = np.arange(len(Yn)) / FS
    T = float(t[-1])
    fb = estimate_fb(Yn, t)
    model = PINN308(T, fb, Yn.shape[1], tau_min)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    td = torch.tensor(t, dtype=torch.float32)[:, None]
    Yt = torch.tensor(Yn, dtype=torch.float32)
    t0 = time.time()
    for it in range(iters):
        yhat, _ = model(td)
        Ld = ((yhat - Yt) ** 2).mean()
        tc = torch.rand(512, 1) * T                            # kolokasi acak baru tiap iterasi
        Lr = (model.residual(tc) ** 2).mean()
        w = lam * min(1.0, it / (0.2 * iters))                 # pemanasan bobot fisika
        loss = Ld + w * Lr
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and (it % 500 == 0 or it == iters - 1):
            print(f"     it {it:5d} Ldata={Ld.item():.5f} Lfisika={Lr.item():.5f} ({time.time() - t0:.0f} s)")
    with torch.no_grad():
        yhat, u = model(td)
    yhat, u = yhat.numpy(), u.numpy()
    s = u.max()
    u_n = u / s
    K = model.K().detach().numpy() * s                         # skala dilaporkan: max u = 1
    tau = model.tau().detach().numpy()
    # 4.5 validasi frekuensi pada komponen lolos-tinggi jendela paparan
    bh, ah = d.butter(3, 0.07, FS, "highpass")
    yh = d.filtfilt(bh, ah, Yn)
    uh = d.filtfilt(bh, ah, u_n)
    on = np.where(u_n > 0.05)[0]
    # jendela paparan; 30 s awal dibuang (transien besar bocor ke bin f_b), tren linear dibuang
    ex = slice(on[0] + int(30 * FS), on[-1] - int(5 * FS)) if len(on) > 60 * FS else slice(None)
    tt = t[ex]
    n_ex = len(tt)

    def detr(x):
        A = np.column_stack([np.ones(n_ex), tt])
        return x - A @ np.linalg.lstsq(A, x, rcond=None)[0]

    w = d.window("hann", n_ex)
    Yf = d.dft_at((detr(yh[ex]) * w[:, None]).T, [fb], FS)[:, 0]
    Uf = d.dft_at(detr(uh[ex]) * w, [fb], FS)[0]
    ratio_m = np.abs(Yf) / (K * np.abs(Uf))
    wt = 2 * np.pi * fb * tau
    ratio_t = 1 / np.sqrt(1 + wt ** 2)
    phase_m = np.angle(Yf / Uf)
    phase_t = -np.arctan(wt)
    return dict(t=t, Yn=Yn, yhat=yhat, u=u_n, out=dict(
        tau=tau.tolist(), K=K.tolist(), fb=fb, ratio_measured=ratio_m.tolist(), ratio_theory=ratio_t.tolist(),
        phase_measured_rad=phase_m.tolist(), phase_theory_rad=phase_t.tolist(),
        r2_fit=cm.r2(Yn, yhat).tolist(), tau_min=tau_min, exposure_window_s=[float(t[ex][0]), float(t[ex][-1])],
        meta=S["meta"]))


def pick_samples(R, n=3):
    """Pilih n sampel dari kelas berbeda memakai kolom metadata kelas yang tersedia."""
    keys = ("gas", "class", "lab", "label", "Gas", "Class")
    col = next((k for k in keys if k in R["samples"][0]["meta"]), None)
    if col is None:
        return list(range(n))
    seen, out = set(), []
    for i, S in enumerate(R["samples"]):
        v = S["meta"][col]
        if v not in seen:
            seen.add(v)
            out.append(i)
        if len(out) == n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, nargs="+", default=None)
    ap.add_argument("--tau-min", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lam", type=float, default=1.0)
    a = ap.parse_args()
    R = du.load_308()
    idx = a.samples or pick_samples(R)
    res, fits = {}, []
    for i in idx:
        S = R["samples"][i]
        label = f"{S['key']}_" + "_".join(str(v) for v in S["meta"].values())[:40]
        print(f"[4] sampel {label}")
        F = fit_sample(S, a.tau_min, a.iters, a.lam, cm.SEED)
        res[label] = F["out"]
        fits.append((label, F))
        o = F["out"]
        print(f"   fb={o['fb']:.4f} Hz, R2 rerata={np.mean(o['r2_fit']):.3f}, "
              f"tau={np.round(o['tau'], 1)}")
    taus = np.array([v["tau"] for v in res.values()])
    cv = (taus.std(0) / taus.mean(0)).tolist()
    res["_summary"] = dict(tau_mean=taus.mean(0).tolist(), tau_cv=cv, tau_min=a.tau_min,
                           note="CV tinggi = tau sulit diidentifikasi dari satu pengukuran")
    json.dump(res, open(f"{RES}/part4_results.json", "w"), indent=1)
    print("   CV tau antar-sampel:", np.round(cv, 2))

    label, F = fits[0]
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax[0].plot(F["t"], F["u"], "k")
    ax[0].set_ylabel("u(t) (maks = 1)")
    ax[0].set_title(f"UCI 308 {label}")
    for j in (0, 5, 10, 15):
        l, = ax[1].plot(F["t"], F["Yn"][:, j], lw=0.8, label=f"S{j + 1} data")
        ax[1].plot(F["t"], F["yhat"][:, j], "--", c=l.get_color(), lw=1)
    ax[1].set_ylabel("y ternormalisasi")
    ax[1].set_xlabel("waktu (s)")
    ax[1].legend(fontsize=7, ncol=4)
    plt.tight_layout()
    plt.savefig(f"{FIG}/p4_u_and_fit.png", dpi=150)
    plt.close()

    plt.figure(figsize=(4.5, 4))
    for label, F in fits:
        plt.scatter(F["out"]["ratio_theory"], F["out"]["ratio_measured"], s=14, label=label[:20])
    lim = [0, max(1e-3, max(max(F["out"]["ratio_theory"] + F["out"]["ratio_measured"]) for _, F in fits)) * 1.1]
    plt.plot(lim, lim, "k:")
    plt.xlabel("1/sqrt(1+(2 pi fb tau)^2)")
    plt.ylabel("|Y(fb)| / (K |U(fb)|) terukur")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{FIG}/p4_freq_validation.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 3))
    for k, (label, F) in enumerate(fits):
        plt.plot(np.arange(1, 17) + 0.2 * k, F["out"]["tau"], "o", label=label[:20])
    plt.xlabel("sensor")
    plt.ylabel("tau (s)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{FIG}/p4_tau_stability.png", dpi=150)
    plt.close()
    print("selesai ->", f"{RES}/part4_results.json")


if __name__ == "__main__":
    main()

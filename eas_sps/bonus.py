"""
bonus.py - Bagian bonus UCI 270: drift 36 bulan.

    python bonus.py

B.1  tau(alpha) = -Ts / ln(1 - alpha) untuk alpha = 0,001; 0,01; 0,1.
B.2  Decoder fisika per gas: ln dR_s = a_s + delta_s(b) + beta_s ln c,  delta_s(1) = 0,
     delta halus antar-batch (penalti selisih berurutan). Label hanya batch 1-2;
     batch 3-10 hanya memberi fitur (ln c laten diestimasi bersama delta).
B.3  RMSE relatif per batch vs regresi data-saja (ridge ln c ~ ln dR, latih batch 1-2).
"""
import os
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data_uci as du
import common as cm

FIG, RES = "figs", "results"
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def rel_rmse(c, chat):
    return float(np.sqrt(np.mean(((chat - c) / c) ** 2)))


def ridge_fit(X, y, alpha=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


def physics_decoder(L, lnc, batch, n_batches=10, smooth=10.0, iters=3000, seed=cm.SEED):
    """L: (N, S) ln dR; lnc: (N,) dengan NaN untuk sampel tanpa label (batch >= 3)."""
    cm.set_seed(seed)
    N, S = L.shape
    lab = ~np.isnan(lnc)
    # inisialisasi a_s, beta_s dari regresi linear di batch 1 (acuan)
    b1 = lab & (batch == 1)
    A = np.column_stack([np.ones(b1.sum()), lnc[b1]])
    coef = np.linalg.lstsq(A, L[b1], rcond=None)[0]                    # (2, S)
    a = torch.tensor(coef[0], dtype=torch.float32, requires_grad=True)
    beta = torch.tensor(np.clip(coef[1], 0.05, None), dtype=torch.float32, requires_grad=True)
    delta_rest = torch.zeros(n_batches - 1, S, requires_grad=True)       # delta(1) = 0 (acuan)
    lnc_free = torch.tensor(np.where(lab, 0.0, np.nanmean(lnc)), dtype=torch.float32, requires_grad=True)
    Lt = torch.tensor(L, dtype=torch.float32)
    lab_t = torch.tensor(lab)
    lnc_lab = torch.tensor(np.nan_to_num(lnc), dtype=torch.float32)
    bi = torch.tensor(batch - 1)
    opt = torch.optim.Adam([a, beta, delta_rest, lnc_free], lr=0.02)
    for it in range(iters):
        delta = torch.cat([torch.zeros(1, S), delta_rest], 0)
        lc = torch.where(lab_t, lnc_lab, lnc_free)
        pred = a + delta[bi] + beta * lc[:, None]
        loss = ((pred - Lt) ** 2).mean() + smooth * ((delta[1:] - delta[:-1]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        delta = torch.cat([torch.zeros(1, S), delta_rest], 0)
        # inversi akhir per sampel (kuadrat terkecil atas sensor): ln c = sum beta (L - a - delta) / sum beta^2
        R = Lt - a - delta[bi]
        lnc_hat = (R * beta).sum(1) / (beta ** 2).sum()
    return lnc_hat.numpy(), delta.numpy(), beta.detach().numpy()


def main():
    B = du.load_270()
    Ts = 1.0
    out = {"B1_tau_samples": {str(al): float(-Ts / np.log(1 - al)) for al in (0.001, 0.01, 0.1)},
           "B1_note": "tau dalam satuan periode cuplik Ts; EMA dengan tau terpanjang paling mendekati nilai tunak",
           "gas_mapping": du.GAS_270, "per_gas": {}}
    print("[B.1]", out["B1_tau_samples"])
    feat_dR = np.arange(16) * 8                                          # fitur pertama tiap sensor = dR
    batches = np.arange(1, 11)
    fig, ax = plt.subplots(1, 1, figsize=(7, 3.5))
    for g in sorted(set(B["gas"])):
        m = B["gas"] == g
        X = B["X"][m][:, feat_dR]
        c = B["conc"][m]
        b = B["batch"][m]
        L = np.log(np.clip(np.abs(X), 1e-3, None))
        train = b <= 2
        lnc = np.where(train, np.log(c), np.nan)
        lnc_hat, delta, beta = physics_decoder(L, lnc, b)
        ridge = ridge_fit(L[train], np.log(c[train]))
        lnc_ridge = ridge(L)
        rows = {}
        for k in batches:
            s = b == k
            if s.sum() == 0:
                continue
            rows[int(k)] = dict(n=int(s.sum()), phys=rel_rmse(c[s], np.exp(lnc_hat[s])),
                                data_only=rel_rmse(c[s], np.exp(lnc_ridge[s])))
        out["per_gas"][du.GAS_270.get(int(g), str(g))] = dict(per_batch=rows,
                                                              delta_mean_per_batch=delta.mean(1).tolist(),
                                                              beta=beta.tolist())
        name = du.GAS_270.get(int(g), str(g))
        ks = sorted(rows)
        l, = ax.plot(ks, [rows[k]["phys"] for k in ks], "o-", ms=3, label=f"{name} fisika")
        ax.plot(ks, [rows[k]["data_only"] for k in ks], "x--", c=l.get_color(), ms=3)
        print(f"[B.2] {name:12s} " + " ".join(f"b{k}:{rows[k]['phys']:.2f}/{rows[k]['data_only']:.2f}" for k in ks))
    ax.set_yscale("log")
    ax.set_xlabel("batch")
    ax.set_ylabel("RMSE relatif")
    ax.set_title("bulat-garis: decoder fisika, silang-putus: data-saja")
    ax.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{FIG}/bonus_rel_rmse.png", dpi=150)
    plt.close()
    json.dump(out, open(f"{RES}/bonus_results.json", "w"), indent=1)
    print("selesai ->", f"{RES}/bonus_results.json")


if __name__ == "__main__":
    main()

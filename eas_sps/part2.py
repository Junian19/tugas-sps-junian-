"""
part2.py - Bagian 2 (P1): identifikasi parameter MOX dengan multiple shooting + BPTT.

    python part2.py                       # model utama + ablasi -> results/part2_metrics.json
    python part2.py --iters 400 --no-ablation   # cepat untuk uji
"""
import os
import json
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from physics import MOXArray
import common as cm

FIG, RES = "figs", "results"
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def g0_init(D):
    clean = D["tr"] & (D["c"].sum(1) < 1e-3)
    return D["y"][clean].mean(0) if clean.sum() > 50 else np.percentile(D["y"][D["tr"]], 5, axis=0)


def train(D, W=120, symmetric=False, iters=800, batch=32, lr=0.03, seed=cm.SEED, verbose=True):
    cm.set_seed(seed)
    y = torch.tensor(D["y"], dtype=torch.float32)
    c = torch.tensor(D["c"], dtype=torch.float32)
    idx = np.where(D["tr"])[0]
    lo, hi = idx[0], idx[-1] - W
    model = MOXArray(y.shape[1], tau_min=1.0, symmetric=symmetric, g0_init=g0_init(D))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    ar = torch.arange(W)
    t0 = time.time()
    for it in range(iters):
        s = torch.randint(lo, hi, (batch,))
        ii = s[:, None] + ar[None, :]                     # (B, W)
        yt = y[ii]                                        # (B, W, C)
        yhat = model.simulate(c[ii, 0], c[ii, 1], yt[:, 0])
        loss = ((yhat - yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and (it % 100 == 0 or it == iters - 1):
            print(f"   it {it:4d}  MSE={loss.item():.4f}  ({time.time() - t0:.0f} s)")
    return model


@torch.no_grad()
def free_run(model, D, mask, seg=1000):
    """Simulasi bebas, diinisialisasi ulang dengan keadaan terukur setiap `seg` detik."""
    y = torch.tensor(D["y"], dtype=torch.float32)
    c = torch.tensor(D["c"], dtype=torch.float32)
    idx = np.where(mask)[0]
    starts = np.arange(idx[0], idx[-1] - seg + 1, seg)
    ii = torch.tensor(starts)[:, None] + torch.arange(seg)[None, :]
    yhat = model.simulate(c[ii, 0], c[ii, 1], y[ii[:, 0]])
    return y[ii].reshape(-1, y.shape[1]).numpy(), yhat.reshape(-1, y.shape[1]).numpy(), starts


def evaluate(model, D):
    ytr, ptr, _ = free_run(model, D, D["tr"])
    yte, pte, starts = free_run(model, D, D["te"])
    return cm.r2(ytr, ptr), cm.r2(yte, pte), (yte, pte, starts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gas", default="CO")
    ap.add_argument("--W", type=int, default=120)
    ap.add_argument("--W-alt", type=int, nargs=2, default=[60, 300])
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()

    D = cm.prepare(a.gas)
    print(f"[2] td={D['td']:.1f} s, tau_c={D['tau_c']} s, sensor={len(D['channels'])}")
    model = train(D, W=a.W, iters=a.iters)
    r2tr, r2te, (yte, pte, starts) = evaluate(model, D)
    P = model.summary()
    out = dict(channels=D["channels"], r2_train=r2tr.tolist(), r2_test=r2te.tolist(),
               tau_up=P["tau_up"], tau_down=P["tau_down"],
               beta=(np.array(P["beta"]) * D["sd"]).tolist(),            # beta dalam satuan ln G
               kX_per_ppm=(np.array(P["kX"]) / D["scale"][0]).tolist(),
               kE_per_ppm=(np.array(P["kE"]) / D["scale"][1]).tolist(),
               g0=(np.array(P["g0"]) * D["sd"] + D["mu"]).tolist(),
               config=dict(W=a.W, iters=a.iters, td=D["td"], tau_c=D["tau_c"], seed=cm.SEED))
    for ch, a1, b1, tu, td in zip(D["channels"], r2tr, r2te, P["tau_up"], P["tau_down"]):
        print(f"   {ch:5s} R2 latih={a1:6.3f} uji={b1:6.3f}  tau+={tu:6.1f}  tau-={td:6.1f}")
    torch.save(dict(state=model.state_dict(), symmetric=False, td=D["td"], tau_c=D["tau_c"],
                    channels=D["channels"]), f"{RES}/part2_model.pt")

    # figur: satu potongan uji 1000 s
    k = len(starts) // 2
    sl = slice(k * 1000, (k + 1) * 1000)
    tt = D["t"][starts[k]:starts[k] + 1000]
    worst = np.argsort(r2te)[:2].tolist()
    show = sorted(set([0, 4, 8] + worst))
    fig, ax = plt.subplots(len(show), 1, figsize=(8, 1.6 * len(show)), sharex=True)
    for a_, j in zip(np.atleast_1d(ax), show):
        a_.plot(tt, yte[sl, j], "k", lw=1, label="terukur")
        a_.plot(tt, pte[sl, j], "C1--", lw=1, label="simulasi")
        a_.set_ylabel(f"{D['channels'][j]}\nR2={r2te[j]:.2f}", fontsize=8)
    np.atleast_1d(ax)[0].legend(fontsize=8)
    np.atleast_1d(ax)[-1].set_xlabel("waktu (s)")
    plt.tight_layout()
    plt.savefig(f"{FIG}/p2_sim_vs_measured.png", dpi=150)
    plt.close()

    # ablasi
    abl = {}
    if not a.no_ablation:
        def summ(m, Dx):
            r_tr, r_te, _ = evaluate(m, Dx)
            return dict(r2_train_mean=float(np.mean(r_tr)), r2_test_mean=float(np.mean(r_te)),
                        r2_test=r_te.tolist())
        abl["baseline"] = dict(r2_train_mean=float(np.mean(r2tr)), r2_test_mean=float(np.mean(r2te)))
        print("[2.4a] tau simetris")
        abl["symmetric"] = summ(train(D, W=a.W, symmetric=True, iters=a.iters, verbose=False), D)
        print("[2.4b] tanpa chamber")
        D0 = cm.prepare(a.gas, td=0.0, use_chamber=False)
        abl["no_chamber"] = summ(train(D0, W=a.W, iters=a.iters, verbose=False), D0)
        abl["W"] = {}
        for W in a.W_alt:
            print(f"[2.4c] W={W}")
            abl["W"][str(W)] = summ(train(D, W=W, iters=a.iters, verbose=False), D)
        for k_, v in abl.items():
            print("  ", k_, {kk: vv for kk, vv in v.items() if kk != "r2_test"} if k_ != "W" else
                  {w: round(x["r2_test_mean"], 3) for w, x in v.items()})
    out["ablation"] = abl
    json.dump(out, open(f"{RES}/part2_metrics.json", "w"), indent=1)
    print("selesai ->", f"{RES}/part2_metrics.json")


if __name__ == "__main__":
    main()

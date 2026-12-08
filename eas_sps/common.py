"""common.py - persiapan data UCI 322 (1 Hz) yang dipakai Bagian 2 dan 3."""
import json
import os
import numpy as np
import torch
import data_uci as du
from physics import chamber_response, C_SCALE

SEED = 2026
T_WARM, T_SPLIT = 1200.0, 24000.0
BAD_CH = [1]


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def part1_delay(default_td=0.0):
    """Tunda transport dari Bagian 1 bila tersedia (results/part1_metrics.json), else default."""
    p = "results/part1_metrics.json"
    if os.path.exists(p):
        M = json.load(open(p))
        tds = [v["td"] for v in M.get("1.5_step_table", {}).values() if v.get("td") is not None]
        tau_c = 12.0
        if tds:
            # td hasil fit orde-satu menyerap sebagian lag chamber; kurangi tau_c/2 sebagai koreksi kasar
            return max(float(np.median(tds)) - tau_c / 2, 0.0)
    return default_td


def prepare(gas="CO", td=None, tau_c=12.0, use_chamber=True):
    C = du.load_cache_322(gas)
    t, G = C["t"], C["G"]
    good = [c for c in range(G.shape[1]) if c not in BAD_CH]
    y = np.log(np.clip(G[:, good], 1e-6, None))
    if td is None:
        td = part1_delay()
    sp = np.stack([C["cX"], C["cE"]], 1)
    cch = chamber_response(sp, tau_c, td) if use_chamber else sp
    sx = C_SCALE["CO" if gas == "CO" else "CH4"]
    cn = cch / np.array([sx, C_SCALE["E"]])
    tr = (t >= T_WARM) & (t < T_SPLIT)
    te = t >= T_SPLIT
    mu, sd = y[tr].mean(0), y[tr].std(0)
    yn = (y - mu) / sd                                      # ln G dikurangi rerata, dibagi s_i
    return dict(t=t, y=yn, mu=mu, sd=sd, c=cn, c_ppm=cch, scale=np.array([sx, C_SCALE["E"]]),
                tr=tr, te=te, channels=[f"ch{c + 1}" for c in good], td=td, tau_c=tau_c,
                gas=gas, use_chamber=use_chamber)


def r2(y, yhat):
    ss = ((y - yhat) ** 2).sum(0)
    st = ((y - y.mean(0)) ** 2).sum(0)
    return 1 - ss / st

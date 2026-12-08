"""
physics.py - Model fisika EAS (persamaan 2-5) dalam PyTorch.

  chamber_response : pers. (2), diskretisasi ZOH eksak -> IIR orde satu + tunda
  MOXArray.simulate: pers. (3), Euler eksplisit, dapat didiferensiasi (BPTT)
  MOXArray.residual: pers. (5), residual fisika untuk PINN Bagian 3

Jika kit starter resmi (eas_physics.py) tersedia, salin ISI fungsi-fungsi ini ke TODO-nya
dan pertahankan nama serta tanda tangan fungsi resmi.
"""
import numpy as np
import torch
import torch.nn as nn
import sps_dsp as d

# Skala konsentrasi agar besaran berorde satuan (Lampiran C: normalisasi)
C_SCALE = {"CO": 600.0, "CH4": 300.0, "E": 20.0}


def chamber_response(c_in, tau_c=12.0, td=0.0, Ts=1.0):
    """c[n] = a c[n-1] + (1-a) c_in[n-nd], a = exp(-Ts/tau_c). c_in: (N,) atau (N, k).
    Keadaan awal tunak (lfilter_zi) supaya tidak ada transien palsu di awal."""
    x = np.asarray(c_in, float)
    nd = int(round(td / Ts))
    if nd > 0:
        x = np.concatenate([np.repeat(x[:1], nd, axis=0), x[:len(x) - nd]], axis=0)
    if tau_c <= 0:
        return x
    a = np.exp(-Ts / tau_c)
    b_, a_ = [1 - a], [1.0, -a]
    zi = d.lfilter_zi(b_, a_)
    zi = zi[:, None] * x[0][None, :] if x.ndim == 2 else zi * x[0]
    y, _ = d.lfilter(b_, a_, x, zi)
    return y


def _pos(theta, lo=0.0):
    return lo + torch.exp(theta)


class MOXArray(nn.Module):
    """C sensor MOX: tau_i(+-) dy_i/dt = y_eq_i(cX, cE) - y_i,
    y_eq_i = g0_i + beta_i ln(1 + kX_i cX + kE_i cE), dengan cX, cE sudah dinormalisasi.
    Besaran positif diparameterisasi dalam log (tau = tau_min + e^theta)."""

    def __init__(self, n_sensors, tau_min=1.0, symmetric=False, g0_init=None):
        super().__init__()
        C = n_sensors
        self.tau_min = tau_min
        self.symmetric = symmetric
        g0 = torch.zeros(C) if g0_init is None else torch.as_tensor(g0_init, dtype=torch.float32)
        self.g0 = nn.Parameter(g0.clone().float())
        self.log_beta = nn.Parameter(torch.full((C,), np.log(0.5)))
        self.log_kX = nn.Parameter(torch.zeros(C))
        self.log_kE = nn.Parameter(torch.zeros(C))
        self.log_tau_up = nn.Parameter(torch.full((C,), np.log(20.0 - tau_min)))
        self.log_tau_down = nn.Parameter(torch.full((C,), np.log(40.0 - tau_min)))

    # --- besaran fisis
    def params(self):
        tu = _pos(self.log_tau_up, self.tau_min)
        td = tu if self.symmetric else _pos(self.log_tau_down, self.tau_min)
        return dict(g0=self.g0, beta=torch.exp(self.log_beta), kX=torch.exp(self.log_kX),
                    kE=torch.exp(self.log_kE), tau_up=tu, tau_down=td)

    def y_eq(self, cX, cE):
        """cX, cE: (...,) -> (..., C)"""
        p = self.params()
        z = 1.0 + p["kX"] * cX[..., None] + p["kE"] * cE[..., None]
        return p["g0"] + p["beta"] * torch.log(z)

    def tau(self, yeq, y):
        p = self.params()
        return torch.where(yeq > y, p["tau_up"], p["tau_down"])

    # --- pers. (3): simulasi Euler eksplisit
    def simulate(self, cX, cE, y0, Ts=1.0):
        """cX, cE: (B, W) konsentrasi chamber ternormalisasi; y0: (B, C) keadaan awal terukur.
        Mengembalikan y: (B, W, C) dengan y[:, 0] = y0. Stabil bila Ts < 2 tau_min."""
        yeq = self.y_eq(cX, cE)
        ys = [y0]
        y = y0
        for n in range(cX.shape[1] - 1):
            tau = self.tau(yeq[:, n], y)
            y = y + Ts / tau * (yeq[:, n] - y)
            ys.append(y)
        return torch.stack(ys, dim=1)

    # --- pers. (5): residual fisika
    def residual(self, y, ydot, cX, cE, y_scale=None):
        """r_i = ydot_i - (y_eq_i(c) - y_i)/tau_i(+-).
        Dengan y_scale (simpangan baku y_i) dikembalikan residual TERNORMALISASI
        r~_i = tau_i r_i / s_i = (tau_i ydot_i - (y_eq_i - y_i)) / s_i  (tak berdimensi),
        sehingga lambda dapat dibaca sebagai bobot relatif terhadap L_data."""
        yeq = self.y_eq(cX, cE)
        tau = self.tau(yeq, y)
        r = ydot - (yeq - y) / tau
        if y_scale is None:
            return r
        return tau * r / y_scale

    def summary(self):
        with torch.no_grad():
            return {k: v.detach().cpu().numpy().tolist() for k, v in self.params().items()}

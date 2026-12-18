"""End-to-end experiment runner.

E1  Attack evidence across LSTM / GNN / Transformer (fills Table III):
    clean vs white-box PGD (untargeted) vs black-box (transfer) vs poisoning. Metric: MAE.
E2  Error != harm: targeted-UP vs targeted-DOWN at the same budget,
    reporting MAE, SLA-violation rate, and wasted capacity. Similar error, opposite harm.
E3  Realistic attacker: injection-only (add traffic, few cells, budget) vs unrestricted
    white-box, reporting waste and SLA-violation. Cheap attack wastes capacity;
    SLA breaches need stronger access.

Writes results/results.json and prints every table.
"""
import os, sys, time, json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from data import get_dataset, make_windows
from models import LSTMForecaster, STGCN, TransformerForecaster, distance_adjacency
import attacks as A

torch.manual_seed(0); np.random.seed(0)
DEV = "cpu"
OUT = os.path.join(os.path.dirname(__file__), "results"); os.makedirs(OUT, exist_ok=True)
WIN = 12
EPS = 0.1          # L_inf budget (normalized units) for white/black-box evasion
STEPS = 10
DATA_PATH = os.environ.get("MILANO_H5")   # set when the real file is present


def standardize(train, full):
    mu = train.mean(0, keepdims=True); sd = train.std(0, keepdims=True) + 1e-6
    return (full - mu) / sd, mu.squeeze(0), sd.squeeze(0)


def train_model(model, Xtr, Ytr, epochs=20, bs=64, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr); lossf = nn.MSELoss()
    n = Xtr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(); loss = lossf(model(Xtr[idx]), Ytr[idx])
            loss.backward(); opt.step()
    return model


def mae(model, X, Y):
    with torch.no_grad():
        return float((model(X) - Y).abs().mean())


def sla_metrics(model, X, Y, mu, sd, margin=0.10, cells=None):
    """provision = forecast*(1+margin); SLA violation if actual>provision; waste otherwise.

    If `cells` is given, metrics are restricted to those columns (used for the
    few-cell realistic attacker, whose harm would otherwise be diluted).
    """
    with torch.no_grad():
        f = model(X).numpy()
    f = np.clip(f * sd + mu, 0, None); actual = Y.numpy() * sd + mu
    prov = f * (1 + margin)
    if cells is not None:
        prov = prov[:, cells]; actual = actual[:, cells]
    viol = float((actual > prov).mean())
    waste = float(np.clip(prov - actual, 0, None).mean())
    return viol, waste


def build(name, N, adj):
    if name == "LSTM":        return LSTMForecaster(N)
    if name == "GNN":         return STGCN(N, adj, win=WIN)
    if name == "Transformer": return TransformerForecaster(N, win=WIN)


def main():
    t0 = time.time()
    ds = get_dataset(path=DATA_PATH, n_cells=30, seed=1)
    traffic, lng, lat = ds["traffic"], ds["lng"], ds["lat"]
    T, N = traffic.shape; test_steps = ds["test_steps"]
    print(f"[data] source={ds['source']}  T={T}  cells={N}  test_steps={test_steps}")

    split = T - test_steps
    norm, mu, sd = standardize(traffic[:split], traffic)
    Xall, Yall = make_windows(norm, win=WIN)
    s = split - WIN
    Xtr, Ytr = torch.tensor(Xall[:s]), torch.tensor(Yall[:s])
    Xte, Yte = torch.tensor(Xall[s:]), torch.tensor(Yall[s:])
    peak = traffic[:split].max(0)
    adj = distance_adjacency(lng, lat)

    nets = {}
    for name in ["LSTM", "GNN", "Transformer"]:
        tt = time.time()
        m = build(name, N, adj).to(DEV); train_model(m, Xtr, Ytr, epochs=20)
        nets[name] = m
        print(f"[train] {name:12s} cleanMAE={mae(m,Xte,Yte):.4f}  ({time.time()-tt:.0f}s)")

    # ---------- E1: attack evidence across architectures ----------
    # Separate surrogate LSTM (different seed) so no victim is attacked with itself.
    torch.manual_seed(7)
    surrogate = LSTMForecaster(N); train_model(surrogate, Xtr, Ytr, epochs=20)
    torch.manual_seed(0)
    Xbb = A.pgd_untargeted(surrogate, Xte, Yte, eps=EPS, steps=STEPS)   # craft once on surrogate
    POISON_FRAC = 0.30
    e1 = []
    for name, m in nets.items():
        clean = mae(m, Xte, Yte)
        wb = mae(m, A.pgd_untargeted(m, Xte, Yte, eps=EPS, steps=STEPS), Yte)
        bb = mae(m, Xbb, Yte)
        Yp = A.poison_targets(Ytr.numpy(), frac=POISON_FRAC, scale=3.0, seed=0)  # inject outliers
        mp = build(name, N, adj); train_model(mp, Xtr, torch.tensor(Yp), epochs=20)
        po = mae(mp, Xte, Yte)
        e1.append([name, round(clean,3), round(wb,3), round(bb,3), round(po,3)])
        print(f"[E1] {name:12s} clean={clean:.3f} wb={wb:.3f} bb={bb:.3f} poison={po:.3f}")

    # ---------- E2: error != harm (up vs down at same budget) ----------
    e2 = []
    for name, m in nets.items():
        b_mae = mae(m, Xte, Yte); b_v, b_w = sla_metrics(m, Xte, Yte, mu, sd)
        Xup = A.pgd_targeted_up(m, Xte, mult=1.5, eps=EPS, steps=STEPS)
        u_mae = mae(m, Xup, Yte); u_v, u_w = sla_metrics(m, Xup, Yte, mu, sd)
        Xdn = A.pgd_targeted_down(m, Xte, frac=0.5, eps=EPS, steps=STEPS)
        d_mae = mae(m, Xdn, Yte); d_v, d_w = sla_metrics(m, Xdn, Yte, mu, sd)
        e2.append([name, round(b_mae,3), round(b_v,3), round(b_w,3),
                   round(u_mae,3), round(u_v,3), round(u_w,3),
                   round(d_mae,3), round(d_v,3), round(d_w,3)])
        print(f"[E2] {name:12s} base(MAE={b_mae:.3f},SLA={b_v:.3f},waste={b_w:.3f}) | "
              f"UP(MAE={u_mae:.3f},SLA={u_v:.3f},waste={u_w:.3f}) | "
              f"DOWN(MAE={d_mae:.3f},SLA={d_v:.3f},waste={d_w:.3f})")

    # ---------- E3: realistic injection-only vs unrestricted (measured AT attacked cells) ----------
    e3 = []; few = list(range(min(5, N)))
    for name, m in nets.items():
        b_v, b_w = sla_metrics(m, Xte, Yte, mu, sd, cells=few)              # clean, on attacked cells
        Xinj = A.injection_only(m, Xte, mu, sd, peak, few, frac_peak=0.10, steps=STEPS)
        i_v, i_w = sla_metrics(m, Xinj, Yte, mu, sd, cells=few)             # cheap attacker
        Xdn = A.pgd_targeted_down(m, Xte, frac=0.5, eps=EPS, steps=STEPS)
        d_v, d_w = sla_metrics(m, Xdn, Yte, mu, sd, cells=few)              # strong attacker
        e3.append([name, round(b_v,3), round(b_w,1),
                   round(i_v,3), round(i_w,1), round(d_v,3), round(d_w,1)])
        print(f"[E3@cells] {name:12s} base(SLA={b_v:.3f},waste={b_w:.1f}) | "
              f"inject(SLA={i_v:.3f},waste={i_w:.1f}) | unrestricted-down(SLA={d_v:.3f},waste={d_w:.1f})")

    json.dump({"source": ds["source"], "N": N, "T": T, "margin": 0.10, "eps": EPS,
               "E1_cols": ["model","clean","whitebox","blackbox","poison"], "E1": e1,
               "E2_cols": ["model","base_MAE","base_SLA","base_waste",
                           "up_MAE","up_SLA","up_waste","down_MAE","down_SLA","down_waste"], "E2": e2,
               "E3_cols": ["model","base_SLA","base_waste","inject_SLA","inject_waste",
                           "unrestricted_SLA","unrestricted_waste"], "E3": e3,
               "runtime_s": round(time.time()-t0,1)},
              open(os.path.join(OUT, "results.json"), "w"), indent=2)
    print(f"[done] {time.time()-t0:.0f}s -> results/results.json")


if __name__ == "__main__":
    main()

"""Full experiment runner with multiple seeds (error bars) and a defense study.

Over SEEDS independent model inits/trainings (cell subset fixed for comparability):
  E1  clean / white-box / black-box / poisoning MAE per architecture.
  E2  inflate-vs-suppress: MAE and SLA-violation per architecture (error != harm).
  E4  DEFENSE: adversarial training (vs PGD). Reduces PGD harm but NOT the
      injection-only attack -> defenses are narrow.

Writes results/results_full.json with mean +/- std for every reported number.
"""
import os, sys, time, json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from data import get_dataset, make_windows
from models import LSTMForecaster, STGCN, TransformerForecaster, distance_adjacency
import attacks as A

DEV = "cpu"
OUT = os.path.join(os.path.dirname(__file__), "results"); os.makedirs(OUT, exist_ok=True)
WIN = 12; EPS = 0.1; STEPS = 10
SEEDS = [0, 1, 2, 3, 4]
DATA_PATH = os.environ.get("MILANO_H5")


def standardize(train, full):
    mu = train.mean(0, keepdims=True); sd = train.std(0, keepdims=True) + 1e-6
    return (full - mu) / sd, mu.squeeze(0), sd.squeeze(0)


def train_model(model, Xtr, Ytr, epochs=20, bs=64, lr=1e-3, adv=False):
    opt = torch.optim.Adam(model.parameters(), lr=lr); lossf = nn.MSELoss()
    n = Xtr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; xb, yb = Xtr[idx], Ytr[idx]
            if adv:                                   # adversarial training vs PGD
                xb = A.pgd_batch(model, xb, yb, eps=EPS, alpha=0.02, steps=7)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
    return model


def mae(model, X, Y):
    with torch.no_grad():
        return float((model(X) - Y).abs().mean())


def sla(model, X, Y, mu, sd, margin=0.10, cells=None):
    with torch.no_grad():
        f = model(X).numpy()
    f = np.clip(f * sd + mu, 0, None); actual = Y.numpy() * sd + mu
    prov = f * (1 + margin)
    if cells is not None:
        prov = prov[:, cells]; actual = actual[:, cells]
    return float((actual > prov).mean()), float(np.clip(prov - actual, 0, None).mean())


def build(name, N, adj):
    if name == "LSTM":        return LSTMForecaster(N)
    if name == "GNN":         return STGCN(N, adj, win=WIN)
    if name == "Transformer": return TransformerForecaster(N, win=WIN)


def ms(vals):
    a = np.array(vals, float); return [round(float(a.mean()), 3), round(float(a.std()), 3)]


def main():
    t0 = time.time()
    ds = get_dataset(path=DATA_PATH, n_cells=30, seed=1)   # fixed cells across seeds
    traffic, lng, lat = ds["traffic"], ds["lng"], ds["lat"]
    T, N = traffic.shape; test_steps = ds["test_steps"]
    split = T - test_steps
    norm, mu, sd = standardize(traffic[:split], traffic)
    Xall, Yall = make_windows(norm, win=WIN); s = split - WIN
    Xtr, Ytr = torch.tensor(Xall[:s]), torch.tensor(Yall[:s])
    Xte, Yte = torch.tensor(Xall[s:]), torch.tensor(Yall[s:])
    peak = traffic[:split].max(0); adj = distance_adjacency(lng, lat)
    few = list(range(min(5, N)))
    names = ["LSTM", "GNN", "Transformer"]
    print(f"[data] {ds['source']} T={T} N={N} test={test_steps} seeds={len(SEEDS)}")

    acc = {n: {k: [] for k in
               ["clean","clean_sla","wb","bb","poison",
                "up_mae","up_sla","dn_mae","dn_sla",
                "cell_clean_sla","cell_inject_sla","cell_suppress_sla",
                "def_clean","def_wb","undef_wb",
                "def_inj_waste","undef_inj_waste","def_inj_sla","undef_inj_sla"]}
           for n in names}

    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        # one shared surrogate (separate seed) for black-box transfer this round
        torch.manual_seed(seed + 100); surro = LSTMForecaster(N); train_model(surro, Xtr, Ytr)
        Xbb = A.pgd_untargeted(surro, Xte, Yte, eps=EPS, steps=STEPS)

        for name in names:
            torch.manual_seed(seed)
            m = build(name, N, adj); train_model(m, Xtr, Ytr)                 # undefended
            torch.manual_seed(seed)
            md = build(name, N, adj); train_model(md, Xtr, Ytr, adv=True)     # adversarially trained

            # E1
            acc[name]["clean"].append(mae(m, Xte, Yte))
            acc[name]["clean_sla"].append(sla(m, Xte, Yte, mu, sd)[0])
            acc[name]["wb"].append(mae(m, A.pgd_untargeted(m, Xte, Yte, eps=EPS, steps=STEPS), Yte))
            acc[name]["bb"].append(mae(m, Xbb, Yte))
            Yp = A.poison_targets(Ytr.numpy(), frac=0.30, scale=3.0, seed=seed)
            mp = build(name, N, adj); train_model(mp, Xtr, torch.tensor(Yp))
            acc[name]["poison"].append(mae(mp, Xte, Yte))

            # E2
            Xup = A.pgd_targeted_up(m, Xte, eps=EPS, steps=STEPS)
            Xdn = A.pgd_targeted_down(m, Xte, eps=EPS, steps=STEPS)
            acc[name]["up_mae"].append(mae(m, Xup, Yte)); acc[name]["up_sla"].append(sla(m, Xup, Yte, mu, sd)[0])
            acc[name]["dn_mae"].append(mae(m, Xdn, Yte)); acc[name]["dn_sla"].append(sla(m, Xdn, Yte, mu, sd)[0])

            # E3 access, measured at the attacked cells: clean vs injection-only vs suppress
            acc[name]["cell_clean_sla"].append(sla(m, Xte, Yte, mu, sd, cells=few)[0])
            Xi = A.injection_only(m, Xte, mu, sd, peak, few, frac_peak=0.10, steps=STEPS)
            acc[name]["cell_inject_sla"].append(sla(m, Xi, Yte, mu, sd, cells=few)[0])
            acc[name]["cell_suppress_sla"].append(sla(m, Xdn, Yte, mu, sd, cells=few)[0])

            # E4 defense: hardened vs undefended under white-box PGD, and under injection-only
            acc[name]["undef_wb"].append(mae(m,  A.pgd_untargeted(m,  Xte, Yte, eps=EPS, steps=STEPS), Yte))
            acc[name]["def_wb"].append(  mae(md, A.pgd_untargeted(md, Xte, Yte, eps=EPS, steps=STEPS), Yte))
            acc[name]["def_clean"].append(mae(md, Xte, Yte))
            Xi_u = A.injection_only(m,  Xte, mu, sd, peak, few, frac_peak=0.10, steps=STEPS)
            Xi_d = A.injection_only(md, Xte, mu, sd, peak, few, frac_peak=0.10, steps=STEPS)
            v_u, w_u = sla(m,  Xi_u, Yte, mu, sd, cells=few)
            v_d, w_d = sla(md, Xi_d, Yte, mu, sd, cells=few)
            acc[name]["undef_inj_waste"].append(w_u); acc[name]["def_inj_waste"].append(w_d)
            acc[name]["undef_inj_sla"].append(v_u);   acc[name]["def_inj_sla"].append(v_d)
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)")

    res = {n: {k: ms(v) for k, v in acc[n].items()} for n in names}
    out = {"source": ds["source"], "N": N, "T": T, "seeds": SEEDS,
           "eps": EPS, "margin": 0.10, "note": "each value is [mean, std] over seeds",
           "results": res, "runtime_s": round(time.time()-t0, 1)}
    json.dump(out, open(os.path.join(OUT, "results_full.json"), "w"), indent=2)

    def g(n, k): return res[n][k]
    print("\n=== E1 MAE (mean+/-std) clean | white-box | black-box | poison ===")
    for n in names:
        print(f"  {n:11s} {g(n,'clean')} | {g(n,'wb')} | {g(n,'bb')} | {g(n,'poison')}")
    print("=== E2 inflate vs suppress (MAE, SLA) ===")
    for n in names:
        print(f"  {n:11s} UP(MAE={g(n,'up_mae')},SLA={g(n,'up_sla')}) DOWN(MAE={g(n,'dn_mae')},SLA={g(n,'dn_sla')})")
    print("=== E4 defense: white-box MAE undef vs hardened | injection waste undef vs hardened ===")
    for n in names:
        print(f"  {n:11s} wb: undef={g(n,'undef_wb')} hardened={g(n,'def_wb')} (clean_def={g(n,'def_clean')}) | "
              f"inj waste: undef={g(n,'undef_inj_waste')} hardened={g(n,'def_inj_waste')}")
    print(f"[done] {time.time()-t0:.0f}s -> results/results_full.json")


if __name__ == "__main__":
    main()

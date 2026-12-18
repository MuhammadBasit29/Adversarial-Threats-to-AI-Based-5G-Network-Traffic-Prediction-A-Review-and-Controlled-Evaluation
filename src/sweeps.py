"""Stage-2 robustness sweeps: do the findings depend on the assumptions?

(a) Poisoning rate   -> MAE          (attack strength)
(b) Attack budget eps-> SLA violation (suppress attack; attacker capability)
(c) Capacity margin  -> SLA violation (robustness to the 10% provisioning choice)

3 seeds; models trained once per seed then reused for (b)/(c); (a) retrains.
Writes results/sweeps.json.
"""
import os, sys, json, time
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
from data import get_dataset, make_windows
from models import LSTMForecaster, STGCN, TransformerForecaster, distance_adjacency
import attacks as A

OUT = os.path.join(os.path.dirname(__file__), "results"); os.makedirs(OUT, exist_ok=True)
WIN=12; STEPS=10; SEEDS=[0,1,2,3,4]; DATA=os.environ.get("MILANO_H5")
names=["LSTM","GNN","Transformer"]

def stdz(tr,full):
    mu=tr.mean(0,keepdims=True); sd=tr.std(0,keepdims=True)+1e-6
    return (full-mu)/sd, mu.squeeze(0), sd.squeeze(0)
def train(m,X,Y,ep=20,bs=64,adv=False,eps=0.1):
    opt=torch.optim.Adam(m.parameters(),1e-3); lf=nn.MSELoss(); n=X.shape[0]
    for _ in range(ep):
        p=torch.randperm(n)
        for i in range(0,n,bs):
            idx=p[i:i+bs]; xb,yb=X[idx],Y[idx]
            opt.zero_grad(); lf(m(xb),yb).backward(); opt.step()
    return m
def mae(m,X,Y):
    with torch.no_grad(): return float((m(X)-Y).abs().mean())
def slav(m,X,Y,mu,sd,margin):
    with torch.no_grad(): f=m(X).numpy()
    f=np.clip(f*sd+mu,0,None); a=Y.numpy()*sd+mu
    return float((a>f*(1+margin)).mean())
def build(n,N,adj):
    return {"LSTM":LSTMForecaster(N),"GNN":STGCN(N,adj,win=WIN),"Transformer":TransformerForecaster(N,win=WIN)}[n]

def main():
    t0=time.time()
    ds=get_dataset(path=DATA,n_cells=30,seed=1)
    tr=ds["traffic"]; T,N=tr.shape; ts=ds["test_steps"]; split=T-ts
    norm,mu,sd=stdz(tr[:split],tr); Xa,Ya=make_windows(norm,win=WIN); s=split-WIN
    Xtr,Ytr=torch.tensor(Xa[:s]),torch.tensor(Ya[:s]); Xte,Yte=torch.tensor(Xa[s:]),torch.tensor(Ya[s:])
    adj=distance_adjacency(ds["lng"],ds["lat"])
    P_RATES=[0.0,0.1,0.2,0.3,0.4]; EPS=[0.0,0.05,0.10,0.15,0.20]; MARG=[0.05,0.10,0.15,0.20,0.25]
    acc={n:{"poison":{r:[] for r in P_RATES},"eps":{e:[] for e in EPS},"margin":{m:[] for m in MARG}} for n in names}

    for seed in SEEDS:
        for n in names:
            torch.manual_seed(seed); np.random.seed(seed)
            m=build(n,N,adj); train(m,Xtr,Ytr)
            # (b) eps sweep: suppress attack at varying budget, fixed 10% margin
            for e in EPS:
                Xd = Xte if e==0 else A.pgd_targeted_down(m,Xte,eps=e,steps=STEPS)
                acc[n]["eps"][e].append(slav(m,Xd,Yte,mu,sd,0.10))
            # (c) margin sweep: suppress attack at eps=0.1, varying provisioning margin
            Xd=A.pgd_targeted_down(m,Xte,eps=0.10,steps=STEPS)
            for mg in MARG:
                acc[n]["margin"][mg].append(slav(m,Xd,Yte,mu,sd,mg))
            # (a) poisoning rate sweep: retrain on corrupted targets
            for r in P_RATES:
                if r==0.0: acc[n]["poison"][r].append(mae(m,Xte,Yte)); continue
                Yp=A.poison_targets(Ytr.numpy(),frac=r,scale=3.0,seed=seed)
                mp=build(n,N,adj); train(mp,Xtr,torch.tensor(Yp))
                acc[n]["poison"][r].append(mae(mp,Xte,Yte))
        print(f"  seed {seed} done ({time.time()-t0:.0f}s)")

    def ms(d): return {str(k):[round(float(np.mean(v)),3),round(float(np.std(v)),3)] for k,v in d.items()}
    res={n:{k:ms(acc[n][k]) for k in acc[n]} for n in names}
    json.dump({"rates":P_RATES,"eps":EPS,"margins":MARG,"seeds":SEEDS,"results":res,
               "runtime_s":round(time.time()-t0,1)}, open(os.path.join(OUT,"sweeps.json"),"w"),indent=2)
    print(f"[done] {time.time()-t0:.0f}s -> results/sweeps.json")

if __name__=="__main__": main()

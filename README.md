# Attacking AI-Based Traffic Forecasters in 5G — Case-Study Code

Reproducible code for the empirical case study in the paper
*"From Traffic Prediction to Network Disruption: A Threat Investigation of
AI-Based Forecasting in 5G Networks"* (IEEE SaTC 2027).

The review identifies two gaps: (i) cellular **GNN** and **Transformer**
forecasters have no direct security evaluation, and (ii) most studies report
only prediction error, not operational harm. This code tests both on the real
Telecom Italia **Milan** dataset.

## What it runs

Three forecasters — **LSTM**, a spatio-temporal **GNN** (distance-based cell
graph), and a **Transformer** encoder — are trained to predict next-hour
traffic from a 12-hour window, then attacked.

| Experiment | Question | Output |
|---|---|---|
| **E1** | Are GNN/Transformer attackable on cellular data? | Table IV (MAE: clean / white-box / black-box / poisoning) |
| **E2** | Does prediction error reflect network harm? | Figure 1 (inflate vs suppress: MAE and SLA violations) |
| **E3** | Does attacker access decide harm? | Table V (injection-only vs unrestricted, at attacked cells) |

## Setup and run

```bash
pip install -r requirements.txt
# Place the FedDA-preprocessed Milan file (milano.h5) in the repo root, then:
MILANO_H5=milano.h5 python3 src/run.py
```

Results (JSON + figure) are written to `results/`. Runtime is ~10 s on 2 CPU
cores. Without `MILANO_H5` the code runs on a synthetic generator of the same
shape (for a smoke test only — not for reported numbers).

### Dataset
Telecom Italia "Telecommunications – SMS, Call, Internet – MI"
(Barlacchi et al., *Scientific Data*, 2015). We use the FedDA authors'
preprocessed `milano.h5` (internet-activity key `net`). The file is not
redistributed here.

## Reproducibility / configuration

All settings are fixed constants at the top of `src/run.py`:

| Setting | Value |
|---|---|
| Model sizes | LSTM 26.5k / GNN 11.9k / Transformer 71.6k params |
| Cells | 30 (random subset, `seed=1`) |
| History / horizon | 12 steps in → 1 step ahead |
| Train / test split | first 49 days / last 7 days |
| Epochs, batch, optimizer | 20, 64, Adam (lr 1e-3) |
| Global seed | `torch.manual_seed(0)`, `np.random.seed(0)` |
| Surrogate (black-box) | separate LSTM, `seed=7` |
| White/black-box evasion | PGD, L∞ ε=0.1 (normalized), 10 steps |
| Poisoning | 30% of training targets ×3 (outliers), then retrain |
| Defense (E4) | adversarial training vs PGD (7 inner steps) |
| Injection-only (E3) | additive, ≥0, ≤10% of per-cell peak, 5 cells |
| SLA rule | provision = forecast × (1 + 0.10 margin) |

> Each configuration is run once with the fixed seeds above. The numbers are a
> controlled, single-run case study, not a benchmark with variance bars; see the
> paper's Limitations paragraph.

## Files

```
src/data.py      # Milan loader (+ synthetic fallback), windowing
src/models.py    # LSTM, STGCN-style GNN, Transformer; distance adjacency
src/attacks.py   # PGD (untargeted/up/down), injection-only, target poisoning
src/run.py       # trains models, runs E1–E3, writes results/
results/         # results.json and the Figure 1 source (fig_harm.pdf/png)
```

## License
Research code, provided as-is for review and reproducibility.

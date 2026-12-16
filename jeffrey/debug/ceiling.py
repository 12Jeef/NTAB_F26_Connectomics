"""Signal ceiling: re-simulate (same seed, same code path) recording spikes, to compare
spike-level vs calcium-level connectivity signal. Does NOT write to cache/synth."""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "../..")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

from common import deconv, load, offdiag, report
from synth.config import Config
from synth.network import place, wire

d = load()
A, D, X = d["A"], d["D"], d["traces"]
cfg = Config(**{k: (tuple(map(tuple, v)) if k == "p_conn" else v)
                for k, v in json.load(open("../cache/synth/config.json")).items()})
rng = np.random.default_rng(cfg.seed)
xyz, cls = place(cfg, rng)
n, W = wire(cfg, xyz, cls, rng)
assert np.allclose(xyz, d["xyz"]), "placement mismatch"
assert ((n > 0) == A).all(), "wiring mismatch"

# copy of synth.activity.simulate that also records per-frame spike counts
n_neurons = W.shape[0]
spf = round(1 / (cfg.fps * cfg.dt_s))
n_frames = round(cfg.minutes * 60 * cfg.fps)
base = rng.lognormal(np.log(cfg.rate_hz), cfg.rate_sigma, n_neurons)
W_in = W.T.tocsr()
sd, cd = np.exp(-cfg.dt_s / cfg.tau_syn_s), np.exp(-cfg.dt_s / cfg.tau_ca_s)
syn = np.zeros(n_neurons); ca = np.zeros(n_neurons)
dff = np.empty((n_frames, n_neurons), np.float32)
spk = np.zeros((n_frames, n_neurons), np.float32)
spk_fine = []  # first 2 minutes at 10ms
for f in range(n_frames):
    for _ in range(spf):
        rate = np.minimum(base * np.exp(W_in @ syn), cfg.max_rate_hz)
        s = rng.poisson(rate * cfg.dt_s)
        syn = syn * sd + s
        ca = ca * cd + cfg.dff_per_spike * s
        spk[f] += s
        if f < 750 * 4:
            spk_fine.append(s.astype(np.float32))
    dff[f] = ca
traces_re = dff + cfg.noise * rng.standard_normal(dff.shape, dtype=np.float32)
print("re-simulated traces identical to cache:", np.allclose(traces_re, X, atol=1e-5))
print(f"mean rate {spk.sum(0).mean() / (cfg.minutes*60):.2f} Hz; max {spk.sum(0).max() / (cfg.minutes*60):.1f} Hz")

fine = np.stack(spk_fine)  # (T_fine, N) 10ms bins, first 8 min
Zf = (fine - fine.mean(0)) / (fine.std(0) + 1e-9)
lag1_fine = Zf[:-1].T @ Zf[1:] / len(Zf)
lag2_fine = Zf[:-2].T @ Zf[2:] / len(Zf)

scores = {
    "|corr| calcium (frames)": np.abs(np.corrcoef(X.T)),
    "|corr| true spikes (frames)": np.abs(np.corrcoef(spk.T)),
    "corr true spikes (frames)": np.corrcoef(spk.T),
    "lag1 true spikes 10ms (dir)": lag1_fine + lag2_fine,
    "|lag1| true spikes 10ms (dir)": np.abs(lag1_fine + lag2_fine),
    "W_true |weight| (oracle sanity)": np.abs(W.toarray()),
}
rows = [report(k, v, A, D) for k, v in scores.items()]

# distance + functional, properly scaled, |.| features, 5-fold CV over pairs
def lr(feats, name):
    F = StandardScaler().fit_transform(np.stack([offdiag(f) for f in feats], 1))
    y = offdiag(A)
    p = cross_val_predict(LogisticRegression(max_iter=3000), F, y, cv=5, method="predict_proba")[:, 1]
    S = np.zeros_like(D); S[~np.eye(len(D), dtype=bool)] = p
    return report(name, S, A, D)

C = np.corrcoef(X.T)
Dsq = D ** 2
rows += [
    lr([D, Dsq], "LR[d,d^2]"),
    lr([D, Dsq, np.abs(C)], "LR[d,d^2,|corr|]"),
    lr([D, Dsq, np.abs(C), C, d["exc"][:, None] * np.ones_like(D), d["exc"][None, :] * np.ones_like(D)],
       "LR[d,d^2,|corr|,corr,exc_pre,exc_post]"),
    lr([D, Dsq, scores["|corr| true spikes (frames)"]], "LR[d,d^2,|corr spikes|] (ceiling-ish)"),
]
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(4).to_string(index=False))

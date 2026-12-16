"""Non-neural baselines: how much connectivity signal is in the synthetic traces at all?"""
import json

import numpy as np
import pandas as pd
from scipy.ndimage import convolve1d
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression

from common import deconv, load, offdiag, report

d = load()
X, A, D = d["traces"], d["A"], d["D"]
N = A.shape[0]
cfg = json.load(open("../cache/synth/config.json"))
gamma = np.exp(-(1 / cfg["fps"]) / cfg["tau_ca_s"])
print(f"N={N} edges={A.sum()} density={A.sum()/(N*(N-1)):.4f} recip={(A & A.T).sum()/max(A.sum(),1):.3f}")
print(f"frames={X.shape[0]} gamma/frame={gamma:.3f}")


def corr(Z):
    return np.corrcoef(Z.T)


def notebook_pre(trace, tau=0.1):
    x = convolve1d(trace, weights=np.ones(3), mode="nearest")
    x = np.diff(x, prepend=x[0])
    return np.maximum(x - tau, 0)


S_dec = deconv(X, gamma)
S_dec_pos = np.maximum(S_dec, 0)
S_nb = np.stack([notebook_pre(X[:, i]) for i in range(N)], 1)

scores = {}
scores["-distance"] = -D
scores["corr_raw"] = corr(X)
scores["|corr_raw|"] = np.abs(corr(X))
scores["corr_notebook_pre"] = corr(S_nb)
scores["corr_deconv"] = corr(S_dec)
scores["corr_deconv_relu"] = corr(S_dec_pos)
# lagged (directed): pre at t predicts post at t+1  -> S[pre, post]
Z = (S_dec - S_dec.mean(0)) / S_dec.std(0)
scores["xcorr_lag1_deconv(dir)"] = Z[:-1].T @ Z[1:] / (len(Z) - 1)
scores["xcorr_lag1-minus-rev(dir)"] = scores["xcorr_lag1_deconv(dir)"] - scores["xcorr_lag1_deconv(dir)"].T
# partial correlation (precision)
P = LedoitWolf().fit(Z).precision_
dg = np.sqrt(np.diag(P))
scores["partial_corr_deconv"] = -P / np.outer(dg, dg)
scores["|partial_corr_deconv|"] = np.abs(scores["partial_corr_deconv"])
# ridge VAR(1) on deconvolved: Z[t+1] = Z[t] B ; B[pre, post]
lam = 50.0
Xt, Yt = Z[:-1], Z[1:]
B = np.linalg.solve(Xt.T @ Xt + lam * np.eye(N), Xt.T @ Yt)
scores["ridgeVAR1(dir)"] = B
scores["|ridgeVAR1|(dir)"] = np.abs(B)

rows = [report(k, v, A, D) for k, v in scores.items()]
sub = np.arange(100)
rows_100 = [report(k, v, A, D, sub) for k, v in scores.items()]

# logistic regression combos (5-fold over pairs, in-sample-ish sanity)
def lr_combo(feats, name, sub=None):
    from sklearn.model_selection import cross_val_predict
    F = np.stack([offdiag(f, sub) for f in feats], 1)
    y = offdiag(A, sub)
    p = cross_val_predict(LogisticRegression(max_iter=2000), F, y, cv=5, method="predict_proba")[:, 1]
    S = np.zeros((N, N)) if sub is None else np.zeros((len(sub), len(sub)))
    S[~np.eye(S.shape[0], dtype=bool)] = p
    Afull = A if sub is None else A[np.ix_(sub, sub)]
    Dfull = D if sub is None else D[np.ix_(sub, sub)]
    return report(name, S, Afull, Dfull)

combos = {
    "LR[dist,dist^2]": [D, D**2],
    "LR[dist,dist^2,corr_deconv]": [D, D**2, scores["corr_deconv"]],
    "LR[dist,dist^2,pcorr,lag1,lag1T]": [D, D**2, scores["partial_corr_deconv"], scores["xcorr_lag1_deconv(dir)"], scores["xcorr_lag1_deconv(dir)"].T],
    "LR[dist,dist^2,pcorr,B,BT]": [D, D**2, scores["partial_corr_deconv"], B, B.T],
}
for k, v in combos.items():
    rows.append(lr_combo(v, k))
    rows_100.append(lr_combo(v, k, sub))

pd.set_option("display.width", 200)
print("\n=== ALL 1000 neurons ===")
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\n=== first 100 neurons (the notebook's current subset) ===")
print(pd.DataFrame(rows_100).round(4).to_string(index=False))
print("\nprevalence all:", offdiag(A).mean().round(4), " first100:", offdiag(A, sub).mean().round(4))

# functional_df graph density as the notebook uses it
C = scores["corr_raw"]
print("\nfraction of pairs with corr_raw>0 (notebook keeps these as f-edges):", (offdiag(C) > 0).mean().round(3))
print("corr_raw quantiles:", np.quantile(offdiag(C), [0.01, 0.5, 0.99, 0.999]).round(4))

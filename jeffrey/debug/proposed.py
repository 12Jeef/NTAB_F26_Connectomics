"""Proposed redesign: pair-feature-first link predictor + NCN on a sparse |corr| graph.
Usage: python proposed.py <variant> [split=pair|neuron]
variants: dist | dist_corr | dist_corr_cls | dist_corr_cls_ncn | full_gnn | corr_only | corr_ncn
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from common import load, matched_auc

torch.set_num_threads(2)
torch.manual_seed(0)
VAR = sys.argv[1]
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "pair"

d = load()
A, D, X, exc = d["A"], d["D"], d["traces"], d["exc"].astype(np.float32)
N = len(A)
C = np.corrcoef(X.T); np.fill_diagonal(C, 0)
Cabs = np.abs(C)

# sparse functional graph: symmetric top-k by |corr|
K = int(__import__('os').environ.get('K', 15))
nbr = np.argsort(-Cabs, 1)[:, :K]
G = np.zeros((N, N), bool); G[np.repeat(np.arange(N), K), nbr.ravel()] = True; G |= G.T
Gw = np.where(G, Cabs, 0.0)
# NCN features: common neighbors count, sum of min weights, Adamic-Adar
deg = G.sum(1)
CN = G.astype(np.float32) @ G.astype(np.float32)
AA = (G / np.log(deg + 1.5)[None, :]).astype(np.float32) @ G.astype(np.float32).T

pi, pj = np.nonzero(~np.eye(N, dtype=bool))
y = A[pi, pj].astype(np.float32)

feat_list = []
if "dist" in VAR:
    dz = (D[pi, pj] - D.mean()) / D.std()
    feat_list += [dz, dz ** 2]
Cfeat = np.where(G, C, 0.0) if "sparsecorr" in VAR else C
if "corr" in VAR:
    cz = Cfeat[pi, pj] / Cfeat[pi, pj].std()
    feat_list += [np.abs(cz), cz, G[pi, pj].astype(np.float32)]
if "cls" in VAR:
    feat_list += [exc[pi], exc[pj], exc[pi] * exc[pj]]
if "ncn" in VAR:
    feat_list += [CN[pi, pj] / K, AA[pi, pj] / AA.std()]
Fp = torch.tensor(np.stack(feat_list, 1), dtype=torch.float32)

# splits
rng = np.random.default_rng(0)
if SPLIT == "neuron":  # inductive: test pairs have both endpoints unseen in training labels
    perm = rng.permutation(N); tr_n = np.zeros(N, bool); tr_n[perm[:700]] = True
    tr = tr_n[pi] & tr_n[pj]; te = ~tr_n[pi] & ~tr_n[pj]
else:
    r = rng.random(len(y)); tr = r < 0.7; te = r >= 0.7

# node encoder for full_gnn: summary stats of deconvolved trace -> GCN over sparse graph
class NodeGNN(nn.Module):
    def __init__(self, n_in, h=32):
        super().__init__()
        self.inp = nn.Linear(n_in, h)
        self.l1s, self.l1n = nn.Linear(h, h), nn.Linear(h, h)
    def forward(self, x, Anorm):
        h = F.relu(self.inp(x))
        return F.relu(self.l1s(h) + self.l1n(Anorm @ h))

class Model(nn.Module):
    def __init__(self, n_pair, gnn):
        super().__init__()
        self.gnn = gnn
        n_node = 32 if gnn else 0
        self.mlp = nn.Sequential(nn.Linear(n_pair + 3 * n_node, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, idx, nodeh=None):
        f = Fp[idx]
        if self.gnn:
            a, b = pi_t[idx], pj_t[idx]
            ha, hb = nodeh[a], nodeh[b]
            f = torch.cat([f, ha, hb, ha * hb], 1)
        return self.mlp(f).squeeze(-1)

pi_t, pj_t = torch.tensor(pi), torch.tensor(pj)
gnn = None
if "gnn" in VAR:
    gamma = np.exp(-0.16 / 1.5)
    S = X[1:] - gamma * X[:-1]
    nx = np.stack([X.mean(0), X.std(0), S.std(0), (S > 3 * S.std(0)).mean(0), exc, *(d["xyz"].T - 200) / 100], 1)
    nx = torch.tensor((nx - nx.mean(0)) / nx.std(0), dtype=torch.float32)
    Ag = torch.tensor(G, dtype=torch.float32); Anorm = Ag / Ag.sum(1, keepdim=True)
    gnn = NodeGNN(nx.shape[1])

model = Model(Fp.shape[1], gnn)
opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
tr_idx = torch.tensor(np.flatnonzero(tr)); te_idx = np.flatnonzero(te)
pos_w = torch.tensor((1 - y[tr].mean()) / y[tr].mean())
yt = torch.tensor(y)
for ep in range(8):
    model.train()
    perm = tr_idx[torch.randperm(len(tr_idx))]
    for b in range(0, len(perm), 8192):
        idx = perm[b:b + 8192]
        nodeh = model.gnn(nx, Anorm) if gnn else None
        loss = F.binary_cross_entropy_with_logits(model(idx, nodeh), yt[idx], pos_weight=pos_w)
        opt.zero_grad(); loss.backward(); opt.step()
model.eval()
with torch.no_grad():
    nodeh = model.gnn(nx, Anorm) if gnn else None
    s = torch.cat([model(torch.tensor(te_idx[b:b + 65536]), nodeh) for b in range(0, len(te_idx), 65536)]).numpy()
yte = y[te_idx].astype(bool)
print(f"{VAR:22s} split={SPLIT:6s} AP={average_precision_score(yte, s):.4f} AUC={roc_auc_score(yte, s):.4f} "
      f"dmAUC={matched_auc(yte, s, D[pi, pj][te_idx]):.4f} prev={yte.mean():.4f} "
      f"| dist-only AP={average_precision_score(yte, -D[pi, pj][te_idx]):.4f}")

"""Faithful replica of official.ipynb NCN training, with toggles for experiments.

Model classes are exec'd straight from the notebook cell so they match exactly.
Usage: python ncn_harness.py <variant> [epochs] [n_neurons]
"""
import json
import warnings
warnings.filterwarnings("ignore")
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from common import deconv, load, matched_auc

torch.set_num_threads(2)
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "replica"
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
NSUB = int(sys.argv[3]) if len(sys.argv) > 3 else 100
torch.manual_seed(0)

# ---- pull model code from notebook -------------------------------------------------
nb = json.load(open("../official.ipynb"))
model_src = next("".join(c["source"]) for c in nb["cells"]
                 if c["cell_type"] == "code" and "class DirectedNCN(" in "".join(c["source"]))
G = {}
exec(model_src, G)
flags = dict(
    distinject="NCN_DISTANCE_INJECT", corrinject="NCN_CORRELATION_INJECT",
)
for key, flag in flags.items():
    if key in VARIANT:
        G[flag] = True

# ---- data (same semantics as notebook cell 37) -------------------------------------
d = load()
sub = np.arange(NSUB)
X = d["traces"][:, sub]
A = d["A"][np.ix_(sub, sub)]
D = d["D"][np.ix_(sub, sub)]
N = len(sub)
C = np.corrcoef(d["traces"].T)[np.ix_(sub, sub)]  # == functional.parquet strength

rng = np.random.default_rng(42)
off = ~np.eye(N, dtype=bool)
pi, pj = np.nonzero(off)
y_all = A[pi, pj].astype(np.float32)
# 70/30 split of ordered pairs; train on balanced pos/neg drawn from the 70% only
split = rng.random(len(y_all)) < 0.7
pos = np.flatnonzero((y_all == 1) & split)
neg = np.flatnonzero((y_all == 0) & split)
neg_sel = rng.choice(neg, size=len(pos), replace=False)
train_idx = rng.permutation(np.concatenate([pos, neg_sel]))
heldout_mask = ~split

# functional edges: notebook keeps strength > 0 (all ordered pairs)
if "topk" in VARIANT:
    k = 10
    Cabs = np.abs(C.copy()); np.fill_diagonal(Cabs, -np.inf)
    nbr = np.argsort(-Cabs, 1)[:, :k]
    fe_src = np.repeat(np.arange(N), k); fe_dst = nbr.ravel()
    keepmat = np.zeros((N, N), bool); keepmat[fe_src, fe_dst] = True; keepmat |= keepmat.T
    fe_src, fe_dst = np.nonzero(keepmat)
    fe_w = C[fe_src, fe_dst]
else:
    fe_src, fe_dst = np.nonzero((C > 0) & off)
    fe_w = C[fe_src, fe_dst]
f_edges = torch.tensor(np.stack([fe_src, fe_dst, fe_w]), dtype=torch.float32)
f_nbr = torch.zeros((N, N))
f_nbr[fe_src, fe_dst] = torch.tensor(fe_w, dtype=torch.float32)
f_nbr[fe_dst, fe_src] = torch.tensor(fe_w, dtype=torch.float32)

tr = torch.tensor(X.T, dtype=torch.float32)
if "zscore" in VARIANT:
    tr = (tr - tr.mean(1, keepdim=True)) / tr.std(1, keepdim=True)
if "chunk" in VARIANT:  # split the one 20-min trace into 30 'trials' of 250 frames
    T = tr.shape[1] // 30 * 30
    tr = tr[:, :T].reshape(N, 30, T // 30)
else:
    tr = tr[:, None, :]
traces = tr.contiguous()
trial_lengths = torch.full(traces.shape[:2], traces.shape[2], dtype=torch.long)
feats = torch.zeros((N, 0))
if "xyzfeat" in VARIANT:
    feats = torch.tensor((d["xyz"][sub] - 200) / 100, dtype=torch.float32)
qp = torch.tensor(np.stack([pi, pj]), dtype=torch.long)
qd = torch.tensor(D[pi, pj], dtype=torch.float32)
if "distnorm" in VARIANT:
    qd = (qd - qd.mean()) / qd.std()
y = torch.tensor(y_all)

model = G["DirectedNCN"](
    n_trace_enc_int=32, n_trace_emb=64, n_neuron_feat=feats.shape[1], n_neuron_emb=64,
    enc_int_n=[], enc_method=G["MERGE_METHOD_MEAN"], pred_method=G["MERGE_METHOD_MEAN"],
    use_traces="notraces" not in VARIANT and "idemb" not in VARIANT,
    use_functional="nofunc" not in VARIANT,
)

# ID-embedding capacity test: replace trace encoder output with a free per-neuron vector
if "idemb" in VARIANT:
    emb = nn.Parameter(torch.randn(N, 64) * 0.5)
    model.register_parameter("idemb", emb)
    orig_te = model.trace_encoder.forward
    model.use_traces = True
    model.trace_encoder.forward = lambda t, l: emb

lr = 1e-2 if "lr1e-2" in VARIANT else 1e-3
opt = torch.optim.Adam(model.parameters(), lr=lr)
lossf = nn.BCEWithLogitsLoss()


def fwd(pairs_idx=None):
    q = qp if pairs_idx is None else qp[:, pairs_idx]
    dd = qd if pairs_idx is None else qd[pairs_idx]
    return model(traces, trial_lengths, feats, q, dd, f_edges, f_nbr)


# ---- diagnostics at init -----------------------------------------------------------
def embed_stats():
    with torch.no_grad():
        h0 = model.trace_encoder(traces, trial_lengths) if model.use_traces else torch.zeros(N, 64)
        h1 = F.relu(model.feature_linear(torch.cat([feats, h0], -1)))
        ff = f_edges if model.use_functional else f_edges[:, :0]
        h2 = model.encoder(h1, ff)
    s = lambda h: f"mean|h|={h.abs().mean():.4f} std_across_neurons={h.std(0).mean():.5f} dead_frac={(h.abs().max(0).values == 0).float().mean():.2f}"
    return {"trace_enc": s(h0), "feat_lin": s(h1), "gnn": s(h2)}


t0 = time.time()
print(f"[{VARIANT}] N={N} pos={len(pos)} train_pairs={len(train_idx)} f_edges={f_edges.shape[1]} "
      f"f_density={f_edges.shape[1]/(N*(N-1)):.3f} traces={tuple(traces.shape)}")
for k, v in embed_stats().items():
    print(f"  init {k}: {v}")

# gradient norms at init
model.train(); opt.zero_grad()
out = fwd(train_idx); loss = lossf(out, y[train_idx]); loss.backward()
gn = {}
for n_, p in model.named_parameters():
    if p.grad is not None:
        top = n_.split(".")[0]
        gn[top] = gn.get(top, 0) + p.grad.norm().item() ** 2
print("  init grad norms:", {k: f"{v**0.5:.2e}" for k, v in gn.items()})
print(f"  init logits std over train pairs: {out.std().item():.4f}")

hist = []
for ep in range(EPOCHS):
    model.train(); opt.zero_grad()
    out = fwd(train_idx)
    loss = lossf(out, y[train_idx])
    loss.backward(); opt.step()
    if ep % max(1, EPOCHS // 10) == 0 or ep == EPOCHS - 1:
        model.eval()
        with torch.no_grad():
            s = fwd().numpy()
        yt = y_all.astype(bool)
        tr_auc = roc_auc_score(yt[train_idx], s[train_idx])
        ho = heldout_mask
        rec = dict(ep=ep, loss=round(loss.item(), 4), train_auc=round(tr_auc, 3),
                   AP_all=round(average_precision_score(yt, s), 4),
                   AP_heldout=round(average_precision_score(yt[ho], s[ho]), 4),
                   AUC_heldout=round(roc_auc_score(yt[ho], s[ho]), 3),
                   dmAUC_heldout=round(matched_auc(yt[ho], s[ho], D[pi, pj][ho]), 3),
                   logit_std=round(float(s.std()), 4))
        hist.append(rec); print("  ", rec, flush=True)
for k, v in embed_stats().items():
    print(f"  final {k}: {v}")
print(f"  ref: distance AP_heldout={average_precision_score(y_all[heldout_mask], -D[pi,pj][heldout_mask]):.4f} "
      f"prevalence={y_all[heldout_mask].mean():.4f}  time={time.time()-t0:.0f}s")

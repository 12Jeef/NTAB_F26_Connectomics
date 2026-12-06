"""Shared loading + metrics for debug experiments. Read-only on cache/synth."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score, roc_auc_score

SYNTH = Path(__file__).resolve().parent.parent / "cache" / "synth"


def load():
    neurons = pd.read_parquet(SYNTH / "neurons.parquet")
    synapses = pd.read_parquet(SYNTH / "synapses.parquet")
    traces = np.load(SYNTH / "traces.npy").astype(np.float64)  # (T, N), unit_id == row order
    ids = neurons.index.to_numpy()
    idx = {v: i for i, v in enumerate(ids)}
    N = len(ids)
    A = np.zeros((N, N), dtype=bool)  # A[pre, post]
    pre = synapses.index.get_level_values("pre_id").map(idx).to_numpy()
    post = synapses.index.get_level_values("post_id").map(idx).to_numpy()
    A[pre, post] = True
    xyz = neurons[["x", "y", "z"]].to_numpy()
    D = cdist(xyz, xyz)
    exc = (neurons["cell_class"] == "excitatory").to_numpy()
    return dict(neurons=neurons, traces=traces, A=A, D=D, xyz=xyz, exc=exc, ids=ids)


def matched_auc(labels, scores, distances, bin_um=10.0):
    """Same as synth/evaluate.py: negatives reweighted to positives' distance distribution."""
    labels = np.asarray(labels).astype(bool)
    bins = (np.asarray(distances) // bin_um).astype(int)
    pos = np.bincount(bins, labels)
    neg = np.bincount(bins, ~labels)
    w = np.where(labels, (neg > 0)[bins], (pos / np.maximum(neg, 1))[bins])
    return roc_auc_score(labels, scores, sample_weight=w)


def offdiag(M, sub=None):
    if sub is not None:
        M = M[np.ix_(sub, sub)]
    return M[~np.eye(M.shape[0], dtype=bool)]


def report(name, S, A, D, sub=None):
    y = offdiag(A, sub)
    s = offdiag(S, sub)
    d = offdiag(D, sub)
    yu = offdiag(A | A.T, sub)
    return dict(
        method=name,
        AP_dir=average_precision_score(y, s),
        AUC_dir=roc_auc_score(y, s),
        dmAUC_dir=matched_auc(y, s, d),
        dmAUC_undir=matched_auc(yu, s, d),
    )


def deconv(traces, gamma):
    """Inverse of c_t = gamma c_{t-1} + a s_t (frame-level approximation)."""
    s = traces[1:] - gamma * traces[:-1]
    return s

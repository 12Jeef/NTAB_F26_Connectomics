"""Apply the DIAGNOSIS.md §4 changes to official.ipynb (edits JSON only; does not execute)."""
import json
import re
import uuid
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "official.ipynb"
nb = json.loads(NB.read_text())
cells = {c["id"]: c for c in nb["cells"]}


def src(text):
    text = text.strip("\n") + "\n"
    lines = text.splitlines(keepends=True)
    lines[-1] = lines[-1].rstrip("\n")
    return lines


def set_code(cell_id, text):
    c = cells[cell_id]
    c["source"] = src(text)
    c["outputs"] = []
    c["execution_count"] = None


def new_cell(kind, text):
    c = {"cell_type": kind, "id": uuid.uuid4().hex[:8], "metadata": {}, "source": src(text)}
    if kind == "code":
        c["outputs"] = []
        c["execution_count"] = None
    return c


# ---------------------------------------------------------------------------------------
# Cell 1: run flags
# ---------------------------------------------------------------------------------------
c = cells["7b906a58"]
s = "".join(c["source"])
assert "moves ./cache/ to ./cache/synth/ effectively\nSYNTH = True\n" in s
s = s.replace(
    "# use synthetic data or not! moves ./cache/ to ./cache/synth/ effectively\nSYNTH = True\n",
    "# use synthetic data or not! reads ./cache/ from SYNTH_DIR instead\nSYNTH = True\n"
    "# which synthetic dataset to use. \"cache/synth\" is the main one (coupling=3);\n"
    "# \"cache/synth_g0\" is the coupling=0 control (see section 7). never overwrite cache/synth.\n"
    "SYNTH_DIR = \"cache/synth\"\n",
)
s = s.rstrip("\n") + """

# ncn dataset options
# number of neurons used for the ncn (None = all of them)
N_NEURONS = None
# True: predict pre -> post (directed). False: predict "connected in either direction"
LABEL_DIRECTED = True
# functional graph sparsity: each neuron keeps its TOPK_FUNCTIONAL strongest |correlation| partners
TOPK_FUNCTIONAL = 8
# True: keep an edge only if BOTH neurons pick each other (mutual kNN, much sparser)
# False: keep an edge if EITHER neuron picks the other (union kNN)
FUNCTIONAL_MUTUAL_KNN = False
# trains the ablation table (pair features only / + traces / + gnn / + ncn). slow, disable if not using
NCN_ABLATIONS = False
"""
c["source"] = src(s)

# ---------------------------------------------------------------------------------------
# Synth paths: "cache/synth/x" -> f"{SYNTH_DIR}/x"  (cells 7, 10, 16, 20, 23)
# ---------------------------------------------------------------------------------------
for cid in ["1837844d", "9e71f6e3", "f8d077a2", "f23a8c97", "414162ab"]:
    c = cells[cid]
    s = "".join(c["source"])
    s2 = re.sub(r'"cache/synth/([^"]+)"', r'f"{SYNTH_DIR}/\1"', s)
    assert s2 != s, cid
    c["source"] = src(s2)

# ---------------------------------------------------------------------------------------
# Cell 23: keep negative correlations; kNN builders rank by |correlation|
# ---------------------------------------------------------------------------------------
c = cells["414162ab"]
s = "".join(c["source"])
old_filter = '    functional_df = functional_df[functional_df["strength"] > 0]\n'
assert old_filter in s
s = s.replace(
    old_filter,
    "    # NOTE: negative correlations are kept on purpose. inhibitory connections show up as\n"
    "    # NEGATIVE correlations, so filtering strength > 0 throws away that evidence.\n"
    "    # the graph is sparsified later (top-k by |strength|) in the ncn dataset cell.\n",
)
old_knn = "    neighbors = np.argpartition(corr, -k, axis=1)[:, -k:]\n"
assert old_knn in s
s = s.replace(
    old_knn,
    "    # rank by |correlation| so strong negative (inhibitory-like) partners are kept too\n"
    "    abs_corr = np.abs(corr)\n"
    "    np.fill_diagonal(abs_corr, -np.inf)\n"
    "    neighbors = np.argpartition(abs_corr, -k, axis=1)[:, -k:]\n",
)
old_sort = "        cols = cols[np.argsort(corr[i, cols])[::-1]]\n"
assert old_sort in s
s = s.replace(old_sort, "        cols = cols[np.argsort(abs_corr[i, cols])[::-1]]\n")
old_lex = "            order = np.lexsort((neuron_ids, -scores[local_i]))\n"
assert old_lex in s
s = s.replace(
    old_lex,
    "            # rank by |correlation| so strong negative partners are kept too\n"
    "            order = np.lexsort((neuron_ids, -np.abs(scores[local_i])))\n",
)
c["source"] = src(s)

# ---------------------------------------------------------------------------------------
# Section 6 markdown
# ---------------------------------------------------------------------------------------
cells["1fff3349"]["source"] = src("""
# 6. NCN Model Testing

See [this](https://app.notion.com/p/Jeffrey-Trying-To-Understand-NCNs-401f756f6bd6802997bdf8f60f92b67a?source=copy_link) Notion page for detailed information about what is being implemented here.

See `debug/DIAGNOSIS.md` for why the model is built this way. In short:
- **Pair features go straight into the predictor**: distance, |correlation|, signed correlation, correlation × "pre is inhibitory", cell classes, and common-neighbor counts on the functional graph. Distance is by far the strongest clue, and inhibitory connections show up as *negative* correlations.
- **Each trace is split into a signal and a residual.** The signal is the mean of the whole trace (one number). The residual is the trace minus that mean (the fluctuations), and a small 1D CNN encodes it.
- **The functional graph is sparse**: top-k by |correlation|, with signed and weighted edges. A dense graph made every neuron look the same.
- **Split by neuron** (train/val/test neurons never overlap). Minibatch over pairs, class-weighted loss, epoch chosen on validation only.
- **Metrics**: AP, AUC, and the distance-matched AUC (dmAUC). dmAUC is 0.5 when the model knows nothing beyond "close neurons connect more".
""")

# ---------------------------------------------------------------------------------------
# Cell 36: model
# ---------------------------------------------------------------------------------------
set_code("022ebe09", r'''
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

PROFILE = False


class ProfiledModule(nn.Module):
    def __init__(self, *a, **kwa):
        super().__init__(*a, **kwa)

        self._name = None
        self._t0 = 0

    def start(self, name):
        if not PROFILE:
            return
        self._name = name
        self._t0 = time.time()

    def stop(self):
        if not PROFILE:
            return
        t1 = time.time()
        m_name = str(self.__class__.__name__)
        name = str(self._name)
        ms = (t1-self._t0) * 1e3
        print(f"{m_name}{' '*(30-len(m_name))}: {name}{' '*(15-len(name))} = {ms:.2f}ms")

    def stopstart(self, name):
        if not PROFILE:
            return
        self.stop()
        self.start(name)


class TraceEncoder(ProfiledModule):
    """
    Splits every trial trace into two parts:
      signal   = mean of the whole trace (one number)
      residual = trace - signal (the fluctuations over time)

    The signal is passed through as-is. The residual is encoded by a small strided 1D CNN,
    then mean- and max-pooled over time (padding masked out). Trials are averaged per neuron.

    Output: (n_neurons, 1 + n_trace_emb) = [signal, residual embedding]
    """

    def __init__(self, *, n_channels=16, n_trace_emb=32, n_layers=3, kernel_size=9, stride=4):
        super().__init__()

        self.n_trace_emb = n_trace_emb
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.stride = stride

        layers = []
        c_in = 1
        for _ in range(n_layers):
            layers += [
                nn.Conv1d(c_in, n_channels, kernel_size, stride=stride, padding=kernel_size // 2),
                nn.ReLU(),
            ]
            c_in = n_channels
        self.conv = nn.Sequential(*layers)

        self.project = nn.Sequential(
            nn.Linear(2 * n_channels, n_trace_emb),
            nn.ReLU(),
        )

    def out_lengths(self, lengths):
        k, s, p = self.kernel_size, self.stride, self.kernel_size // 2
        for _ in range(self.n_layers):
            lengths = (lengths + 2 * p - k) // s + 1
        return lengths

    def forward(self, signals, residuals, trial_lengths):
        """
        signals:       (n_neurons, max_trials)            mean of each trial (normalized)
        residuals:     (n_neurons, max_trials, max_time)  trial - its mean (normalized), zero-padded
        trial_lengths: (n_neurons, max_trials)            0 means no trial; otherwise actual length
        """

        n_neurons = residuals.shape[0]

        self.start("trials")

        valid = trial_lengths > 0
        neuron_idx, trial_idx = valid.nonzero(as_tuple=True)

        if neuron_idx.numel() == 0:
            return residuals.new_zeros((n_neurons, 1 + self.n_trace_emb))

        self.stopstart("conv")

        x = residuals[neuron_idx, trial_idx].unsqueeze(1)  # (n_trials, 1, max_time)
        z = self.conv(x)                                    # (n_trials, C, T')

        self.stopstart("pool")

        out_len = self.out_lengths(trial_lengths[neuron_idx, trial_idx]).clamp(min=1, max=z.shape[-1])
        mask = torch.arange(z.shape[-1], device=z.device)[None, :] < out_len[:, None]  # (n_trials, T')
        z_mean = (z * mask[:, None, :]).sum(-1) / out_len[:, None].to(z.dtype)
        z_max = z.masked_fill(~mask[:, None, :], float("-inf")).max(-1).values
        residual_emb = torch.cat([z_mean, z_max], dim=-1)                  # (n_trials, 2C)
        signal = signals[neuron_idx, trial_idx].unsqueeze(-1)               # (n_trials, 1)
        trial_emb = torch.cat([signal, residual_emb], dim=-1)               # (n_trials, 1 + 2C)

        self.stopstart("aggregate")

        # Average trial embeddings per neuron.
        trial_sum = trial_emb.new_zeros((n_neurons, trial_emb.shape[-1]))
        trial_sum.index_add_(0, neuron_idx, trial_emb)
        counts = trial_emb.new_zeros((n_neurons, 1))
        counts.index_add_(0, neuron_idx, trial_emb.new_ones((len(neuron_idx), 1)))
        neuron_emb = trial_sum / counts.clamp(min=1)

        self.stopstart("project")

        neuron_signal = neuron_emb[:, :1]
        neuron_residual = self.project(neuron_emb[:, 1:])
        r = torch.cat([neuron_signal, neuron_residual], dim=-1)

        self.stop()

        return r


class SignedGNNLayer(ProfiledModule):
    """One message-passing step on the sparse functional graph.
    Positive- and negative-correlation neighbors get separate weights.
    Messages are weighted by |correlation| (rows of the adjacency are normalized)."""

    def __init__(self, *, n):
        super().__init__()

        self.self_linear = nn.Linear(n, n)
        self.pos_linear = nn.Linear(n, n, bias=False)
        self.neg_linear = nn.Linear(n, n, bias=False)

    def forward(self, h, adj_pos, adj_neg):
        # h: n_neurons x n ; adj_*: sparse n_neurons x n_neurons (row-normalized)
        self.start("nh")
        nh_pos = torch.sparse.mm(adj_pos, h)
        nh_neg = torch.sparse.mm(adj_neg, h)
        self.stopstart("relu")
        r = F.relu(self.self_linear(h) + self.pos_linear(nh_pos) + self.neg_linear(nh_neg))
        self.stop()
        return r


class FunctionalEncoder(ProfiledModule):
    def __init__(self, *, n, n_layers):
        super().__init__()

        self.layers = nn.ModuleList([SignedGNNLayer(n=n) for _ in range(n_layers)])

    def forward(self, h, adj_pos, adj_neg):
        for i, layer in enumerate(self.layers):
            self.start(f"layer{i}")
            # residual connection: a noisy graph can't wipe out each neuron's own identity
            h = h + layer(h, adj_pos, adj_neg)
            self.stop()
        return h


class DirectedNCNPredictor(ProfiledModule):
    """Scores a (src -> dst) pair from:
      pair features (distance, correlation, classes, common-neighbor counts, ...)
      src / dst embeddings and their elementwise product
      mean embedding of their common functional neighbors (NCN)"""

    def __init__(self, *, n_neuron_emb, n_pair_feat, dropout=0.1, use_ncn=True):
        super().__init__()

        self.use_ncn = use_ncn

        n_in = n_pair_feat + (4 if use_ncn else 3) * n_neuron_emb
        self.mlp = nn.Sequential(
            nn.Linear(n_in, n_neuron_emb),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_neuron_emb, n_neuron_emb),
            nn.ReLU(),
            nn.Linear(n_neuron_emb, 1),
        )

    def forward(self, h, q_pairs, pair_feats, f_adj):
        # q_pairs: 2 x n_pairs (src, dst) ; pair_feats: n_pairs x n_pair_feat ; f_adj: bool n x n

        self.start("lookup")

        src, dst = q_pairs
        src_h = h[src]
        dst_h = h[dst]
        parts = [pair_feats, src_h, dst_h, src_h * dst_h]

        if self.use_ncn:
            self.stopstart("ncn")
            common = (f_adj[src] & f_adj[dst]).to(h.dtype)  # n_pairs x n_neurons
            nh_h = (common @ h) / common.sum(dim=1, keepdim=True).clamp(min=1)
            parts.append(nh_h)

        self.stopstart("mlp")

        r = self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)

        self.stop()

        return r


class DirectedNCN(ProfiledModule):
    def __init__(
            self, *,
            n_neuron_feat, n_pair_feat,
            n_trace_channels=16, n_trace_emb=32, n_neuron_emb=64, n_gnn_layers=2, dropout=0.1,
            use_traces=True, use_functional=True, use_ncn=True,
        ):
        super().__init__()

        self.config = dict(
            n_neuron_feat=n_neuron_feat, n_pair_feat=n_pair_feat,
            n_trace_channels=n_trace_channels, n_trace_emb=n_trace_emb, n_neuron_emb=n_neuron_emb,
            n_gnn_layers=n_gnn_layers, dropout=dropout,
            use_traces=use_traces, use_functional=use_functional, use_ncn=use_ncn,
        )

        self.trace_encoder = (
            TraceEncoder(n_channels=n_trace_channels, n_trace_emb=n_trace_emb)
            if use_traces else None
        )
        n_in = n_neuron_feat + ((1 + n_trace_emb) if use_traces else 0)
        assert n_in > 0, "need node features or traces"
        self.input = nn.Sequential(
            nn.Linear(n_in, n_neuron_emb),
            nn.ReLU(),
        )
        self.encoder = (
            FunctionalEncoder(n=n_neuron_emb, n_layers=n_gnn_layers)
            if use_functional else None
        )
        self.predictor = DirectedNCNPredictor(
            n_neuron_emb=n_neuron_emb,
            n_pair_feat=n_pair_feat,
            dropout=dropout,
            use_ncn=use_ncn,
        )

    def embed(self, signals, residuals, trial_lengths, feats, f_adj_pos, f_adj_neg):
        """Node embeddings for every neuron: n_neurons x n_neuron_emb."""
        self.start("trace")
        parts = [feats]
        if self.trace_encoder is not None:
            parts.append(self.trace_encoder(signals, residuals, trial_lengths))
        self.stopstart("input")
        h = self.input(torch.cat(parts, dim=-1))
        self.stopstart("enc")
        if self.encoder is not None:
            h = self.encoder(h, f_adj_pos, f_adj_neg)
        self.stop()
        return h

    def score(self, h, q_pairs, pair_feats, f_adj):
        """Logits for the query pairs, given node embeddings h."""
        return self.predictor(h, q_pairs, pair_feats, f_adj)

    def forward(self, signals, residuals, trial_lengths, feats, f_adj_pos, f_adj_neg, q_pairs, pair_feats, f_adj):
        h = self.embed(signals, residuals, trial_lengths, feats, f_adj_pos, f_adj_neg)
        return self.score(h, q_pairs, pair_feats, f_adj)

    def serialize(self):
        return {
            "model_state_dict": self.state_dict(),
            "config": self.config,
        }

    @classmethod
    def deserialize(cls, checkpoint):
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        return model
''')

# ---------------------------------------------------------------------------------------
# Cell 37: dataset
# ---------------------------------------------------------------------------------------
set_code("f09edc98", r'''
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

pd.set_option("future.no_silent_downcasting", True)

SPLIT_FRACS = (0.7, 0.15, 0.15)  # train / val / test NEURONS
SPLIT_NAMES = {0: "train", 1: "val", 2: "test"}

rng = np.random.default_rng(42)

ids_np = neurons_df[["x", "y", "z"]].dropna().index.to_numpy()
if N_NEURONS is not None:
    ids_np = ids_np[:N_NEURONS]

PAIR_FEATURE_NAMES = [
    "dist", "dist^2",
    "|corr|", "corr", "corr*pre_inh",
    "pre_exc", "post_exc", "pre_exc*post_exc",
    "f_edge", "common_neighbors", "adamic_adar",
]


def sparse_row_normalized(M):
    """dense nonnegative N x N numpy -> row-normalized torch sparse tensor"""
    M = M / np.maximum(M.sum(axis=1, keepdims=True), 1e-12)
    r, c = np.nonzero(M)
    return torch.sparse_coo_tensor(
        torch.tensor(np.stack([r, c]), dtype=torch.long),
        torch.tensor(M[r, c], dtype=torch.float32),
        M.shape,
    ).coalesce()


def build_dataset(ids, *, topk=TOPK_FUNCTIONAL, mutual=FUNCTIONAL_MUTUAL_KNN, directed=LABEL_DIRECTED):
    ids = np.asarray(ids)
    N = len(ids)
    id_to_idx = pd.Series(np.arange(N), index=ids)
    neurons = neurons_df.loc[ids]

    # ---- traces: signal (mean of the trace) and residual (trace - signal) ----
    traces = load_traces_for_ids(ids)
    max_trials = max(1, max(len(t) for t in traces))
    max_time = max([len(trial) for neuron_trials in traces for trial in neuron_trials] + [1])
    signals = torch.zeros((N, max_trials), dtype=torch.float32)
    residuals = torch.zeros((N, max_trials, max_time), dtype=torch.float32)
    trial_lengths = torch.zeros((N, max_trials), dtype=torch.long)
    for i, neuron_trials in enumerate(traces):
        for j, trial in enumerate(neuron_trials):
            trial = np.asarray(trial, dtype=np.float32)
            signal = float(trial.mean())
            signals[i, j] = signal
            residuals[i, j, :len(trial)] = torch.from_numpy(trial - signal)
            trial_lengths[i, j] = len(trial)
    valid = trial_lengths > 0
    # signal: z-scored across all trials. residual: divided by ONE global std, so the
    # relative size of each neuron's fluctuations is kept.
    sig_mean, sig_std = signals[valid].mean(), signals[valid].std()
    signals = torch.where(valid, (signals - sig_mean) / (sig_std + 1e-8), torch.zeros_like(signals))
    time_mask = torch.arange(max_time)[None, None, :] < trial_lengths[:, :, None]
    res_std = residuals[time_mask].std()
    residuals = residuals / (res_std + 1e-8)

    # ---- node features: cell class + normalized position ----
    exc = (neurons["cell_class"] == "excitatory").to_numpy(dtype=np.float32)
    inh = (neurons["cell_class"] == "inhibitory").to_numpy(dtype=np.float32)
    xyz = neurons[["x", "y", "z"]].to_numpy(dtype=np.float64)
    xyz_norm = (xyz - xyz.mean(axis=0)) / (xyz.std(axis=0) + 1e-8)
    feats = torch.tensor(np.column_stack([exc, inh, xyz_norm]), dtype=torch.float32)

    # ---- functional correlation matrix (signed, symmetric) ----
    f_df = functional_df.reset_index()
    f_df = f_df[
        f_df["pre_id"].isin(id_to_idx.index)
        & f_df["post_id"].isin(id_to_idx.index)
        & (f_df["pre_id"] != f_df["post_id"])
    ]
    C = np.zeros((N, N), dtype=np.float32)
    C[id_to_idx[f_df["pre_id"]].to_numpy(), id_to_idx[f_df["post_id"]].to_numpy()] = f_df["strength"].to_numpy()
    C = np.where(np.abs(C) >= np.abs(C.T), C, C.T)  # symmetrize, keep the stronger entry
    np.fill_diagonal(C, 0)
    C_abs = np.abs(C)

    # ---- sparse functional graph: top-k partners by |corr| ----
    k = min(topk, N - 1)
    nbr = np.argpartition(-C_abs, k, axis=1)[:, :k]
    G = np.zeros((N, N), dtype=bool)
    G[np.repeat(np.arange(N), k), nbr.ravel()] = True
    G = (G & G.T) if mutual else (G | G.T)
    G &= C_abs > 0
    np.fill_diagonal(G, False)

    # signed, |corr|-weighted adjacency for message passing
    W = np.where(G, C_abs, 0).astype(np.float32)
    f_adj_pos = sparse_row_normalized(np.where(C > 0, W, 0))
    f_adj_neg = sparse_row_normalized(np.where(C < 0, W, 0))

    # common-neighbor features on the sparse graph
    Gf = G.astype(np.float32)
    deg = Gf.sum(axis=1)
    CN = Gf @ Gf                                     # number of common neighbors
    AA = (Gf / np.log(deg + 2.0)[None, :]) @ Gf      # Adamic-Adar: rare common neighbors count more

    # ---- labels ----
    s_df = synapses_df.reset_index()
    s_df = s_df[
        s_df["pre_id"].isin(id_to_idx.index)
        & s_df["post_id"].isin(id_to_idx.index)
        & (s_df["pre_id"] != s_df["post_id"])
    ]
    Y = np.zeros((N, N), dtype=bool)
    Y[id_to_idx[s_df["pre_id"]].to_numpy(), id_to_idx[s_df["post_id"]].to_numpy()] = True
    if not directed:
        Y |= Y.T
    np.fill_diagonal(Y, False)

    # ---- split by NEURON: a pair belongs to a split only if both neurons are in it ----
    perm = rng.permutation(N)
    n_train = int(N * SPLIT_FRACS[0])
    n_val = int(N * SPLIT_FRACS[1])
    part = np.full(N, 2)
    part[perm[:n_train]] = 0
    part[perm[n_train:n_train + n_val]] = 1

    pi, pj = np.nonzero(~np.eye(N, dtype=bool))
    same = part[pi] == part[pj]
    pi, pj = pi[same], pj[same]
    pair_split = part[pi]

    # ---- pair features (all normalized; unsupervised, so computing stats on all pairs is fine) ----
    D = cdist(xyz, xyz, metric="euclidean")
    d = D[pi, pj]
    d_norm = (d - d.mean()) / (d.std() + 1e-8)
    c = C[pi, pj]
    c_norm = c / (c.std() + 1e-8)
    aa = AA[pi, pj]
    pair_feats = np.column_stack([
        d_norm, d_norm ** 2,
        np.abs(c_norm), c_norm, c_norm * inh[pi],
        exc[pi], exc[pj], exc[pi] * exc[pj],
        G[pi, pj].astype(np.float32), CN[pi, pj] / max(k, 1), aa / (aa.std() + 1e-8),
    ])
    assert pair_feats.shape[1] == len(PAIR_FEATURE_NAMES)

    data = dict(
        ids=ids,
        signals=signals,
        residuals=residuals,
        trial_lengths=trial_lengths,
        feats=feats,
        f_adj_pos=f_adj_pos,
        f_adj_neg=f_adj_neg,
        f_adj=torch.tensor(G),
        q_pairs=torch.tensor(np.stack([pi, pj]), dtype=torch.long),
        pair_feats=torch.tensor(pair_feats, dtype=torch.float32),
        labels=torch.tensor(Y[pi, pj], dtype=torch.float32),
        distances=torch.tensor(d, dtype=torch.float32),
        corr=torch.tensor(c, dtype=torch.float32),
        pair_split=torch.tensor(pair_split, dtype=torch.long),
    )

    print(f"neurons: {N}   traces: {tuple(residuals.shape)}   node feats: {tuple(feats.shape)}")
    print(f"functional graph: k={k} mutual={mutual} edges={int(G.sum())} "
          f"density={G.sum() / (N * (N - 1)):.4f} mean degree={deg.mean():.1f}")
    print(f"pair features: {PAIR_FEATURE_NAMES}")

    return data


data = build_dataset(ids_np)
''')

# ---------------------------------------------------------------------------------------
# Cell 38: split stats
# ---------------------------------------------------------------------------------------
set_code("c647addd", r'''
train_idx = torch.nonzero(data["pair_split"] == 0).squeeze(1)
val_idx = torch.nonzero(data["pair_split"] == 1).squeeze(1)
test_idx = torch.nonzero(data["pair_split"] == 2).squeeze(1)

for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
    labels = data["labels"][idx].numpy()
    print(
        name,
        "pairs:", len(labels),
        "positives:", int(labels.sum()),
        "prevalence:", round(float(labels.mean()), 5),
    )
''')

# ---------------------------------------------------------------------------------------
# Cell 39: training
# ---------------------------------------------------------------------------------------
set_code("1517af0d", r'''
import copy
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

EPOCHS = 30
BATCH_SIZE = 16384     # pairs per step; node embeddings are recomputed every step
EVAL_BATCH_SIZE = 16384
LR = 3e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 5           # epochs without val improvement before stopping
VAL_METRIC = "ap"      # "ap" or "dmauc"


def matched_auc(labels, scores, distances, bin_um=10.0):
    """Distance-matched AUC (same as synth/evaluate.py): negatives are reweighted to the
    positives' distance distribution. 0.5 = nothing beyond distance."""
    labels = np.asarray(labels).astype(bool)
    bins = (np.asarray(distances) // bin_um).astype(int)
    pos = np.bincount(bins, labels)
    neg = np.bincount(bins, ~labels)
    weights = np.where(labels, (neg > 0)[bins], (pos / np.maximum(neg, 1))[bins])
    return roc_auc_score(labels, scores, sample_weight=weights)


def metrics(y_true, y_score, distances):
    y_true = np.asarray(y_true).astype(bool)
    return dict(
        ap=average_precision_score(y_true, y_score),
        auc=roc_auc_score(y_true, y_score),
        dmauc=matched_auc(y_true, y_score, distances),
    )


def node_inputs():
    return (
        data["signals"], data["residuals"], data["trial_lengths"], data["feats"],
        data["f_adj_pos"], data["f_adj_neg"],
    )


@torch.no_grad()
def score_pairs(model, idx):
    model.eval()
    h = model.embed(*node_inputs())
    return torch.cat([
        model.score(h, data["q_pairs"][:, b], data["pair_feats"][b], data["f_adj"])
        for b in idx.split(EVAL_BATCH_SIZE)
    ]).numpy()


def evaluate(model, idx):
    scores = score_pairs(model, idx)
    return metrics(data["labels"][idx].numpy(), scores, data["distances"][idx].numpy()), scores


def train_model(*, use_traces=True, use_functional=True, use_ncn=True, verbose=True):
    torch.manual_seed(0)

    model = DirectedNCN(
        n_neuron_feat=data["feats"].shape[1],
        n_pair_feat=data["pair_feats"].shape[1],
        n_trace_channels=16,
        n_trace_emb=32,
        n_neuron_emb=64,
        n_gnn_layers=2,
        dropout=0.1,
        use_traces=use_traces,
        use_functional=use_functional,
        use_ncn=use_ncn,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # class-weighted loss on ALL training pairs instead of throwing negatives away
    y_train = data["labels"][train_idx]
    pos_weight = (1 - y_train.mean()) / y_train.mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history = []
    best_value = -float("inf")
    best_epoch = -1
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(EPOCHS):
        model.train()
        batch_losses = []
        for b in train_idx[torch.randperm(len(train_idx))].split(BATCH_SIZE):
            h = model.embed(*node_inputs())
            logits = model.score(h, data["q_pairs"][:, b], data["pair_feats"][b], data["f_adj"])
            loss = loss_fn(logits, data["labels"][b])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        val, _ = evaluate(model, val_idx)
        history.append(dict(epoch=epoch + 1, train_loss=float(np.mean(batch_losses)), **{f"val_{k}": v for k, v in val.items()}))
        if verbose:
            print(
                f"Epoch {epoch + 1:03d} | Train loss: {history[-1]['train_loss']:.4f} | "
                f"Val AP: {val['ap']:.4f} | Val AUC: {val['auc']:.4f} | Val dmAUC: {val['dmauc']:.4f}"
            )

        # model selection on VALIDATION only
        if val[VAL_METRIC] > best_value:
            best_value = val[VAL_METRIC]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    if verbose:
        print("=" * 30)
        print(f"picking Epoch {best_epoch + 1:03d} | Val {VAL_METRIC}: {best_value:.4f}")
    return model, history


if NCN_MODEL_TRAIN:

    model, history = train_model()
    torch.save(model.serialize(), "cache/ncn.pth")

    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="Train loss", color="tab:blue")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss (class-weighted BCE)")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_ap"] for h in history], label="Val AP", color="tab:orange")
    ax2.plot(epochs, [h["val_dmauc"] for h in history], label="Val dmAUC", color="tab:green")
    ax2.set_ylabel("Validation metric")
    fig.legend(loc="upper right")
    ax1.grid(True)
    plt.title("NCN: training loss and validation metrics")
    plt.tight_layout()
    plt.show()

else:

    checkpoint = torch.load(
        "cache/ncn.pth",
        map_location="cpu",
        weights_only=True,
    )
    model = DirectedNCN.deserialize(checkpoint)
''')

# ---------------------------------------------------------------------------------------
# Cell 40: evaluation
# ---------------------------------------------------------------------------------------
set_code("df21363b", r'''
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

model.eval()

val_metrics, val_scores = evaluate(model, val_idx)
test_metrics, test_scores = evaluate(model, test_idx)

y_val = data["labels"][val_idx].numpy().astype(bool)
y_test = data["labels"][test_idx].numpy().astype(bool)
d_test = data["distances"][test_idx].numpy()
c_test = data["corr"][test_idx].numpy()

# decision threshold chosen on VALIDATION (max F1), not a fixed 0
precision, recall, thresholds = precision_recall_curve(y_val, val_scores)
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
best_threshold = thresholds[np.argmax(f1[:-1])]
print(f"Threshold (max val F1): {best_threshold:.4f}")

bench(test_scores > best_threshold, y_test)

# compare against simple baselines on the SAME test pairs
results = pd.DataFrame({
    "NCN": test_metrics,
    "-distance": metrics(y_test, -d_test, d_test),
    "|corr|": metrics(y_test, np.abs(c_test), d_test),
}).T
results["prevalence"] = y_test.mean()
display(results.round(4))

plt.figure(figsize=(8, 6))
for name, scores in [("NCN", test_scores), ("-distance", -d_test), ("|corr|", np.abs(c_test))]:
    p, r, _ = precision_recall_curve(y_test, scores)
    plt.plot(r, p, label=f"{name} (AP = {results.loc[name, 'ap']:.4f})")
plt.axhline(
    y=y_test.mean(),
    linestyle="--",
    color="gray",
    label=f"Random baseline (prevalence = {y_test.mean():.4f})",
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (test neurons)")
plt.legend()
plt.grid(True)
plt.show()

print(f"NCN test   AP: {test_metrics['ap']:.4f}   AUC: {test_metrics['auc']:.4f}   dmAUC: {test_metrics['dmauc']:.4f}")
''')

# ---------------------------------------------------------------------------------------
# Cell 41: distance-threshold bench on the test pairs
# ---------------------------------------------------------------------------------------
set_code("c3286d2d", r'''
if DISTANCE_BENCH:

    y_pred = data["distances"][test_idx].numpy() <= best_distance
    y_true = data["labels"][test_idx].numpy().astype(bool)

    bench(y_pred, y_true)
''')

# ---------------------------------------------------------------------------------------
# New cells: ablation table + coupling=0 control
# ---------------------------------------------------------------------------------------
ablation_md = new_cell("markdown", """
## 6.1. Ablations

Which parts of the model earn their keep? Each row retrains from scratch and is scored on the same test neurons. "Pair features only" still includes the graph-derived pair features (common neighbors, Adamic-Adar), but has no trace encoder, no GNN, and no NCN aggregation.
""")
ablation_code = new_cell("code", r'''
if NCN_ABLATIONS:

    configs = {
        "pair features only": dict(use_traces=False, use_functional=False, use_ncn=False),
        "+ traces (signal/residual)": dict(use_traces=True, use_functional=False, use_ncn=False),
        "+ traces + GNN": dict(use_traces=True, use_functional=True, use_ncn=False),
        "+ traces + GNN + NCN (full)": dict(use_traces=True, use_functional=True, use_ncn=True),
    }
    rows = {}
    for name, cfg in configs.items():
        print(f"training: {name}")
        m, _ = train_model(**cfg, verbose=False)
        rows[name], _ = evaluate(m, test_idx)
    rows["-distance"] = metrics(y_test, -d_test, d_test)
    rows["|corr|"] = metrics(y_test, np.abs(c_test), d_test)
    display(pd.DataFrame(rows).T.round(4))
''')
control_md = new_cell("markdown", """
# 7. Coupling = 0 Control

If the neurons are not coupled at all (`coupling=0`), the activity carries **no** information about the wiring. A correct pipeline must then give **dmAUC ≈ 0.5**. Anything clearly above that means the model is exploiting an artifact, not activity.

1. Run the cell below once with `MAKE_CONTROL_DATASET = True`. It writes a **new** folder, `cache/synth_g0`, and never touches `cache/synth`.
2. In section 0, set `SYNTH_DIR = "cache/synth_g0"` and rerun the notebook.
3. Compare test dmAUC: expect about 0.65 on `cache/synth` and about 0.5 on `cache/synth_g0`.
""")
control_code = new_cell("code", r'''
import os
import subprocess
import sys

MAKE_CONTROL_DATASET = False

CONTROL_DIR = os.path.abspath("cache/synth_g0")

if MAKE_CONTROL_DATASET:
    if os.path.exists(CONTROL_DIR):
        print(f"Skip! {CONTROL_DIR} already exists")
    else:
        # the synth package lives at the repo root (one level up from this notebook)
        subprocess.run(
            [sys.executable, "-m", "synth.dataset", CONTROL_DIR, "coupling=0"],
            cwd=os.path.abspath(".."),
            check=True,
        )
        print(f"Wrote control dataset to {CONTROL_DIR}")
''')

order = [c["id"] for c in nb["cells"]]
i = order.index("c3286d2d") + 1
nb["cells"][i:i] = [ablation_md, ablation_code, control_md, control_code]

NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("patched", NB)

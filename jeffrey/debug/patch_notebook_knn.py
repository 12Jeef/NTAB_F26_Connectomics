"""Merge the two top-k filters: section 4 builds the full correlation lookup + the ONE kNN graph
(functional_df); build_dataset uses functional_df as-is. Edits JSON only; does not execute."""
import json
from pathlib import Path

NB = Path(__file__).resolve().parent.parent / "official.ipynb"
nb = json.loads(NB.read_text())
cells = {c["id"]: c for c in nb["cells"]}


def src(text):
    text = text.strip("\n") + "\n"
    lines = text.splitlines(keepends=True)
    lines[-1] = lines[-1].rstrip("\n")
    return lines


def get(cid):
    return "".join(cells[cid]["source"])


def put(cid, text, clear=False):
    cells[cid]["source"] = src(text)
    if clear and cells[cid]["cell_type"] == "code":
        cells[cid]["outputs"] = []
        cells[cid]["execution_count"] = None


def replace_once(text, old, new):
    assert text.count(old) == 1, (text.count(old), old[:80])
    return text.replace(old, new)


# ---------------------------------------------------------------------------------------
# Cell 1: flag comments
# ---------------------------------------------------------------------------------------
s = get("7b906a58")
s = replace_once(
    s,
    "# functional graph sparsity: each neuron keeps its TOPK_FUNCTIONAL strongest |correlation| partners\n",
    "# functional graph sparsity: each neuron keeps its TOPK_FUNCTIONAL strongest |correlation| partners.\n"
    "# this is the ONLY top-k filter; it is applied once in section 4 to build functional_df.\n",
)
put("7b906a58", s)

# ---------------------------------------------------------------------------------------
# Section 4 markdown
# ---------------------------------------------------------------------------------------
put("06294d1d", """
# 4. Construct Functional Graph

This section builds two things from the calcium traces.

**1. `corr_ids`, `corr_matrix`**: the full pairwise correlation lookup, with no filtering. `corr_matrix[i, j]` is the Pearson correlation between neurons `corr_ids[i]` and `corr_ids[j]`. It is `NaN` when the pair was never recorded together, and on the diagonal. The NCN uses it for the `|corr|` / `corr` pair features of **every** pair. Throwing away the correlations of non-graph pairs costs about 0.06 dmAUC (see `debug/DIAGNOSIS.md`).

**2. `functional_df`**: the functional graph, made by the **single** top-k filter (`knn_graph`). Each neuron keeps its `TOPK_FUNCTIONAL` strongest partners by **|correlation|**, so strong negative (inhibitory-like) partners are kept too. The graph is then made symmetric: an edge is kept if *either* neuron picked the other (union), or only if *both* did when `FUNCTIONAL_MUTUAL_KNN = True`. Both directions are stored.

| Key | Type | Description |
| - | - | - |
| `pre_id` | int | INDEX, one neuron id |
| `post_id` | int | INDEX, the other neuron id (every edge is stored in both directions) |
| `strength` | float | signed Pearson correlation of the pair |
""")

# ---------------------------------------------------------------------------------------
# Cell 23: correlation lookup + single kNN filter
# ---------------------------------------------------------------------------------------
s = get("414162ab")
start = s.index("def raghav_knn_edges(")
head = s[:start]  # preprocess_trace + plot, unchanged

body = r'''
def raghav_correlations(traces, node_ids):
    """Full Pearson correlation matrix from one trace per neuron (adapted from raghav_knn_edges,
    without the top-k step). Returns (node_ids, corr) with NaN on the diagonal and for flat traces."""
    x = np.asarray(traces, dtype=np.float64)
    node_ids = np.asarray(node_ids)
    x = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1)
    keep = norms > 0
    corr = np.full((len(node_ids), len(node_ids)), np.nan, dtype=np.float32)
    corr[np.ix_(keep, keep)] = (x[keep] @ x[keep].T) / np.outer(norms[keep], norms[keep])
    np.fill_diagonal(corr, np.nan)
    return node_ids, corr


def corr_matrix_from_df(df, node_ids):
    """(pre_id, post_id) -> strength table holding all pairs  ->  dense correlation matrix."""
    node_ids = np.asarray(node_ids)
    lookup = pd.Series(np.arange(len(node_ids)), index=node_ids)
    f = df.reset_index()
    f = f[f["pre_id"].isin(lookup.index) & f["post_id"].isin(lookup.index)]
    corr = np.full((len(node_ids), len(node_ids)), np.nan, dtype=np.float32)
    corr[lookup[f["pre_id"]].to_numpy(), lookup[f["post_id"]].to_numpy()] = f["strength"].to_numpy()
    np.fill_diagonal(corr, np.nan)
    return node_ids, corr


def build_global_correlations(block_size=256):
    """Full correlation matrix across all MICrONS sessions: per-trial Pearson correlations are
    averaged over every trial in which both neurons were recorded. NaN = never recorded together.
    Saved to cache/functional/corr_matrix.npy (memmap) + corr_ids.npy."""
    # Stable global ordering of anatomical neurons.
    neuron_ids = np.sort(neurons_df.index.unique())
    n = len(neuron_ids)

    global_lookup = {int(nid): i for i, nid in enumerate(neuron_ids)}

    cache_dir = Path("cache/global_correlations")
    cache_dir.mkdir(parents=True, exist_ok=True)

    sums = np.lib.format.open_memmap(
        cache_dir / "sums.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n, n),
    )
    counts = np.lib.format.open_memmap(
        cache_dir / "counts.npy",
        mode="w+",
        dtype=np.uint32,
        shape=(n, n),
    )

    sums[:] = 0
    counts[:] = 0

    for (session, scan_idx), group in traces_by_session_key:
        session_neuron_ids = group.index.to_numpy(dtype=np.int64)
        session_unit_ids = group["unit_id"].to_numpy(dtype=np.int64)

        global_rows = np.array(
            [global_lookup[int(nid)] for nid in session_neuron_ids]
        )

        session_key = f"{session}_{scan_idx}"

        with reader.MicronsReader(data_path) as r:
            if f"sessions/{session_key}" not in r.f:
                print(f"Missing HDF5 session: {session_key}")
                print(f"Available sessions: {list(r.f['sessions'].keys())[:30]}")
                continue

            available_units = np.asarray(
                r.f[f"sessions/{session_key}/meta/unit_ids"]
            )

            row_lookup = {
                int(uid): i for i, uid in enumerate(available_units)
            }

            # Filter missing functional units, preserving neuron/unit pairing.
            keep = np.array([
                int(uid) in row_lookup for uid in session_unit_ids
            ])

            session_neuron_ids = session_neuron_ids[keep]
            session_unit_ids = session_unit_ids[keep]
            global_rows = global_rows[keep]

            row_idx = np.array([
                row_lookup[int(uid)] for uid in session_unit_ids
            ])

            trial_indices = sorted(
                r.f[f"sessions/{session_key}/trials"].keys(),
                key=int,
            )

            for trial_idx in trial_indices:
                trial = r.get_trial(
                    session_key,
                    trial_idx=int(trial_idx),
                    brain_area=None,
                )

                X = np.asarray(
                    trial["responses"], dtype=np.float32
                )[row_idx, :].copy()

                # Pearson correlation: center and normalize each trace.
                X -= X.mean(axis=1, keepdims=True)
                norms = np.linalg.norm(X, axis=1)
                valid = norms > 1e-8

                Z = np.zeros_like(X)
                Z[valid] = X[valid] / norms[valid, None]

                m = len(global_rows)

                for start in range(0, m, block_size):
                    stop = min(start + block_size, m)

                    corr = Z[start:stop] @ Z.T
                    valid_pairs = (
                        valid[start:stop, None] & valid[None, :]
                    )

                    # Map this session's correlations into global matrices.
                    gi = global_rows[start:stop]

                    sums[np.ix_(gi, global_rows)] += np.where(
                        valid_pairs, corr, 0
                    )

                    counts[np.ix_(gi, global_rows)] += valid_pairs.astype(
                        np.uint32
                    )

        print(
            f"Finished session {session_key}: "
            f"{len(session_neuron_ids)} neurons"
        )

    sums.flush()
    counts.flush()

    # Average over shared trials -> full correlation matrix (no top-k here).
    out_dir = Path("cache/functional")
    out_dir.mkdir(parents=True, exist_ok=True)
    corr_matrix = np.lib.format.open_memmap(
        out_dir / "corr_matrix.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n, n),
    )
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        block_sums = np.asarray(sums[start:stop])
        block_counts = np.asarray(counts[start:stop])
        block = np.divide(
            block_sums,
            block_counts,
            out=np.full(block_sums.shape, np.nan, dtype=np.float32),
            where=block_counts > 0,
        )
        block[np.arange(stop - start), np.arange(start, stop)] = np.nan
        corr_matrix[start:stop] = block
    corr_matrix.flush()
    np.save(out_dir / "corr_ids.npy", neuron_ids)

    return neuron_ids, corr_matrix


def knn_graph(node_ids, corr, k, mutual=False, block_size=1024):
    """THE functional-graph filter. Each neuron picks its k strongest partners by |corr|
    (NaN / unobserved pairs are never picked). Symmetrized: union (either picked the other) or
    mutual (both picked each other). Returns (pre_id, post_id) -> strength, both directions."""
    node_ids = np.asarray(node_ids)
    n = len(node_ids)
    k = min(k, n - 1)
    rows, cols = [], []
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        a = np.abs(np.asarray(corr[start:stop], dtype=np.float32))
        a = np.nan_to_num(a, nan=-1.0)
        a[np.arange(stop - start), np.arange(start, stop)] = -1.0  # never pick yourself
        nbr = np.argpartition(-a, k - 1, axis=1)[:, :k]
        ok = np.take_along_axis(a, nbr, axis=1) > 0
        r = np.repeat(np.arange(start, stop)[:, None], k, axis=1)
        rows.append(r[ok])
        cols.append(nbr[ok])
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)

    picked = pd.MultiIndex.from_arrays([rows, cols])
    if mutual:
        keep = picked.isin(pd.MultiIndex.from_arrays([cols, rows]))
        rows, cols = rows[keep], cols[keep]
    else:
        rows, cols = np.concatenate([rows, cols]), np.concatenate([cols, rows])
    edges = pd.DataFrame({"i": rows, "j": cols}).drop_duplicates()
    i = edges["i"].to_numpy()
    j = edges["j"].to_numpy()

    df = pd.DataFrame({
        "pre_id": node_ids[i].astype(np.int64),
        "post_id": node_ids[j].astype(np.int64),
        "strength": np.asarray(corr[i, j], dtype=np.float32),
    })
    return df.set_index(["pre_id", "post_id"]).sort_index()


# ---- 1. full correlation lookup (unfiltered) ----
# NOTE: negative correlations are kept on purpose. inhibitory connections show up as
# NEGATIVE correlations, so filtering strength > 0 throws away that evidence.
if SYNTH:

    if FUNCTIONAL_REGEN:
        # recompute from traces (cheap for synth; nothing is written to SYNTH_DIR)
        corr_ids, corr_matrix = raghav_correlations([
            load_traces(get_traces_by_neuron_id(neuron_id)[0])[0][0]
            for neuron_id in neurons_df.index
        ], neurons_df.index.to_numpy())
    else:
        # the synthetic functional.parquet already holds the correlation of every pair
        corr_ids, corr_matrix = corr_matrix_from_df(
            pd.read_parquet(f"{SYNTH_DIR}/functional.parquet"),
            np.sort(neurons_df.index.unique()),
        )

else:

    if FUNCTIONAL_REGEN:
        corr_ids, corr_matrix = build_global_correlations(block_size=256)
    else:
        # NOTE: requires a run with FUNCTIONAL_REGEN = True once (older caches only stored top-15 edges)
        corr_ids = np.load("cache/functional/corr_ids.npy")
        corr_matrix = np.load("cache/functional/corr_matrix.npy", mmap_mode="r")

# ---- 2. functional graph: the ONE top-k filter ----
functional_df = knn_graph(corr_ids, corr_matrix, k=TOPK_FUNCTIONAL, mutual=FUNCTIONAL_MUTUAL_KNN)

n_corr = len(corr_ids)
print(f"correlation lookup: {n_corr} neurons, "
      f"{np.isfinite(np.asarray(corr_matrix[:min(n_corr, 2000)])).mean():.3f} of (sampled) pairs observed")
print(f"functional graph: k={TOPK_FUNCTIONAL} mutual={FUNCTIONAL_MUTUAL_KNN} "
      f"edges={len(functional_df)} density={len(functional_df) / (n_corr * (n_corr - 1)):.4f} "
      f"negative edges={(functional_df['strength'] < 0).mean():.2f}")
print(functional_df.columns.to_list())
print(functional_df.shape)
display(functional_df.head())
'''
put("414162ab", head + body.lstrip("\n"), clear=True)

# ---------------------------------------------------------------------------------------
# Cell 37: build_dataset uses functional_df as-is + corr lookup; no second top-k
# ---------------------------------------------------------------------------------------
s = get("f09edc98")
s = replace_once(
    s,
    "def build_dataset(ids, *, topk=TOPK_FUNCTIONAL, mutual=FUNCTIONAL_MUTUAL_KNN, directed=LABEL_DIRECTED):\n",
    "def build_dataset(ids, *, directed=LABEL_DIRECTED):\n",
)
a = s.index("    # ---- functional correlation matrix (signed, symmetric) ----")
b = s.index("    # common-neighbor features on the sparse graph")
s = s[:a] + r'''    # ---- full correlation lookup (section 4) -> pair features for EVERY pair ----
    corr_pos = pd.Series(np.arange(len(corr_ids)), index=corr_ids)[ids].to_numpy()
    C = np.nan_to_num(np.asarray(corr_matrix[np.ix_(corr_pos, corr_pos)], dtype=np.float32), nan=0.0)
    np.fill_diagonal(C, 0)

    # ---- functional graph: functional_df used AS-IS (already top-k filtered in section 4) ----
    f_df = functional_df.reset_index()
    f_df = f_df[
        f_df["pre_id"].isin(id_to_idx.index)
        & f_df["post_id"].isin(id_to_idx.index)
        & (f_df["pre_id"] != f_df["post_id"])
    ]
    f_src = id_to_idx[f_df["pre_id"]].to_numpy()
    f_dst = id_to_idx[f_df["post_id"]].to_numpy()
    f_strength = f_df["strength"].to_numpy(dtype=np.float32)
    G = np.zeros((N, N), dtype=bool)
    G[f_src, f_dst] = True
    S = np.zeros((N, N), dtype=np.float32)  # signed edge strength
    S[f_src, f_dst] = f_strength

    # signed, |corr|-weighted adjacency for message passing
    f_adj_pos = sparse_row_normalized(np.where(S > 0, S, 0))
    f_adj_neg = sparse_row_normalized(np.where(S < 0, -S, 0))

''' + s[b:]
s = replace_once(
    s,
    "        G[pi, pj].astype(np.float32), CN[pi, pj] / max(k, 1), aa / (aa.std() + 1e-8),\n",
    "        G[pi, pj].astype(np.float32), CN[pi, pj] / max(TOPK_FUNCTIONAL, 1), aa / (aa.std() + 1e-8),\n",
)
s = replace_once(
    s,
    '''    print(f"functional graph: k={k} mutual={mutual} edges={int(G.sum())} "''',
    '''    print(f"functional graph (from functional_df): edges={int(G.sum())} "''',
)
assert "topk" not in s and "argpartition" not in s and "mutual" not in s, "leftover second filter"
put("f09edc98", s, clear=True)

# ---------------------------------------------------------------------------------------
# Section 6 markdown bullet
# ---------------------------------------------------------------------------------------
s = get("1fff3349")
s = replace_once(
    s,
    "- **The functional graph is sparse**: top-k by |correlation|, with signed and weighted edges. A dense graph made every neuron look the same.\n",
    "- **The functional graph is sparse**: `functional_df` from section 4 (the one top-k filter by |correlation|) is used as-is, with signed and weighted edges. A dense graph made every neuron look the same. The full correlation lookup (`corr_matrix`) supplies the `|corr|` / `corr` pair features for every pair.\n",
)
put("1fff3349", s)

NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("patched", NB)

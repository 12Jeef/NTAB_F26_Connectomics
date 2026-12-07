# NCN on synthetic data: diagnosis and planned notebook changes

All tests ran on `cache/synth` (1000 neurons, coupling = 3, seed = 0). Neither the dataset nor the notebook was modified. The evidence comes from the scripts in `jeffrey/debug/`:

| Script | What it does |
|---|---|
| `baselines.py` | Simple non-neural scores: distance, correlation, partial correlation, lagged, VAR |
| `ceiling.py` | Re-runs the simulator with the same seed (traces bit-identical) and records the hidden spikes, to see how much the calcium loses |
| `quick_a.py` | Recording length, correlation sign by cell class, directed vs undirected labels |
| `ncn_harness.py` | Runs the **exact** model code from `official.ipynb`, with on/off switches and an honest train/held-out split. Results are in `logs/` |
| `proposed.py` | A simple redesign, used to check what is achievable |

**Metric.** "dmAUC" is the README's *distance-matched AUC*. It asks whether the model knows anything **beyond "nearby neurons connect more"**. 0.5 means nothing beyond distance; higher is better.

---

## 1. The short version (high level)

The model is asked to guess which neurons are wired together. On this dataset, two kinds of clues exist:

1. **Distance.** Nearby neurons connect far more often. This is the strongest clue by a wide margin.
2. **Activity similarity.** Connected neurons' calcium traces are slightly correlated. The catch is that inhibitory neurons make their targets *less* active, so for them the correlation is **negative**.

The current model:

* **never sees distance**,
* **deletes every negative correlation**, which throws away the inhibitory clue (the strongest activity clue),
* **connects every neuron to about half of all other neurons** in its "functional graph", so averaging over neighbours turns every neuron into the same blurry average,
* summarizes each 20-minute trace using **only the last moment** of a small recurrent network, so per-neuron embeddings carry almost no information,
* trains on **100 neurons for ~25 effective steps** and grades itself on the same pairs it trained on.

So it has almost nothing useful to learn from, and not enough training to learn it. It ends up at chance.

What a fixed version can reach on this data is **AP ≈ 0.30 and dmAUC ≈ 0.65**. The current model gets AP 0.036. Even "closer = more likely connected" beats it at AP 0.137.

---

## 2. What signal actually exists (ceiling tests)

All 1000 neurons, directed labels (pre→post). 2.76% of pairs are connected.

| Score | AP | AUC | dmAUC | Meaning |
|---|---|---|---|---|
| −distance | 0.137 | 0.868 | 0.50 | Strongest single clue |
| signed corr (what the notebook uses) | 0.044 | 0.495 | **0.49** | Useless as fed |
| \|corr\| | 0.071 | 0.596 | 0.59 | Weak but real |
| \|partial corr\|, deconvolved | 0.076 | 0.596 | 0.59 | No better than \|corr\| |
| lagged / VAR (directional) | ~0.03 | ~0.5 | ~0.5 | Calcium has no timing information |
| \|corr\| of the **true hidden spikes** | 0.221 | 0.745 | 0.72 | What calcium blurs away |
| corr for **excitatory-pre** pairs only | – | – | **0.62** (+corr) | Excitatory edges: positive corr |
| corr for **inhibitory-pre** pairs only | – | – | **0.77** (−corr) | Inhibitory edges: negative corr. **The best clue, and it is deleted** |
| **Redesign** (distance + corr + cell class + common-neighbour features), test on unseen neurons | **0.30** | **0.90** | **0.66** | Realistic target |

More facts from the same tests:

* **Recording length matters.** \|corr\| dmAUC is 0.51, 0.53, 0.56, 0.59 at 2, 5, 10, 20 minutes, still climbing. More data would help on its own.
* **Direction is nearly unrecoverable.** Calcium decays over 1.5 s and frames are 160 ms apart, while a synapse acts within about 20 ms. A→B and B→A look identical. Only 11% of connections are reciprocal. Undirected labels roughly double AP for every method (\|corr\| 0.07 → 0.13).

---

## 3. What is wrong with the current model (from testing)

Ablation of the exact notebook model: 100 neurons, 300 epochs, 70/30 held-out pair split.

| Variant | Train AUC | Held-out AP | Held-out AUC | Held-out dmAUC |
|---|---|---|---|---|
| As-is (notebook settings, but 300 epochs) | 0.84 | 0.034 | 0.59 | 0.57 |
| As-is, lr 1e-2 | 0.99 | 0.032 | 0.54 | 0.52 (memorizes) |
| **Functional graph removed** | 0.80 | 0.039 | **0.62** | **0.60** |
| Traces removed (graph only) | 0.43 | 0.024 | 0.52 | 0.52 (outputs constant) |
| Sparse top-10 graph instead of dense | 0.95 | 0.029 | 0.57 | 0.56 |
| Free per-neuron vector instead of traces (capacity test) | 1.00 | 0.026 | 0.56 | 0.57 |
| Positions as node features | 0.99 | 0.056 | 0.77 | 0.54 |
| Distance injected (normalized) | 0.93 | 0.109 | 0.84 | 0.54 |
| Distance + correlation injected | 0.92 | 0.117 | 0.83 | 0.50 |
| *Reference: −distance* | – | 0.102 | 0.88 | 0.50 |

With only ~70 held-out positives, differences under ~0.03 are noise.

### Problem 1: distance is never given to the model
* **Simply:** the best clue is withheld.
* **Specifically:** `feats` is an empty `(N, 0)` tensor in `build_dataset`, and `NCN_DISTANCE_INJECT = False`. Turning distance on lifts held-out AUC from 0.59 to 0.84–0.87.
* **Caveat:** distance must be **normalized**. Fed raw in µm (up to ~600), the predictor's gradient is about 1,000× everything else's (42 vs 0.03), initial logits have std 2.6, and the loss starts at 0.90.

### Problem 2: negative correlations are deleted
* **Simply:** half the evidence (inhibitory connections) goes in the bin.
* **Specifically:** `functional_df = functional_df[functional_df["strength"] > 0]` in the functional-graph cell. Inhibitory pairs carry the strongest functional signal (dmAUC 0.77 using −corr). Signed correlation *without* knowing the presynaptic class is useless (0.49). The model needs both the sign and the class.

### Problem 3: the functional graph is ~54% dense, and it actively hurts
* **Simply:** every neuron is "connected" to half the others, so averaging over neighbours makes all neurons look identical. The common-neighbour (NCN) part is the same for nearly every pair.
* **Specifically:**
  * There are 5,236 edges among 9,900 pairs (536k of 999k on the full set), because every corr > 0 pair becomes an edge.
  * After the GNN, embeddings vary by **0.0013 across neurons** against a typical magnitude of 0.055. That is collapse.
  * The common-neighbour mask for a pair covers about 25% of all neurons, nearly the same set for every pair.
  * `FunctionalGNNLayer` reads `strength` and never uses it. A corr of 0.001 counts the same as 0.1.
  * **Removing the graph improves results** (AUC 0.59 → 0.62), and the graph alone produces constant outputs.

### Problem 4: the trace encoder throws away nearly everything
* **Simply:** each neuron's 20-minute recording is summarized by the final state of a small GRU, which mostly remembers the last few seconds.
* **Specifically:**
  * A GRU with 32 units reads one raw, unnormalized 7,500-step sequence, and only the last timestep's output is kept.
  * The synthetic data has **one trial per neuron**, so the "trial std" half of the embedding is always 0.
  * Embeddings vary 0.0085 across neurons; 34–41% of units are dead after the two stacked ReLUs; the gradient into the GRU is about 1e-3.
  * More fundamentally, connectivity lives in **how two traces relate**, which is a pair property. Separate per-neuron summaries can't easily express that.
  * The capacity test confirms it: a free learned vector per neuron memorizes the training pairs perfectly but generalizes no better (AUC 0.56).

### Problem 5: too little data and too little training
* **Simply:** the model stops before it starts learning.
* **Specifically:**
  * Only the first 100 neurons are used (`neurons_df.index[:100]`), giving 243 positive pairs.
  * Training is full-batch, so 1 step per epoch, at lr 1e-3, with patience 15 on a noisy val AP. The loss is still 0.693 (chance) when early stopping fires at about epoch 25.
  * With 300 epochs it does start fitting (train AUC 0.84), but on so few examples it overfits instead of generalizing.

### Problem 6: evaluation leaks
* **Simply:** the exam questions are the homework questions, and the grade is still failing.
* **Specifically:**
  * `ids_train = ids_val = ids_test = ids_np[:]`.
  * Training pairs include **every** positive, so val/test contain all of them.
  * The "best epoch" is chosen on what is effectively the test set.
  * The bench uses threshold `y_score > 0` on logits that are all slightly positive, which gives "predict everything connected" (TN = 0).

### Problem 7: directed labels with direction-blind inputs
* **Simply:** the model is asked "A→B or B→A?" with information that can't tell them apart.
* **Specifically:** labels come from `(pre_id, post_id)`, while correlation is symmetric and the calcium has no lag information (§2). The only usable direction clues are cell class (inhibitory vs excitatory pre) and class-specific connection rates.

### Minor issues
* In `NCN_SELECT_TOP` mode, `nh_h = common_mask @ h` overwrites the top-k sum computed on the line before it.
* `Dropout(0.2)` is too aggressive for ~500 training examples.
* `feature_linear` adds a second ReLU after `TraceEncoder.project`'s ReLU, so units die twice.
* The `distance_matched_auc` in the evaluation cell uses quantile bins and drops bins without both classes. Use the README's `matched_auc` so numbers are comparable.
* `rng` is re-created twice in the dataset cell, and the cell types list is empty in synth. Harmless, but noisy.

---

## 4. Planned notebook changes (cell by cell)

> **Status: applied** to `official.ipynb` by `debug/patch_notebook.py`. The notebook has not been run; the new cell code was only smoke-tested on a 60-neuron slice. Differences from the plan below:
> * The trace encoder splits each trace into a **signal** (the mean of the whole trace, one number, z-scored across neurons) and a **residual** (trace − signal, divided by one global std). The residual goes through a 3-layer strided 1D CNN with masked mean+max pooling. This replaces "Phase A: drop the encoder".
> * Graph density is reduced with **`TOPK_FUNCTIONAL = 8`** (union kNN: 10,962 edges, 1.1% density, mean degree 11). **`FUNCTIONAL_MUTUAL_KNN = True`** gives a mutual-kNN graph (5,038 edges, 0.5%).
> * **Single top-k filter** (`debug/patch_notebook_knn.py`). Section 4 builds (1) `corr_ids` / `corr_matrix`, the full unfiltered correlation lookup, and (2) `functional_df = knn_graph(...)`, the only top-k filter. `build_dataset` uses `functional_df` as-is. The full lookup is kept for the `|corr|` / `corr` pair features, because restricting them to graph edges dropped AP 0.30 → 0.24 and dmAUC 0.66 → 0.60 (tested at k = 8 and 15). For MICrONS, `build_global_correlations` saves `cache/functional/corr_matrix.npy` + `corr_ids.npy`, which needs one run with `FUNCTIONAL_REGEN = True`.
> * `USE_STRENGTH` and `MATCH_POSNEG` were removed (binary labels, class-weighted loss).
> * Synth paths now go through `SYNTH_DIR` so the coupling = 0 control is a one-line switch.
> * The MICrONS kNN builders (`raghav_knn_edges`, `build_global_knn`) now rank partners by |corr|. A cached real-data `functional.parquet` built with the old positive-only ranking needs `FUNCTIONAL_REGEN = True` once.

Ordered by impact. Steps 1–4 alone should take the model from chance to roughly the redesign numbers.

### Cell 1 (run flags)
* Add `N_NEURONS = None` (use all) instead of hard-coding `[:100]` later.
* Add `LABEL_DIRECTED = True/False`, to compare against undirected labels.
* Add `TOPK_FUNCTIONAL = 15` for the sparse graph.

### Cell 23 (functional graph)
* **Remove the `strength > 0` filter.** Keep negative correlations.
* Optionally store `abs_strength` alongside `strength`.
* Do the graph sparsification in the dataset cell, not here, so `functional_df` stays a complete lookup.

### Cell 36 (model)
1. **Make pairwise features the main input to the predictor.** The predictor MLP should receive, per query pair:
   * normalized distance and distance²,
   * \|corr\| and signed corr, both scaled by corr's std,
   * **corr × [presynaptic is inhibitory]**, the explicit sign-by-class interaction,
   * presynaptic class, postsynaptic class, and their product,
   * whether the pair is an edge in the sparse functional graph,
   * common-neighbour count and Adamic-Adar score on the sparse graph.

   This replaces the `NCN_DISTANCE_INJECT` / `NCN_CORRELATION_INJECT` toggles with a single always-on `pair_feats` tensor.
2. **GNN on a sparse, signed, weighted graph:**
   * Use separate weight matrices for positive and negative edges (like `self_linear` / `nh_linear`, plus a `neg_linear`).
   * Weight messages by \|corr\|.
   * Add a residual connection (`h = h + layer(h)`) so a bad graph can't wipe out node identity.
   * 1–2 layers.
3. **Replace the GRU-last-state trace encoder.** Phase it:
   * **Phase A:** drop it. Use simple per-neuron summary stats as node features: mean, std, std of first difference, event rate, cell class, normalized xyz. The redesign shows the GNN/node-embedding part adds only about +0.01, so the pair features carry the signal.
   * **Phase B, later:** if a learned encoder is wanted, z-score each trace, deconvolve (`x[t] − 0.9·x[t−1]`), split into windows, run a small 1D CNN with mean pooling, and compare pairs by **cross-correlating their time-resolved embeddings**. Do not use the last hidden state.
4. Predictor input becomes `[pair_feats, h_src, h_dst, h_src * h_dst, common-neighbour mean of h]`. Remove the double ReLU, set dropout to 0–0.1, and fix the `NCN_SELECT_TOP` overwrite bug.

### Cell 37 (dataset)
1. **Use all 1000 neurons.**
2. **Split by neuron, not by pair:**
   * Assign neurons 70/15/15 to train/val/test.
   * Train on pairs with both ends in train, validate on val–val pairs, test on test–test pairs.
   * This tests generalization to *unseen neurons*, which is what MICrONS needs.
   * Activity and correlation stay available for all neurons; only labels are hidden.
3. **Build the sparse functional graph:** symmetric top-k (k ≈ 15) by \|corr\|, keeping the sign as an edge attribute.
4. **Normalize every scalar input** (distance, corr, positions, trace stats) to zero mean and unit variance.
5. Precompute the pair-feature tensor for every ordered pair. 1M × ~11 floats is about 44 MB, which is fine.
6. Labels follow `LABEL_DIRECTED`. Drop `MATCH_POSNEG` subsampling; use class weighting instead (next cell).

### Cell 39 (training)
* **Minibatch over pairs** (batch ~4096, shuffle each epoch), recomputing node embeddings each step (cheap at N = 1000).
* Loss: `BCEWithLogitsLoss(pos_weight = n_neg / n_pos)` on all training pairs, instead of throwing away negatives.
* Optimizer: AdamW, lr ≈ 3e-3, small weight decay.
* Early stopping on **validation** AP or dmAUC, patience counted in epochs of minibatches. Never select on test.
* Log train loss, val AP, val AUC and val dmAUC each epoch.

### Cell 40 (evaluation)
* Report **AP, AUC and dmAUC** on the held-out test neurons, next to two baselines evaluated on the same pairs:
  * −distance (AP ≈ 0.14, dmAUC 0.50),
  * \|corr\| (AP ≈ 0.07, dmAUC ≈ 0.59).
* Swap `distance_matched_auc` for the README's `matched_auc` (from `synth/evaluate.py`).
* Choose the decision threshold on **val** (for example, max F1), not `0`.
* Add a small ablation table: pair features only, + GNN, + NCN. That shows which parts earn their keep.

### New final step: the control
* Generate a `coupling=0` dataset into a **separate** folder (for example `cache/synth_g0`; never overwrite `cache/synth`) and run the same notebook with a path switch.
* A correct pipeline gives **dmAUC ≈ 0.5** there. Anything higher means the model is exploiting an artifact rather than activity.

### Targets to expect after the changes

| Setting | AP | AUC | dmAUC |
|---|---|---|---|
| Current notebook | 0.036 | 0.59 | ~0.55 |
| After steps 1–4 (seen in `proposed.py`) | ~0.30 | ~0.90 | ~0.65 |
| coupling = 0 control | ~0.14 (distance only) | ~0.87 | ~0.50 |

---

## 5. Notes for the later move to MICrONS

* MICrONS imaging is the same 6.3 Hz GCaMP6s, so expect the same "no direction, weak correlation" limits, with fewer frames per pair. Neurons from different scans were never recorded together, so their correlation is undefined.
* Labels are much sparser: only about 150 presynaptic neurons have proofread axons. "Not connected" is only trustworthy when the presynaptic axon is proofread, so restrict negatives to those.
* Ding et al. 2025 (Nature) control for **axon-dendrite proximity** (co-travel length), not soma distance. On real data, the matched metric should match on proximity.

---

## 6. Parallelizable experiments (each one is an independent process)

| ID | Experiment | Status |
|---|---|---|
| A1 | \|corr\| vs recording length | done |
| A2 | Preprocessing sweep: raw / diff / deconv γ ∈ 0.85–0.95 / notebook `preprocess_trace` τ / z-score / global-signal removal | todo |
| A3 | Partial correlation / graphical lasso across regularization strengths | todo |
| A4 | Sign × presynaptic class | done |
| A5 | Directed vs undirected labels | done |
| B1–B4 | Notebook-model ablations (13 variants) | done |
| B5 | Notebook model + normalized distance + sparse signed graph | todo |
| C1 | Redesign feature-set grid | done (7 sets) |
| C2 | Sparse graph k ∈ {5, 10, 20, 40}; \|corr\| vs \|partial corr\| graph | todo |
| C3 | NCN variants: common neighbours, Adamic-Adar, resource allocation, min-strength weighting, NCNC | todo |
| C4 | GNN depth 1/2/3 × mean/sum/attention × signed vs unsigned edges | todo |
| C5 | Learned CNN trace encoder + pairwise cross-correlation head vs fixed \|corr\| | todo |
| C6 | Loss: pos_weight BCE vs balanced sampling vs focal vs ranking loss | todo |
| C7 | 5 seeds for each top configuration | todo |
| D1 | coupling = 0 control (new folder) | todo |
| D2 | coupling ∈ {1, 3, 6} dose-response | todo |
| D3 | Train on seed 0, test on seed 1 (a new network) | todo |
| D4 | Noise ∈ {0.05, 0.1, 0.2}, fps ∈ {6.25, 30} | todo |
| D5 | MICrONS-like: observe 10% of neurons, labels only from 15% "proofread" presynaptic neurons | todo |

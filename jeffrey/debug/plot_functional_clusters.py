"""Functional graph grouped by correlation clusters instead of soma position.

Left:  Louvain communities on the |corr| >= threshold graph. Each cluster is laid out on its own
       (spring layout, weight = |corr|) and clusters are packed in rows so they never overlap.
       Green = positive corr, red dashed = negative corr. Edges between clusters are drawn too.
Right: the full correlation matrix with neurons reordered by cluster (blocks on the diagonal = clumps).

Usage: python plot_functional_clusters.py [threshold=0.1] [synth_dir=../cache/synth]
Read-only on the synth dir."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

THRESH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
SYNTH = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "cache" / "synth"
OUT = f"functional_clusters_t{THRESH:g}.png"
MIN_CLUSTER = 10

POS, NEG = "#008a17", "#ec4647"           # validated pair (CVD dE 8.3) + dashed negatives as 2nd cue
NODE, TEXT, TEXT2, HULL, HULL_EDGE = "#9c9c9c", "#191919", "#666666", "#efefef", "#d4d4d4"

# ---- data ----
neurons = pd.read_parquet(SYNTH / "neurons.parquet")
full = pd.read_parquet(SYNTH / "functional.parquet").reset_index()
pairs = full[full["pre_id"] < full["post_id"]]
strong = pairs[pairs["strength"].abs() >= THRESH]

G = nx.Graph()
G.add_nodes_from(neurons.index)
G.add_weighted_edges_from(zip(strong["pre_id"], strong["post_id"], strong["strength"].abs()))
isolated = [n for n in G if G.degree(n) == 0]
H = G.subgraph([n for n in G if G.degree(n) > 0])

communities = sorted(nx.community.louvain_communities(H, weight="weight", seed=0), key=len, reverse=True)
modularity = nx.community.modularity(H, communities, weight="weight")
big_coms = [set(c) for c in communities if len(c) >= MIN_CLUSTER]
small = set().union(*[c for c in communities if len(c) < MIN_CLUSTER]) if len(big_coms) < len(communities) else set()

groups = [(f"{len(c)}", c) for c in big_coms]
if small:
    groups.append((f"{len(small)} in clusters <{MIN_CLUSTER}", small))
if isolated:
    groups.append((f"{len(isolated)} with no edge", set(isolated)))

# ---- cluster-first layout: each cluster alone, packed in rows ----
radii = [np.sqrt(len(c)) for _, c in groups]
row_w = sum(2 * r for r in radii) / np.sqrt(len(groups)) * 1.3
GAP = 1.6
pos, circles = {}, []
x = y = row_h = 0.0
for (label, com), rad in zip(groups, radii):
    if x > 0 and x + 2 * rad > row_w:
        x, y, row_h = 0.0, y - row_h - GAP, 0.0
    cx, cy = x + rad, y - rad
    sub = G.subgraph(com)
    p = nx.spring_layout(sub, weight="weight", seed=0, iterations=200) if sub.number_of_edges() else nx.circular_layout(sub)
    P = np.array(list(p.values()), dtype=float)
    P -= P.mean(axis=0)
    P *= rad * 0.9 / max(np.linalg.norm(P, axis=1).max(), 1e-9)
    for n, q in zip(p.keys(), P):
        pos[n] = q + (cx, cy)
    circles.append((label, cx, cy, rad))
    x += 2 * rad + GAP
    row_h = max(row_h, 2 * rad)

fig, (ax, axm) = plt.subplots(1, 2, figsize=(20, 10.5), gridspec_kw={"width_ratios": [1.2, 1]})

for label, cx, cy, rad in circles:
    ax.add_patch(plt.Circle((cx, cy), rad, facecolor=HULL, edgecolor=HULL_EDGE, lw=0.8, zorder=0))
    ax.text(cx, cy + rad + 0.3, label, color=TEXT2, fontsize=8, ha="center", va="bottom")

# edges: weakest first; between-cluster edges fainter so the clumps read
com_of = {n: i for i, (_, c) in enumerate(groups) for n in c}
s = strong["strength"].to_numpy()
a_ids, b_ids = strong["pre_id"].to_numpy(), strong["post_id"].to_numpy()
order = np.argsort(np.abs(s))
s, a_ids, b_ids = s[order], a_ids[order], b_ids[order]
segs = np.array([[pos[a], pos[b]] for a, b in zip(a_ids, b_ids)])
inside = np.array([com_of[a] == com_of[b] for a, b in zip(a_ids, b_ids)])
mag = np.abs(s)
lo, hi = THRESH, max(mag.max(), THRESH + 1e-6)
t = (mag - lo) / (hi - lo)
alpha = np.where(inside, 0.35 + 0.55 * t, 0.06)
width = np.where(inside, 0.6 + 1.6 * t, 0.4)
for sign, color, style in [(1, POS, "solid"), (-1, NEG, (0, (4, 2)))]:
    m = np.sign(s) == sign
    rgba = np.zeros((m.sum(), 4))
    rgba[:, :3] = to_rgb(color)
    rgba[:, 3] = alpha[m]
    ax.add_collection(LineCollection(segs[m], colors=rgba, linewidths=width[m], linestyles=style, zorder=1))

exc = neurons["cell_class"] == "excitatory"
for mask, marker, size, color, lw in [(exc, "o", 9, NODE, 0), (~exc, "^", 20, TEXT2, 0.4)]:
    xy = np.array([pos[n] for n in neurons.index[mask]])
    ax.scatter(xy[:, 0], xy[:, 1], s=size, c=color, marker=marker, edgecolors="white", linewidths=lw, zorder=3)

n_pos, n_neg = int((s > 0).sum()), int((s < 0).sum())
ax.legend(handles=[
    Line2D([], [], color=POS, lw=2, label=f"positive corr ({n_pos:,} edges)"),
    Line2D([], [], color=NEG, lw=2, ls=(0, (4, 2)), label=f"negative corr ({n_neg:,} edges)"),
    Line2D([], [], color=NODE, marker="o", lw=0, markersize=5, label=f"excitatory neuron ({exc.sum():,})"),
    Line2D([], [], color=TEXT2, marker="^", lw=0, markersize=7, label=f"inhibitory neuron ({(~exc).sum():,})"),
    Patch(facecolor=HULL, edgecolor=HULL_EDGE, label="correlation cluster (label = # neurons)"),
    Line2D([], [], color=NODE, lw=1, alpha=0.4, label="faint lines = edges between clusters"),
], loc="upper left", bbox_to_anchor=(0, 0.02), ncol=2, frameon=False, labelcolor=TEXT, fontsize=10)
ax.set_title(f"Neurons grouped by correlation cluster (Louvain on |corr| ≥ {THRESH:g})\n"
             f"{len(big_coms)} clusters of ≥{MIN_CLUSTER} neurons · modularity {modularity:.2f}",
             color=TEXT, loc="left", fontsize=12)
ax.set_aspect("equal")
ax.autoscale_view()
ax.axis("off")

# ---- correlation matrix reordered by cluster ----
idx = pd.Series(np.arange(len(neurons)), index=neurons.index)
M = np.zeros((len(neurons), len(neurons)), np.float32)
M[idx[full["pre_id"]].to_numpy(), idx[full["post_id"]].to_numpy()] = full["strength"].to_numpy()
order_ids, bounds = [], [0]
for _, com in groups:
    order_ids += sorted(com, key=lambda n: -G.degree(n, weight="weight"))
    bounds.append(len(order_ids))
o = idx[order_ids].to_numpy()
Mo = M[np.ix_(o, o)]
VMAX = 0.15
im = axm.imshow(Mo, cmap=LinearSegmentedColormap.from_list("neg_pos", [NEG, "#f2f2f2", POS]),
                vmin=-VMAX, vmax=VMAX, interpolation="nearest")
for bnd in bounds[1:-1]:
    axm.axhline(bnd - 0.5, color=TEXT2, lw=0.4)
    axm.axvline(bnd - 0.5, color=TEXT2, lw=0.4)
cb = fig.colorbar(im, ax=axm, fraction=0.046, pad=0.02, extend="both")
cb.set_label(f"pairwise correlation (clipped at ±{VMAX})", color=TEXT2)
cb.ax.tick_params(colors=TEXT2, labelsize=8)
cb.outline.set_visible(False)
axm.set_title("Correlation matrix, neurons ordered by cluster\n"
              "(blocks on the diagonal = clumps; gray lines = cluster boundaries)",
              color=TEXT, loc="left", fontsize=12)
axm.set_xlabel("neuron (sorted by cluster)", color=TEXT2)
axm.set_ylabel("neuron (sorted by cluster)", color=TEXT2)
axm.tick_params(colors=TEXT2, labelsize=8)
for side in axm.spines.values():
    side.set_visible(False)

plt.tight_layout()
plt.savefig(OUT, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.3)

# ---- numbers: are clusters real, and do they just mirror physical proximity? ----
lab = np.full(len(neurons), -1)
for gi, (_, com) in enumerate(groups[:len(big_coms)]):
    lab[idx[list(com)].to_numpy()] = gi
iu = np.triu_indices(len(neurons), 1)
both = (lab[iu[0]] >= 0) & (lab[iu[1]] >= 0)
same = both & (lab[iu[0]] == lab[iu[1]])
absC = np.abs(M[iu])
xyz = neurons[["x", "y", "z"]].to_numpy()
dist = np.linalg.norm(xyz[iu[0]] - xyz[iu[1]], axis=1)
print(f"threshold={THRESH}: {len(big_coms)} clusters >= {MIN_CLUSTER} (sizes {[len(c) for c in big_coms]}), "
      f"{len(small)} in small clusters, {len(isolated)} isolated, modularity={modularity:.3f}")
print(f"  mean |corr|: within cluster {absC[same].mean():.4f} vs between clusters {absC[both & ~same].mean():.4f}")
print(f"  median soma distance: within cluster {np.median(dist[same]):.0f} µm vs between {np.median(dist[both & ~same]):.0f} µm "
      f"(all pairs {np.median(dist):.0f} µm)")
print(f"  -> {OUT}")

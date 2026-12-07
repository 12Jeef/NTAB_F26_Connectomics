"""Functional graph from functional.parquet, thresholded on |corr|. Green = positive, red = negative (dashed).
Usage: python plot_functional_graph.py [threshold=0.08] [synth_dir=../cache/synth] [out=functional_graph.png]
Read-only on the synth dir."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

THRESH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.08
SYNTH = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "cache" / "synth"
OUT = sys.argv[3] if len(sys.argv) > 3 else f"functional_graph_t{THRESH:g}.png"

POS, NEG = "#008a17", "#ec4647"           # validated pair (CVD dE 8.3) + dashed negatives as 2nd cue
NODE, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"

neurons = pd.read_parquet(SYNTH / "neurons.parquet")
f = pd.read_parquet(SYNTH / "functional.parquet").reset_index()
f = f[f["pre_id"] < f["post_id"]]          # table is symmetric: keep each pair once
strong = f[f["strength"].abs() >= THRESH].sort_values("strength", key=np.abs)  # weakest drawn first

xy = neurons[["x", "y"]]
p0 = xy.loc[strong["pre_id"]].to_numpy()
p1 = xy.loc[strong["post_id"]].to_numpy()
segs = np.stack([p0, p1], axis=1)
s = strong["strength"].to_numpy()
mag = np.abs(s)
lo, hi = THRESH, max(mag.max() if len(mag) else THRESH, THRESH + 1e-6)
alpha = 0.25 + 0.65 * (mag - lo) / (hi - lo)
width = 0.6 + 1.4 * (mag - lo) / (hi - lo)

fig, (ax, axh) = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1.35, 1]})

for sign, color, style in [(1, POS, "solid"), (-1, NEG, (0, (4, 2)))]:
    m = np.sign(s) == sign
    rgba = np.zeros((m.sum(), 4))
    rgba[:, :3] = plt.matplotlib.colors.to_rgb(color)
    rgba[:, 3] = alpha[m]
    ax.add_collection(LineCollection(segs[m], colors=rgba, linewidths=width[m], linestyles=style, zorder=1))

exc = neurons["cell_class"] == "excitatory"
ax.scatter(xy.x[exc], xy.y[exc], s=10, c=NODE, marker="o", linewidths=0, zorder=2)
ax.scatter(xy.x[~exc], xy.y[~exc], s=22, c=TEXT2, marker="^", edgecolors="white", linewidths=0.5, zorder=3)

n_pos, n_neg = int((s > 0).sum()), int((s < 0).sum())
ax.legend(handles=[
    Line2D([], [], color=POS, lw=2, label=f"positive corr ({n_pos:,} edges)"),
    Line2D([], [], color=NEG, lw=2, ls=(0, (4, 2)), label=f"negative corr ({n_neg:,} edges)"),
    Line2D([], [], color=NODE, marker="o", lw=0, markersize=5, label=f"excitatory neuron ({exc.sum():,})"),
    Line2D([], [], color=TEXT2, marker="^", lw=0, markersize=7, label=f"inhibitory neuron ({(~exc).sum():,})"),
], loc="upper left", bbox_to_anchor=(0, -0.07), ncol=2, frameon=False, labelcolor=TEXT, fontsize=10)
ax.set_aspect("equal")
ax.set_xlabel("x (µm)", color=TEXT2)
ax.set_ylabel("y (µm)", color=TEXT2)
ax.set_title(f"Functional graph, |corr| ≥ {THRESH:g}  (top-down view, soma positions)",
             color=TEXT, loc="left", fontsize=12)

# distribution of all pair correlations with the threshold marked
bins = np.linspace(f["strength"].min(), f["strength"].max(), 120)
axh.hist(f["strength"], bins=bins, color=NODE, linewidth=0)
for t in (-THRESH, THRESH):
    axh.axvline(t, color=TEXT, lw=1, ls=(0, (2, 2)))
axh.hist(f.loc[f["strength"] >= THRESH, "strength"], bins=bins, color=POS, linewidth=0)
axh.hist(f.loc[f["strength"] <= -THRESH, "strength"], bins=bins, color=NEG, linewidth=0)
axh.set_yscale("log")
axh.set_xlabel("pairwise correlation", color=TEXT2)
axh.set_ylabel("neuron pairs (log scale)", color=TEXT2)
kept = len(strong) / len(f)
axh.set_title(f"All {len(f):,} pairs: {kept:.2%} kept at ±{THRESH:g}", color=TEXT, loc="left", fontsize=12)

for a in (ax, axh):
    a.tick_params(colors=TEXT2, labelsize=9)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        a.spines[side].set_color(GRID)
axh.grid(axis="y", color=GRID, lw=0.6)
axh.set_axisbelow(True)

plt.tight_layout()
plt.savefig(OUT, dpi=150, facecolor="white")
deg = pd.concat([strong["pre_id"], strong["post_id"]]).value_counts().reindex(neurons.index, fill_value=0)
print(f"threshold={THRESH}: {len(strong):,} edges ({n_pos:,} pos / {n_neg:,} neg), "
      f"mean degree {deg.mean():.1f}, isolated neurons {(deg == 0).sum()} -> {OUT}")

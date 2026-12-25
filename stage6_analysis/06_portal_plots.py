"""Portal benchmark plots from the final per-question scores (same file names as the plots the portal serves).
Usage: python make_portal_plots.py REPO_ROOT OUT_DIR"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
REPO, OUT = sys.argv[1:3]
d = pd.read_csv(f"{REPO}/data/evaluation/final/master_qa_pairs_final_6615.csv")
models = sorted(d.Model.unique(), key=str.lower)
CONDS = [("closed_book", "Baseline (closed-book)", "#c9825f"), ("few_shot", "Few-shot", "#4c72b0"), ("zero_shot", "Zero-shot", "#55a868")]
plt.rcParams.update({"font.family": "DejaVu Serif"})

def boxes(ax, metric, points):
    rng = np.random.default_rng(2026)
    use = [c for c in CONDS if d[d.Condition == c[0]][metric].notna().any()]
    w = 0.8 / len(use)
    for j, (c, _, col) in enumerate(use):
        data = [d[(d.Model == m) & (d.Condition == c)][metric].dropna().values for m in models]
        pos = np.arange(len(models)) - 0.4 + w * (j + 0.5)
        ax.boxplot(data, positions=pos, widths=w * 0.9, patch_artist=True, showfliers=False, showmeans=True,
                   boxprops={"facecolor": col, "linewidth": 0.8}, medianprops={"color": "black"},
                   meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 3.5})
        if points:
            for x, v in zip(pos, data):
                ax.scatter(x + rng.uniform(-w * 0.3, w * 0.3, len(v)), v, s=1.5, color="black", alpha=0.35, zorder=3)
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=90, fontsize=8); ax.set_xlim(-0.6, len(models) - 0.4)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    return [Patch(facecolor=col, edgecolor="black", label=l) for _, l, col in use]

for fname, metric, label in [("bert_score_boxplot_individual_points", "BERT_Score", "BERTScore"), ("bleu_boxplot_individual_points", "BLEU", "BLEU"),
                             ("rouge_l_boxplot_individual_points", "ROUGE_L", "ROUGE-L"), ("meteor_boxplot_individual_points", "METEOR", "METEOR")]:
    fig, ax = plt.subplots(figsize=(14, 8))
    h = boxes(ax, metric, True)
    if metric == "BERT_Score":                       # a few empty answers score 0; keep the axis on the data range
        low = int((d[metric] < 0.65).sum())
        ax.set_ylim(0.65, 0.95)
        ax.text(0.005, 0.012, f"{low} of {len(d):,} answers score below 0.65 and are not shown (boxes and means include them)", transform=ax.transAxes, fontsize=8)
    ax.set_title(f"Comparative Performance: {label}", fontsize=16, fontweight="bold"); ax.set_ylabel(f"{label} score", fontweight="bold")
    ax.set_xlabel("Model", fontweight="bold"); ax.legend(handles=h, title="Condition", loc="upper left", bbox_to_anchor=(1.005, 1))
    fig.tight_layout(); fig.savefig(f"{OUT}/{fname}.png", dpi=200); plt.close(fig)

fig, axes = plt.subplots(3, 2, figsize=(16, 19))
for ax, m in zip(axes.flat, ["Correctness", "Completeness", "Alignment", "Hallucination", "Faithfulness", "Relevance"]):
    h = boxes(ax, m, False)
    ax.set_title(f"Comparative Distribution: {m}", fontweight="bold")
    ax.set_ylim((0, 10.5) if m not in ("Faithfulness", "Relevance") else (0, 1.05))
    ax.set_ylabel("Score (1-10)" if m not in ("Faithfulness", "Relevance") else "Score (0-1)")
fig.legend(handles=[Patch(facecolor=c, edgecolor="black", label=l) for _, l, c in CONDS], loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(f"{OUT}/05_qualitative_metrics_composite_distribution.png", dpi=180); plt.close(fig)
print("5 plots written")

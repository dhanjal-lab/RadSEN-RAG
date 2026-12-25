#!/usr/bin/env python3
"""Stage 6, step 02: publication figures 1, 3, 4, 5 and S1 (PNG at 300 dpi, Figure 5 at 250 dpi, and SVG), computed from files in this repository.

    python stage6_analysis/02_figures.py [--root .] [--out figures]

Inputs (relative to --root):
  data/tables_figures/retrieval_recall_ci.csv   measured recall with CIs (Figure 3; written by stage3_retrieval_eval/01_recall_ci_from_hits.py)
  data/evaluation/final/master_qa_pairs_all_10_metrics_final.csv   all scores per answer, final scoring basis (Figures 4, 5 and S1; built by 05_build_final_tables.py)
Figure 2 (retrieval schematic) is a hand-drawn vector graphic and is shipped as figures/figure_2_retrieval_schematic.svg.
Figures 4, 5 and S1: boxes show the quartiles of the 147 per-question scores, black + marks the mean.
Colours follow the manuscript legends: baseline grey, zero-shot pink, few-shot green.
Rendering (fonts, anti-aliasing) can differ slightly between matplotlib versions.
"""
import argparse, csv, collections, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
csv.field_size_limit(10**9)
ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--out", default="figures")
ARGS = ap.parse_args(); a = ARGS
D, OUT = ARGS.root, ARGS.out; os.makedirs(OUT, exist_ok=True); np.random.seed(2026)

# ---------------- Figure 1 ----------------
fig, ax = plt.subplots(figsize=(13, 6.4)); ax.set_xlim(0, 13); ax.set_ylim(0, 6.4); ax.axis("off")
FILL, EDGE, TXT = "#8696B1", "#2B3A55", "#FFFFFF"
def cyl(x, y, w, h, text, size=14):
    ax.add_patch(Rectangle((x, y), w, h, fc=FILL, ec=EDGE, lw=1.5, zorder=2))
    ax.add_patch(Ellipse((x + w / 2, y), w, 0.28, fc=FILL, ec=EDGE, lw=1.5, zorder=1))
    ax.add_patch(Ellipse((x + w / 2, y + h), w, 0.28, fc="#B5C0D3", ec=EDGE, lw=1.5, zorder=3))
    ax.text(x + w / 2, y + h / 2 - 0.05, text, ha="center", va="center", color=TXT, fontsize=size, zorder=4)
def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=18, lw=1.4, color="#222", zorder=5))
ax.text(0.85, 5.0, "PubMed /\nPMC", ha="center", va="center", fontsize=16, fontweight="bold", color="#3C6CA8")
arrow((1.8, 4.95), (4.0, 4.95)); ax.text(2.9, 5.45, "Radiation-induced\nimmunosenescence", ha="center", va="center", fontsize=11)
cyl(4.1, 4.3, 2.9, 1.3, "Literature data\n7,301 records", 14)
ax.text(5.55, 3.45, "5,432 indexed documents\n(4,166 from the records,\n1,266 added for the benchmark):\n4,655 PMC full text,\n777 abstract-only", ha="center", va="center", fontsize=11.5, color="#2B3A55")
arrow((7.2, 4.95), (9.0, 4.95)); ax.text(8.1, 5.45, "Question\ngeneration", ha="center", va="center", fontsize=11)
cyl(9.1, 4.3, 3.3, 1.3, "147 human-generated\nquestions", 14)
arrow((10.75, 4.0), (10.75, 1.85)); ax.text(11.0, 2.95, "GPT-OSS:120b", ha="left", va="center", fontsize=12, rotation=90)
cyl(9.1, 0.5, 3.3, 1.2, "147 QA pairs", 14)
arrow((8.9, 1.1), (6.9, 1.1)); ax.text(7.9, 1.8, "Human evaluation\nLLM judge evaluation", ha="center", va="center", fontsize=10)
cyl(3.6, 0.5, 3.2, 1.2, "147 QA pairs\nhuman reviewed", 14)
for ext in ("png", "svg"): fig.savefig(f"{OUT}/figure_1_workflow.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig); print("fig1 done")

# ---------------------------- Figure 3 ----------------------------
# Measured recall@k (paper-level) of the retrieval strategies of Table 3. Reads data/tables_figures/retrieval_recall_ci.csv,
# written by stage3_retrieval_eval/01_recall_ci_from_hits.py (run it first).
import pandas as pd
_rc = f"{D}/data/tables_figures/retrieval_recall_ci.csv"
if os.path.exists(_rc):
    R3 = pd.read_csv(_rc)
    KS = [1, 5, 10, 20, 50, 100]
    CFG = [("500c_hybrid_alpha_0.6", "#BDBDC2", "500-char, hybrid (0.6)"),
           ("2000c_single_alpha_0.0", "#8E6C8A", "2000-char, BM25"),
           ("2000c_single_alpha_1.0", "#59A14F", "2000-char, dense"),
           ("2000c_single_alpha_0.6", "#F28E2B", "2000-char, hybrid (0.6)"),
           ("2000c_single_alpha_0.2", "#E8174D", "2000-char, hybrid (0.2)"),
           ("2000c_multiquery_rrf_alpha_0.2", "#1F3F99", "Multi-query hybrid (0.2, RRF)")]
    def _r(c, k, col="recall"): return float(R3[(R3.config == c) & (R3.k == k)][col].iloc[0])
    fig = plt.figure(figsize=(14.5, 6.3))
    ax3 = fig.add_axes([0.06, 0.12, 0.52, 0.78])
    for c, col, lab in CFG:
        ax3.plot(KS, [_r(c, k) for k in KS], "-o", color=col, lw=3, ms=10, mec="white", mew=1.4, label=lab, zorder=3)
    ax3.set_xlim(-3, 106); ax3.set_ylim(0, 1.0); ax3.set_xlabel("Documents retrieved (k)", fontsize=14); ax3.set_ylabel("Recall score (paper level)", fontsize=14)
    ax3.set_title("Retrieval strategies: measured Recall@k (1-100)", fontsize=14); ax3.grid(ls=":", alpha=.4)
    ax3.legend(title="Strategy", loc="lower right", fontsize=10.5, title_fontsize=12, framealpha=.95)
    fig.text(0.015, 0.93, "A", fontsize=26, fontweight="bold"); fig.text(0.63, 0.93, "B", fontsize=26, fontweight="bold")
    bx = fig.add_axes([0.69, 0.30, 0.29, 0.60]); w = 0.38
    for off, k, hatch in ((-w / 2, 10, None), (w / 2, 100, "//")):
        for i, (c, col, lab) in enumerate(CFG):
            m, lo, hi = _r(c, k), _r(c, k, "ci_lo"), _r(c, k, "ci_hi")
            bx.bar(i + off, m, w, color=col, edgecolor="white", hatch=hatch, zorder=2)
            bx.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], color="black", capsize=3, lw=1.2, zorder=3)
    bx.set_xticks(range(len(CFG))); bx.set_xticklabels([l for _, _, l in CFG], rotation=45, ha="right", fontsize=11)
    bx.set_ylim(0, 1.0); bx.set_ylabel("Recall with 95% CI", fontsize=14); bx.grid(axis="y", ls=":", alpha=.4)
    bx.legend(handles=[Patch(fc="#999", label="R@10"), Patch(fc="#999", hatch="//", ec="white", label="R@100")], loc="upper left", fontsize=11)
    for ext in ("png", "svg"): fig.savefig(f"{OUT}/figure_3_retrieval.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("fig3 done")
else:
    print("fig3 skipped: run stage3_retrieval_eval/01_recall_ci_from_hits.py first")


# ---------------------------- Figures 4-5 ----------------------------
ORDER = [("BioMistral_BioMistral-7B-DARE", "BioMistral-7B-DARE"), ("ContactDoctor_Bio-Medical-Llama-3-8B", "Bio-Medical-Llama-3-8B"), ("deepseek-ai_deepseek-coder-6.7b-instruct", "DeepSeek-Coder-6.7B"), ("deepseek-ai_deepseek-llm-7b-chat", "DeepSeek-LLM-7B"),
         ("llama3.1_8b", "Llama-3.1-8B-Instruct"), ("gemma3_27b", "Gemma3-27B"), ("gpt-oss_120b", "GPT-OSS-120B"), ("llama4_latest", "Llama4"), ("meta-llama_Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct"),
         ("microsoft_BioGPT-Large", "BioGPT-Large"), ("microsoft_BioGPT-Large-PubMedQA", "BioGPT-PubMedQA"), ("mistralai_Mistral-7B-Instruct-v0.3", "Mistral-7B-Instruct-v0.3"),
         ("openbuddy_openbuddy-llama3-8b-v21.1-8k", "OpenBuddy-Llama3-8B"), ("Qwen_Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct"), ("stanford-crfm_BioMedLM", "BioMedLM")]
CONDS = [("Baseline", "Baseline", "#8C8C8C"), ("Zeroshot", "Zero-shot", "#F2568B"), ("Fewshot", "Few-shot", "#3C9A7C")]
R = list(csv.DictReader(open(f"{D}/data/evaluation/final/master_qa_pairs_all_10_metrics_final.csv", encoding="utf-8")))
V = collections.defaultdict(list)
for r in R:
    for m in ("BERT_Score", "METEOR", "Correctness", "Completeness", "Alignment", "Hallucination", "Faithfulness", "Relevance", "ROUGE_L", "BLEU"):
        try: V[(r["Model"], r["Shot_Type"], m)].append(float(r[m]))
        except ValueError: pass   # Faithfulness and Relevance are NA for closed-book answers
def panel(ax, metric, ylabel, ylim, show_names):
    w = 0.26
    for ci, (sh, _, col) in enumerate(CONDS):
        pos = [i + (ci - 1) * w * 1.1 for i in range(15)]
        data = [V[(m, sh, metric)] for m, _ in ORDER]
        bp = ax.boxplot(data, positions=pos, widths=w, patch_artist=True, showfliers=False, whis=1.5, medianprops=dict(color="black", lw=1.4), boxprops=dict(lw=1.0), whiskerprops=dict(color="#666"), capprops=dict(color="#666"))
        for p in bp["boxes"]: p.set_facecolor(col); p.set_alpha(.85)
        for x, d in zip(pos, data):
            ax.scatter([x], [np.mean(d)], marker="+", s=30, color="black", linewidths=1.0, zorder=5)
    ax.set_xlim(-0.6, 14.6); ax.set_ylim(*ylim); ax.set_ylabel(ylabel, fontsize=13)
    ax.set_xticks(range(15)); ax.grid(axis="y", ls=":", alpha=.4)
    if show_names: ax.set_xticklabels([n for _, n in ORDER], rotation=90, fontsize=10); ax.set_xlabel("Model architectures", fontsize=13)
    else: ax.set_xticklabels([f"M{i+1}" for i in range(15)], fontsize=10)
legh = [Patch(fc=c, ec="black", label=l) for _, l, c in CONDS] + [Line2D([0], [0], marker="+", color="w", mec="black", ms=8, label="Mean")]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 11), gridspec_kw={"hspace": 0.10})
panel(a1, "BERT_Score", "BERTScore (F1)", (0.5, 1.0), False); panel(a2, "METEOR", "METEOR", (0, 0.5), True)
a1.legend(handles=legh, title="Benchmarking conditions", loc="upper right", ncol=4, fontsize=10, title_fontsize=11)
_low = [(lab, sh, np.mean(V[(m, sh, "BERT_Score")])) for m, lab in ORDER for sh, _, _ in CONDS if np.mean(V[(m, sh, "BERT_Score")]) < 0.5]
if _low:   # note only if some set mean lies below the axis (computed from the data, not typed)
    a1.text(0.01, 0.03, "Axis starts at 0.5; " + "; ".join(f"{lab} {sh} mean {mu:.2f}" for lab, sh, mu in _low) + " extend below.", transform=a1.transAxes, fontsize=8.5, color="#444")
fig.text(0.07, 0.885, "A", fontsize=24, fontweight="bold"); fig.text(0.07, 0.485, "B", fontsize=24, fontweight="bold")
for ext in ("png", "svg"): fig.savefig(f"{OUT}/figure_4_bert_meteor.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

def panel6(ax, metric, ylabel, ylim, names, conds):
    w = 0.26
    for sh, _, col in CONDS:
        if sh not in conds: continue
        ci = [c[0] for c in CONDS].index(sh); pos = [i + (ci - 1) * w * 1.1 for i in range(15)]
        data = [V[(m, sh, metric)] for m, _ in ORDER]
        bp = ax.boxplot(data, positions=pos, widths=w, patch_artist=True, showfliers=False, whis=1.5, medianprops=dict(color="black", lw=1.3), boxprops=dict(lw=.9), whiskerprops=dict(color="#666"), capprops=dict(color="#666"))
        for p in bp["boxes"]: p.set_facecolor(col); p.set_alpha(.85)
        for x, d in zip(pos, data):
            ax.scatter([x], [np.mean(d)], marker="+", s=24, color="black", linewidths=.9, zorder=5)
    ax.set_xlim(-0.6, 14.6); ax.set_ylim(*ylim); ax.set_ylabel(ylabel, fontsize=12); ax.set_xticks(range(15)); ax.grid(axis="y", ls=":", alpha=.4)
    if names: ax.set_xticklabels([n for _, n in ORDER], rotation=90, fontsize=9); ax.set_xlabel("Model architectures", fontsize=12)
    else: ax.set_xticklabels([f"M{i+1}" for i in range(15)], fontsize=9)
fig, axs = plt.subplots(3, 2, figsize=(15, 15), gridspec_kw={"hspace": 0.22, "wspace": 0.16})
ALL = {"Baseline", "Zeroshot", "Fewshot"}; RAG = {"Zeroshot", "Fewshot"}
panel6(axs[0, 0], "Correctness", "Correctness score", (0, 10.3), False, ALL); panel6(axs[0, 1], "Completeness", "Completeness score", (0, 10.3), False, ALL)
panel6(axs[1, 0], "Alignment", "Alignment score", (0, 10.3), False, ALL); panel6(axs[1, 1], "Hallucination", "Hallucination score", (0, 10.3), False, ALL)
panel6(axs[2, 0], "Faithfulness", "Faithfulness score", (0, 1.05), True, RAG); panel6(axs[2, 1], "Relevance", "Relevance score", (0, 1.05), True, RAG)
for ax, t in zip(axs.flat, "ABCDEF"): ax.text(-0.09, 1.03, t, transform=ax.transAxes, fontsize=22, fontweight="bold")
legh = [Patch(fc=c, ec="black", label=l) for _, l, c in CONDS] + [Line2D([0], [0], marker="+", color="w", mec="black", ms=8, label="Mean")]
fig.legend(handles=legh, title="Benchmarking conditions", loc="lower center", bbox_to_anchor=(0.5, -0.085), ncol=4, fontsize=11, title_fontsize=12, frameon=True)
for ext in ("png", "svg"): fig.savefig(f"{OUT}/figure_5_judge_scores.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
print("figure 5 done")
plt.close(fig)

# ---------------------------- Figure S1 ----------------------------
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 11), gridspec_kw={"hspace": 0.10})
def _top(metric):   # highest upper whisker over all sets, so that no whisker is cut off
    return max(max(v for v in d if v <= np.percentile(d, 75) + 1.5 * (np.percentile(d, 75) - np.percentile(d, 25)))
               for d in (V[(m, sh, metric)] for m, _ in ORDER for sh, _, _ in CONDS))
panel(a1, "ROUGE_L", "ROUGE-L", (0, 1.25 * _top("ROUGE_L")), False); panel(a2, "BLEU", "BLEU", (0, 1.05 * _top("BLEU")), True)
a1.legend(handles=legh, title="Benchmarking conditions", loc="upper right", ncol=4, fontsize=10, title_fontsize=11)
fig.text(0.07, 0.885, "A", fontsize=24, fontweight="bold"); fig.text(0.07, 0.485, "B", fontsize=24, fontweight="bold")
for ext in ("png", "svg"): fig.savefig(f"{OUT}/figure_s1_rouge_bleu.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig); print("figure S1 done")

#!/usr/bin/env python3
"""Stage 6 (Level 1, CPU): build the final score sheets and the tables of the final manuscript from files in this repository.

    python stage6_analysis/05_build_final_tables.py            # from the repository root

Scoring basis of the final manuscript (see PROVENANCE.md, "Provenance of the reported scores"):
  * judge (Correctness, Completeness, Alignment, Hallucination): Qwen2.5-7B-Instruct, 4-bit NF4, greedy, on the shipped answer
    text, all 6,615 answers (data/evaluation/uniform/judge_all_6615_rawtext.csv);
  * NLP metrics (BERTScore, ROUGE-L, BLEU, METEOR): one rule for all 45 sets, "rule H" (ASCII fold and clean_text on both texts,
    lower-cased tokens for BLEU and METEOR; no refusal zeroing; data/evaluation/final/nlp_metrics_all_6615_ruleH.csv);
  * Faithfulness and Relevance: the shipped context evaluator (NF4, greedy, seed 2026) on the stored contexts of the original
    sets and the prompt-fitted contexts of the regenerated sets (data/evaluation/final/faithfulness_relevance_all_4410_stored_contexts.csv).
Outputs (data/evaluation/final/ and data/tables_figures/): master_qa_pairs_final_6615.csv, master_qa_pairs_all_10_metrics_final.csv,
  master_scores_summary_final.csv, table_4_model_leaderboard.csv, table_s3_auxiliary_metrics.csv,
  table_s7_auxiliary_context_metrics.csv, table_s6_second_judge_*.csv, overall_composite_final.csv.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("RADSENRAG_ROOT", ".")
P = lambda *a: os.path.join(ROOT, *a)
FIN, TAB = P("data/evaluation/final"), P("data/tables_figures")
JUDGE = ["Correctness", "Completeness", "Alignment", "Hallucination"]
NLP = ["BERT_Score", "ROUGE_L", "BLEU", "METEOR"]
CORE = ["Correctness", "Completeness", "Hallucination", "BERT_Score", "METEOR", "ROUGE_L"]
SHOT = {"closed_book": "Baseline", "zero_shot": "Zeroshot", "few_shot": "Fewshot"}
COND_ORDER = ["closed_book", "zero_shot", "few_shot"]


def build_master():
    rep = pd.read_csv(P("data/evaluation/master_qa_pairs_reported_metrics.csv"))[
        ["Model", "Condition", "Question_Number", "Question", "Generated_Answer", "Golden_Answer", "source"]]
    j = pd.read_csv(P("data/evaluation/uniform/judge_all_6615_rawtext.csv"))[["Model", "Condition", "Question_Number"] + JUDGE]
    n = pd.read_csv(P("data/evaluation/final/nlp_metrics_all_6615_ruleH.csv"))
    f = pd.read_csv(P("data/evaluation/final/faithfulness_relevance_all_4410_stored_contexts.csv")).rename(
        columns={"model": "Model", "question_id": "Question_Number", "faithfulness": "Faithfulness", "relevance": "Relevance"})
    f["Condition"] = f.condition.str.lower().map({"fewshot": "few_shot", "zeroshot": "zero_shot"})
    # Llama-3.1-8B few-shot: the original scoring run kept no chunk lists for this set (data/generation/contexts_original_run_stored.csv
    # has 19 of the 20 original sets), so its Faithfulness is taken from the round-33 rescoring on the rebuilt contexts
    # (contexts_used_final.csv); Relevance does not depend on the context and is identical in both files.
    r33 = pd.read_csv(P("data/evaluation/uniform/faithfulness_relevance_all_4410_round33.csv")).rename(
        columns={"model": "Model", "question_id": "Question_Number", "faithfulness": "F33", "relevance": "R33"})
    r33["Condition"] = r33.condition.str.lower().map({"fewshot": "few_shot", "zeroshot": "zero_shot"})
    f = f.merge(r33[["Model", "Condition", "Question_Number", "F33", "R33"]], on=["Model", "Condition", "Question_Number"], how="left")
    sel = (f.Model == "llama3.1_8b") & (f.Condition == "few_shot")
    f.loc[sel, "Faithfulness"] = f.loc[sel, "F33"]
    f = f.drop(columns=["F33", "R33"])
    m = (rep.merge(j, on=["Model", "Condition", "Question_Number"], how="left")
            .merge(n[["Model", "Condition", "Question_Number"] + NLP], on=["Model", "Condition", "Question_Number"], how="left")
            .merge(f[["Model", "Condition", "Question_Number", "Faithfulness", "Relevance"]], on=["Model", "Condition", "Question_Number"], how="left"))
    # A judge output whose first number lies outside the 1-10 scale is treated as unparseable and scored 1.0, like an output without a number
    # (one case: Bio-Medical-Llama-3-8B zero-shot question 29, Completeness; the output mentioned "day 90").
    for c in JUDGE:
        bad = (m[c] < 1) | (m[c] > 10)
        if bad.any():
            print(f"{int(bad.sum())} {c} value(s) outside 1-10 set to 1.0")
            m.loc[bad, c] = 1.0
    assert len(m) == 6615 and m[JUDGE + NLP].notna().all().all() and m.Faithfulness.notna().sum() == 4410
    return m


def composite(d):
    mm = d.groupby("Model")[CORE].mean()
    return ((mm - mm.min()) / (mm.max() - mm.min())).mean(axis=1)


def qw_kappa(a, b, lo=1, hi=10):
    a = np.clip(np.floor(np.asarray(a) + 0.5).astype(int), lo, hi) - lo
    b = np.clip(np.floor(np.asarray(b) + 0.5).astype(int), lo, hi) - lo
    k = hi - lo + 1
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    return 1 - (w * o).sum() / (w * e).sum()


def main():
    os.makedirs(FIN, exist_ok=True)
    m = build_master()
    m.to_csv(os.path.join(FIN, "master_qa_pairs_final_6615.csv"), index=False)
    a10 = m.assign(Shot_Type=m.Condition.map(SHOT))[["Model", "Shot_Type", "Question", "Generated_Answer", "Golden_Answer", "Correctness", "Completeness",
                                                    "Alignment", "Hallucination", "Faithfulness", "Relevance", "BERT_Score", "ROUGE_L", "BLEU", "METEOR", "source"]]
    a10.to_csv(os.path.join(FIN, "master_qa_pairs_all_10_metrics_final.csv"), index=False)

    # existing row order and display names
    t4_old = pd.read_csv(os.path.join(TAB, "table_4_model_leaderboard.csv"))
    s7_old = pd.read_csv(os.path.join(TAB, "table_s7_auxiliary_context_metrics.csv"))
    disp = s7_old.drop_duplicates("Model").set_index("Model").Model_Display.to_dict()
    s3_old = pd.read_csv(os.path.join(TAB, "table_s3_auxiliary_metrics.csv"))
    order4 = list(zip(t4_old.Model, t4_old.Condition))
    order3 = list(zip(s3_old.Model_Name, s3_old.Condition))
    order7 = list(zip(s7_old.Model, s7_old.Condition))

    g = m.groupby(["Model", "Condition"])
    means = g[JUDGE + ["Faithfulness", "Relevance"] + NLP].mean()
    sds = g[["Alignment", "Faithfulness", "Relevance"]].std(ddof=1)
    cnt = g.Faithfulness.count()
    means.round(4).reset_index().to_csv(os.path.join(FIN, "master_scores_summary_final.csv"), index=False)

    t4 = means.loc[order4, ["Correctness", "Completeness", "Hallucination", "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]].round(4).reset_index()
    t4.to_csv(os.path.join(TAB, "table_4_model_leaderboard.csv"), index=False)

    # Table S3: Model column is "<id>_<condition>", Model_Name is the id (as in the previous release)
    rows = []
    for (name, c) in order3:
        r = means.loc[(name, c)]
        rows.append({"Model": f"{name}_{c}", "Model_Name": name, "Condition": c,
                     **{k: round(float(r[k]), 4) if pd.notna(r[k]) else np.nan for k in JUDGE + ["Faithfulness", "Relevance"] + NLP}})
    pd.DataFrame(rows)[["Model", "Model_Name", "Condition", "Correctness", "Completeness", "Alignment", "Hallucination", "Faithfulness", "Relevance",
                        "BERT_Score", "ROUGE_L", "BLEU", "METEOR"]].to_csv(os.path.join(TAB, "table_s3_auxiliary_metrics.csv"), index=False)

    rows = []
    for (name, c) in order7:
        r, s, n = means.loc[(name, c)], sds.loc[(name, c)], int(cnt.loc[(name, c)])
        rows.append({"Model": name, "Model_Display": disp[name], "Condition": c, "Total_Questions": 147,
                     "Alignment_Mean": round(float(r.Alignment), 4), "Alignment_SD": round(float(s.Alignment), 4),
                     "Faithfulness_Mean": round(float(r.Faithfulness), 4) if n else np.nan, "Faithfulness_SD": round(float(s.Faithfulness), 4) if n else np.nan,
                     "Faithfulness_Valid_Count": n,
                     "Relevance_Mean": round(float(r.Relevance), 4) if n else np.nan, "Relevance_SD": round(float(s.Relevance), 4) if n else np.nan})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "table_s7_auxiliary_context_metrics.csv"), index=False)

    # overall composites
    oc = []
    for cond in ["few_shot", "zero_shot"]:
        c = composite(m[m.Condition == cond]).sort_values(ascending=False)
        for rank, (mod, v) in enumerate(c.items(), 1):
            oc.append({"Condition": cond, "Rank": rank, "Model": mod, "Overall_Composite": round(float(v), 4)})
    pd.DataFrame(oc).to_csv(os.path.join(TAB, "overall_composite_final.csv"), index=False)

    # second judge (Phi-4) against the final Qwen scores
    sj = pd.read_csv(P("stage5_evaluation/second_judge_scores_r28_variantA.csv"))
    sj = sj.merge(m[["Model", "Condition", "Question_Number", "Correctness", "Completeness", "Hallucination"]], on=["Model", "Condition", "Question_Number"], how="left",
                  suffixes=("_old", ""))
    mets = [("Correctness", "Judge2_Correctness"), ("Completeness", "Judge2_Completeness"), ("Hallucination", "Judge2_Hallucination")]
    rows = []
    for met, col in mets:
        for cond in ["all"] + COND_ORDER:
            d = sj if cond == "all" else sj[sj.Condition == cond]
            d = d[d[col].notna()]
            rows.append({"Metric": met, "Condition": cond, "Judge1_Mean": round(d[met].mean(), 3), "Judge2_Mean": round(d[col].mean(), 3),
                         "Spearman_Rho": round(d[met].corr(d[col], method="spearman"), 3), "Quadratic_Kappa": round(qw_kappa(d[met], d[col]), 3), "N_Valid": len(d)})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "table_s6_second_judge_metrics.csv"), index=False)

    rk = []
    models4 = ["Qwen_Qwen2.5-7B-Instruct", "gemma3_27b", "llama4_latest", "gpt-oss_120b"]
    for met, col in mets:
        for cond in COND_ORDER:
            d = sj[(sj.Condition == cond) & sj.Model.isin(models4)]
            for jn, cc in (("Judge1", met), ("Judge2", col)):
                mm = d.groupby("Model")[cc].mean().sort_values(ascending=False)
                for r_, (mod, v) in enumerate(mm.items(), 1):
                    rk.append({"Metric": met, "Condition": cond, "Judge": jn, "Rank": r_, "Model": mod, "Mean": round(float(v), 3)})
    pd.DataFrame(rk).to_csv(os.path.join(TAB, "table_s6_second_judge_rankings.csv"), index=False)

    sp = []
    rng = np.random.RandomState(2026)
    for met, col in mets:
        for cond in COND_ORDER:
            d = sj[(sj.Condition == cond) & sj.Model.isin(models4)].copy()
            row = {"Condition": cond, "Metric": met}
            for jn, cc in (("Judge 1 (Qwen2.5-7B-Instruct)", met), ("Judge 2 (Phi-4)", col)):
                dd = d[d[cc].notna()]
                piv = dd.pivot_table(index="Question_Number", columns="Model", values=cc)
                piv = piv.dropna()
                diff = piv["Qwen_Qwen2.5-7B-Instruct"] - piv.drop(columns="Qwen_Qwen2.5-7B-Instruct").mean(axis=1)
                bs = [diff.values[rng.randint(0, len(diff), len(diff))].mean() for _ in range(1000)]
                sp.append({"Condition": cond, "Metric": met, "Judge": jn, "Qwen_Score": round(float(piv["Qwen_Qwen2.5-7B-Instruct"].mean()), 3),
                           "Others_Mean": round(float(piv.drop(columns="Qwen_Qwen2.5-7B-Instruct").values.mean()), 3), "Difference": round(float(diff.mean()), 3),
                           "CI_Lower_95": round(float(np.percentile(bs, 2.5)), 3), "CI_Upper_95": round(float(np.percentile(bs, 97.5)), 3), "N_Questions": len(piv)})
    pd.DataFrame(sp).to_csv(os.path.join(TAB, "table_s6_second_judge_self_preference.csv"), index=False)
    # Supplementary Table S8: robustness of the overall score to the quantisation type of the judge (NF4 = main, FP4 = alternative);
    # both with NLP rule H. The FP4 values come from data/evaluation/final/ (server run of the judge in FP4, see PROVENANCE.md).
    rk = pd.read_csv(os.path.join(FIN, "composite_rankings_side_by_side_ruleH.csv"))
    rk["Condition"] = rk.Condition.str.lower().map({"fewshot": "few_shot", "zeroshot": "zero_shot"})
    s8a = rk[["Condition", "Model", "NF4_RuleH_Composite", "NF4_RuleH_Rank", "FP4_RuleH_Composite", "FP4_RuleH_Rank"]].rename(
        columns={"NF4_RuleH_Composite": "NF4_Overall_Score", "NF4_RuleH_Rank": "NF4_Rank", "FP4_RuleH_Composite": "FP4_Overall_Score", "FP4_RuleH_Rank": "FP4_Rank"})
    s8a.sort_values(["Condition", "NF4_Rank"]).round(4).to_csv(os.path.join(TAB, "table_s8a_overall_score_judge_quantisation.csv"), index=False)
    bs = pd.read_csv(os.path.join(FIN, "composite_bootstrap_side_by_side_ruleH.csv"))
    bs = bs[bs.Configuration.isin(["NF4_RuleH", "FP4_RuleH"])].copy()
    bs["Condition"] = bs.Condition.str.lower().map({"fewshot": "few_shot", "zeroshot": "zero_shot"})
    bs["Judge_Quantisation"] = bs.Configuration.str.replace("_RuleH", "", regex=False)
    other = {"Qwen minus Gemma3": "gemma3_27b", "Qwen minus Llama4": "llama4_latest"}
    def observed(r):   # observed difference of the two overall scores (the bootstrap CI is from the server run)
        c = rk[rk.Condition == r.Condition].set_index("Model")[f"{r.Judge_Quantisation}_RuleH_Composite"]
        return c["Qwen_Qwen2.5-7B-Instruct"] - c[other[r.Comparison]]
    bs["Observed_Diff"] = bs.apply(observed, axis=1)
    bs[["Condition", "Comparison", "Judge_Quantisation", "Observed_Diff", "CI_Lower", "CI_Upper"]].round(3).to_csv(
        os.path.join(TAB, "table_s8b_paired_differences_judge_quantisation.csv"), index=False)
    print("wrote final sheets and tables")
    print(pd.DataFrame(oc).head(6).to_string(index=False))


if __name__ == "__main__":
    main()

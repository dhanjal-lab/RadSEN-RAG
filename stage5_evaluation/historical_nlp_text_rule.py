#!/usr/bin/env python3
"""The text rule behind the NLP metrics of the manuscript v18 sheet for the 18 of 20 original retrieval-augmented sets
(all original zero-/few-shot sets except Llama-3.1-8B).

The reported ROUGE-L, BLEU and METEOR (and BERTScore, on the cleaned text) of those sets were computed on

    text -> ascii_fold(text) -> clean_text(text)

for BOTH the generated and the reference answer, with BLEU and METEOR on lower-cased NLTK word tokens and ROUGE-L with the
stemmer (rouge_score). Independently verified on 30 non-zeroed rows per set (ROUGE-L, BLEU, METEOR equal to the reported values to
1e-6): 97% to 100% for each of the 18 sets, and 0% when only one of the two steps or neither is applied.
The two Llama-3.1-8B sets were scored on the raw text without lower-casing (90% exact in the same test); the 10 regenerated sets
and all closed-book sets were scored on raw text (stage5_evaluation/01_nlp_metrics.py).
`ascii_fold` is the function of the authors' 12_fix_csv_encoding.py (clean_special_chars); `clean_text` is the function of
results_plottnig.py (strips the "**Evidence**" block, "Source n", "[Source n]", "[n]", "PMID: n" and collapses whitespace).
This module only documents and exposes the rule; it computes no metrics.
"""
import re
import unicodedata

_REPL = {"ï": "i", "ë": "e", "†": "*", "⁻": "-", "⁺": "+", "₂": "2", "γ": "gamma", "α": "alpha", "β": "beta", "μ": "mu",
         "±": "+/-", "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"'}


def ascii_fold(text):
    text = "" if text is None else str(text)
    for old, new in _REPL.items():
        text = text.replace(old, new)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def clean_text(text):
    if text is None:
        return ""
    text = str(text)
    if "**Evidence**" in text:
        text = text.split("**Evidence**")[0]
    text = re.sub(r"\(?Source\s*\d+\)?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[Source\s*\d+\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"PMID:\s*\d+", "", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def historical_scored_text(text):
    """Text that was passed to the metrics for the 18 original RAG sets."""
    return clean_text(ascii_fold(text))

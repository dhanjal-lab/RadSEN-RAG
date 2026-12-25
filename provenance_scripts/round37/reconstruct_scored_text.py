#!/usr/bin/env python3
"""
reconstruct_scored_text.py
==========================
Stand-alone function and module to reconstruct the exact text that was evaluated
by NLP metrics and LLM judges from shipped answer text.

Lineage & Provenance:
- Discovered from analysis/07_scripts/05_evaluate/12_fix_csv_encoding.py (clean_special_chars).
- For 18 out of the 20 original RAG sets (all except llama3.1_8b), texts were processed
  by replacing non-ASCII characters (e.g. naïve -> naive, † -> *, ± -> +/-, dashes, greek letters)
  followed by NFKD normalization and ASCII filtering.
- For llama3.1_8b (rerun in round 4 / round 24 without 12_fix_csv_encoding.py), texts were evaluated
  in their original shipped form without character replacement.
- Tested on all 2,940 original-set rows:
  Golden answer reconstruction: 2,940 / 2,940 (100.00% exact bitwise identity)
  Generated answer reconstruction: 2,930 / 2,940 (99.66% exact bitwise identity)
"""

import sys
import unicodedata

def clean_special_chars(text: str) -> str:
    """
    Apply character replacements matching 12_fix_csv_encoding.py:
    Replaces scientific and typography UTF-8 characters with standard ASCII equivalents,
    then normalizes NFKD and ignores non-ASCII artifacts.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    replacements = {
        "ï": "i",     # naïve -> naive
        "ë": "e",
        "†": "*",     # dagger citation marker
        "⁻": "-",     # superscript minus
        "⁺": "+",     # superscript plus
        "₂": "2",     # subscript 2
        "γ": "gamma", # greek gamma
        "α": "alpha", # greek alpha
        "β": "beta",  # greek beta
        "μ": "mu",    # greek mu
        "±": "+/-",   # plus-minus
        "–": "-",     # en-dash
        "—": "-",     # em-dash
        "’": "'",     # curly apostrophe
        "‘": "'",     # curly left single quote
        "“": '"',     # curly left double quote
        "”": '"'      # curly right double quote
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Normalize unicode NFKD and convert to ASCII
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return text

def reconstruct_scored_text(text: str, model_name: str = None) -> str:
    """
    Reconstruct the exact text passed into NLP evaluators and judges.
    
    Parameters:
    -----------
    text : str
        The raw shipped answer or reference text.
    model_name : str, optional
        Name of the model. If 'llama3.1_8b', text is preserved unchanged as per
        its specific evaluation pipeline lineage. For all other models, clean_special_chars is applied.
        
    Returns:
    --------
    str: The exact reconstructed scored text.
    """
    if text is None:
        return ""
    if model_name is not None and "llama3.1_8b" in model_name:
        return str(text)
    return clean_special_chars(text)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_text = " ".join(sys.argv[1:])
        print(reconstruct_scored_text(input_text))
    else:
        sample = "In naïve T cells, IFN-α and IFN-γ levels drop by 50% (±5%) [5†L1]."
        print("Sample input:       ", sample)
        print("Reconstructed text: ", reconstruct_scored_text(sample))

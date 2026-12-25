# Data Licensing Terms (RadSEN-RAG)

## 1. Derived Datasets & Annotations (CC BY 4.0)

Except where otherwise noted, all original benchmark questions, reference answers (drafted with GPT-OSS-120B from literature search snippets and not edited after drafting; reviewed by RERF experts), gold passage alignments, LLM judge annotations, evaluation metrics, and summary tables in this repository are licensed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

To view a copy of this license, visit:
https://creativecommons.org/licenses/by/4.0/

You are free to:
- **Share:** copy and redistribute the material in any medium or format.
- **Adapt:** remix, transform, and build upon the material for any purpose, even commercially.

Under the following terms:
- **Attribution:** You must give appropriate credit, provide a link to the license, and indicate if changes were made.

---

## 2. Third-Party Scientific Literature Corpus (Licensing Exclusions)

The underlying scientific literature corpus comprises 5,432 indexed documents (4,655 PMC full-text XML articles and 777 PubMed abstracts) with publication dates from 1949 to 2025 (search records; 1,266 indexed documents are undated in the metadata).

In compliance with academic publishing and copyright regulations:
1. **Redistribution Policy:** Raw full-text content of proprietary or restricted-access articles is **NOT** bundled in this public repository.
2. **Licence status of the 4,655 PMC full-text articles** (`data/corpus/pmc_licenses_per_doc.csv`, from the licence statement in each article's XML): 3,522 carry an open-access licence statement (CC BY 2,153; CC BY-NC-ND 365; CC0 307; open access with unspecified terms 281; CC BY-NC 235; other explicit licence 144; CC BY-NC-SA 36; CC BY-SA 1) and 1,133 carry no licence element. Do not assume that any given article may be redistributed. The article texts are not part of this repository; only identifiers and metadata are shipped.
3. **PubMed Abstracts (777 documents):** Distributed as PMIDs and metadata records only.
4. **Reproducibility Access:** The complete metadata manifests (`records_7301.csv` and `indexed_documents_5432.csv`) provide PMIDs, PMCIDs, DOIs, and chunk boundaries. The 5,432 indexed documents are not a subset of the 7,301 search records (see `PROVENANCE.md`). The automated pipeline (`stage1_corpus/`) fetches texts from NCBI PubMed Central via the official E-utilities API; users must respect each article's licence. Generated answers in `data/generation/` are outputs of third-party models (Llama 3.x/4, Gemma 3, GPT-OSS, Qwen, Mistral, DeepSeek and others) and are subject to those models' terms of use as well.

## 3. Quotations in generated answers
Some generated answers quote short fragments of the retrieved articles after a `Source n:` label (454 of the 6,615 answers). These fragments remain subject to the licence of the source article (see section 2; many PMC articles are CC BY-NC or CC BY-NC-ND).

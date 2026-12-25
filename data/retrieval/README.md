# data/retrieval

- `measured_hits/`: the per-question hit vectors behind Tables 3, S4 and S5 (see `../../stage3_retrieval_eval/README.md`).
- `index_equivalence_summary.csv`, `retrieval_hits_equivalence_p2_2.csv`, `chunker_equivalence_250docs.csv`: tests that the shipped indices, retrieval code and chunker reproduce the production ones.
- `single_query_alpha_0.2_retrieval_per_question.csv`: **legacy**. A per-question file of an earlier retriever (max-division normalisation, pool 20). It has the same total as Table 3 at k = 10 (70 of 147) but differs from the measured vector `measured_hits/` on 24 questions; it is not the data behind Table 3.

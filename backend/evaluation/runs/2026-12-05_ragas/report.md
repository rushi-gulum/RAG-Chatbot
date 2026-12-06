# RAGAS scores, IRS real-world test

Updated 2026-12-05 23:57. RAGAS 0.4.4. Judge: Groq `openai/gpt-oss-20b`, reasoning effort low (the answers were written by `openai/gpt-oss-120b`). Embeddings: Cloudflare `@cf/baai/bge-small-en-v1.5`. Judge tokens used so far: 958,411.

Scenarios scored in every run: 13 of 13 answerable (r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11, r12, r13). The averages below use only these, so the runs are compared on the same questions. The 3 abstention scenarios (r14, r15, r16) have no reference answer and are not scored here.

| Metric | first run | v4 | v5 |
|---|---|---|---|
| faithfulness | 0.718 (n=13) | 0.795 (n=13) | 0.777 (n=13) |
| answer_relevancy | 0.813 (n=13) | 0.800 (n=13) | 0.802 (n=13) |
| context_precision | 0.737 (n=13) | 0.656 (n=13) | 0.682 (n=13) |
| context_recall | 0.846 (n=13) | 0.846 (n=13) | 0.846 (n=13) |
| factual_correctness | 0.525 (n=13) | 0.346 (n=13) | 0.423 (n=13) |

Faithfulness: share of the answer's claims supported by the retrieved passages (arithmetic the answer works out itself counts as unsupported). Answer relevancy: how closely questions generated from the answer match the question asked. Context precision: whether passages useful for the reference answer are ranked first. Context recall: share of the reference answer's claims found in the passages. Factual correctness (recall mode): share of the reference answer's claims the answer states.

## Per scenario

Scores are faithfulness / relevancy / precision / recall / factual correctness; - means the judgement failed.

| Scenario | Kind | first run | v4 | v5 |
|---|---|---|---|---|
| r01 | lookup | 0.67 / 0.96 / 0.00 / 0.00 / 0.00 | 1.00 / 0.97 / 0.33 / 1.00 / 0.00 | 1.00 / 0.97 / 0.50 / 1.00 / 0.00 |
| r02 | lookup | 1.00 / 0.83 / 1.00 / 1.00 / 1.00 | 1.00 / 0.78 / 0.58 / 1.00 / 1.00 | 1.00 / 0.88 / 0.58 / 1.00 / 1.00 |
| r03 | procedure | 1.00 / 0.87 / 0.92 / 1.00 / 0.00 | 1.00 / 0.81 / 0.89 / 1.00 / 0.00 | 1.00 / 0.86 / 0.89 / 1.00 / 0.00 |
| r04 | arithmetic | 0.00 / 0.76 / 0.58 / 1.00 / 1.00 | 0.00 / 0.71 / 0.50 / 1.00 / 1.00 | 0.00 / 0.74 / 0.50 / 1.00 / 1.00 |
| r05 | rule | 0.67 / 0.85 / 0.81 / 1.00 / 0.00 | 0.33 / 0.94 / 0.89 / 1.00 / 0.50 | 0.25 / 0.75 / 1.00 / 1.00 / 0.00 |
| r06 | rule, informal phrasing | 0.33 / 0.78 / 1.00 / 1.00 / 0.50 | 0.50 / 0.83 / 1.00 / 1.00 / 0.00 | 0.60 / 0.85 / 0.92 / 1.00 / 1.00 |
| r07 | edge case | 1.00 / 0.93 / 1.00 / 0.00 / 1.00 | 0.83 / 0.92 / 0.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| r08 | table lookup | 1.00 / 0.98 / 0.59 / 1.00 / 1.00 | 1.00 / 0.97 / 0.58 / 1.00 / 1.00 | 1.00 / 0.97 / 0.58 / 1.00 / 1.00 |
| r09 | table lookup | 1.00 / 0.94 / 0.45 / 1.00 / 1.00 | 1.00 / 0.00 / 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.20 / 1.00 / 1.00 |
| r10 | rule | 0.67 / 0.92 / 0.87 / 1.00 / 0.00 | 0.67 / 0.87 / 1.00 / 1.00 / 0.00 | 1.00 / 0.76 / 1.00 / 1.00 / 0.00 |
| r11 | summary | 1.00 / 0.95 / 1.00 / 1.00 / 1.00 | 1.00 / 0.97 / 1.00 / 1.00 / 1.00 | 1.00 / 0.95 / 1.00 / 1.00 / 0.00 |
| r12 | dense table lookup | 0.00 / 0.00 / 1.00 / 1.00 / 0.00 | 1.00 / 0.82 / 0.95 / 1.00 / 0.00 | 0.50 / 0.91 / 0.81 / 0.00 / 0.00 |
| r13 | cross-document | 1.00 / 0.81 / 0.37 / 1.00 / 0.33 | 1.00 / 0.80 / 0.81 / 1.00 / 0.00 | 0.75 / 0.77 / 0.89 / 1.00 / 0.50 |

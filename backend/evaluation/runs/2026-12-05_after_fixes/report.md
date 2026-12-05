# Generation replay after fixes, 5 December 2026

The current `/rag/search-llm` generator completed all 24 questions on Groq `openai/gpt-oss-120b`. The replay skipped retrieval and reused each baseline passage in its original order at `top_k=5` to isolate generation and source extraction. Question q23 had one passage.

| Measure | 4 Dec baseline | 5 Dec replay |
|---|---:|---:|
| Answerable responses with returned source metadata | 8/18 (44.4%) | 18/18 (100%) |
| Appropriate abstention | 6/6 (100%) | 6/6 (100%) |
| Requested reference facts correct, agent-reviewed | 17/18 (94.4%) | 18/18 (100%) |
| Unsupported additions in q01, q16, q22 | 3/3 cases | 0/3 cases |
| Final generation failures | 0/24 | 0/24 |
| Average generation time | 1.35 s | 23.52 s |

Every answer was reviewed against `reviewed_dataset.json`. For q17, the replay correctly said the Lead Generation package includes Google Business and Search Console setup. Citation `[1]` points to the brochure passage that lists both. The baseline denied inclusion and invented a higher package.

The replay dropped the unsupported later-stage comment recommendation in q01, the app-store interpretation of AEO in q16, and the expansion of VW to Volkswagen in q22.

All 23 returned source records matched their cited baseline passage positions. No Unicode citation brackets or numbered `Source N` labels remained in the answers.

Generation time excludes deliberate pacing and includes any time spent in the generator's retry and backoff path. The replay waited four seconds between calls. The baseline reused unpaced successes and recovered failures with 40-second spacing. Compare the timings in light of those different call schedules.

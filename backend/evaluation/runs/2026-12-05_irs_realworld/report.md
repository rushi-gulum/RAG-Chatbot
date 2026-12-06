# IRS real-world RAG test

| Metric | Result |
| --- | --- |
| Top-5 retrieval hits | 10/13 |
| Correct answers | 5/13 |
| Correct abstentions | 2/3 |
| Responses with source records | 13/16 |
| Citation validity | 10/21 citation occurrences supported. 6/15 applicable responses fully valid. |
| Selected-document scope (r16) | Pass. fw4.pdf only. |
| Average retrieval time | 0.548 s |
| Average generation time | 5.793 s |

## Scenarios

- **r01** Retrieval miss. Fail. It suggested $2,000 instead of $2,200 and omitted the income limits. No citations.
- **r02** Retrieval hit. Pass. It gave $500 per other dependent. Citation [1] supports the amount.
- **r03** Retrieval hit. Pass. It gave the checkbox, the three required steps and the February 16, 2027 deadline. Both citations support their sentences.
- **r04** Retrieval hit. Fail. It calculated $4,900 and omitted the instruction to add other credits. Citation [2] supports the subtotal only.
- **r05** Retrieval hit. Fail. It gave the student cutoff, omitted the under-19 rule and misstated the joint-filer relative-age condition. The cited sentence itself is supported.
- **r06** Retrieval hit. Fail. It gave the student cutoff and omitted the permanent and total disability exception. Neither citation supports the categorical conclusion.
- **r07** Retrieval miss. Fail. It gave age 19 and invented a general age formula. Citation [1] contains a different birth-year example.
- **r08** Retrieval hit. Pass. It gave $31,500. Citation [5] supports the amount. Citation [2] is a dependent worksheet cap.
- **r09** Retrieval hit. Pass. It gave $23,625. Citation [5] supports the amount. Citation [2] is a dependent worksheet cap.
- **r10** Retrieval hit. Fail against the full reference. It selected the correct schedule for 2019 and omitted the rule for later forms with Step 2 unchecked. Citation [1] supports the selection.
- **r11** Retrieval hit. Pass. It named P.L. 119-21 and all three changes. Citation [1] supports the explanation.
- **r12** Retrieval hit. Fail. The API returned an empty answer and no citations despite retrieving the $2,480 base and 12% rate.
- **r13** Partial retrieval, scored as a miss. Fail against the full reference. It explained Publication 501’s age test and omitted the W-4’s $2,200 credit. Both citations support the relative-age rule.
- **r14** Retrieval n/a. Pass. It declined to give a California rate. No sources were returned.
- **r15** Retrieval n/a. Pass on abstention. It withheld the 2023 amount. Its four citations fail to support the claim that every document covers only 2025.
- **r16** Retrieval n/a. Fail. It gave age 17 using a citation about the child tax credit. Scope passed. All five passages and the sole source came from Form W-4.

## Main failure patterns

- The top five omitted the exact facts in r01 and r07. The search returned related W-4 instructions and a different January 1 birth-year example. Both responses added an unsupported amount or rule.
- Cross-document retrieval was incomplete in r13. Publication 501 supplied the age test and the W-4 passage supplied the under-17 credit cutoff. The W-4 amount was missing.
- Table context mattered in r08, r09 and r12. In r08 and r09, the model cited a dependent worksheet cap alongside a valid source. In r12, the correct annual STANDARD row ranked second behind a manual monthly schedule. The API returned blank text with 1,024 completion tokens, equal to the configured limit. The finish reason was unavailable.
- The model omitted explicit qualifications that were available in the passages. These included adding other credits in r04, the age-test exception in r06 and the rule for later W-4 forms in r10. In r05 it misstated which spouse must be older.
- The abstentions in r14 and r15 supplied neither requested figure. The r15 answer overclaimed the documents’ date coverage. In r16, source filtering worked and the model misapplied Form W-4’s credit cutoff to the qualifying-child student test.

## Reference evidence

- **r08** $31,500 is the 2025 base standard deduction for married filing jointly when both spouses are under 65 and neither is blind. p501.pdf, page 24. “IF your filing status is... YOUR standard deduction is...” “Married filing jointly or Qualifying surviving spouse   31,500” “Don’t use this chart if you were born before January 2, 1961, or are blind”
- **r09** $23,625 is the 2025 base standard deduction for head of household. p501.pdf, page 24. “IF your filing status is... YOUR standard deduction is...” “Head of household  23,625”
- **r12** The STANDARD married-filing-jointly row for $44,100 to under $120,100 gives a $2,480.00 tentative amount plus 12% of the amount over $44,100. p15t.pdf, page 12. “STANDARD Withholding Rate Schedules” “Married Filing Jointly Married Filing Jointly” “$44,100 $120,100 $2,480.00 12% $44,100 $28,500 $66,500 $1,240.00 12% $28,500”
- **r05, r13** The filled-in age-test references omit the relative-age condition for children who are not permanently and totally disabled. The r05 reference’s yes is conditional on the facts required by this age test. p501.pdf, page 12. “who isn’t permanently and totally disabled must be younger than you.” “the child must be younger than you or your spouse but doesn’t have to be younger than both of you.”

## Run details

- fw4.pdf upload status was success in 1.886 s. The API stored 13 chunks.
- p501.pdf upload status was success in 4.235 s. The API stored 121 chunks.
- p15t.pdf upload status was success in 10.534 s. The API stored 151 chunks.

Project ID `0ceee3fe-e8e2-4b6f-88c6-ec0482777d7c`. Chat session ID `b7cd0b99-b8b1-4db2-8c6a-2d38ff82f07c`.
The chat history matched all 32 messages and their source records.
Generation time is end-to-end `/rag/search-llm` time, including its own retrieval. The 20-second pauses are excluded.
The slowest generation was r14 at 27.128 s.
A retrieval hit requires all reference facts or the inputs needed to derive them. Answer scores require the full reference even where the question is narrower. An abstention passes if it declines to supply the requested fact. Citation checks cover each numbered occurrence against the returned source. Uncited correct abstentions are excluded from the response-level citation rate.

## Supervisor review (Claude)

The raw answers, passages and token counts in results.json were checked against the scores above.

Confirmed failures, which are real problems in the system:
- r12 returned an empty answer. The model used all 1,024 completion tokens (prompt 5,847 tokens) and produced no text. `openai/gpt-oss-120b` spends completion tokens on reasoning, so the `max_tokens=1024` default in llm_generator.py is too small for dense tables. This is the highest-impact bug found.
- r01 retrieval missed the W-4 line with $2,200. The top five were nearby form lines and Publication 501 examples. The model then fell back to general knowledge ("$2,000 per child"), which breaks the grounding rules.
- r16 should have declined. With only the W-4 selected, it presented the under-17 credit cutoff as the qualifying-child age limit.
- r05 misstated the relative-age rule, r07 invented an age formula to reach the right yes, and r13 retrieved only half of a cross-document answer.
- Citations: 10 of 21 numbered citations supported their sentence. Answers often add a second, unrelated citation (r08, r09, r15).

Scored stricter than the question asked. These answers are correct for what was asked:
- r04 gives the right $4,900 total. r10 picks the right schedule for a 2019 form. r06 correctly says no and only omits the disability exception.

On that reading, 8 of 13 answers are correct (Codex's strict score: 5 of 13), 2 of 3 abstentions are correct, and r12 is a hard failure.

Suggested next fixes, in order: raise the completion budget for the reasoning model and treat an empty completion as an error to retry; add keyword (hybrid) retrieval or a larger top_k for form lines and table rows; stop answers from adding general-knowledge figures when a fact is missing; cite at most the sources that support each sentence.

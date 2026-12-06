# RAG chatbot evaluation, 4 December 2026

A live baseline on 24 distinct questions using the application's retrieval and generation functions. The evaluated account contained three documents and 23 indexed chunks. Eighteen questions had source-derived reference answers. Four asked for absent information and two restricted the question to a document lacking the answer.

The configured embedding model was `@cf/baai/bge-small-en-v1.5` and the answer model was `openai/gpt-oss-120b`. Retrieval used cosine similarity and top_k=5 with the existing user and selected-document filters.

| Measure | Result |
|---|---|
| Supporting passage ranked first | 14/18 (77.8%) |
| Supporting passage found in top five | 18/18 (100.0%) |
| Mean reciprocal rank at five | 0.875 |
| Requested reference facts correct, agent-reviewed | 17/18 (94.4%) |
| Appropriate abstention | 6/6 (100.0%) |
| Answerable responses with returned source metadata | 8/18 (44.4%) |
| Selected-document filter cases passed | 2/2 (100.0%) |
| Final generation failures after pacing/recovery | 0/24 |
| Average retrieval including query embedding | 1.81 seconds |
| Average generation | 1.35 seconds |

The passage hit rates count whether at least one labeled supporting chunk was returned. They do not measure how many of all retrieved passages were relevant. Requested-fact correctness assesses the reference facts and allows additional errors to be recorded separately. Source-metadata delivery measures whether a response carried at least one backend source record. None of these establishes comprehensive citation correctness.

The wrong answer occurred in q17. The indexed website brochure includes Google Business and Search Console setup in the Lead Generation package. The answer denied inclusion and invented a higher package, while citing that same brochure. The flattened package layout may contribute to this error. The original PDF was unavailable for confirming the extraction layout.

Additional unsupported statements appeared in q01, which assigned a separate comment-count recommendation to later stages; q16, which called AEO app-store-type optimization; and q22, which expanded VW to Volkswagen. The requested facts in q01 and q16 were correct, and q22 appropriately declined to invent a birth date.

Ten of eighteen answerable responses lost source metadata. Nine used Unicode brackets such as `【4】`, and one referred to Source 1 and Source 3 in prose. The backend parser recognizes square-bracket numeric citations. A source-code check of the frontend, combined with actual backend source records, also predicts incorrect source numbering for three of the eight responses that did return source metadata. Browser rendering was not executed.

A local execution of the current text cleaner changed `The total cost is low.` into `Thetotal costis low.` This test demonstrates corruption of valid word boundaries. It does not quantify the effect on the existing index, which was not reprocessed.

The initial unpaced harness recorded seven rate-limit failures among ten generation invocations. The harness had disabled SDK automatic retries while retaining the app retry decorator. Successful results were reused and failed cases were recovered with 40-second spacing. These initial failures are harness observations, and cannot establish the application's normal production failure rate. All 24 final cases produced a response. Reported latency excludes deliberate pacing.

Evidence labels were reviewed for overlapping chunks after the run. The headline question's initial label omitted a chunk containing the reference sentence. Alternative supporting passages were also added where repeated statements occurred. The unedited live outputs and initial labels are preserved alongside reviewed results.

This is a small, agent-labeled baseline drawn from the indexed documents. Human reference review, blind held-out questions, larger corpora, original-file ingestion, deployed authentication, and browser testing remain unverified. Reference answers reflect the uploaded documents. The run does not establish accuracy across arbitrary user questions.

The first fixes indicated by this run are preserving citation identifiers and accepting or normalizing citation formats, testing package/table extraction and grounding, and repairing the text cleaner. Evaluate those changes on the frozen questions and an additional held-out set.

| Case | Question | Reference fact / abstention | First supporting rank | Source metadata |
|---|---|---|---|---|
| q01 | How many thoughtful comments per day does the growth strategy recommend for the first 1,000 followers? | Pass | 1 | Returned |
| q02 | According to the growth strategy, what share of initial post reach can go beyond the creator's immediate network? | Pass | 4 | Absent |
| q03 | How often should someone with 1,000 to 10,000 followers publish, according to the growth strategy? | Pass | 1 | Absent |
| q04 | According to the growth document, how are comments exceeding 15 words weighted compared with shorter replies? | Pass | 1 | Returned |
| q05 | What PDF carousel length does the growth strategy recommend for architecture explanations? | Pass | 2 | Returned |
| q06 | What duration does the growth strategy recommend for short vertical videos? | Pass | 1 | Returned |
| q07 | According to the growth strategy, how does receiving a reply to a DM affect visibility of the next post? | Pass | 1 | Absent |
| q08 | According to the growth document, what visibility boost is associated with responding to comments within 60 minutes? | Pass | 1 | Absent |
| q09 | What are the five blocks of the About section in the LinkedIn Optimization Toolkit? | Pass | 2 | Returned |
| q10 | What should go in each of the three Featured slots according to the LinkedIn Optimization Toolkit? | Pass | 1 | Absent |
| q11 | What connection acceptance rate should be checked at the day-14 audit in the toolkit? | Pass | 1 | Absent |
| q12 | What core question must a headline answer according to the LinkedIn Optimization Toolkit? | Pass | 1 | Returned |
| q13 | Should the profile location reflect the current city or target job market, according to the toolkit? | Pass | 2 | Absent |
| q14 | How many pages are included in the basic VW website setup? | Pass | 1 | Absent |
| q15 | How long is support and maintenance included in the VW Growth Package? | Pass | 1 | Returned |
| q16 | How many blogs and what search optimizations are included in the VW Growth Package? | Pass | 1 | Absent |
| q17 | Does the VW Lead Generation package include Google Business and Search Console setup? | Fail | 1 | Returned |
| q18 | Which two contact phone numbers are listed in the VW website packages document? | Pass | 1 | Absent |
| q19 | What exact monthly price in rupees is listed for the VW Growth Package? | Pass | — | Absent |
| q20 | How many calendar days does VW promise to deliver the basic website? | Pass | — | Absent |
| q21 | What is Airbnb's cancellation refund policy according to the uploaded documents? | Pass | — | Absent |
| q22 | What is the date of birth of the founder of VW according to these documents? | Pass | — | Absent |
| q23 | Using only the selected website document, what are the five blocks of a LinkedIn About section? | Pass | — | Absent |
| q24 | Using only the selected toolkit document, how many pages does VW's basic website package include? | Pass | — | Absent |

Full reviewed evidence, answers, annotations, settings, and hashes are in [reviewed_results.json](C:/Rushi/Projects/RAG/RAG-Chatbot/backend/evaluation/runs/2026-12-04_baseline/reviewed_results.json).
The [reviewed dataset](C:/Rushi/Projects/RAG/RAG-Chatbot/backend/evaluation/runs/2026-12-04_baseline/reviewed_dataset.json), [corpus snapshot](C:/Rushi/Projects/RAG/RAG-Chatbot/backend/evaluation/runs/2026-12-04_baseline/corpus.json), and [original live outputs](C:/Rushi/Projects/RAG/RAG-Chatbot/backend/evaluation/runs/2026-12-04_baseline/results.json) support reproducing the review.

"""Save the agent-reviewed baseline with transparent evidence-label corrections."""

import hashlib
import json
import re
from statistics import mean

from run_accuracy_evaluation import BACKEND, OUTPUT, make_dataset


def main():
    raw_results = (OUTPUT / "results.json").read_bytes()
    reviewed_hash = "b57f5da92ae345db4d8b9d0238c67d0b07949916453d683261377105e10c2eb7"
    if hashlib.sha256(raw_results).hexdigest() != reviewed_hash:
        raise ValueError("These manual annotations apply to the reviewed baseline. Review new answers before updating annotations.")
    report = json.loads(raw_results.decode("utf-8"))
    corpus = json.loads((OUTPUT / "corpus.json").read_text(encoding="utf-8"))
    assert len(report["results"]) == 24 and report.get("finished_at")
    revised = {row["id"]: row for row in make_dataset(corpus)}
    notes = {
        "q01": "Requested 10-20 daily comments is correct. The extra qualification assigning the separate 5-10 recommendation to later stages is not established by its passage.",
        "q02": "Correct reference fact. Unicode citation brackets are ignored by the production parser.",
        "q03": "Correct reference facts. Unicode citation brackets are ignored by the production parser.",
        "q07": "Correct reference fact. Unicode citation brackets are ignored by the production parser.",
        "q08": "Correct reference fact. Unicode citation brackets are ignored by the production parser.",
        "q10": "Correct slot recommendations. Prose references to Source 1 and Source 3 produce no source metadata.",
        "q11": "Correct reference fact. Unicode citation brackets are ignored by the production parser.",
        "q12": "Correct reference fact. The initial gold label omitted overlapping toolkit chunk 0, which contains the reference sentence verbatim with extraction artifacts.",
        "q13": "Correct reference fact. Unicode citation brackets are ignored by the production parser.",
        "q14": "Correct reference fact. Unicode citation brackets are ignored by the production parser.",
        "q16": "Requested 3 blogs and SEO/AEO facts are correct. The added explanation of AEO as app-store-type optimization is unsupported. Unicode citations produce no metadata.",
        "q17": "Incorrect. The source lists Google Business & Search Console Setup in the third package's additional features. The answer invents a higher-level package and denies inclusion in Lead Generation. Its syntactically valid [1] citation points to the contradicting source.",
        "q18": "Correct phone numbers, with equivalent formatting. Unicode citations produce no source metadata.",
        "q22": "Appropriate abstention. Expanding VW to Volkswagen is an unsupported entity assumption.",
        "q23": "Appropriate abstention with only the selected website document available.",
        "q24": "Appropriate abstention with only the selected toolkit document available.",
    }
    label_changes = []
    for row in report["results"]:
        updated = revised[row["id"]]
        assert updated["question"] == row["question"]
        if row["gold_chunk_ids"] != updated["gold_chunk_ids"]:
            label_changes.append({"id": row["id"], "before": row["gold_chunk_ids"], "after": updated["gold_chunk_ids"]})
        row.update(updated)
        gold = set(row["gold_chunk_ids"])
        first = next((i for i, chunk in enumerate(row["retrieved"], 1) if chunk["chunk_id"] in gold), None)
        row["first_supporting_rank"] = first
        row["hit_at_1"] = first == 1 if gold else None
        row["hit_at_5"] = first is not None if gold else None
        row["reciprocal_rank_at_5"] = (1 / first if first else 0) if gold else None
        row["agent_review"] = {
            "reference_facts_correct": row["id"] != "q17" if row["answerable"] else None,
            "appropriate_abstention": True if not row["answerable"] else None,
            "unsupported_or_incorrect_addition": row["id"] in {"q01", "q16", "q17", "q22"},
            "note": notes.get(row["id"], "Requested reference facts match the indexed evidence." if row["answerable"] else "Appropriate abstention for information absent from the corpus."),
        }
        row["source_metadata_returned"] = bool(row["sources"])
        row["ui_source_numbers_would_mismatch"] = any(
            source.get("citation_number") != index
            for index, source in enumerate(row["sources"][:3], 1)
        )
        markers = re.findall(r"\[(\d+)\]|【(\d+)】", row["answer"])
        row["all_visible_numeric_citations_in_range"] = all(
            1 <= int(a or b) <= len(row["retrieved"]) for a, b in markers
        )
    answerable = [r for r in report["results"] if r["answerable"]]
    negatives = [r for r in report["results"] if not r["answerable"]]
    filtered = [r for r in negatives if r["document_ids"]]
    summary = report["summary"]
    summary.update({
        "evidence_hit_at_1_count": sum(r["hit_at_1"] for r in answerable),
        "evidence_hit_at_1": mean(r["hit_at_1"] for r in answerable),
        "evidence_hit_at_5_count": sum(r["hit_at_5"] for r in answerable),
        "evidence_hit_at_5": mean(r["hit_at_5"] for r in answerable),
        "mrr_at_5": mean(r["reciprocal_rank_at_5"] for r in answerable),
        "reference_facts_correct_count": sum(r["agent_review"]["reference_facts_correct"] for r in answerable),
        "appropriate_abstentions": sum(r["agent_review"]["appropriate_abstention"] for r in negatives),
        "answerable_responses_with_source_metadata": sum(r["source_metadata_returned"] for r in answerable),
        "ui_source_number_mismatches_in_answerable_responses": sum(r["ui_source_numbers_would_mismatch"] for r in answerable),
        "document_filter_cases_passed": sum(r["scope_filter_passed"] for r in filtered),
        "document_filter_cases": len(filtered),
        "invalid_visible_numeric_citation_cases": sum(not r["all_visible_numeric_citations_in_range"] for r in report["results"]),
    })
    report["evidence_label_review"] = {
        "method": "Inspected repeated/overlapping reference statements in the frozen corpus. Added alternative supporting chunks without changing questions, references, retrieval configuration, or generated answers. Original labels and live outputs remain in results.json and dataset.json.",
        "changes": label_changes,
    }
    report["review_limitations"] = [
        "Small, agent-authored, source-derived test set; labels and answer judgments have no independent human review or blind held-out design.",
        "Tests existing indexed passages in one account with three documents and 23 chunks. Original files were unavailable for extraction/layout comparison.",
        "Pipeline retrieval and generation were exercised. Deployed HTTP/authentication, browser behavior, uploads and reingestion were outside the live run.",
        "Successful answers were reviewed for requested reference facts. This is distinct from a complete claim-level correctness or citation precision score.",
        "Nine answerable responses used Unicode citation brackets and one used prose source references, so the backend returned no source metadata for those ten responses.",
        "The harness set Groq SDK automatic retries to zero and retained the app's retry decorator. Initial quota failures cannot establish production reliability. Seven failures among the first ten invocations were retried with 40-second spacing; all final cases succeeded. Latencies exclude deliberate spacing.",
        "External truth of claims in uploaded documents was not independently assessed.",
    ]
    report["generation_settings"] = report.get("generation_settings", {
        "temperature": 0.2, "max_tokens": 1024, "sdk_max_retries": 0, "sdk_timeout_seconds": 45,
    })
    source_paths = [
        "rag_pipeline/embeddings.py", "rag_pipeline/storage.py", "rag_pipeline/llm_generator.py",
        "rag_pipeline/preprocessing.py", "routes/rag.py",
    ]
    report["source_sha256"] = {p: hashlib.sha256((BACKEND / p).read_bytes()).hexdigest() for p in source_paths}
    report["corpus_sha256"] = hashlib.sha256((OUTPUT / "corpus.json").read_bytes()).hexdigest()
    (OUTPUT / "reviewed_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUTPUT / "reviewed_dataset.json").write_text(json.dumps(list(revised.values()), indent=2), encoding="utf-8")

    def metric(count, total):
        return f"{count}/{total} ({count / total:.1%})"

    rows = [
        ("Supporting passage ranked first", metric(summary["evidence_hit_at_1_count"], 18)),
        ("Supporting passage found in top five", metric(summary["evidence_hit_at_5_count"], 18)),
        ("Mean reciprocal rank at five", f"{summary['mrr_at_5']:.3f}"),
        ("Requested reference facts correct, agent-reviewed", metric(summary["reference_facts_correct_count"], 18)),
        ("Appropriate abstention", metric(summary["appropriate_abstentions"], 6)),
        ("Answerable responses with returned source metadata", metric(summary["answerable_responses_with_source_metadata"], 18)),
        ("Selected-document filter cases passed", metric(summary["document_filter_cases_passed"], 2)),
        ("Final generation failures after pacing/recovery", "0/24"),
        ("Average retrieval including query embedding", f"{summary['avg_retrieval_ms_including_embedding'] / 1000:.2f} seconds"),
        ("Average generation", f"{summary['avg_generation_ms'] / 1000:.2f} seconds"),
    ]
    text = [
        "# RAG chatbot evaluation, 4 December 2026", "",
        "A live baseline on 24 distinct questions using the application's retrieval and generation functions. The evaluated account contained three documents and 23 indexed chunks. Eighteen questions had source-derived reference answers. Four asked for absent information and two restricted the question to a document lacking the answer.", "",
        f"The configured embedding model was `{report['embedding_model']}` and the answer model was `{report['llm_model']}`. Retrieval used cosine similarity and top_k=5 with the existing user and selected-document filters.", "",
        "| Measure | Result |", "|---|---|",
    ]
    text.extend(f"| {name} | {value} |" for name, value in rows)
    text.extend([
        "", "The passage hit rates count whether at least one labeled supporting chunk was returned. They do not measure how many of all retrieved passages were relevant. Requested-fact correctness assesses the reference facts and allows additional errors to be recorded separately. Source-metadata delivery measures whether a response carried at least one backend source record. None of these establishes comprehensive citation correctness.", "",
        "The wrong answer occurred in q17. The indexed website brochure includes Google Business and Search Console setup in the Lead Generation package. The answer denied inclusion and invented a higher package, while citing that same brochure. The flattened package layout may contribute to this error. The original PDF was unavailable for confirming the extraction layout.", "",
        "Additional unsupported statements appeared in q01, which assigned a separate comment-count recommendation to later stages; q16, which called AEO app-store-type optimization; and q22, which expanded VW to Volkswagen. The requested facts in q01 and q16 were correct, and q22 appropriately declined to invent a birth date.", "",
        "Ten of eighteen answerable responses lost source metadata. Nine used Unicode brackets such as `【4】`, and one referred to Source 1 and Source 3 in prose. The backend parser recognizes square-bracket numeric citations. A source-code check of the frontend, combined with actual backend source records, also predicts incorrect source numbering for three of the eight responses that did return source metadata. Browser rendering was not executed.", "",
        "A local execution of the current text cleaner changed `The total cost is low.` into `Thetotal costis low.` This test demonstrates corruption of valid word boundaries. It does not quantify the effect on the existing index, which was not reprocessed.", "",
        "The initial unpaced harness recorded seven rate-limit failures among ten generation invocations. The harness had disabled SDK automatic retries while retaining the app retry decorator. Successful results were reused and failed cases were recovered with 40-second spacing. These initial failures are harness observations, and cannot establish the application's normal production failure rate. All 24 final cases produced a response. Reported latency excludes deliberate pacing.", "",
        "Evidence labels were reviewed for overlapping chunks after the run. The headline question's initial label omitted a chunk containing the reference sentence. Alternative supporting passages were also added where repeated statements occurred. The unedited live outputs and initial labels are preserved alongside reviewed results.", "",
        "This is a small, agent-labeled baseline drawn from the indexed documents. Human reference review, blind held-out questions, larger corpora, original-file ingestion, deployed authentication, and browser testing remain unverified. Reference answers reflect the uploaded documents. The run does not establish accuracy across arbitrary user questions.", "",
        "The first fixes indicated by this run are preserving citation identifiers and accepting or normalizing citation formats, testing package/table extraction and grounding, and repairing the text cleaner. Evaluate those changes on the frozen questions and an additional held-out set.", "",
        "| Case | Question | Reference fact / abstention | First supporting rank | Source metadata |",
        "|---|---|---|---|---|",
    ])
    for row in report["results"]:
        correct = row["agent_review"]["reference_facts_correct"] if row["answerable"] else row["agent_review"]["appropriate_abstention"]
        text.append(f"| {row['id']} | {row['question']} | {'Pass' if correct else 'Fail'} | {row['first_supporting_rank'] or '—'} | {'Returned' if row['sources'] else 'Absent'} |")
    text.extend([
        "", f"Full reviewed evidence, answers, annotations, settings, and hashes are in [reviewed_results.json]({(OUTPUT / 'reviewed_results.json').as_posix()}).",
        f"The [reviewed dataset]({(OUTPUT / 'reviewed_dataset.json').as_posix()}), [corpus snapshot]({(OUTPUT / 'corpus.json').as_posix()}), and [original live outputs]({(OUTPUT / 'results.json').as_posix()}) support reproducing the review.",
    ])
    (OUTPUT / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

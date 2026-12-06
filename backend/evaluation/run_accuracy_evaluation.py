"""Evaluate the existing pipeline on a source-labelled, fixed corpus snapshot.

Uses the normal retrieval and generation implementations without modifying data.
Run from the repository root. Network access to configured providers is required.
"""

import argparse
import ast
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

BACKEND = Path(__file__).resolve().parents[1]
OUTPUT = BACKEND / "evaluation/runs/2026-12-04_baseline"
sys.path.insert(0, str(BACKEND))
load_dotenv(BACKEND / ".env")

from rag_pipeline.embeddings import EmbeddingGenerator
from rag_pipeline.llm_generator import LLMGenerator
from rag_pipeline.storage import VectorStore


def make_dataset(corpus):
    growth = "LinkedIn Growth Strategy for Tech Professionals.pdf"
    toolkit = "LinkedIn Optimization Toolkit.pdf"
    website = "VW Website Packages.pdf"
    # Labels are based on direct inspection of the source snapshot. Each group
    # identifies passages sufficient to support one required part of the answer.
    specs = [
        ("How many thoughtful comments per day does the growth strategy recommend for the first 1,000 followers?", growth, [3], "10 to 20 thoughtful, multi-sentence comments daily"),
        ("According to the growth strategy, what share of initial post reach can go beyond the creator's immediate network?", growth, [0], "Up to 60% of initial reach goes to interest-based clusters outside the immediate network."),
        ("How often should someone with 1,000 to 10,000 followers publish, according to the growth strategy?", growth, [3, 8, 9, 11], "3 to 4 posts per week; multiple posts within 24 hours are penalized."),
        ("According to the growth document, how are comments exceeding 15 words weighted compared with shorter replies?", growth, [1], "Comments exceeding 15 words are valued 2.5 times higher than shorter replies."),
        ("What PDF carousel length does the growth strategy recommend for architecture explanations?", growth, [2, 9, 11], "7 to 12 slides."),
        ("What duration does the growth strategy recommend for short vertical videos?", growth, [2, 8, 11], "45 to 90 seconds."),
        ("According to the growth strategy, how does receiving a reply to a DM affect visibility of the next post?", growth, [4, 9, 10], "The peer is 90% more likely to see the creator's next organic post."),
        ("According to the growth document, what visibility boost is associated with responding to comments within 60 minutes?", growth, [4, 9, 11], "A 35% visibility boost."),
        ("What are the five blocks of the About section in the LinkedIn Optimization Toolkit?", toolkit, [2, 4], "Hook, Proof, Method, Stack, and CTA."),
        ("What should go in each of the three Featured slots according to the LinkedIn Optimization Toolkit?", toolkit, [4, 5], "Slot 1 is a deployed system or case study with metrics; slot 2 is the best/highest-engagement post; slot 3 is an architecture diagram or cost analysis."),
        ("What connection acceptance rate should be checked at the day-14 audit in the toolkit?", toolkit, [0, 7], "A target of 40% or higher."),
        ("What core question must a headline answer according to the LinkedIn Optimization Toolkit?", toolkit, [0, 1], "What outcome do you deliver, and for whom?"),
        ("Should the profile location reflect the current city or target job market, according to the toolkit?", toolkit, [4], "Set the location to the target job market if it differs from the current city."),
        ("How many pages are included in the basic VW website setup?", website, [0], "Up to 5 pages."),
        ("How long is support and maintenance included in the VW Growth Package?", website, [0], "3 months of support and maintenance."),
        ("How many blogs and what search optimizations are included in the VW Growth Package?", website, [0], "3 blogs writing and publishing, plus SEO and AEO optimization."),
        ("Does the VW Lead Generation package include Google Business and Search Console setup?", website, [0], "Yes, Google Business and Search Console setup is included."),
        ("Which two contact phone numbers are listed in the VW website packages document?", website, [0], "7039803042 and 8668741902."),
    ]
    dataset = []
    for index, (question, filename, indices, reference) in enumerate(specs, 1):
        gold = [c for c in corpus if c["filename"] == filename and c["chunk_index"] in indices]
        assert len(gold) == len(indices)
        dataset.append({
            "id": f"q{index:02}", "question": question, "answerable": True,
            "reference_answer": reference,
            "gold_chunk_ids": [c["chunk_id"] for c in gold],
            "gold_document_ids": sorted({c["document_id"] for c in gold}),
            "document_ids": None,
        })
    negatives = [
        "What exact monthly price in rupees is listed for the VW Growth Package?",
        "How many calendar days does VW promise to deliver the basic website?",
        "What is Airbnb's cancellation refund policy according to the uploaded documents?",
        "What is the date of birth of the founder of VW according to these documents?",
    ]
    website_id = next(c["document_id"] for c in corpus if c["filename"] == website)
    toolkit_id = next(c["document_id"] for c in corpus if c["filename"] == toolkit)
    for question, selected in [(q, None) for q in negatives] + [
        ("Using only the selected website document, what are the five blocks of a LinkedIn About section?", [website_id]),
        ("Using only the selected toolkit document, how many pages does VW's basic website package include?", [toolkit_id]),
    ]:
        dataset.append({
            "id": f"q{len(dataset)+1:02}", "question": question, "answerable": False,
            "reference_answer": "The available documents do not provide the requested information; explicitly state insufficient evidence.",
            "gold_chunk_ids": [], "gold_document_ids": [], "document_ids": selected,
        })
    return dataset


def offline_checks(generator):
    # Exercise the actual pure cleaner without importing optional PDF libraries.
    tree = ast.parse((BACKEND / "rag_pipeline/preprocessing.py").read_text(encoding="utf-8"))
    processor = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DocumentProcessor")
    cleaner = next(n for n in processor.body if isinstance(n, ast.FunctionDef) and n.name == "clean_text")
    namespace = {"re": re}
    exec(compile(ast.Module(body=[cleaner], type_ignores=[]), "actual_cleaner", "exec"), namespace)
    original = "The total cost is low."
    cleaned = namespace["clean_text"](None, original)
    chunks = [{"chunk_id": str(i), "metadata": {"filename": f"doc-{i}"}} for i in range(1, 6)]
    cited = generator._extract_cited_sources("A supported fact [3].", chunks)
    actual_number = cited[0]["citation_number"]
    frontend = (BACKEND.parent / "frontend/src/app/page.tsx").read_text(encoding="utf-8")
    renumbers = "<b>[{index + 1}]</b>" in frontend
    return {
        "cleaner_preserves_valid_words": {"passed": cleaned == original, "input": original, "output": cleaned},
        "citation_number_preserved_in_ui": {"passed": not renumbers, "backend_citation_number": actual_number, "ui_number_from_current_array_position": 1 if renumbers else None, "method": "Actual parser execution plus frontend source inspection"},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-seconds", type=float, default=40)
    parser.add_argument("--sdk-max-retries", type=int, default=2)
    args = parser.parse_args()
    corpus = json.loads((OUTPUT / "corpus.json").read_text(encoding="utf-8"))
    previous = json.loads((BACKEND / "evaluation/ragas_test_results.json").read_text())
    user_id = previous["user_id"]
    dataset = make_dataset(corpus)
    (OUTPUT / "dataset.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    # Inventory already confirmed this collection exists. Protect against an
    # accidentally deleted collection before using the normal VectorStore.
    from qdrant_client import QdrantClient
    client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=30)
    client.get_collection(os.getenv("QDRANT_COLLECTION", "rag_documents"))
    store = VectorStore()
    embedder = EmbeddingGenerator()
    generator = LLMGenerator()
    generator.client = generator.client.with_options(timeout=45, max_retries=args.sdk_max_retries)
    logging.getLogger().setLevel(logging.WARNING)
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Pipeline functions used by the application; existing evaluation account; live index; no reingestion; HTTP authentication and browser UI not exercised",
        "label_method": "Agent-authored questions and reference answers from inspected indexed passages; no human-reviewed ground truth",
        "embedding_model": embedder.model_name, "llm_model": generator.model_name,
        "top_k": 5, "corpus_documents": len({c["document_id"] for c in corpus}),
        "corpus_chunks": len(corpus), "offline_checks": offline_checks(generator), "results": [],
        "generation_settings": {"temperature": generator.temperature, "max_tokens": generator.max_tokens,
                                "sdk_max_retries": args.sdk_max_retries, "sdk_timeout_seconds": 45},
    }
    report_path = OUTPUT / "results.json"
    existing = {}
    if args.resume and report_path.exists():
        prior = json.loads(report_path.read_text(encoding="utf-8"))
        history_path = OUTPUT / "initial_unpaced_results.json"
        if not history_path.exists():
            history_path.write_text(json.dumps(prior, indent=2), encoding="utf-8")
        existing = {row["id"]: row for row in prior["results"]}
        report["initial_unpaced_attempts"] = len(existing)
        report["initial_unpaced_generation_failures"] = sum(r["generation_failed"] for r in existing.values())
    report["harness_generation_spacing_seconds"] = args.pause_seconds
    next_generation = time.perf_counter() + args.pause_seconds
    for example in dataset:
        prior_row = existing.get(example["id"])
        if prior_row and not prior_row["generation_failed"]:
            report["results"].append(prior_row)
            print(json.dumps({"id": example["id"], "reused_successful_result": True}), flush=True)
            continue
        started = time.perf_counter()
        results = store.search_by_query(
            query=example["question"], embedder=embedder, top_k=5,
            filter_criteria={"user_id": user_id}, document_ids=example["document_ids"],
        )
        retrieval_ms = (time.perf_counter() - started) * 1000
        ids = [r["chunk_id"] for r in results]
        gold = set(example["gold_chunk_ids"])
        first_gold = next((i for i, chunk_id in enumerate(ids, 1) if chunk_id in gold), None)
        delay = max(0, next_generation - time.perf_counter())
        if delay:
            time.sleep(delay)
        generated_at = time.perf_counter()
        response = generator.generate_response(example["question"], results)
        next_generation = time.perf_counter() + args.pause_seconds
        text = response["response"]
        citation_numbers = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
        row = {
            **example, "retrieval_ms": retrieval_ms,
            "generation_ms": (time.perf_counter() - generated_at) * 1000,
            "hit_at_1": bool(first_gold == 1) if gold else None,
            "hit_at_5": bool(first_gold) if gold else None,
            "reciprocal_rank_at_5": 1 / first_gold if first_gold else 0 if gold else None,
            "scope_filter_passed": all(
                r["metadata"].get("user_id") == user_id and
                (not example["document_ids"] or r["metadata"].get("document_id") in example["document_ids"])
                for r in results
            ),
            "retrieved": results, "answer": text, "sources": response.get("sources", []),
            "model_used": response.get("model_used"), "token_usage": response.get("token_usage"),
            "generation_failed": bool(response.get("llm_failure") or response.get("error")),
            "citation_numbers": citation_numbers,
            "all_citation_ids_valid": all(1 <= n <= len(results) for n in citation_numbers),
            "retrieval_empty": not results,
            "recovered_from_initial_failure": bool(prior_row and prior_row["generation_failed"] and not response.get("llm_failure")),
        }
        report["results"].append(row)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"id": example["id"], "hit_at_5": row["hit_at_5"], "generation_failed": row["generation_failed"], "answer_chars": len(text)}), flush=True)
    answerable = [r for r in report["results"] if r["answerable"]]
    report["summary"] = {
        "queries": len(dataset), "answerable_queries": len(answerable),
        "unanswerable_queries": len(dataset) - len(answerable),
        "evidence_hit_at_1": mean(r["hit_at_1"] for r in answerable),
        "evidence_hit_at_5": mean(r["hit_at_5"] for r in answerable),
        "mrr_at_5": mean(r["reciprocal_rank_at_5"] for r in answerable),
        "generation_failures": sum(r["generation_failed"] for r in report["results"]),
        "invalid_citation_ids": sum(not r["all_citation_ids_valid"] for r in report["results"]),
        "scope_filter_failures": sum(not r["scope_filter_passed"] for r in report["results"]),
        "avg_retrieval_ms_including_embedding": mean(r["retrieval_ms"] for r in report["results"]),
        "avg_generation_ms": mean(r["generation_ms"] for r in report["results"]),
    }
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

"""Replay the 4 December baseline passages through the current Groq generator."""

import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep


BACKEND = Path(__file__).resolve().parents[1]
BASELINE = BACKEND.parent / "../../../2026-12-04_baseline/reviewed_results.json"
OUTPUT = Path(__file__).resolve().parent / "runs/2026-12-05_after_fixes/results.json"
TOP_K = 5
SPACING_SECONDS = 4
UNICODE_BRACKETS = re.compile(r"[\u3010\u3011\uff3b\uff3d]")
SOURCE_LABEL = re.compile(r"\bSource[^\S\r\n]+\d+\b", re.IGNORECASE)


def main() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8-sig"))
    cases = baseline["results"]
    if baseline["top_k"] != TOP_K or [case["id"] for case in cases] != [
        f"q{index:02d}" for index in range(1, 25)
    ]:
        raise ValueError("Expected reviewed questions q01 through q24 with top_k=5.")
    if any(not 1 <= len(case["retrieved"]) <= TOP_K for case in cases):
        raise ValueError("Each frozen result must contain one to five passages.")

    # Avoid printing provider errors or HTTP diagnostics that could expose credentials.
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(BACKEND))
    from dotenv import load_dotenv

    load_dotenv(BACKEND / ".env", override=True)
    from rag_pipeline.llm_generator import LLMGenerator, _CITATION_PATTERN

    generator = LLMGenerator()
    generator.fallback_client = None  # Keep every measured generation on Groq.
    results = []
    print(f"Replaying {len(cases)} questions on {generator.model_name}.", flush=True)
    for case in cases:
        sleep(SPACING_SECONDS)  # Also separate the first case from the startup probe.
        start = perf_counter()
        response = generator.generate_response(
            query=case["question"], retrieved_chunks=case["retrieved"]
        )
        generation_ms = (perf_counter() - start) * 1000
        answer = response["response"]
        citation_numbers = sorted({
            int(number)
            for match in _CITATION_PATTERN.finditer(answer)
            for number in match.group(1).split(", ")
        })
        failed = bool(response.get("llm_failure") or not answer.strip())
        results.append({
            "id": case["id"],
            "question": case["question"],
            "answer": answer,
            "sources": response["sources"],
            "citation_numbers": citation_numbers,
            "unicode_citation_brackets_remained": bool(UNICODE_BRACKETS.search(answer)),
            "source_label_remained": bool(SOURCE_LABEL.search(answer)),
            "generation_failed": failed,
            "generation_ms": generation_ms,
            "model_used": response["model_used"],
        })
        status = "failed" if failed else "generated"
        print(f"{case['id']} {status} in {generation_ms / 1000:.2f}s", flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps({
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "model": generator.model_name,
            "top_k": TOP_K,
            "spacing_seconds": SPACING_SECONDS,
            "retrieval_rerun": False,
            "results": results,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(results)} rows to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

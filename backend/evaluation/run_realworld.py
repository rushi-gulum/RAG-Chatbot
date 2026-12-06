"""Capture the live IRS RAG run, then render a supplied manual evidence review.

Run from the repository root with backend/.venv/Scripts/python.exe.
Use --review-stdin to attach the passage and citation review without live calls.
"""

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


EVALUATION = Path(__file__).resolve().parent
RUN_DIR = EVALUATION / "runs" / "2026-12-05_irs_realworld"
DOCS = Path("C:/Users/Abhishek/AppData/Local/Temp/claude/s/076737006090/scratchpad/realworld_docs")
BASE_URL = "http://localhost:8000"
PROJECT = "IRS real-world test"
CHAT = "Real-world test run"
DOCUMENTS = {key: f"{key}.pdf" for key in ("fw4", "p501", "p15t")}
GENERATION_PAUSE = 20
DEDUCTION_HEADING = "IF your filing status is... YOUR standard deduction is..."
JOINT_ROW = "Married filing jointly or Qualifying surviving spouse   31,500"
HEAD_ROW = "Head of household  23,625"


def now():
    return datetime.now(timezone.utc).isoformat()


def save_results(run, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    temporary = run_dir / "results.json.tmp"
    temporary.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(run_dir / "results.json")


def extract_evidence(key, page, *quotes):
    extracted = (DOCS / f"{DOCUMENTS[key]}.txt").read_text(encoding="utf-8-sig")
    pages = extracted.split(f"Page {page} of ", 1)
    if len(pages) != 2:
        raise ValueError(f"Page {page} marker missing from {DOCUMENTS[key]}.txt")
    page_text = pages[1].split(f"Page {page + 1} of ", 1)[0]
    for quote in quotes:
        if quote not in page_text:
            raise ValueError(f"Evidence quote missing from {DOCUMENTS[key]} page {page}")
    return {"filename": DOCUMENTS[key], "page": page, "quotes": list(quotes)}


def derived_references():
    return {
        "r08": {
            "reference": "$31,500 is the 2025 base standard deduction for married filing jointly when both spouses are under 65 and neither is blind.",
            "evidence": extract_evidence("p501", 24, DEDUCTION_HEADING, JOINT_ROW,
                                         "Don’t use this chart if you were born before January 2, 1961, or are blind"),
        },
        "r09": {
            "reference": "$23,625 is the 2025 base standard deduction for head of household.",
            "evidence": extract_evidence("p501", 24, DEDUCTION_HEADING, HEAD_ROW),
        },
        "r12": {
            "reference": "The STANDARD married-filing-jointly row for $44,100 to under $120,100 gives a $2,480.00 tentative amount plus 12% of the amount over $44,100.",
            "evidence": extract_evidence("p15t", 12, "STANDARD Withholding Rate Schedules",
                                         "Married Filing Jointly Married Filing Jointly",
                                         "$44,100 $120,100 $2,480.00 12% $44,100 $28,500 $66,500 $1,240.00 12% $28,500"),
        },
    }


def call(session, method, path, **kwargs):
    started = time.perf_counter()
    record = {"method": method, "path": path, "started_at": now()}
    try:
        response = session.request(method, BASE_URL + path, timeout=(10, 1200), **kwargs)
    except requests.RequestException as exc:
        record.update(http_status=None, transport_error=type(exc).__name__, body=None)
    else:
        try:
            body = response.json()
        except ValueError:
            body = response.text
        record.update(http_status=response.status_code, body=body)
    record["elapsed_seconds"] = round(time.perf_counter() - started, 6)
    return record


def ok(record):
    status = record["http_status"]
    return status is not None and 200 <= status < 300


def require_ok(record):
    if not ok(record):
        outcome = record["http_status"] or record.get("transport_error")
        raise RuntimeError(f"{record['method']} {record['path']} failed ({outcome}). See results.json.")
    return record["body"]


def upload_documents(session, run, run_dir):
    params = {"project_id": run["project_id"]}
    initial = call(session, "GET", "/documents/list", params=params)
    run["api"]["documents_before"] = initial
    save_results(run, run_dir)
    listed = {item["filename"]: item for item in require_ok(initial)["documents"]}
    for filename in DOCUMENTS.values():
        info = {"filename": filename, "status": "skipped_existing", "elapsed_seconds": None,
                "chunks_processed": None, "chunks_embedded": None, "chunks_stored": None}
        if filename in listed:
            info["listed_document"] = listed[filename]
        else:
            print(f"Uploading {filename}", flush=True)
            with (DOCS / filename).open("rb") as file:
                upload = call(session, "POST", "/documents/upload-pdf", params=params,
                              files={"file": (filename, file, "application/pdf")})
            body = upload["body"] if ok(upload) else {}
            info.update(api=upload, elapsed_seconds=upload["elapsed_seconds"],
                        status=body.get("status", "failed"),
                        **{key: body.get(key) for key in ("chunks_processed", "chunks_embedded", "chunks_stored")})
        run["uploads"].append(info)
        save_results(run, run_dir)
        print(f"{filename}: {info['status']}, {info['chunks_stored']} chunks stored", flush=True)
    final = call(session, "GET", "/documents/list", params=params)
    run["api"]["documents_after"] = final
    save_results(run, run_dir)
    final_docs = require_ok(final)["documents"]
    file_ids = {}
    for key, filename in DOCUMENTS.items():
        matches = [item["file_id"] for item in final_docs if item["filename"] == filename]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one listed {filename}; found {len(matches)}. See results.json.")
        file_ids[key] = matches[0]
    run["document_ids"] = file_ids
    run["additional_project_documents"] = [item for item in final_docs if item["filename"] not in DOCUMENTS.values()]


def normalize_passages(records):
    passages = []
    for rank, item in enumerate(records, 1):
        metadata = item["metadata"]
        passages.append({"rank": rank, "filename": metadata.get("filename"),
                         "page": metadata.get("page", metadata.get("page_number")),
                         "document_id": metadata.get("document_id"), "chunk_id": item["chunk_id"],
                         "text": item["text"], "score": item["similarity_score"]})
    return passages


def verify_chat(run):
    expected = []
    for entry in run["scenarios"]:
        if entry["answer"] is None or len(entry["message_api"]) != 2 or not all(map(ok, entry["message_api"])):
            return False
        expected.extend([("user", entry["question"], []), ("assistant", entry["answer"], entry["sources"])])
    history = require_ok(run["api"]["chat_history"])
    # The chat API serializes an empty source list as null.
    saved = [(message["type"], message["content"], message.get("sources") or []) for message in history["messages"]]
    return (history["session_id"] == run["chat_session_id"]
            and history["title"] == run.get("chat_title", CHAT) and saved == expected)


def run_scenarios(session, run, run_dir):
    last_generation_end = None
    history_path = f"/chat/sessions/{run['chat_session_id']}"
    for entry in run["scenarios"]:
        query = {"query": entry["question"], "top_k": 5, "project_id": run["project_id"],
                 "document_ids": None if entry["scope"] == ["all"] else [run["document_ids"][key] for key in entry["scope"]]}
        entry["request"] = query
        print(f"{entry['id']}: retrieving passages", flush=True)
        search = call(session, "POST", "/rag/search", json=query)
        entry["retrieval_api"] = search
        entry["passages"] = normalize_passages(search["body"]) if ok(search) else []
        save_results(run, run_dir)
        if last_generation_end is not None:
            time.sleep(max(0, GENERATION_PAUSE - (time.monotonic() - last_generation_end)))
        generation = call(session, "POST", "/rag/search-llm", json=query)
        last_generation_end = time.monotonic()
        entry["generation_api"] = generation
        body = generation["body"] if ok(generation) else {}
        entry["answer"] = body.get("response")
        entry["sources"] = body.get("sources", [])
        save_results(run, run_dir)

        messages = [{"message_type": "user", "content": entry["question"]}]
        if entry["answer"] is not None:
            messages.append({"message_type": "assistant", "content": entry["answer"], "sources": entry["sources"]})
        entry["message_api"] = []
        for message in messages:
            entry["message_api"].append(call(session, "POST", f"{history_path}/messages", json=message))
            save_results(run, run_dir)
        print(f"{entry['id']}: HTTP {generation['http_status']}, retrieval {search['elapsed_seconds']:.2f}s, generation {generation['elapsed_seconds']:.2f}s", flush=True)

    history = call(session, "GET", history_path)
    run["api"]["chat_history"] = history
    run["chat_verified"] = verify_chat(run)
    run["completed_at"] = now()
    save_results(run, run_dir)


def capture(project_name, chat_title, run_dir):
    if (run_dir / "results.json").exists():
        raise RuntimeError("This dated run already has results. Use --review-stdin to attach scores.")
    for filename in DOCUMENTS.values():
        if not (DOCS / filename).is_file():
            raise FileNotFoundError(filename)
    dataset = json.loads((EVALUATION / "realworld_scenarios.json").read_text(encoding="utf-8-sig"))
    run = {"started_at": now(), "base_url": BASE_URL, "generation_pause_seconds": GENERATION_PAUSE,
           "dataset": {key: value for key, value in dataset.items() if key != "scenarios"},
           "derived_references": derived_references(), "scenarios": dataset["scenarios"], "api": {}, "uploads": [],
           "chat_title": chat_title}
    with requests.Session() as session:
        session.trust_env = False
        listing = call(session, "GET", "/projects")
        run["api"]["projects"] = listing
        save_results(run, run_dir)
        matching = [item for item in require_ok(listing) if item["name"] == project_name]
        if len(matching) > 1:
            raise RuntimeError(f"Multiple exact matches for {project_name}. See results.json.")
        if matching:
            project = matching[0]
        else:
            created = call(session, "POST", "/projects", json={"name": project_name})
            run["api"]["project_create"] = created
            save_results(run, run_dir)
            project = require_ok(created)
        run.update(project_id=project["project_id"], project_reused=bool(matching))
        upload_documents(session, run, run_dir)
        chat = call(session, "POST", "/chat/sessions", json={"title": chat_title, "project_id": run["project_id"]})
        run["api"]["chat_create"] = chat
        save_results(run, run_dir)
        run["chat_session_id"] = require_ok(chat)["session_id"]
        save_results(run, run_dir)
        run_scenarios(session, run, run_dir)
    print(f"Project {run['project_id']}, chat {run['chat_session_id']}, chat verified: {run['chat_verified']}", flush=True)


RATE_LIMITED = re.compile(r"The language model is rate limited on every API key\. Try again in about (\d+) minute")


def retry_failed(run_dir):
    """Ask again only the questions that got no answer, keeping each failed attempt on record.

    The chat history is left as it was: the retried answers are not added to it.
    """
    run = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    failed = [entry for entry in run["scenarios"] if not entry.get("answer") or RATE_LIMITED.match(entry["answer"])]
    if not failed:
        print("Every scenario has an answer; nothing to retry.", flush=True)
        return
    last_generation_end = None
    with requests.Session() as session:
        session.trust_env = False
        for entry in failed:
            entry.setdefault("earlier_attempts", []).append(
                {key: entry.get(key) for key in ("retrieval_api", "generation_api", "answer", "sources", "passages")}
            )
            query = entry["request"]
            print(f"{entry['id']}: retrying", flush=True)
            search = call(session, "POST", "/rag/search", json=query)
            entry["retrieval_api"] = search
            entry["passages"] = normalize_passages(search["body"]) if ok(search) else []
            if last_generation_end is not None:
                time.sleep(max(0, GENERATION_PAUSE - (time.monotonic() - last_generation_end)))
            for _ in range(8):
                generation = call(session, "POST", "/rag/search-llm", json=query)
                last_generation_end = time.monotonic()
                body = generation["body"] if ok(generation) else {}
                limited = RATE_LIMITED.match(body.get("response") or "")
                if not limited:
                    break
                # Every key is out of tokens: wait as long as the app says, then ask again.
                minutes = min(20, int(limited.group(1)) + 1)
                print(f"{entry['id']}: rate limited, waiting {minutes} min", flush=True)
                time.sleep(minutes * 60)
            entry["generation_api"] = generation
            entry["answer"] = None if limited else body.get("response")
            entry["sources"] = [] if limited else body.get("sources", [])
            save_results(run, run_dir)
            print(f"{entry['id']}: HTTP {generation['http_status']}, generation {generation['elapsed_seconds']:.2f}s", flush=True)
    run.setdefault("retries", []).append({"at": now(), "ids": [entry["id"] for entry in failed]})
    save_results(run, run_dir)


def checked_quote(passage, quote):
    if " ".join(quote.split()) not in " ".join(passage["text"].split()):
        raise ValueError(f"Evidence quote missing from the passage at rank {passage['rank']}: {quote}")
    return {"rank": passage["rank"], "filename": passage["filename"], "page": passage["page"],
            "chunk_id": passage["chunk_id"], "quote": quote}


def review_citations(entry, opinions):
    markers = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", entry["answer"] or "")
    numbers = [int(value) for marker in markers for value in marker.split(",")]
    if numbers != [item[0] for item in opinions]:
        raise ValueError(f"{entry['id']} expected one review for each citation occurrence in order: {numbers}")
    records = {source.get("citation_number", i): source for i, source in enumerate(entry["sources"], 1)}
    passages = {passage["chunk_id"]: passage for passage in entry["passages"]}
    reviews = []
    for number, sentence, supported, reason, quotes in opinions:
        source = records.get(number)
        passage = passages.get(source["chunk_id"]) if source else None
        if isinstance(quotes, str):
            quotes = [quotes]
        evidence = [checked_quote(passage, quote) for quote in quotes] if passage and quotes else []
        if supported and not evidence:
            raise ValueError(f"{entry['id']} citation [{number}] needs its returned chunk and a supporting quote")
        reviews.append({"number": number, "claim": sentence, "source_returned": source is not None,
                        "source": source, "supports_claim": supported, "reason": reason, "evidence": evidence})
    return reviews


def score_scenario(entry, review, run):
    retrieval, reason, matches = review["retrieval"]
    if (entry["expect"] == "abstain") != (retrieval == "n/a") or (retrieval == "hit" and not matches):
        raise ValueError(f"{entry['id']} has an inconsistent retrieval score")
    by_rank = {passage["rank"]: passage for passage in entry["passages"]}
    evidence = [checked_quote(by_rank[rank], quote) for rank, quote in matches]
    correct, correctness_reason = review["correct"]
    citations = review_citations(entry, review["citations"])
    if citations:
        citation_status = "valid" if all(item["supports_claim"] for item in citations) else "invalid"
    else:
        citation_status = "n/a" if entry["expect"] == "abstain" and correct else "missing"
    scope = None
    if entry["id"] == "r16":
        selected_names = [DOCUMENTS[key] for key in entry["scope"]]
        selected_ids = entry["request"]["document_ids"]
        retrieval_exceptions = [item["rank"] for item in entry["passages"]
                                if item["filename"] not in selected_names or
                                (item["document_id"] and item["document_id"] not in selected_ids)]
        source_exceptions = [item for item in entry["sources"] if item.get("filename") not in selected_names]
        status = "pass" if ok(entry["retrieval_api"]) and ok(entry["generation_api"]) and not (retrieval_exceptions or source_exceptions) else "fail"
        scope = {"status": status, "selected_filenames": selected_names, "selected_file_ids": selected_ids,
                 "retrieval_filenames": sorted({item["filename"] for item in entry["passages"] if item["filename"]}),
                 "source_filenames": sorted({item["filename"] for item in entry["sources"] if item.get("filename")}),
                 "out_of_scope_retrieval_ranks": retrieval_exceptions, "out_of_scope_sources": source_exceptions}
    if entry["id"] in run["derived_references"]:
        entry["derived_reference"] = run["derived_references"][entry["id"]]
    return {"retrieval": {"status": retrieval, "reason": reason, "evidence": evidence},
            "correct": {"status": "pass" if correct else "fail", "reason": correctness_reason},
            "unsupported_claims": review["unsupported"],
            "citations": {"status": citation_status, "source_records_returned": len(entry["sources"]), "checks": citations},
            "scope": scope, "report_line": review["line"]}


def summary_rows(run):
    answer = [item for item in run["scenarios"] if item["expect"] == "answer"]
    abstain = [item for item in run["scenarios"] if item["expect"] == "abstain"]
    scores = [item["score"] for item in run["scenarios"]]
    checks = [item for score in scores for item in score["citations"]["checks"]]
    applicable = [score for score in scores if score["citations"]["status"] != "n/a"]
    scope = next(score["scope"] for score in scores if score["scope"])
    retrieval = sum(item["score"]["retrieval"]["status"] == "hit" for item in answer)
    answers_correct = sum(item["score"]["correct"]["status"] == "pass" for item in answer)
    abstentions_correct = sum(item["score"]["correct"]["status"] == "pass" for item in abstain)
    markers_valid = sum(item["supports_claim"] for item in checks)
    citations_valid = sum(score["citations"]["status"] == "valid" for score in applicable)
    source_responses = sum(bool(score["citations"]["source_records_returned"]) for score in scores)
    average_search = statistics.mean(item["retrieval_api"]["elapsed_seconds"] for item in run["scenarios"])
    average_generation = statistics.mean(item["generation_api"]["elapsed_seconds"] for item in run["scenarios"])
    scope_result = f"{scope['status'].capitalize()}. {', '.join(scope['selected_filenames'])} only."
    if not scope["source_filenames"]:
        scope_result += " No generation sources returned."
    return [
        ["Top-5 retrieval hits", f"{retrieval}/{len(answer)}"],
        ["Correct answers", f"{answers_correct}/{len(answer)}"],
        ["Correct abstentions", f"{abstentions_correct}/{len(abstain)}"],
        ["Responses with source records", f"{source_responses}/{len(scores)}"],
        ["Citation validity", f"{markers_valid}/{len(checks)} citation occurrences supported. {citations_valid}/{len(applicable)} applicable responses fully valid."],
        ["Selected-document scope (r16)", scope_result],
        ["Average retrieval time", f"{average_search:.3f} s"],
        ["Average generation time", f"{average_generation:.3f} s"],
    ]


def attach_review(review, run_dir):
    run = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    if not run.get("completed_at") or set(review["scenarios"]) != {item["id"] for item in run["scenarios"]}:
        raise ValueError("The completed run needs one manual review per scenario.")
    for entry in run["scenarios"]:
        entry["score"] = score_scenario(entry, review["scenarios"][entry["id"]], run)
    run["chat_verified"] = verify_chat(run)
    run["failure_patterns"] = review["failure_patterns"]
    run["reference_flags"] = []
    for flag in review["reference_flags"]:
        evidence = extract_evidence(flag["document"], flag["page"], *flag["quotes"])
        run["reference_flags"].append({"ids": flag["ids"], "note": flag["note"], "evidence": evidence})
    run["summary"] = summary_rows(run)
    lines = ["# IRS real-world RAG test", "", "| Metric | Result |", "| --- | --- |"]
    lines.extend(f"| {metric} | {value} |" for metric, value in run["summary"])
    lines.extend(["", "## Scenarios", ""])
    lines.extend(f"- **{item['id']}** {item['score']['report_line']}" for item in run["scenarios"])
    lines.extend(["", "## Main failure patterns", ""])
    lines.extend(f"- {pattern}" for pattern in run["failure_patterns"])
    lines.extend(["", "## Reference evidence", ""])
    for scenario_id, derived in run["derived_references"].items():
        evidence = derived["evidence"]
        quoted = " ".join(f'“{quote}”' for quote in evidence["quotes"])
        lines.append(f"- **{scenario_id}** {derived['reference']} {evidence['filename']}, page {evidence['page']}. {quoted}")
    for flag in run["reference_flags"]:
        evidence = flag["evidence"]
        quoted = " ".join(f'“{" ".join(quote.split())}”' for quote in evidence["quotes"])
        lines.append(f"- **{', '.join(flag['ids'])}** {flag['note']} {evidence['filename']}, page {evidence['page']}. {quoted}")
    lines.extend(["", "## Run details", ""])
    for info in run["uploads"]:
        if info["elapsed_seconds"] is None:
            lines.append(f"- {info['filename']} was already listed in the project.")
        else:
            lines.append(f"- {info['filename']} upload status was {info['status']} in {info['elapsed_seconds']:.3f} s. The API stored {info['chunks_stored']} chunks.")
    slowest = max(run["scenarios"], key=lambda item: item["generation_api"]["elapsed_seconds"])
    lines.extend(["", f"Project ID `{run['project_id']}`. Chat session ID `{run['chat_session_id']}`.",
                  "The chat history matched all 32 messages and their source records." if run["chat_verified"] else "The saved chat did not match the expected message history.",
                  "Generation time is end-to-end `/rag/search-llm` time, including its own retrieval. The 20-second pauses are excluded.",
                  f"The slowest generation was {slowest['id']} at {slowest['generation_api']['elapsed_seconds']:.3f} s.",
                  "A retrieval hit requires all reference facts or the inputs needed to derive them. Answer scores require the full reference even where the question is narrower. An abstention passes if it declines to supply the requested fact. Citation checks cover each numbered occurrence against the returned source. Uncited correct abstentions are excluded from the response-level citation rate."])
    save_results(run, run_dir)
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=PROJECT, help="Name of the project used for the run.")
    parser.add_argument("--chat", default=CHAT, help="Title of the chat created for the run.")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR, help="Directory for results.json and report.md.")
    parser.add_argument("--review-stdin", action="store_true", help="Attach the manual review and generate report.md.")
    parser.add_argument("--retry-failed", action="store_true", help="Ask again the questions in --run-dir that got no answer.")
    args = parser.parse_args()
    if args.retry_failed:
        retry_failed(args.run_dir)
    elif args.review_stdin:
        attach_review(json.load(sys.stdin), args.run_dir)
    else:
        capture(args.project, args.chat, args.run_dir)


if __name__ == "__main__":
    main()

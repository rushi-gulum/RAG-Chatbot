"""Score the IRS real-world runs with the RAGAS library.

Reads the answers and retrieved passages saved by run_realworld.py (no new retrieval or
generation), and scores every answerable scenario with RAGAS 0.4 metrics:
faithfulness, answer relevancy, context precision, context recall and factual correctness.
Abstention scenarios (expect "abstain") have no reference answer and are left out; their
pass/fail is in each run's report.md.

Judge: Groq openai/gpt-oss-20b with low reasoning effort, through Groq's OpenAI-compatible
endpoint. It is not the model that wrote the answers (gpt-oss-120b). Instructor's markdown
JSON mode is used because Groq's own JSON validation rejected this model's output. Answer
relevancy embeds with the Cloudflare model the app uses. Keys are read from backend/.env.

Groq's free tier allows 200,000 tokens a day per model and one answer costs about 20,000, so
a full run takes more than a day's budget. Scenarios are scored in pairs (each run's answer
to the same question in turn), the run stops when the daily limit is reached, and running it
again later continues where it stopped. The report averages only scenarios scored in every
run, so the comparison stays like for like.

RAGAS pulls in many packages, so run it from its own virtual environment, not the
backend's:
    python -m venv ragas_venv
    ragas_venv/Scripts/python -m pip install ragas==0.4.4 openai python-dotenv
    ragas_venv/Scripts/python backend/evaluation/run_ragas_realworld.py
"""

import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

import instructor
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness,
    Faithfulness,
)

EVALUATION = Path(__file__).resolve().parent
RUNS = EVALUATION / "runs"
DEFAULT_RUNS = {
    "first run": RUNS / "2026-12-05_irs_realworld",
    "v4": RUNS / "2026-12-05_irs_realworld_after_v4",
    "v5": RUNS / "2026-12-05_irs_realworld_after_v5",
}
OUT_DIR = RUNS / "2026-12-05_ragas"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "factual_correctness"]
JUDGE_MODEL = os.getenv("RAGAS_JUDGE_MODEL", "openai/gpt-oss-20b")
JUDGE_REASONING = os.getenv("RAGAS_JUDGE_REASONING", "low")
EMBED_MODEL = "@cf/baai/bge-small-en-v1.5"
USAGE = {"tokens": 0}


class DailyLimitReached(Exception):
    pass


def samples_from(run_dir: Path):
    data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    derived = data.get("derived_references") or {}
    for entry in data["scenarios"]:
        if entry["expect"] != "answer":
            continue
        reference = entry.get("reference") or (derived.get(entry["id"]) or {}).get("reference")
        yield {
            "id": entry["id"],
            "kind": entry["kind"],
            "question": entry["question"],
            "answer": entry.get("answer") or "",
            "contexts": [p["text"] for p in entry.get("passages") or []],
            "reference": reference,
        }


def _judge_client() -> AsyncOpenAI:
    client = AsyncOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
        max_retries=4,  # per-minute limits clear quickly; the daily limit is handled below
        timeout=120,
    )
    create = client.chat.completions.create

    async def create_with_options(*args, **kwargs):
        kwargs.setdefault("extra_body", {})["reasoning_effort"] = JUDGE_REASONING
        try:
            response = await create(*args, **kwargs)
        except Exception as exc:
            if "tokens per day" in str(exc):
                raise DailyLimitReached(str(exc)[:300]) from exc
            raise
        if getattr(response, "usage", None):
            USAGE["tokens"] += response.usage.total_tokens
        return response

    client.chat.completions.create = create_with_options
    return client


def build_metrics():
    load_dotenv(EVALUATION.parent / ".env")
    embed_client = AsyncOpenAI(
        base_url=f"https://api.cloudflare.com/client/v4/accounts/{os.environ['CLOUDFLARE_ACCOUNT_ID']}/ai/v1",
        api_key=os.environ["CLOUDFLARE_API_TOKEN"],
        max_retries=5,
    )
    llm = llm_factory(JUDGE_MODEL, client=_judge_client(), mode=instructor.Mode.MD_JSON)
    embeddings = OpenAIEmbeddings(client=embed_client, model=EMBED_MODEL)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        # Recall: does the answer contain the reference facts. The references are one line, so
        # F1 would mark down correct extra detail; unsupported detail is caught by faithfulness.
        "factual_correctness": FactualCorrectness(llm=llm, mode="recall"),
    }


async def score_sample(metrics, sample):
    q, a, ctx, ref = sample["question"], sample["answer"], sample["contexts"], sample["reference"]
    calls = {
        "faithfulness": lambda m: m.ascore(user_input=q, response=a, retrieved_contexts=ctx),
        "answer_relevancy": lambda m: m.ascore(user_input=q, response=a),
        "context_precision": lambda m: m.ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
        "context_recall": lambda m: m.ascore(user_input=q, retrieved_contexts=ctx, reference=ref),
        "factual_correctness": lambda m: m.ascore(response=a, reference=ref),
    }
    scores, errors = {}, {}
    for name in METRICS:
        if not a.strip() and name in ("faithfulness", "answer_relevancy", "factual_correctness"):
            scores[name] = 0.0  # empty answer: nothing faithful, relevant or correct
            continue
        try:
            result = await calls[name](metrics[name])
            scores[name] = None if result.value is None else round(float(result.value), 4)
        except Exception as exc:
            if isinstance(exc, DailyLimitReached) or isinstance(exc.__cause__, DailyLimitReached) \
                    or "tokens per day" in str(exc):
                raise DailyLimitReached(str(exc)[:300]) from exc
            scores[name] = None  # one failed judgement should not stop the run
            errors[name] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return scores, errors


def _rows(state, label):
    return {r["id"]: r for r in state["runs"].get(label, {}).get("samples", [])}


def write_report(state, labels):
    by_label = {label: _rows(state, label) for label in labels}
    paired = sorted(set.intersection(*(set(rows) for rows in by_label.values()))) if by_label else []
    total = len({sid for rows in by_label.values() for sid in rows} | set(paired))

    def avg(label, metric):
        values = [by_label[label][sid]["scores"].get(metric) for sid in paired]
        values = [v for v in values if v is not None]
        return f"{mean(values):.3f} (n={len(values)})" if values else "n/a"

    lines = [
        "# RAGAS scores, IRS real-world test",
        "",
        f"Updated {datetime.now():%Y-%m-%d %H:%M}. RAGAS {state['ragas_version']}. Judge: Groq "
        f"`{state['judge_model']}`, reasoning effort {state['judge_reasoning']} (the answers were written "
        f"by `openai/gpt-oss-120b`). Embeddings: Cloudflare `{EMBED_MODEL}`. Judge tokens used so far: "
        f"{state.get('judge_tokens', 0):,}.",
        "",
        f"Scenarios scored in every run: {len(paired)} of 13 answerable ({', '.join(paired) or 'none'}). "
        "The averages below use only these, so the runs are compared on the same questions. The 3 "
        "abstention scenarios (r14, r15, r16) have no reference answer and are not scored here.",
        "",
        "| Metric | " + " | ".join(labels) + " |",
        "|---|" + "---|" * len(labels),
    ]
    for metric in METRICS:
        lines.append(f"| {metric} | " + " | ".join(avg(label, metric) for label in labels) + " |")
    lines += [
        "",
        "Faithfulness: share of the answer's claims supported by the retrieved passages (arithmetic the "
        "answer works out itself counts as unsupported). Answer relevancy: how closely questions generated "
        "from the answer match the question asked. Context precision: whether passages useful for the "
        "reference answer are ranked first. Context recall: share of the reference answer's claims found in "
        "the passages. Factual correctness (recall mode): share of the reference answer's claims the "
        "answer states.",
        "",
        "## Per scenario",
        "",
        "Scores are faithfulness / relevancy / precision / recall / factual correctness; - means the "
        "judgement failed.",
        "",
        "| Scenario | Kind | " + " | ".join(labels) + " |",
        "|---|---|" + "---|" * len(labels),
    ]
    ids = sorted({sid for rows in by_label.values() for sid in rows})
    for sid in ids:
        kind, cells = "", []
        for label in labels:
            row = by_label[label].get(sid)
            if not row:
                cells.append("not scored yet")
                continue
            kind = row["kind"]
            cells.append(" / ".join("-" if row["scores"].get(m) is None else f"{row['scores'][m]:.2f}" for m in METRICS))
        lines.append(f"| {sid} | {kind} | " + " | ".join(cells) + " |")
    failed = [
        f"- {label} {sid} {metric}: {msg}"
        for label in labels for sid, row in by_label[label].items()
        for metric, msg in row.get("errors", {}).items()
    ]
    if failed:
        lines += ["", "## Judgements that failed (left out of the averages)", "", *failed]
    if state.get("stopped"):
        lines += ["", f"Stopped early: {state['stopped']}. Run the script again after the daily limit "
                  "resets to score the rest."]
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retry-failed", action="store_true", help="Score again samples with a failed metric.")
    args = parser.parse_args()

    import ragas

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state_path = OUT_DIR / "scores.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"runs": {}}
    judge = {"judge_model": JUDGE_MODEL, "judge_reasoning": JUDGE_REASONING}
    if state.get("runs") and any(state.get(k) != v for k, v in judge.items()):
        raise SystemExit(f"{state_path} holds scores from another judge; move it away to start over.")
    state.update(judge, ragas_version=ragas.__version__)
    state.pop("stopped", None)
    labels = [label for label, run_dir in DEFAULT_RUNS.items() if (run_dir / "results.json").exists()]
    samples = {label: {s["id"]: s for s in samples_from(DEFAULT_RUNS[label])} for label in labels}
    for label in labels:
        state["runs"].setdefault(label, {"run_dir": str(DEFAULT_RUNS[label].relative_to(EVALUATION)), "samples": []})

    metrics = build_metrics()
    ids = sorted({sid for per_run in samples.values() for sid in per_run})
    try:
        for sid in ids:  # pairs: each run's answer to the same question in turn
            for label in labels:
                sample = samples[label].get(sid)
                previous = _rows(state, label).get(sid)
                if not sample or (previous and not (args.retry_failed and previous.get("errors"))):
                    continue
                started, tokens_before = time.monotonic(), USAGE["tokens"]
                scores, errors = await score_sample(metrics, sample)
                row = {"id": sid, "kind": sample["kind"], "scores": scores, "errors": errors,
                       "seconds": round(time.monotonic() - started, 1), "judge_tokens": USAGE["tokens"] - tokens_before}
                run_rows = [r for r in state["runs"][label]["samples"] if r["id"] != sid] + [row]
                state["runs"][label]["samples"] = sorted(run_rows, key=lambda r: r["id"])
                state["judge_tokens"] = state.get("judge_tokens", 0) + row["judge_tokens"]
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                print(label, sid, scores, "errors: " + ", ".join(errors) if errors else "",
                      f"{row['seconds']}s {row['judge_tokens']} tokens", flush=True)
    except DailyLimitReached as exc:
        state["stopped"] = f"Groq daily token limit for {JUDGE_MODEL} reached ({datetime.now():%H:%M})"
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print("Daily token limit reached; run again later to continue.", str(exc)[:200])
    write_report(state, labels)
    print("wrote", OUT_DIR / "report.md")


if __name__ == "__main__":
    asyncio.run(main())

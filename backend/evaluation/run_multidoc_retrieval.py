"""Evaluate passage retrieval over the four PDFs in multidoc_scenarios.json."""

import argparse
import json
import os
from pathlib import Path

import requests

from run_realworld import EVALUATION, call, normalize_passages, ok


def request(session, method, path, **kwargs):
    record = call(session, method, path, **kwargs)
    if not ok(record):
        outcome = record["http_status"] or record.get("transport_error")
        raise RuntimeError(f"{method} {path} failed ({outcome}).")
    return record["body"]


def prepare_project(session, project_name, reuse_project, pdf_paths):
    if reuse_project:
        projects = request(session, "GET", "/projects")
        matches = [project for project in projects if project["name"] == project_name]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one project named {project_name!r}, found {len(matches)}.")
        return matches[0]["project_id"]

    project = request(session, "POST", "/projects", json={"name": project_name})
    project_id = project["project_id"]
    for path in pdf_paths:
        print(f"Uploading {path.name}", flush=True)
        with path.open("rb") as file:
            # The upload endpoint returns after processing and storage finish.
            uploaded = request(
                session, "POST", "/documents/upload-pdf",
                params={"project_id": project_id},
                files={"file": (path.name, file, "application/pdf")},
            )
        if uploaded.get("status") not in {"success", "already_processed"}:
            raise RuntimeError(f"Processing did not complete for {path.name}.")
    return project_id


def first_match(scenario, passages):
    figure = scenario["kind"] == "figure"

    def normalize(text):
        text = " ".join(text.split())
        return text.casefold() if figure else text

    gold = [normalize(value) for value in scenario["gold_figure" if figure else "gold"]]
    if not gold or not all(gold):
        raise ValueError(f"{scenario['id']} has an empty gold answer.")
    for passage in passages:
        text = normalize(passage["text"])
        if all(value in text for value in gold):
            return passage["rank"]
    return None


def metrics(results):
    ranks = [result["rank"] for result in results if result["rank"] is not None]
    return {
        "total": len(results),
        "found_in_top_k": len(ranks),
        "ranked_first": ranks.count(1),
        "mrr": sum(1 / rank for rank in ranks) / len(results),
    }


def summarize(results):
    summary = {"overall": metrics(results)}
    for field in ("kind", "doc"):
        groups = {}
        for result in results:
            groups.setdefault(result[field], []).append(result)
        summary[f"by_{field}"] = {name: metrics(group) for name, group in groups.items()}
    return summary


def evaluate(docs_dir, out_dir, project_name, top_k, reuse_project):
    with (EVALUATION / "multidoc_scenarios.json").open(encoding="utf-8") as file:
        dataset = json.load(file)
    pdf_paths = [docs_dir / filename for filename in dataset["documents"].values()]
    if not reuse_project:
        for path in pdf_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Missing PDF: {path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with requests.Session() as session:
        session.trust_env = False
        token = os.getenv("VW_BRAIN_EVAL_TOKEN")
        if token:
            session.headers["Authorization"] = f"Bearer {token}"
        project_id = prepare_project(session, project_name, reuse_project, pdf_paths)
        for scenario in dataset["scenarios"]:
            search = request(session, "POST", "/rag/search", json={
                "query": scenario["question"], "top_k": top_k, "project_id": project_id,
            })
            passages = normalize_passages(search)
            rank = first_match(scenario, passages[:top_k])
            for passage in passages:
                passage["text"] = passage["text"][:300]
            results.append({**scenario, "rank": rank, "passages": passages})
            print(f"{scenario['id']} {scenario['kind']} {rank if rank is not None else 'miss'}", flush=True)

    summary = summarize(results)
    report = {
        "project_name": project_name, "project_id": project_id, "project_reused": reuse_project,
        "top_k": top_k, "documents": dataset["documents"], "scenarios": results, "summary": summary,
    }
    (out_dir / "retrieval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def print_metrics(label, row):
        print(f"{label:<20} {row['found_in_top_k']:>2}/{row['total']:<5} "
              f"{row['ranked_first']:>2}/{row['total']:<5} {row['mrr']:.4f}")

    print(f"\n{'Group':<20} {'Top-' + str(top_k):<8} {'First':<8} MRR")
    print_metrics("Overall", summary["overall"])
    for field in ("kind", "doc"):
        for name, row in summary[f"by_{field}"].items():
            print_metrics(f"{field} {name}", row)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set VW_BRAIN_EVAL_TOKEN to a bearer token if the local API requires authentication.",
    )
    parser.add_argument("docs_dir", type=Path, help="Directory containing the four PDFs.")
    parser.add_argument("out_dir", type=Path, help="Directory for retrieval.json.")
    parser.add_argument("project_name", help="Name of the local API project.")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=5, help="Passages to request (default: 5).")
    parser.add_argument("--reuse-project", action="store_true", help="Find the named project and skip uploads.")
    args = parser.parse_args()
    try:
        evaluate(args.docs_dir, args.out_dir, " ".join(args.project_name.split()), args.top_k, args.reuse_project)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

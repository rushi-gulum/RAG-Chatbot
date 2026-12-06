"""Read the existing evaluation user's vectors without changing the index."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models


def main():
    backend = Path(__file__).resolve().parents[1]
    load_dotenv(backend / ".env")
    previous = json.loads((backend / "evaluation/ragas_test_results.json").read_text())
    scope = models.Filter(must=[models.FieldCondition(
        key="user_id", match=models.MatchValue(value=previous["user_id"])
    )])
    client = QdrantClient(
        url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=30
    )
    collection = os.getenv("QDRANT_COLLECTION", "rag_documents")
    points = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection, scroll_filter=scope, offset=offset, limit=100,
            with_payload=True, with_vectors=False,
        )
        points.extend({"chunk_id": str(point.id), **point.payload} for point in batch)
        if offset is None:
            break
    output = backend / "evaluation/runs/2026-12-04_baseline"
    output.mkdir(parents=True, exist_ok=True)
    (output / "corpus.json").write_text(json.dumps(points, indent=2), encoding="utf-8")
    print(json.dumps({"chunks": len(points), "snapshot": str(output / "corpus.json")}))


if __name__ == "__main__":
    main()

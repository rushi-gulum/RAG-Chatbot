"""Re-index library documents into the current Qdrant collection.

Use after changing EMBEDDING_MODEL (and QDRANT_COLLECTION). Each document is rebuilt from
its saved original file with the current chunker and embedding model and written to the
collection in QDRANT_COLLECTION under its existing document ID, so projects, chats and the
library keep pointing at it. The previous collection is only read from, never changed.

Run it from the folder the server is started in: a SQLite DATABASE_URL such as the default
sqlite:///./ragchatbot.db is relative to that folder.
    python backend/scripts/reindex_documents.py --dry-run
    python backend/scripts/reindex_documents.py              # every document not yet in the collection
    python backend/scripts/reindex_documents.py --project-id ID --force
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(BACKEND / ".env")

from qdrant_client import models  # noqa: E402

from database import get_db  # noqa: E402
from database.models import DocumentFile, ProcessedDocument  # noqa: E402
from rag_pipeline.embeddings import EmbeddingGenerator  # noqa: E402
from rag_pipeline.preprocessing import DocumentProcessor  # noqa: E402
from rag_pipeline.storage import VectorStore  # noqa: E402


def points_for(store: VectorStore, document_id: str) -> int:
    return store._count(models.Filter(must=[
        models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
    ]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-index documents into the current collection.")
    parser.add_argument("--user-id", help="Only this user's documents")
    parser.add_argument("--project-id", action="append", help="Only documents in these projects (repeatable)")
    parser.add_argument("--document-id", action="append", help="Only these documents (repeatable)")
    parser.add_argument("--force", action="store_true", help="Rebuild documents already in the collection")
    parser.add_argument("--dry-run", action="store_true", help="List what would be done")
    args = parser.parse_args()

    store, embedder, processor = VectorStore(), EmbeddingGenerator(), DocumentProcessor()
    print(f"Collection {store.collection_name} · model {embedder.model_name} ({embedder.embedding_dim} dims)")

    db = next(get_db())
    query = db.query(ProcessedDocument).filter(ProcessedDocument.status == "processed")
    if args.user_id:
        query = query.filter(ProcessedDocument.user_id == args.user_id)
    if args.project_id:
        query = query.filter(ProcessedDocument.project_id.in_(args.project_id))
    if args.document_id:
        query = query.filter(ProcessedDocument.document_id.in_(args.document_id))
    documents = query.order_by(ProcessedDocument.id).all()

    done = skipped = missing = failed = 0
    for document in documents:
        label = f"{document.filename} ({document.document_id})"
        if not document.document_id:
            continue
        existing = points_for(store, document.document_id)
        if existing and not args.force:
            skipped += 1
            print(f"skip   {label}: already has {existing} chunks")
            continue
        original = db.query(DocumentFile).filter(DocumentFile.document_id == document.document_id).first()
        if original is None:
            missing += 1
            print(f"NO FILE {label}: original was never kept; upload it again to index it")
            continue
        if args.dry_run:
            print(f"would  {label}")
            continue
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"original{Path(original.filename).suffix.lower()}"
                path.write_bytes(original.data)
                chunks = processor.process_document(str(path), document.document_id, document.filename)
            if not chunks:
                raise ValueError("no text could be extracted")
            embedded = embedder.embed_chunks(chunks)
            if existing:
                store._delete_points(document.document_id, None)
            result = store.store_embedded_chunks(embedded, document_id=document.document_id, user_id=document.user_id)
            if result.get("status") != "success":
                raise RuntimeError(result.get("message"))
            document.chunk_count = result.get("stored_chunks", 0)
            db.commit()
            done += 1
            print(f"done   {label}: {document.chunk_count} chunks", flush=True)
        except Exception as error:  # keep going; report at the end
            db.rollback()
            failed += 1
            print(f"FAILED {label}: {error}", flush=True)

    print(f"\n{done} re-indexed, {skipped} already there, {missing} without an original, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

import logging
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Request
import uuid
from urllib.parse import quote

from fastapi.responses import JSONResponse, Response
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from database import get_db, DocumentService
from auth.firebase_auth import require_auth
from auth.middleware import rate_limit

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload-pdf")
@rate_limit("60/minute")  # One request per file; a folder upload sends up to 50 in a row
async def upload_pdf(
    request: Request,
    file: UploadFile = File(...),
    project_id: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth),
):
    """Upload a document and run it through the full RAG pipeline."""
    from routes.rag import process_upload

    if not file.filename:
        raise HTTPException(status_code=400, detail="A filename is required")

    content = await file.read()
    result = await run_in_threadpool(process_upload, file.filename, content, db, current_user["uid"], project_id)

    return JSONResponse(
        status_code=200,
        content={
            "message": "PDF uploaded and processed successfully",
            "file_id": result.document_id,
            "filename": file.filename,
            "chunks_processed": result.chunks_processed,
            "chunks_embedded": result.chunks_embedded,
            "chunks_stored": result.chunks_stored,
            "status": result.status,
        },
    )


@router.get("/list")
def list_uploaded_documents(
    project_id: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth),
):
    """List the current user's processed documents, or only one project's."""
    # The database is the only source of truth for a user's library.
    # (Temporary upload files are shared across users and must never be listed.)
    try:
        db_documents = DocumentService.get_processed_documents(db, current_user["uid"], project_id)
    except Exception as db_error:
        logger.error(f"Database query failed: {db_error}")
        raise HTTPException(status_code=500, detail="Could not load your documents.")

    documents_list = [
        {
            "file_id": doc.document_id,
            "filename": doc.filename,
            "uploaded_at": doc.processed_date.timestamp() if doc.processed_date else 0,
            "size_bytes": doc.file_size or 0,
            "source": "database",
        }
        for doc in db_documents
    ]

    return JSONResponse(
        status_code=200,
        content={"documents": documents_list, "total": len(documents_list)},
    )


@router.get("/chunks/{chunk_id}")
def get_cited_chunk(
    chunk_id: str,
    current_user: dict = Depends(require_auth),
):
    """The text of one cited passage and the document it belongs to."""
    from routes.rag import vector_store

    try:
        uuid.UUID(chunk_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Passage not found")
    if vector_store is None:
        raise HTTPException(status_code=503, detail="The library is not available right now.")
    chunk = vector_store.get_chunk(chunk_id, current_user["uid"])
    if not chunk:
        raise HTTPException(status_code=404, detail="Passage not found")
    return chunk


@router.get("/{file_id}/file")
def get_document_file(
    file_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth),
):
    """The original uploaded file, for viewing a cited passage in place."""
    stored = DocumentService.get_document_file(db, file_id, current_user["uid"])
    if not stored:
        raise HTTPException(
            status_code=404,
            detail="The original file was not kept for this document. Upload it again to view it.",
        )
    return Response(
        content=stored.data,
        media_type=stored.content_type,
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(stored.filename)}",
            "Cache-Control": "private, max-age=3600",
        },
    )


@router.delete("/delete/{file_id}")
def delete_document(
    file_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth),
):
    """
    Delete a document from both storage locations:
      1. PostgreSQL / SQLite — document metadata record
      2. Qdrant — all vector chunks for that document
    (Temporary upload files are removed as soon as processing finishes.)
    """
    try:
        user_id = current_user["uid"]
        deletion_results = {
            "vector_store": False,
            "database": False,
            "document_found": False,
        }

        # 1. Database
        try:
            document = DocumentService.get_document_by_id(db, file_id, user_id)
            if document:
                if document.user_id and document.user_id != user_id:
                    raise HTTPException(
                        status_code=403,
                        detail="Access denied: document belongs to another user",
                    )
                deletion_results["document_found"] = True
                deletion_results["database"] = DocumentService.delete_document(
                    db, file_id, user_id
                )
        except HTTPException:
            raise
        except Exception as db_error:
            logger.error(f"Database deletion failed: {db_error}")

        # 2. Qdrant vector store
        try:
            from routes.rag import vector_store

            if vector_store is None:
                raise RuntimeError("Vector storage not available")
            delete_result = vector_store.delete_document(file_id, user_id)

            if delete_result.get("status") == "success":
                deletion_results["document_found"] = True
                deletion_results["vector_store"] = True
            elif delete_result.get("deleted_count", 0) == 0:
                # Not found in Qdrant — not an error if DB already handled it
                pass
            else:
                logger.warning(
                    f"Vector store deletion issue: {delete_result.get('message')}"
                )
        except Exception as vector_error:
            logger.error(f"Vector store deletion failed: {vector_error}")

        if not deletion_results["document_found"]:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{file_id}' not found in any storage location",
            )

        successful = sum(
            [
                deletion_results["vector_store"],
                deletion_results["database"],
            ]
        )

        response_data = {
            "message": f"Document deletion completed ({successful}/2 locations cleaned)",
            "file_id": file_id,
            "deletion_details": deletion_results,
        }

        status_code = 200 if successful > 0 else 207
        return JSONResponse(status_code=status_code, content=response_data)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during document deletion: {str(e)}",
        )

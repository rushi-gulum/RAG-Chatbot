from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Depends, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union
import logging
import uuid
import os
import zipfile
from io import BytesIO
from pathlib import Path
import json
from datetime import datetime
from sqlalchemy.orm import Session

# Import database dependencies
from database import get_db, DocumentService, ProjectService
from auth.firebase_auth import require_auth
from auth.middleware import rate_limit

# Import RAG pipeline components
try:
    from rag_pipeline.preprocessing import DocumentProcessor
    from rag_pipeline.embeddings import EmbeddingGenerator
    from rag_pipeline.storage import VectorStore
    from rag_pipeline.llm_generator import LLMGenerator
except ImportError as e:
    logging.warning(f"RAG pipeline imports failed: {e}")
    DocumentProcessor = None
    EmbeddingGenerator = None
    VectorStore = None
    LLMGenerator = None

logger = logging.getLogger(__name__)

# Pydantic models for API
class SearchQuery(BaseModel):
    query: str = Field(min_length=1, max_length=4_000)
    top_k: int = Field(default=5, ge=1, le=10)
    document_id: Optional[str] = None  # Keep for backward compatibility
    document_ids: Optional[List[str]] = None  # New field for multiple document search
    project_id: Optional[str] = None  # Search only this project's documents
    session_id: Optional[str] = None

class SearchResult(BaseModel):
    chunk_id: str
    text: str
    similarity_score: float
    metadata: Dict[str, Any]

class LLMResponse(BaseModel):
    response: str
    sources: List[Dict[str, Any]]
    model_used: str
    timestamp: str
    token_usage: Dict[str, int]
    query: str

class ProcessingStatus(BaseModel):
    status: str
    message: str
    document_id: Optional[str] = None
    chunks_processed: int = 0
    chunks_embedded: int = 0
    chunks_stored: int = 0

class CollectionStats(BaseModel):
    total_chunks: int
    unique_documents: int
    collection_name: str
    file_types: List[str]

# Create router
router = APIRouter(prefix="/rag", tags=["RAG Pipeline"])

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain; charset=utf-8",
}


def _keep_original_file(db: Session, document_id: str, user_id: str, filename: str, extension: str, content: bytes) -> None:
    """Store the upload so a cited passage can later be shown in its document.
    The answer pipeline does not depend on it, so a failure is logged, not raised."""
    try:
        DocumentService.save_document_file(
            db, document_id, user_id, filename, CONTENT_TYPES.get(extension, "application/octet-stream"), content
        )
    except Exception as e:
        db.rollback()
        logger.error(f"Could not keep the original file: {e}")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
UPLOADS_DIR = Path(__file__).resolve().parents[1] / "uploads"


def _validate_upload(filename: str, content: bytes) -> tuple[str, str]:
    """Validate file type and return a safe display name and extension."""
    normalized_filename = filename.replace("\\", "/")
    safe_filename = Path(normalized_filename).name
    extension = Path(safe_filename).suffix.lower()

    if not safe_filename or safe_filename != normalized_filename or extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only PDF, DOCX, and TXT files are supported")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit",
        )
    if extension == ".pdf" and not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF")
    if extension == ".docx":
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise ValueError("Missing DOCX document entries")
        except (zipfile.BadZipFile, ValueError):
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid DOCX document")

    return safe_filename, extension

# Initialize RAG components lazily so a transient Qdrant connection failure
# at import time does not crash the entire application on startup.
doc_processor = None
embedder = None
vector_store = None
llm_generator = None

try:
    doc_processor = DocumentProcessor() if DocumentProcessor else None
except Exception as e:
    logging.warning(f"DocumentProcessor init failed: {e}")

try:
    embedder = EmbeddingGenerator() if EmbeddingGenerator else None
except Exception as e:
    logging.warning(f"EmbeddingGenerator init failed: {e}")

try:
    vector_store = VectorStore() if VectorStore else None
except Exception as e:
    logging.warning(f"VectorStore init failed: {e}")

try:
    llm_generator = LLMGenerator() if LLMGenerator else None
except Exception as e:
    logging.warning(f"LLMGenerator init failed: {e}")

@router.get("/status")
def get_rag_status(current_user: dict = Depends(require_auth)):
    """Get RAG pipeline status and availability"""
    return {
        "preprocessing": doc_processor is not None,
        "embeddings": embedder is not None,
        "storage": vector_store is not None,
        "llm": llm_generator is not None,
        "dependencies_installed": all([doc_processor, embedder, vector_store]),
        "llm_available": llm_generator is not None,
        "embedding_model": embedder.model_name if embedder else None,
        "collection_stats": vector_store.get_collection_stats(current_user["uid"]) if vector_store else None
    }

def _document_scope(query: SearchQuery, user_id: str, db: Session) -> Union[List[str], str, None]:
    """The documents a search may read: the chosen ones, kept within the project when one is
    given. An empty list means nothing may be searched (an empty project, or chosen documents
    that are all outside it); None means every document of the user."""
    chosen = query.document_ids or query.document_id
    if not query.project_id:
        return chosen
    if not ProjectService.get_project(db, query.project_id, user_id):
        raise HTTPException(status_code=404, detail="Project not found")
    in_project = ProjectService.document_ids(db, query.project_id, user_id)
    if not chosen:
        return in_project
    allowed = set(in_project)
    return [document_id for document_id in ([chosen] if isinstance(chosen, str) else chosen) if document_id in allowed]


def _search(query: SearchQuery, user_id: str, db: Session) -> List[Dict[str, Any]]:
    document_filter = _document_scope(query, user_id, db)
    if document_filter == []:
        return []
    # Hybrid (keyword + meaning) search finds form lines and table rows that vector search misses.
    search = vector_store.hybrid_search if os.getenv("HYBRID_SEARCH", "true").lower() != "false" else vector_store.search_by_query
    return search(
        query=query.query,
        embedder=embedder,
        top_k=query.top_k,
        filter_criteria={"user_id": user_id},
        document_ids=document_filter,
    )


def process_upload(filename: str, content: bytes, db: Session, user_id: str, project_id: Optional[str] = None) -> ProcessingStatus:
    """
    Complete RAG processing for one upload: validate -> chunk -> embed -> store.

    This is blocking (file parsing plus calls to Cloudflare, Qdrant and the
    database), so async routes must call it through run_in_threadpool.
    Raises HTTPException on any failure; never reports success unless the
    chunks were stored and the document was recorded.
    """
    if not all([doc_processor, embedder, vector_store]):
        raise HTTPException(
            status_code=503,
            detail="Document processing is not available right now.",
        )

    safe_filename, extension = _validate_upload(filename, content)
    if project_id and not ProjectService.get_project(db, project_id, user_id):
        raise HTTPException(status_code=404, detail="Project not found")

    # Deduplicate only within the authenticated user's own library, and within the project:
    # the same file added to another project is a separate document there.
    already_processed = (
        DocumentService.find_processed_document(
            db, safe_filename, DocumentService.calculate_file_hash(content), user_id, project_id
        ) is not None
        if project_id
        else vector_store.is_document_already_processed(safe_filename, content, user_id, db)
    )
    if already_processed:
        logger.info("Document already processed for the current user")
        # Documents processed before originals were kept get their file now.
        existing = DocumentService.find_processed_document(
            db, safe_filename, DocumentService.calculate_file_hash(content), user_id, project_id
        )
        if existing and existing.document_id and not DocumentService.has_document_file(db, existing.document_id):
            _keep_original_file(db, existing.document_id, user_id, safe_filename, extension, content)
        return ProcessingStatus(
            status="already_processed",
            message=f"Document '{safe_filename}' was already processed and stored",
            chunks_processed=0,
            chunks_embedded=0,
        )

    # Document IDs are always generated server-side so a client can never
    # collide with (or overwrite) another document's ID.
    doc_id = str(uuid.uuid4())

    # Never use a client-controlled filename as a filesystem path.
    UPLOADS_DIR.mkdir(exist_ok=True)
    upload_path = UPLOADS_DIR / f"{uuid.uuid4()}{extension}"

    try:
        with open(upload_path, "wb") as buffer:
            buffer.write(content)

        logger.info("Processing uploaded document")
        chunks = doc_processor.process_document(str(upload_path), doc_id, safe_filename)
        if not chunks:
            raise HTTPException(status_code=400, detail="No content could be extracted from the document")

        logger.info(f"Generating embeddings for {len(chunks)} chunks")
        embedded_chunks = embedder.embed_chunks(chunks)
        embedded_count = len([c for c in embedded_chunks if c.get("embedding") is not None])

        logger.info(f"Storing {embedded_count} embedded chunks")
        storage_result = vector_store.store_embedded_chunks(
            embedded_chunks,
            document_id=doc_id,
            filename=safe_filename,
            file_content=content,
            file_size=len(content),
            db=db,
            user_id=user_id,
        )
        if storage_result.get("status") != "success":
            logger.error(f"Document storage failed: {storage_result.get('message')}")
            raise HTTPException(
                status_code=502,
                detail="The document could not be saved to the library. Please try again.",
            )

        _keep_original_file(db, doc_id, user_id, safe_filename, extension, content)
        if project_id:
            DocumentService.assign_project(db, doc_id, user_id, project_id)

        return ProcessingStatus(
            status="success",
            message="Document processed successfully",
            document_id=doc_id,
            chunks_processed=len(chunks),
            chunks_embedded=embedded_count,
            chunks_stored=storage_result.get("stored_chunks", 0),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Document processing failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Document processing failed. Please try again.")
    finally:
        upload_path.unlink(missing_ok=True)


@router.post("/process-document", response_model=ProcessingStatus)
@rate_limit("5/minute")
async def process_document_complete(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth)
):
    """
    Complete RAG processing: Upload -> Process -> Embed -> Store
    Checks if document is already processed to avoid reprocessing.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="A filename is required")

    content = await file.read()
    return await run_in_threadpool(process_upload, file.filename, content, db, current_user["uid"])

@router.post("/search", response_model=List[SearchResult])
@rate_limit("30/minute")
def search_documents(
    request: Request,
    query: SearchQuery,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth)
):
    """
    Search for similar chunks using semantic similarity
    Supports filtering by single document_id or multiple document_ids
    """
    if not all([embedder, vector_store]):
        raise HTTPException(
            status_code=503,
            detail="RAG search not available. Please install dependencies."
        )
    
    try:
        # Every search is scoped to the authenticated user's vectors, and to the project if given.
        results = _search(query, current_user["uid"], db)
        
        # Format results
        search_results = []
        for result in results:
            search_results.append(SearchResult(
                chunk_id=result["chunk_id"],
                text=result["text"],
                similarity_score=result["similarity_score"],
                metadata=result["metadata"]
            ))
        
        return search_results
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Search failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(e)}"
        )

def _rewrite_search_query(query: SearchQuery, user_id: str, db: Session) -> SearchQuery:
    if not query.session_id:
        return query

    from database import ChatService
    from rag_pipeline.query_rewriter import rewrite_query

    if not ChatService.get_chat_session(db, query.session_id, user_id):
        return query

    messages = ChatService.get_chat_history(db, query.session_id)
    # The chat client saves the current question before requesting an answer.
    if messages and messages[-1].message_type == "user" and messages[-1].content == query.query:
        messages = messages[:-1]

    history = [
        {"role": message.message_type, "content": message.content}
        for message in messages
        if message.message_type in ("user", "assistant")
    ][-6:]
    for message in history:
        if message["role"] == "assistant":
            message["content"] = message["content"][:600]

    standalone = rewrite_query(query.query, history)
    return query.model_copy(update={"query": standalone})


@router.post("/search-llm", response_model=LLMResponse)
@rate_limit("15/minute")
def search_documents_with_llm(
    request: Request,
    query: SearchQuery,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth)
):
    """
    Search for similar chunks and generate AI response using LLM
    Supports filtering by single document_id or multiple document_ids
    """
    if not all([embedder, vector_store, llm_generator]):
        raise HTTPException(
            status_code=503,
            detail="RAG+LLM search not available. Please install dependencies and set GROQ_API_KEY."
        )
    
    try:
        document_filter = _document_scope(query, current_user["uid"], db)
        query = _rewrite_search_query(query, current_user["uid"], db)
        results = _search(query, current_user["uid"], db)
        
        # If still no results and specific documents were selected, provide helpful message
        if not results and document_filter:
            logger.warning(f"No relevant content found in selected documents: {document_filter}")
            # Generate a response indicating that the selected documents don't contain relevant information
            return LLMResponse(
                response="I couldn't find any relevant information in the selected documents to answer your question. The documents you've chosen may not contain content related to your query. You could try selecting different documents or asking a different question.",
                sources=[],
                model_used="system_fallback",
                timestamp=datetime.now().isoformat(),
                token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                query=query.query
            )
        
        # Generate AI response using LLM
        llm_response = llm_generator.generate_response(
            query=query.query,
            retrieved_chunks=results
        )
        
        return LLMResponse(
            response=llm_response["response"],
            sources=llm_response["sources"],
            model_used=llm_response["model_used"],
            timestamp=llm_response["timestamp"],
            token_usage=llm_response["token_usage"],
            query=query.query
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"LLM search failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"LLM search failed: {str(e)}"
        )


@router.post("/search-llm/stream")
@rate_limit("15/minute")
def stream_search_documents_with_llm(
    request: Request,
    query: SearchQuery,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth),
):
    """Stream a tenant-scoped RAG response as Server-Sent Events."""
    if not all([embedder, vector_store, llm_generator]):
        raise HTTPException(status_code=503, detail="RAG+LLM search is not available")

    try:
        query = _rewrite_search_query(query, current_user["uid"], db)
        results = _search(query, current_user["uid"], db)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Streaming search failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Search is temporarily unavailable.")

    def event_stream():
        # Each SSE event must end with a blank line (two real newlines).
        for event in llm_generator.generate_streaming_response(query.query, results):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@router.get("/documents/{document_id}/chunks")
def get_document_chunks(
    document_id: str,
    current_user: dict = Depends(require_auth),
):
    """
    Get all chunks for a specific document
    """
    if not vector_store:
        raise HTTPException(
            status_code=503,
            detail="Vector storage not available"
        )
    
    try:
        chunks = vector_store.get_document_chunks(document_id, current_user["uid"])
        return {
            "document_id": document_id,
            "chunk_count": len(chunks),
            "chunks": chunks
        }
        
    except Exception as e:
        logger.error(f"Failed to retrieve document chunks: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve chunks: {str(e)}"
        )

@router.delete("/documents/{document_id}")
def delete_document_from_storage(
    document_id: str,
    current_user: dict = Depends(require_auth)
):
    """
    Delete document and all its chunks from vector storage
    """
    if not vector_store:
        raise HTTPException(
            status_code=503,
            detail="Vector storage not available"
        )
    
    try:
        user_id = current_user["uid"]
        result = vector_store.delete_document(document_id, user_id)
        
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["message"])
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete document: {str(e)}"
        )

@router.get("/collection/stats", response_model=CollectionStats)
def get_collection_statistics(current_user: dict = Depends(require_auth)):
    """
    Get vector collection statistics
    """
    if not vector_store:
        raise HTTPException(
            status_code=503,
            detail="Vector storage not available"
        )
    
    try:
        stats = vector_store.get_collection_stats(current_user["uid"])
        
        if "error" in stats:
            raise HTTPException(status_code=500, detail=stats["error"])
        
        return CollectionStats(
            total_chunks=stats["total_chunks"],
            unique_documents=stats["unique_documents"],
            collection_name=stats["collection_name"],
            file_types=stats.get("file_types", [])
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get collection stats: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get statistics: {str(e)}"
        )

@router.delete("/collection/clear")
def clear_collection(current_user: dict = Depends(require_auth)):
    """
    Clear all documents from the vector collection for the current user
    """
    if not vector_store:
        raise HTTPException(
            status_code=503,
            detail="Vector storage not available"
        )
    
    try:
        user_id = current_user["uid"]

        result = vector_store.clear_user_collection(user_id)

        if result["status"] == "error":
            raise HTTPException(
                status_code=500,
                detail=result["message"]
            )
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to clear collection: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear collection: {str(e)}"
        )

@router.get("/health")
async def rag_health_check():
    """
    Health check for RAG pipeline components
    """
    health_status = {
        "status": "healthy",
        "components": {
            "document_processor": doc_processor is not None,
            "embedding_generator": embedder is not None,
            "vector_store": vector_store is not None
        },
        "ready": all([doc_processor, embedder, vector_store])
    }
    
    if embedder:
        health_status["embedding_info"] = embedder.get_model_info()
    
    return health_status

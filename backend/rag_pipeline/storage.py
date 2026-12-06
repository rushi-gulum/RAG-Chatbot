import re
import math
import os
import threading
import time
import uuid
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional, Union

import numpy as np
from qdrant_client import QdrantClient, models
from sqlalchemy.orm import Session

from database import DocumentService, get_db
from rag_pipeline.embeddings import embedding_dimension
from rag_pipeline.cf_reranker import CloudflareReranker, rerank_candidates, rerank_enabled

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStore:
    """
    Qdrant Cloud vector store.

    Embeddings are generated externally by Cloudflare Workers AI.
    Qdrant is responsible only for vector storage and similarity search.
    """

    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "rag_documents",
        embedding_function: Optional[Any] = None,
    ):
        self.collection_name = os.getenv(
            "QDRANT_COLLECTION",
            collection_name,
        )

        self.vector_size = embedding_dimension()

        self.qdrant_url = os.getenv("QDRANT_URL")
        self.qdrant_api_key = os.getenv("QDRANT_API_KEY")

        if not self.qdrant_url:
            raise ValueError("QDRANT_URL is required")

        if not self.qdrant_api_key:
            raise ValueError("QDRANT_API_KEY is required")

        logger.info("Initializing Qdrant Cloud")
        logger.info(f"Qdrant collection: {self.collection_name}")

        self.client = QdrantClient(
            url=self.qdrant_url,
            api_key=self.qdrant_api_key,
            prefer_grpc=False,  # use HTTP only — avoids gRPC DLL issues on Windows
        )

        self._ensure_collection()

        logger.info("Qdrant Cloud initialized successfully")

        try:
            count = self._count()
            logger.info(
                f"Collection '{self.collection_name}' ready "
                f"with {count} existing vectors"
            )
        except Exception as e:
            logger.warning(f"Could not get collection count: {e}")

    def _ensure_collection(self):
        """Create the collection if it doesn't already exist."""

        if not self.client.collection_exists(self.collection_name):

            logger.info(
                f"Creating Qdrant collection '{self.collection_name}'"
            )

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

            logger.info(
                f"Created collection '{self.collection_name}' "
                f"with {self.vector_size}-dimensional cosine vectors"
            )
        else:
            vectors = self.client.get_collection(self.collection_name).config.params.vectors
            existing_size = getattr(vectors, "size", None)
            if existing_size and existing_size != self.vector_size:
                raise ValueError(
                    f"Qdrant collection '{self.collection_name}' holds {existing_size}-dimensional "
                    f"vectors but the embedding model makes {self.vector_size}. Set QDRANT_COLLECTION "
                    "to a new collection and re-index (scripts/reindex_documents.py)."
                )

        self._ensure_payload_indexes()

    # Every payload field used in a search filter. Qdrant Cloud rejects
    # filtered queries on fields that have no index.
    FILTER_FIELDS = ("user_id", "document_id", "embedding_model")

    def _ensure_payload_indexes(self):
        """Create any missing payload indexes (also on pre-existing collections)."""

        try:
            existing = set(
                (self.client.get_collection(self.collection_name).payload_schema or {}).keys()
            )
        except Exception as e:
            logger.warning(f"Could not read payload indexes: {e}")
            existing = set()

        for field in self.FILTER_FIELDS:
            if field in existing:
                continue
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
                logger.info(f"Created payload index: {field}")
            except Exception as e:
                logger.warning(f"Could not create index for '{field}': {e}")

        # Full-text index on the passage text, for the keyword half of hybrid search.
        if "text" not in existing:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="text",
                    field_schema=models.TextIndexParams(
                        type=models.TextIndexType.TEXT,
                        tokenizer=models.TokenizerType.WORD,
                        lowercase=True,
                        min_token_len=2,
                        max_token_len=30,
                    ),
                )
                logger.info("Created full-text index: text")
            except Exception as e:
                logger.warning(f"Could not create the full-text index: {e}")

    def _count(self, query_filter=None) -> int:
        """Return the number of vectors in the collection."""

        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
            count_filter=query_filter,
        )

        return result.count

    def is_document_already_processed(
        self,
        filename: str,
        file_content: bytes,
        user_id: str,
        db: Session = None,
    ) -> bool:

        if db is None:
            db_gen = get_db()
            db = next(db_gen)

            try:
                return self._check_document_processed(
                    filename,
                    file_content,
                    user_id,
                    db,
                )
            finally:
                db.close()

        return self._check_document_processed(
            filename,
            file_content,
            user_id,
            db,
        )

    def _check_document_processed(
        self,
        filename: str,
        file_content: bytes,
        user_id: str,
        db: Session,
    ) -> bool:

        file_hash = DocumentService.calculate_file_hash(
            file_content
        )

        return DocumentService.is_document_processed(
            db,
            filename,
            file_hash,
            user_id,
        )

    def _clean_metadata(
        self,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Qdrant payload values should be JSON-compatible.
        """

        cleaned = {}

        for key, value in metadata.items():

            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value

            elif isinstance(value, (list, tuple)):
                cleaned[key] = [
                    item
                    for item in value
                    if isinstance(
                        item,
                        (str, int, float, bool),
                    )
                ]

            else:
                cleaned[key] = str(value)

        return cleaned

    def _build_filter(
        self,
        filter_criteria: Optional[Dict[str, Any]] = None,
        document_ids: Optional[Union[str, List[str]]] = None,
    ):
        """
        Convert the existing application's filter format
        into a Qdrant filter.
        """

        conditions = []

        if filter_criteria:

            for field, value in filter_criteria.items():

                if isinstance(value, dict) and "$in" in value:

                    conditions.append(
                        models.FieldCondition(
                            key=field,
                            match=models.MatchAny(
                                any=value["$in"]
                            ),
                        )
                    )

                else:

                    conditions.append(
                        models.FieldCondition(
                            key=field,
                            match=models.MatchValue(
                                value=value
                            ),
                        )
                    )

        if document_ids:

            if isinstance(document_ids, str):
                document_ids = [document_ids]

            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(
                        any=document_ids
                    ),
                )
            )

        if not conditions:
            return None

        return models.Filter(
            must=conditions
        )

    def store_embedded_chunks(
        self,
        embedded_chunks: List[Dict[str, Any]],
        document_id: Optional[str] = None,
        batch_size: int = 100,
        filename: Optional[str] = None,
        file_content: Optional[bytes] = None,
        file_size: Optional[int] = None,
        db: Optional[Session] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:

        if not embedded_chunks:
            return {
                "status": "error",
                "message": "No chunks provided",
            }

        logger.info(
            f"Storing {len(embedded_chunks)} chunks in Qdrant"
        )

        should_track_in_db = all(
            [
                filename,
                file_content is not None,
                file_size is not None,
            ]
        )

        db_session = None

        if should_track_in_db and db is None:
            db_gen = get_db()
            db_session = next(db_gen)
        else:
            db_session = db

        points = []

        valid_chunks = 0
        failed_chunks = 0

        for chunk in embedded_chunks:

            try:

                embedding = chunk.get("embedding")

                if embedding is None:
                    failed_chunks += 1
                    continue

                chunk_id = (
                    chunk.get("metadata", {})
                    .get("chunk_id")
                )

                if not chunk_id:
                    chunk_id = str(uuid.uuid4())

                text = chunk.get("text", "")

                metadata = chunk.get(
                    "metadata",
                    {}
                ).copy()

                metadata["document_id"] = (
                    document_id
                    or metadata.get(
                        "document_id",
                        "unknown",
                    )
                )

                metadata["stored_at"] = (
                    datetime.now().isoformat()
                )

                metadata["storage_status"] = "stored"

                if user_id:
                    metadata["user_id"] = user_id

                metadata.pop("embedding", None)

                metadata = self._clean_metadata(
                    metadata
                )

                if isinstance(
                    embedding,
                    np.ndarray,
                ):
                    embedding = embedding.tolist()

                if not isinstance(
                    embedding,
                    list,
                ) or not embedding:

                    failed_chunks += 1
                    continue

                if len(embedding) != self.vector_size:
                    logger.error(
                        f"Invalid embedding dimension "
                        f"for {chunk_id}: "
                        f"{len(embedding)} instead of {self.vector_size}"
                    )
                    failed_chunks += 1
                    continue

                points.append(
                    models.PointStruct(
                        id=chunk_id,
                        vector=embedding,
                        payload={
                            "text": text,
                            **metadata,
                        },
                    )
                )

                valid_chunks += 1

            except Exception as e:

                logger.error(
                    f"Error preparing chunk: {e}"
                )

                failed_chunks += 1

        if not points:

            return {
                "status": "error",
                "message": "No valid chunks to store",
                "valid_chunks": 0,
                "failed_chunks": failed_chunks,
            }

        stored_count = 0

        try:

            for i in range(
                0,
                len(points),
                batch_size,
            ):

                batch = points[
                    i:i + batch_size
                ]

                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch,
                    wait=True,
                )

                stored_count += len(batch)

                logger.info(
                    f"Stored Qdrant batch "
                    f"{i // batch_size + 1}: "
                    f"{len(batch)} chunks"
                )

            result = {
                "status": "success",
                "message": (
                    f"Successfully stored "
                    f"{stored_count} chunks"
                ),
                "valid_chunks": valid_chunks,
                "failed_chunks": failed_chunks,
                "stored_chunks": stored_count,
                "collection_size": self._count(),
            }

            if should_track_in_db and db_session:

                try:

                    file_hash = (
                        DocumentService
                        .calculate_file_hash(
                            file_content
                        )
                    )

                    DocumentService.mark_document_processed(
                        db_session,
                        filename,
                        file_hash,
                        file_size,
                        valid_chunks,
                        document_id,
                        user_id,
                    )

                except Exception as db_error:

                    # Without a database record the document would never show
                    # up in the user's library, so undo the vector write and
                    # report the upload as failed instead of leaving orphans.
                    logger.error(
                        "Failed to mark document "
                        f"as processed: {db_error}"
                    )
                    db_session.rollback()
                    self._delete_points(document_id, user_id)

                    return {
                        "status": "error",
                        "message": "Failed to record document in database",
                        "valid_chunks": valid_chunks,
                        "failed_chunks": failed_chunks,
                    }

            logger.info(
                f"Qdrant storage completed: {result}"
            )

            return result

        except Exception as e:

            logger.error(
                f"Failed to store chunks in Qdrant: {e}"
            )

            if should_track_in_db and db_session:

                try:

                    file_hash = (
                        DocumentService
                        .calculate_file_hash(
                            file_content
                        )
                    )

                    DocumentService.mark_document_failed(
                        db_session,
                        filename,
                        file_hash,
                        file_size,
                        document_id,
                        user_id,
                    )

                except Exception as db_error:

                    db_session.rollback()
                    logger.warning(
                        "Failed to mark document "
                        f"as failed: {db_error}"
                    )

            # Remove any batches that did make it into Qdrant before the failure.
            self._delete_points(document_id, user_id)

            return {
                "status": "error",
                "message": f"Storage failed: {e}",
                "valid_chunks": valid_chunks,
                "failed_chunks": failed_chunks,
            }

        finally:

            if (
                should_track_in_db
                and db is None
                and db_session
            ):

                try:
                    db_session.close()
                except Exception:
                    pass

    def _delete_points(self, document_id: Optional[str], user_id: Optional[str]) -> None:
        """Best-effort removal of a document's points (used to undo partial writes)."""
        if not document_id:
            return
        criteria = {"document_id": document_id}
        if user_id:
            criteria["user_id"] = user_id
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=self._build_filter(filter_criteria=criteria)
                ),
                wait=True,
            )
        except Exception as cleanup_error:
            logger.error(
                f"Failed to clean up points for document {document_id}: {cleanup_error}"
            )

    def search_similar_chunks(
        self,
        query_embedding: Union[
            np.ndarray,
            List[float],
        ],
        top_k: int = 5,
        filter_criteria: Optional[
            Dict[str, Any]
        ] = None,
        document_ids: Optional[
            Union[str, List[str]]
        ] = None,
    ) -> List[Dict[str, Any]]:

        try:

            if isinstance(
                query_embedding,
                np.ndarray,
            ):
                query_embedding = (
                    query_embedding.tolist()
                )

            query_filter = self._build_filter(
                filter_criteria,
                document_ids,
            )

            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )

            similar_chunks = []

            for point in response.points:

                payload = point.payload or {}

                metadata = {
                    key: value
                    for key, value in payload.items()
                    if key != "text"
                }

                similar_chunks.append(
                    {
                        "chunk_id": str(point.id),
                        "text": payload.get(
                            "text",
                            "",
                        ),
                        "metadata": metadata,
                        "similarity_score": float(
                            point.score
                        ),
                        "distance": float(
                            1 - point.score
                        ),
                    }
                )

            logger.info(
                f"Found {len(similar_chunks)} "
                "similar chunks in Qdrant"
            )

            return similar_chunks

        except Exception as e:

            # Re-raise: an outage must not look like "no relevant documents".
            logger.error(
                f"Qdrant search failed: {e}"
            )

            raise

    def search_by_query(
        self,
        query: str,
        embedder,
        top_k: int = 5,
        filter_criteria: Optional[
            Dict[str, Any]
        ] = None,
        document_ids: Optional[
            Union[str, List[str]]
        ] = None,
    ) -> List[Dict[str, Any]]:

        try:

            query_embedding = (
                embedder.embed_query(query)
            )

            # A collection may contain data from previous embedding models.
            # Never compare vectors produced by different models.
            query_filter = dict(filter_criteria or {})
            query_filter["embedding_model"] = embedder.model_name

            return self.search_similar_chunks(
                query_embedding=query_embedding,
                top_k=top_k,
                filter_criteria=query_filter,
                document_ids=document_ids,
            )

        except Exception as e:

            # Re-raise: an outage must not look like "no relevant documents".
            logger.error(
                f"Query search failed: {e}"
            )

            raise
    
    def _keyword_candidates(
        self,
        terms: List[str],
        filter_criteria: Optional[Dict[str, Any]],
        document_ids: Optional[Union[str, List[str]]],
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Passages in scope that contain at least one of the query's terms."""
        base_filter = self._build_filter(filter_criteria, document_ids)
        query_filter = models.Filter(
            must=[base_filter] if base_filter else None,
            should=[
                models.FieldCondition(key="text", match=models.MatchText(text=term))
                for term in terms
            ],
        )
        # Scroll returns matches unranked, so collect all of them (up to the cap) and let
        # BM25 rank them; a single page could leave out the passage that matters.
        points: list = []
        offset = None
        while len(points) < limit:
            page, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=min(256, limit - len(points)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(page)
            if offset is None:
                break
        return [
            {
                "chunk_id": str(point.id),
                "text": (point.payload or {}).get("text", ""),
                "metadata": {k: v for k, v in (point.payload or {}).items() if k != "text"},
                "similarity_score": 0.0,
                "distance": 1.0,
            }
            for point in points
        ]

    def hybrid_search(
        self,
        query: str,
        embedder,
        top_k: int = 5,
        filter_criteria: Optional[Dict[str, Any]] = None,
        document_ids: Optional[Union[str, List[str]]] = None,
        rerank: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Meaning-based search merged with keyword (BM25) search, then reranked.

        Vector search alone misses passages whose wording differs from the question, such as
        form lines and table rows ("Multiply the number of qualifying children under age 17 by
        $2,200"). Both rankings are merged with reciprocal rank fusion. A cross-encoder then
        reorders the best RERANK_CANDIDATES of them (RERANK=false turns this off).
        """
        from rag_pipeline.llm_reranker import llm_rerank, llm_rerank_candidates, llm_rerank_enabled
        from rag_pipeline.query_expansion import expand_query

        reranker = self._reranker() if (rerank_enabled() if rerank is None else rerank) else None
        wanted = top_k
        use_llm_rerank = llm_rerank_enabled()
        rerank_top_k = max(wanted, llm_rerank_candidates()) if use_llm_rerank else wanted
        if reranker:
            top_k = max(top_k, rerank_candidates(), rerank_top_k)
        elif use_llm_rerank:
            top_k = max(top_k, rerank_top_k)
        query_filter = dict(filter_criteria or {})
        query_filter["embedding_model"] = embedder.model_name
        # With reranking the pools grow with the candidates: a wider net finds passages that
        # fusion ranks low but the reranker recognises (measured on the IRS gold questions).
        pool = max(top_k * 4, 20)

        candidates: Dict[str, Dict[str, Any]] = {}
        fused: Dict[str, float] = {}

        def _search_and_fuse(text_query: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, float]]:
            v_hits = self.search_similar_chunks(
                query_embedding=embedder.embed_query(text_query),
                top_k=pool,
                filter_criteria=query_filter,
                document_ids=document_ids,
            )
            q_terms = keyword_terms(text_query)
            k_hits: List[Dict[str, Any]] = []
            if q_terms:
                try:
                    k_hits = self._keyword_candidates(q_terms, query_filter, document_ids, limit=2000)
                except Exception as e:
                    # Keyword search is an addition; vector results still answer the question.
                    logger.warning(f"Keyword search failed, using vector search only: {e}")

            local_candidates: Dict[str, Dict[str, Any]] = {hit["chunk_id"]: hit for hit in k_hits}
            local_candidates.update({hit["chunk_id"]: hit for hit in v_hits})
            candidates.update(local_candidates)
            k_scores = bm25_scores(q_terms, {cid: hit["text"] for cid, hit in local_candidates.items()})

            for rank, hit in enumerate(v_hits):
                fused[hit["chunk_id"]] = fused.get(hit["chunk_id"], 0.0) + 1.0 / (60 + rank)
            k_ranked = sorted(
                (cid for cid, score in k_scores.items() if score > 0),
                key=lambda cid: k_scores[cid],
                reverse=True,
            )
            for rank, cid in enumerate(k_ranked[:pool]):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)
            return v_hits, k_hits, k_scores

        vector_hits, keyword_hits, keyword_scores = _search_and_fuse(query)
        expansion = expand_query(query)
        if expansion:
            _search_and_fuse(expansion)

        ranked = sorted(fused, key=fused.get, reverse=True)
        chosen = ranked[:top_k]
        if reranker:
            # A short document is outnumbered: the 15 chunks of a form searched together with
            # 300 chunks of publications can miss the candidates entirely, although the reranker
            # puts its passage first once it sees it. So each document also sends its own best few
            # (at most top_k extra in all, so a project with many documents stays fast).
            per_document: Dict[Any, int] = {}
            for cid in chosen:
                document = candidates[cid].get("metadata", {}).get("document_id")
                per_document[document] = per_document.get(document, 0) + 1
            limit = 2 * top_k
            for cid in ranked[top_k:]:
                if len(chosen) >= limit:
                    break
                document = candidates[cid].get("metadata", {}).get("document_id")
                if per_document.get(document, 0) < self.PER_DOCUMENT_CANDIDATES:
                    chosen.append(cid)
                    per_document[document] = per_document.get(document, 0) + 1

        results = []
        for cid in chosen:
            hit = dict(candidates[cid])
            hit["keyword_score"] = round(keyword_scores.get(cid, 0.0), 4)
            hit["fusion_score"] = round(fused[cid], 6)
            results.append(hit)
        logger.info(f"Hybrid search: {len(vector_hits)} vector, {len(keyword_hits)} keyword candidates")
        if reranker and len(results) > 1:
            try:
                hits = reranker.rerank(query, results, rerank_top_k)
            except Exception as e:
                # Reranking only reorders; the fused order still answers the question.
                logger.warning(f"Reranking failed, using the fused order: {e}")
                hits = results[:rerank_top_k]
        else:
            hits = results[:rerank_top_k]
        return llm_rerank(query, hits, wanted) if use_llm_rerank else hits[:wanted]

    # Fused candidates guaranteed to each document in scope when reranking. On the IRS gold
    # questions, Form W-4's answer to r04 is its 6th-8th best fused passage; 3 or 5 missed it.
    PER_DOCUMENT_CANDIDATES = 8

    _reranker_instance = None
    _reranker_failed_at = float("-inf")
    _reranker_lock = threading.Lock()
    RERANKER_RETRY_SECONDS = 300

    def _reranker(self):
        """The shared reranker, or None while it can't be set up (retried every 5 minutes)."""
        cls = VectorStore
        if cls._reranker_instance is not None:
            return cls._reranker_instance
        with cls._reranker_lock:
            if cls._reranker_instance is None and time.monotonic() - cls._reranker_failed_at >= cls.RERANKER_RETRY_SECONDS:
                try:
                    cls._reranker_instance = CloudflareReranker()
                except Exception as e:
                    logger.warning(f"Reranking unavailable: {e}")
                    cls._reranker_failed_at = time.monotonic()
        return cls._reranker_instance

    def search_by_query_with_reranking(
        self,
        query: str,
        embedder,
        top_k: int = 5,
        filter_criteria: Optional[Dict[str, Any]] = None,
        document_ids: Optional[Union[str, List[str]]] = None,
        rerank_multiplier: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Enhanced search with semantic reranking for improved precision
        
        Retrieves more chunks initially (top_k * rerank_multiplier) then uses 
        a heuristic reranker to select the most semantically relevant ones.
        """
        try:
            # Retrieve more chunks initially for reranking
            initial_top_k = top_k * rerank_multiplier
            
            initial_results = self.search_by_query(
                query=query,
                embedder=embedder,
                top_k=initial_top_k,
                filter_criteria=filter_criteria,
                document_ids=document_ids
            )
            
            # If we have enough results, apply reranking
            if len(initial_results) > top_k:
                from rag_pipeline.reranker import HeuristicReranker
                reranker = HeuristicReranker()
                
                logger.info(f"Reranking {len(initial_results)} chunks to find top {top_k}")
                reranked_results = reranker.rerank(
                    query=query,
                    chunks=initial_results,
                    top_k=top_k
                )
                return reranked_results
            else:
                return initial_results[:top_k]
                
        except Exception as e:
            logger.error(f"Reranked search failed, falling back to standard search: {e}")
            return self.search_by_query(
                query=query,
                embedder=embedder,
                top_k=top_k,
                filter_criteria=filter_criteria,
                document_ids=document_ids
            )

    def get_chunk(self, chunk_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        """One stored chunk by its point ID, only if it belongs to this user."""
        try:
            records = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[chunk_id],
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            logger.error(f"Failed to retrieve chunk: {e}")
            return None
        if not records:
            return None
        payload = records[0].payload or {}
        if payload.get("user_id") != user_id:
            return None
        return {
            "chunk_id": str(records[0].id),
            "text": payload.get("text", ""),
            "document_id": payload.get("document_id"),
            "chunk_index": payload.get("chunk_index"),
            "filename": payload.get("filename"),
        }

    def get_document_chunks(
        self,
        document_id: str,
        user_id: str,
    ) -> List[Dict[str, Any]]:

        try:

            query_filter = self._build_filter(
                filter_criteria={"user_id": user_id},
                document_ids=document_id
            )

            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=1000,
                with_payload=True,
                with_vectors=False,
            )

            chunks = []

            for point in records:

                payload = point.payload or {}

                metadata = {
                    key: value
                    for key, value in payload.items()
                    if key != "text"
                }

                chunks.append(
                    {
                        "chunk_id": str(point.id),
                        "text": payload.get(
                            "text",
                            "",
                        ),
                        "metadata": metadata,
                    }
                )

            logger.info(
                f"Retrieved {len(chunks)} chunks "
                f"for document {document_id}"
            )

            return chunks

        except Exception as e:

            logger.error(
                f"Failed to retrieve document chunks: {e}"
            )

            return []

    def delete_document(
        self,
        document_id: str,
        user_id: str = None,
    ) -> Dict[str, Any]:

        try:

            query_filter = self._build_filter(
                filter_criteria={
                    "document_id": document_id
                },
            )

            if user_id:

                query_filter = self._build_filter(
                    filter_criteria={
                        "document_id": document_id,
                        "user_id": user_id,
                    }
                )

            existing, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=10000,
                with_payload=False,
                with_vectors=False,
            )

            deleted_count = len(existing)

            if deleted_count == 0:

                return {
                    "status": "warning",
                    "message": (
                        f"No chunks found for "
                        f"document {document_id}"
                    ),
                    "deleted_count": 0,
                }

            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=query_filter
                ),
                wait=True,
            )

            result = {
                "status": "success",
                "message": (
                    f"Deleted {deleted_count} "
                    f"chunks for document "
                    f"{document_id}"
                ),
                "deleted_count": deleted_count,
                "collection_size": self._count(),
            }

            logger.info(
                f"Document deletion completed: {result}"
            )

            return result

        except Exception as e:

            logger.error(
                f"Failed to delete document: {e}"
            )

            return {
                "status": "error",
                "message": f"Deletion failed: {e}",
                "deleted_count": 0,
            }

    def clear_user_collection(
        self,
        user_id: str,
    ) -> Dict[str, Any]:

        try:

            query_filter = self._build_filter(
                filter_criteria={
                    "user_id": user_id
                }
            )

            existing, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=10000,
                with_payload=False,
                with_vectors=False,
            )

            deleted_count = len(existing)

            if deleted_count == 0:

                return {
                    "status": "success",
                    "message": (
                        "No documents found for user"
                    ),
                    "deleted_count": 0,
                }

            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=query_filter
                ),
                wait=True,
            )

            return {
                "status": "success",
                "message": (
                    f"Cleared {deleted_count} "
                    "chunks for user"
                ),
                "deleted_count": deleted_count,
            }

        except Exception as e:

            logger.error(
                f"Failed to clear user collection: {e}"
            )

            return {
                "status": "error",
                "message": f"Clear failed: {e}",
                "deleted_count": 0,
            }

    def get_collection_stats(self, user_id: Optional[str] = None) -> Dict[str, Any]:

        try:

            query_filter = self._build_filter({"user_id": user_id}) if user_id else None
            total_chunks = self._count(query_filter)

            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=min(
                    100,
                    total_chunks,
                ) if total_chunks > 0 else 1,
                with_payload=True,
                with_vectors=False,
            )

            documents = set()
            file_types = set()

            for point in records:

                payload = point.payload or {}

                if "document_id" in payload:
                    documents.add(
                        payload["document_id"]
                    )

                if "file_type" in payload:
                    file_types.add(
                        payload["file_type"]
                    )

            return {
                "total_chunks": total_chunks,
                "unique_documents": len(documents),
                "file_types": list(file_types),
                "collection_name": self.collection_name,
                "persist_directory": "Qdrant Cloud",
            }

        except Exception as e:

            logger.error(
                f"Failed to get collection stats: {e}"
            )

            return {
                "error": str(e)
            }

    def clear_collection(self) -> Dict[str, Any]:

        try:

            self.client.delete_collection(
                self.collection_name
            )

            self._ensure_collection()

            return {
                "status": "success",
                "message": (
                    f"Collection "
                    f"'{self.collection_name}' "
                    "cleared successfully"
                ),
                "collection_size": 0,
            }

        except Exception as e:

            logger.error(
                f"Failed to clear collection: {e}"
            )

            return {
                "status": "error",
                "message": f"Clear failed: {e}",
            }


# ── Keyword scoring for hybrid search ───────────────────────────────────────

_STOPWORDS = set(
    "a an and are as at be by can could do does did for from has have how i if in into is it its "
    "me my of on or our should so than that the their them then there these they this to too us "
    "was we were what when where which who whom why will with would you your yours about any also "
    "just much many more most some such only own same other all each per please tell give".split()
)


def keyword_terms(query: str) -> List[str]:
    """Search terms from a question: lowercased words and numbers, minus filler words.

    Keeps tokens like "w-4", "15-t", "2,200" and "1(a)" whole, since forms and tables use them.
    """
    tokens = re.findall(r"[a-z0-9][a-z0-9$,.()\-]*[a-z0-9)]|[a-z0-9]", query.lower())
    terms = []
    for token in tokens:
        token = token.strip(".,")
        if len(token) < 2 or token in _STOPWORDS:
            continue
        if token not in terms:
            terms.append(token)
    return terms[:12]


def _tokens(text: str) -> List[str]:
    return [t.strip(".,") for t in re.findall(r"[a-z0-9][a-z0-9$,.()\-]*[a-z0-9)]|[a-z0-9]", text.lower())]


def _term_count(term: str, tokens: List[str]) -> int:
    # A word also matches its longer forms ("child" in "children"), which matters without stemming.
    if len(term) >= 4 and term.isalpha():
        return sum(1 for token in tokens if token.startswith(term))
    return sum(1 for token in tokens if token == term)


def bm25_scores(terms: List[str], texts: Dict[str, str], k1: float = 1.5, b: float = 0.75) -> Dict[str, float]:
    """BM25 over the candidate passages (document frequencies come from the candidates)."""
    if not terms or not texts:
        return {cid: 0.0 for cid in texts}
    tokenized = {cid: _tokens(text) for cid, text in texts.items()}
    average_length = sum(len(t) for t in tokenized.values()) / max(len(tokenized), 1) or 1.0
    count = len(tokenized)
    frequency = {term: sum(1 for t in tokenized.values() if _term_count(term, t)) for term in terms}
    scores = {}
    for cid, tokens in tokenized.items():
        score = 0.0
        for term in terms:
            tf = _term_count(term, tokens)
            if not tf:
                continue
            idf = math.log(1 + (count - frequency[term] + 0.5) / (frequency[term] + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(tokens) / average_length))
        scores[cid] = score
    return scores

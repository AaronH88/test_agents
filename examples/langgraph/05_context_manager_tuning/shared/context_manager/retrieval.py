"""
Document retrieval system for RAG (Retrieval-Augmented Generation).

Provides vector storage, multiple retrieval strategies, and document management
with tenant isolation and quality scoring.
"""

import os
import hashlib
import uuid
from typing import Dict, List, Any, Optional, Union, Tuple
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timezone
from pathlib import Path

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    chromadb = None
    CHROMADB_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SentenceTransformer = None
    SENTENCE_TRANSFORMERS_AVAILABLE = False


class RetrievalStrategy(str, Enum):
    """Retrieval strategies for document search."""
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


@dataclass
class DocumentChunk:
    """A chunk of a document for retrieval."""
    chunk_id: str
    document_id: str
    content: str
    chunk_index: int
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None


@dataclass
class RetrievalResult:
    """Result from document retrieval."""
    chunk: DocumentChunk
    score: float
    strategy: RetrievalStrategy


@dataclass
class RetrievalConfig:
    """Configuration for the retrieval engine."""
    # Chunking settings
    chunk_size: int = 500
    chunk_overlap: int = 50
    max_chunks_per_doc: int = 100

    # Vector store settings
    embedding_model: str = "all-MiniLM-L6-v2"
    vector_store_path: str = "./chroma_db"
    collection_name: str = "context_documents"

    # Retrieval settings
    default_strategy: RetrievalStrategy = RetrievalStrategy.SEMANTIC
    semantic_threshold: float = 0.7
    max_results: int = 5

    # Multi-tenancy
    enable_tenant_isolation: bool = True


class SimpleEmbeddingProvider:
    """Simple embedding provider using sentence transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None

    def _load_model(self):
        """Lazy load the embedding model."""
        if self.model is None:
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                raise ImportError("sentence-transformers is required for embeddings")
            self.model = SentenceTransformer(self.model_name)

    def encode(self, texts: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """Encode text(s) into embeddings."""
        self._load_model()
        return self.model.encode(texts if isinstance(texts, list) else [texts])

    def encode_single(self, text: str) -> List[float]:
        """Encode a single text into embedding."""
        embeddings = self.encode([text])
        return embeddings[0].tolist()


class InMemoryVectorStore:
    """Simple in-memory vector store for fallback when ChromaDB is not available."""

    def __init__(self):
        self.documents: Dict[str, DocumentChunk] = {}
        self.embeddings: Dict[str, List[float]] = {}
        self.metadata: Dict[str, Dict[str, Any]] = {}

    def add_documents(self, chunks: List[DocumentChunk], embeddings: List[List[float]]):
        """Add documents to the store."""
        for chunk, embedding in zip(chunks, embeddings):
            self.documents[chunk.chunk_id] = chunk
            self.embeddings[chunk.chunk_id] = embedding
            self.metadata[chunk.chunk_id] = chunk.metadata

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        """Search for similar documents."""
        # Simple cosine similarity
        similarities = []

        for chunk_id, embedding in self.embeddings.items():
            # Filter by metadata if specified
            if where:
                chunk_metadata = self.metadata[chunk_id]
                if not all(chunk_metadata.get(k) == v for k, v in where.items()):
                    continue

            # Calculate cosine similarity
            similarity = self._cosine_similarity(query_embedding, embedding)
            similarities.append((self.documents[chunk_id], similarity))

        # Sort by similarity and return top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:k]

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = sum(x * y for x, y in zip(a, b))
        magnitude_a = sum(x ** 2 for x in a) ** 0.5
        magnitude_b = sum(x ** 2 for x in b) ** 0.5

        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0

        return dot_product / (magnitude_a * magnitude_b)

    def delete_collection(self):
        """Delete all documents."""
        self.documents.clear()
        self.embeddings.clear()
        self.metadata.clear()


class RetrievalEngine:
    """
    Document retrieval engine with vector storage and multiple strategies.

    Supports semantic search, keyword matching, and hybrid approaches
    with tenant isolation and quality scoring.
    """

    def __init__(self, config: Optional[RetrievalConfig] = None):
        """
        Initialize the retrieval engine.

        Args:
            config: Configuration for the retrieval engine
        """
        self.config = config or RetrievalConfig()

        # Initialize embedding provider
        self.embedding_provider = SimpleEmbeddingProvider(self.config.embedding_model)

        # Initialize vector store
        self.vector_store = self._initialize_vector_store()

        # Document tracking
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.chunks: Dict[str, List[DocumentChunk]] = {}

    def _initialize_vector_store(self):
        """Initialize the vector store (ChromaDB or fallback)."""
        if CHROMADB_AVAILABLE:
            try:
                # Use persistent ChromaDB
                client = chromadb.PersistentClient(
                    path=self.config.vector_store_path,
                    settings=Settings(anonymized_telemetry=False)
                )

                collection = client.get_or_create_collection(
                    name=self.config.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )

                return collection
            except Exception as e:
                print(f"ChromaDB initialization failed: {e}, falling back to in-memory store")

        # Fallback to in-memory store
        return InMemoryVectorStore()

    def add_documents(
        self,
        documents: List[str],
        tenant_id: str = "default",
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """
        Add documents to the retrieval system.

        Args:
            documents: List of document texts
            tenant_id: Tenant identifier for isolation
            metadata: Optional metadata for each document

        Returns:
            List of document IDs
        """
        if metadata is None:
            metadata = [{}] * len(documents)

        document_ids = []

        for i, (doc_text, doc_metadata) in enumerate(zip(documents, metadata)):
            # Generate document ID
            doc_id = str(uuid.uuid4())
            document_ids.append(doc_id)

            # Enhance metadata with tenant and timestamp
            enhanced_metadata = {
                "tenant_id": tenant_id,
                "document_id": doc_id,
                "added_at": datetime.now(timezone.utc).isoformat(),
                "source": doc_metadata.get("source", f"document_{i}"),
                **doc_metadata
            }

            # Store document info
            self.documents[doc_id] = {
                "text": doc_text,
                "metadata": enhanced_metadata,
                "tenant_id": tenant_id
            }

            # Create chunks
            chunks = self._create_chunks(doc_text, doc_id, enhanced_metadata)
            self.chunks[doc_id] = chunks

            # Generate embeddings and add to vector store
            self._add_chunks_to_vector_store(chunks, tenant_id)

        return document_ids

    def retrieve(
        self,
        query: str,
        tenant_id: str = "default",
        max_results: int = None,
        threshold: float = None,
        strategy: RetrievalStrategy = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Search query
            tenant_id: Tenant identifier
            max_results: Maximum number of results to return
            threshold: Minimum similarity threshold
            strategy: Retrieval strategy to use

        Returns:
            List of retrieved document chunks with scores
        """
        max_results = max_results or self.config.max_results
        threshold = threshold or self.config.semantic_threshold
        strategy = strategy or self.config.default_strategy

        if strategy == RetrievalStrategy.SEMANTIC:
            results = self._semantic_search(query, tenant_id, max_results, threshold)
        elif strategy == RetrievalStrategy.KEYWORD:
            results = self._keyword_search(query, tenant_id, max_results)
        elif strategy == RetrievalStrategy.HYBRID:
            results = self._hybrid_search(query, tenant_id, max_results, threshold)
        else:
            raise ValueError(f"Unknown retrieval strategy: {strategy}")

        # Apply deduplication to avoid multiple chunks from same document/source
        results = self._deduplicate_results(results)

        # Convert to output format
        return [
            {
                "content": result.chunk.content,
                "score": result.score,
                "metadata": result.chunk.metadata,
                "document_id": result.chunk.document_id,
                "chunk_id": result.chunk.chunk_id,
                "strategy": result.strategy.value
            }
            for result in results
        ]

    def _semantic_search(
        self,
        query: str,
        tenant_id: str,
        max_results: int,
        threshold: float
    ) -> List[RetrievalResult]:
        """Perform semantic search using embeddings."""
        # Generate query embedding
        query_embedding = self.embedding_provider.encode_single(query)

        # Search in vector store
        if isinstance(self.vector_store, InMemoryVectorStore):
            # In-memory search
            where_filter = {"tenant_id": tenant_id} if self.config.enable_tenant_isolation else None
            similar_chunks = self.vector_store.similarity_search(
                query_embedding,
                k=max_results,
                where=where_filter
            )
        else:
            # ChromaDB search
            where_filter = {"tenant_id": tenant_id} if self.config.enable_tenant_isolation else None
            results = self.vector_store.query(
                query_embeddings=[query_embedding],
                n_results=max_results,
                where=where_filter
            )

            # Convert ChromaDB results
            similar_chunks = []
            if results["documents"]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0]
                )):
                    # Convert distance to similarity (ChromaDB returns distance, not similarity)
                    similarity = 1 - distance
                    chunk = DocumentChunk(
                        chunk_id=results["ids"][0][i],
                        document_id=metadata.get("document_id", ""),
                        content=doc,
                        chunk_index=metadata.get("chunk_index", 0),
                        metadata=metadata
                    )
                    similar_chunks.append((chunk, similarity))

        # Filter by threshold and convert to results
        results = []
        for chunk, score in similar_chunks:
            if score >= threshold:
                results.append(RetrievalResult(
                    chunk=chunk,
                    score=score,
                    strategy=RetrievalStrategy.SEMANTIC
                ))

        return results

    def _keyword_search(
        self,
        query: str,
        tenant_id: str,
        max_results: int
    ) -> List[RetrievalResult]:
        """Perform keyword-based search."""
        query_words = set(query.lower().split())
        results = []

        # Search through all chunks
        for doc_id, doc_chunks in self.chunks.items():
            if self.config.enable_tenant_isolation:
                doc_tenant = self.documents[doc_id]["tenant_id"]
                if doc_tenant != tenant_id:
                    continue

            for chunk in doc_chunks:
                # Simple keyword matching
                chunk_words = set(chunk.content.lower().split())
                matches = len(query_words.intersection(chunk_words))

                if matches > 0:
                    # Score based on match ratio
                    score = matches / len(query_words)
                    results.append(RetrievalResult(
                        chunk=chunk,
                        score=score,
                        strategy=RetrievalStrategy.KEYWORD
                    ))

        # Sort by score and return top results
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:max_results]

    def _hybrid_search(
        self,
        query: str,
        tenant_id: str,
        max_results: int,
        threshold: float
    ) -> List[RetrievalResult]:
        """Perform hybrid search combining semantic and keyword approaches."""
        # Get results from both strategies
        semantic_results = self._semantic_search(query, tenant_id, max_results, threshold)
        keyword_results = self._keyword_search(query, tenant_id, max_results)

        # Combine and re-rank results
        combined_scores = {}

        # Add semantic scores (weighted)
        for result in semantic_results:
            combined_scores[result.chunk.chunk_id] = {
                "chunk": result.chunk,
                "semantic_score": result.score,
                "keyword_score": 0.0
            }

        # Add keyword scores (weighted)
        for result in keyword_results:
            chunk_id = result.chunk.chunk_id
            if chunk_id in combined_scores:
                combined_scores[chunk_id]["keyword_score"] = result.score
            else:
                combined_scores[chunk_id] = {
                    "chunk": result.chunk,
                    "semantic_score": 0.0,
                    "keyword_score": result.score
                }

        # Calculate hybrid scores (weighted average)
        semantic_weight = 0.7
        keyword_weight = 0.3

        hybrid_results = []
        for chunk_id, scores in combined_scores.items():
            hybrid_score = (
                semantic_weight * scores["semantic_score"] +
                keyword_weight * scores["keyword_score"]
            )

            hybrid_results.append(RetrievalResult(
                chunk=scores["chunk"],
                score=hybrid_score,
                strategy=RetrievalStrategy.HYBRID
            ))

        # Sort and return top results
        hybrid_results.sort(key=lambda x: x.score, reverse=True)
        return hybrid_results[:max_results]

    def _create_chunks(
        self,
        text: str,
        document_id: str,
        metadata: Dict[str, Any]
    ) -> List[DocumentChunk]:
        """Create chunks from a document."""
        chunks = []
        text_length = len(text)

        start = 0
        chunk_index = 0

        while start < text_length and chunk_index < self.config.max_chunks_per_doc:
            # Calculate end position
            end = min(start + self.config.chunk_size, text_length)

            # Try to break at word boundary
            if end < text_length:
                # Look for the last space within overlap tolerance
                last_space = text.rfind(' ', end - self.config.chunk_overlap, end)
                if last_space > start:
                    end = last_space

            # Extract chunk content
            chunk_content = text[start:end].strip()

            if chunk_content:  # Only add non-empty chunks
                chunk = DocumentChunk(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document_id,
                    content=chunk_content,
                    chunk_index=chunk_index,
                    metadata={
                        **metadata,
                        "chunk_index": chunk_index,
                        "start_char": start,
                        "end_char": end,
                        "chunk_length": len(chunk_content)
                    }
                )
                chunks.append(chunk)
                chunk_index += 1

            # Move to next chunk with overlap
            start = max(start + self.config.chunk_size - self.config.chunk_overlap, end)

        return chunks

    def _add_chunks_to_vector_store(self, chunks: List[DocumentChunk], tenant_id: str):
        """Add chunks to the vector store."""
        if not chunks:
            return

        # Generate embeddings for all chunks
        chunk_texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_provider.encode(chunk_texts)

        if isinstance(self.vector_store, InMemoryVectorStore):
            # Add to in-memory store
            self.vector_store.add_documents(chunks, embeddings)
        else:
            # Add to ChromaDB
            ids = [chunk.chunk_id for chunk in chunks]
            documents = [chunk.content for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]

            self.vector_store.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )

    def delete_documents(self, document_ids: List[str], tenant_id: str = "default"):
        """Delete documents from the retrieval system."""
        for doc_id in document_ids:
            if doc_id in self.documents:
                # Check tenant access
                if self.config.enable_tenant_isolation:
                    if self.documents[doc_id]["tenant_id"] != tenant_id:
                        continue

                # Remove chunks from vector store
                if doc_id in self.chunks:
                    chunk_ids = [chunk.chunk_id for chunk in self.chunks[doc_id]]

                    if isinstance(self.vector_store, InMemoryVectorStore):
                        # Remove from in-memory store
                        for chunk_id in chunk_ids:
                            self.vector_store.documents.pop(chunk_id, None)
                            self.vector_store.embeddings.pop(chunk_id, None)
                            self.vector_store.metadata.pop(chunk_id, None)
                    else:
                        # Remove from ChromaDB
                        try:
                            self.vector_store.delete(ids=chunk_ids)
                        except Exception as e:
                            print(f"Error deleting chunks from vector store: {e}")

                    del self.chunks[doc_id]

                # Remove document
                del self.documents[doc_id]

    def get_document_info(self, tenant_id: str = "default") -> Dict[str, Any]:
        """Get information about stored documents."""
        if self.config.enable_tenant_isolation:
            tenant_docs = {
                doc_id: info for doc_id, info in self.documents.items()
                if info["tenant_id"] == tenant_id
            }
        else:
            tenant_docs = self.documents

        total_chunks = sum(len(chunks) for doc_id, chunks in self.chunks.items() if doc_id in tenant_docs)

        return {
            "total_documents": len(tenant_docs),
            "total_chunks": total_chunks,
            "tenant_id": tenant_id,
            "documents": [
                {
                    "document_id": doc_id,
                    "source": info["metadata"].get("source", "unknown"),
                    "added_at": info["metadata"].get("added_at"),
                    "chunk_count": len(self.chunks.get(doc_id, []))
                }
                for doc_id, info in tenant_docs.items()
            ]
        }

    def clear_tenant_data(self, tenant_id: str):
        """Clear all data for a specific tenant."""
        tenant_doc_ids = [
            doc_id for doc_id, info in self.documents.items()
            if info["tenant_id"] == tenant_id
        ]
        self.delete_documents(tenant_doc_ids, tenant_id)

    def _deduplicate_results(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """
        Deduplicate results to avoid multiple chunks from the same document source.

        For each unique source, keep only the highest-scoring chunk.

        Args:
            results: List of retrieval results

        Returns:
            Deduplicated list of results
        """
        if not results:
            return results

        # Group results by source (using metadata.source as the key)
        source_groups = {}

        for result in results:
            source = result.chunk.metadata.get('source', result.chunk.document_id)

            if source not in source_groups:
                source_groups[source] = []
            source_groups[source].append(result)

        # For each source, keep only the highest-scoring result
        deduplicated = []
        for source, source_results in source_groups.items():
            # Sort by score (highest first) and take the best one
            best_result = max(source_results, key=lambda r: r.score)
            deduplicated.append(best_result)

        # Sort final results by score (highest first)
        deduplicated.sort(key=lambda r: r.score, reverse=True)

        return deduplicated
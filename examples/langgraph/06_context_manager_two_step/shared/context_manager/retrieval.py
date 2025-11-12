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

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25Okapi = None
    BM25_AVAILABLE = False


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
    candidate_count: int = 50  # New: expanded candidate pool for two-stage retrieval
    enable_two_stage: bool = True  # New: enable two-stage retrieval pipeline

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

        # BM25 indexing for improved keyword search
        self.bm25_index: Optional[Any] = None
        self.bm25_corpus: List[List[str]] = []
        self.bm25_chunk_mapping: List[str] = []  # Maps BM25 index to chunk_id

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
        strategy: RetrievalStrategy = None,
        candidate_count: int = None,
        profile_context: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Search query
            tenant_id: Tenant identifier
            max_results: Maximum number of results to return
            threshold: Minimum similarity threshold
            strategy: Retrieval strategy to use
            candidate_count: Number of candidates for first stage (if None, uses config)
            profile_context: Profile-specific settings for retrieval behavior

        Returns:
            List of retrieved document chunks with scores
        """
        # Use profile settings if available, otherwise fall back to parameters or config
        if profile_context:
            max_results = max_results or profile_context.get('max_results', self.config.max_results)
            threshold = threshold or profile_context.get('similarity_threshold', self.config.semantic_threshold)
            strategy_value = strategy or profile_context.get('retrieval_strategy', self.config.default_strategy)
            candidate_count = candidate_count or profile_context.get('candidate_count', self.config.candidate_count)
        else:
            max_results = max_results or self.config.max_results
            threshold = threshold or self.config.semantic_threshold
            strategy_value = strategy or self.config.default_strategy
            candidate_count = candidate_count or self.config.candidate_count

        # Convert strategy to enum if it's a string
        if isinstance(strategy_value, str):
            strategy = RetrievalStrategy(strategy_value.lower())
        else:
            strategy = strategy_value

        if self.config.enable_two_stage:
            # Two-stage retrieval: expand candidates, then rerank and select
            results = self._two_stage_retrieval(query, tenant_id, max_results, threshold, strategy, candidate_count, profile_context)
        else:
            # Single-stage retrieval (legacy behavior)
            if strategy == RetrievalStrategy.SEMANTIC:
                results = self._semantic_search(query, tenant_id, max_results, threshold)
            elif strategy == RetrievalStrategy.KEYWORD:
                results = self._keyword_search(query, tenant_id, max_results)
            elif strategy == RetrievalStrategy.HYBRID:
                results = self._hybrid_search(query, tenant_id, max_results, threshold)
            else:
                raise ValueError(f"Unknown retrieval strategy: {strategy}")

            # Apply deduplication in single-stage mode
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

    def _two_stage_retrieval(
        self,
        query: str,
        tenant_id: str,
        max_results: int,
        threshold: float,
        strategy: RetrievalStrategy,
        candidate_count: int,
        profile_context: Dict[str, Any] = None
    ) -> List[RetrievalResult]:
        """
        Two-stage retrieval pipeline:
        Stage 1: Retrieve large pool of candidates (50-150)
        Stage 2: Rerank and select final results (3-12)
        """
        # Stage 1: Retrieve expanded candidate pool
        if strategy == RetrievalStrategy.SEMANTIC:
            candidates = self._semantic_search(query, tenant_id, candidate_count, threshold)
        elif strategy == RetrievalStrategy.KEYWORD:
            candidates = self._bm25_search(query, tenant_id, candidate_count) if BM25_AVAILABLE else self._keyword_search(query, tenant_id, candidate_count)
        elif strategy == RetrievalStrategy.HYBRID:
            candidates = self._hybrid_search_rrf(query, tenant_id, candidate_count, threshold)
        else:
            raise ValueError(f"Unknown retrieval strategy: {strategy}")

        # Stage 2: Profile-specific reranking and smart deduplication
        final_results = self._profile_aware_rerank(candidates, max_results, query, profile_context)

        return final_results

    def _profile_aware_rerank(
        self,
        candidates: List[RetrievalResult],
        max_results: int,
        query: str,
        profile_context: Dict[str, Any] = None
    ) -> List[RetrievalResult]:
        """
        Profile-aware reranking that implements different strategies based on the tuning profile.

        Profile strategies:
        - knowledge_heavy: Prioritize comprehensiveness and source diversity
        - precision_critical: Use score-based filtering and verification
        - conversational: Prioritize clarity and immediate relevance
        - creative: Prioritize novelty and diverse inspiration
        """
        if not candidates:
            return candidates

        # Determine profile type from context
        profile_name = None
        if profile_context:
            profile_name = profile_context.get('profile_name', '').lower()

        # Apply profile-specific reranking strategy
        if profile_name == 'knowledge_heavy':
            return self._knowledge_heavy_rerank(candidates, max_results)
        elif profile_name == 'precision_critical':
            return self._precision_critical_rerank(candidates, max_results, query)
        elif profile_name == 'conversational':
            return self._conversational_rerank(candidates, max_results, query)
        elif profile_name == 'creative':
            return self._creative_rerank(candidates, max_results, query)
        else:
            # Default to smart deduplication if no specific profile
            return self._smart_deduplicate_and_rerank(candidates, max_results)

    def _knowledge_heavy_rerank(self, candidates: List[RetrievalResult], max_results: int) -> List[RetrievalResult]:
        """Knowledge-heavy reranking: prioritize comprehensiveness and source diversity."""
        # Group by source
        source_groups = {}
        for result in candidates:
            source = result.chunk.metadata.get('source', result.chunk.document_id)
            if source not in source_groups:
                source_groups[source] = []
            source_groups[source].append(result)

        # Sort each group by score
        for source, results in source_groups.items():
            results.sort(key=lambda r: r.score, reverse=True)

        # Distribute slots to maximize source diversity (at least 1 per source up to max_results)
        selected = []
        sources = list(source_groups.keys())

        # Round-robin selection to ensure diversity
        while len(selected) < max_results and any(source_groups.values()):
            for source in sources:
                if len(selected) >= max_results:
                    break
                if source_groups[source]:
                    selected.append(source_groups[source].pop(0))

        # Sort final results by score
        selected.sort(key=lambda r: r.score, reverse=True)
        return selected

    def _precision_critical_rerank(self, candidates: List[RetrievalResult], max_results: int, query: str) -> List[RetrievalResult]:
        """Precision-critical reranking: strict score thresholds and verification."""
        # Filter by high score threshold (top 50% only)
        if candidates:
            score_threshold = sorted([r.score for r in candidates], reverse=True)[len(candidates)//2]
            high_quality = [r for r in candidates if r.score >= score_threshold]
        else:
            high_quality = candidates

        # Prefer exact matches and high-confidence results
        # Boost scores for exact keyword matches
        query_words = set(query.lower().split())
        for result in high_quality:
            content_words = set(result.chunk.content.lower().split())
            exact_matches = len(query_words.intersection(content_words))
            if exact_matches > 0:
                # Boost score by 10% for each exact word match
                boost = 1.0 + (exact_matches * 0.1)
                result.score *= boost

        # Sort and take top results, avoiding duplicates
        high_quality.sort(key=lambda r: r.score, reverse=True)
        return self._smart_deduplicate_and_rerank(high_quality, max_results)

    def _conversational_rerank(self, candidates: List[RetrievalResult], max_results: int, query: str) -> List[RetrievalResult]:
        """Conversational reranking: prioritize clarity and immediate relevance."""
        # Score based on readability and directness
        for result in candidates:
            content = result.chunk.content

            # Prefer shorter, clearer chunks
            readability_bonus = 1.0
            if len(content) < 200:  # Shorter is often clearer for conversation
                readability_bonus = 1.1
            elif len(content) > 800:  # Penalize very long chunks
                readability_bonus = 0.9

            # Boost chunks that seem to directly answer questions
            if any(word in content.lower() for word in ['answer', 'solution', 'because', 'result']):
                readability_bonus *= 1.05

            result.score *= readability_bonus

        # Sort and take top results with minimal deduplication
        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates[:max_results]

    def _creative_rerank(self, candidates: List[RetrievalResult], max_results: int, query: str) -> List[RetrievalResult]:
        """Creative reranking: prioritize novelty and diverse inspiration."""
        # Calculate novelty scores based on source diversity and content uniqueness
        seen_sources = set()
        unique_content_words = set()

        for result in candidates:
            source = result.chunk.metadata.get('source', result.chunk.document_id)
            content_words = set(result.chunk.content.lower().split())

            # Novelty bonus for new sources
            novelty_bonus = 1.0
            if source not in seen_sources:
                novelty_bonus += 0.2  # 20% bonus for new source
                seen_sources.add(source)

            # Bonus for unique vocabulary (creative inspiration)
            unique_words = content_words - unique_content_words
            if unique_words:
                vocabulary_bonus = min(len(unique_words) / 50.0, 0.3)  # Up to 30% bonus
                novelty_bonus += vocabulary_bonus
                unique_content_words.update(unique_words)

            result.score *= novelty_bonus

        # Sort by enhanced scores and ensure diversity
        candidates.sort(key=lambda r: r.score, reverse=True)

        # Select results ensuring no source is overrepresented
        selected = []
        source_counts = {}
        max_per_source = max(1, max_results // 3)  # Allow max 1/3 from same source

        for result in candidates:
            if len(selected) >= max_results:
                break

            source = result.chunk.metadata.get('source', result.chunk.document_id)
            current_count = source_counts.get(source, 0)

            if current_count < max_per_source:
                selected.append(result)
                source_counts[source] = current_count + 1

        return selected

    def _smart_deduplicate_and_rerank(self, candidates: List[RetrievalResult], max_results: int) -> List[RetrievalResult]:
        """
        Smart deduplication that preserves diversity while respecting max_results.
        Unlike aggressive deduplication, this allows multiple chunks per source
        when it improves overall quality.
        """
        if not candidates:
            return candidates

        # Group by source but don't limit to 1 per source
        source_groups = {}
        for result in candidates:
            source = result.chunk.metadata.get('source', result.chunk.document_id)
            if source not in source_groups:
                source_groups[source] = []
            source_groups[source].append(result)

        # Sort each group by score
        for source, results in source_groups.items():
            results.sort(key=lambda r: r.score, reverse=True)

        # Intelligent selection: balance quality and diversity
        selected = []
        remaining_slots = max_results

        # First pass: take the best result from each source
        for source, results in source_groups.items():
            if remaining_slots > 0 and results:
                selected.append(results[0])
                remaining_slots -= 1

        # Second pass: fill remaining slots with next-best results
        all_remaining = []
        for source, results in source_groups.items():
            if len(results) > 1:
                all_remaining.extend(results[1:])  # Skip the first one already selected

        # Sort remaining by score and take the best
        all_remaining.sort(key=lambda r: r.score, reverse=True)
        selected.extend(all_remaining[:remaining_slots])

        # Final sort by score
        selected.sort(key=lambda r: r.score, reverse=True)
        return selected[:max_results]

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

    def _bm25_search(
        self,
        query: str,
        tenant_id: str,
        max_results: int
    ) -> List[RetrievalResult]:
        """Perform BM25-based keyword search."""
        if not BM25_AVAILABLE or self.bm25_index is None:
            # Fallback to simple keyword search
            return self._keyword_search(query, tenant_id, max_results)

        # Tokenize query
        query_tokens = query.lower().split()

        # Get BM25 scores
        scores = self.bm25_index.get_scores(query_tokens)

        # Create results with tenant filtering
        results = []
        for i, score in enumerate(scores):
            if score > 0:  # Only include chunks with positive scores
                chunk_id = self.bm25_chunk_mapping[i]

                # Find the chunk
                chunk = None
                for doc_id, doc_chunks in self.chunks.items():
                    # Check tenant isolation
                    if self.config.enable_tenant_isolation:
                        if self.documents[doc_id]["tenant_id"] != tenant_id:
                            continue

                    for c in doc_chunks:
                        if c.chunk_id == chunk_id:
                            chunk = c
                            break
                    if chunk:
                        break

                if chunk:
                    results.append(RetrievalResult(
                        chunk=chunk,
                        score=float(score),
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

    def _hybrid_search_rrf(
        self,
        query: str,
        tenant_id: str,
        max_results: int,
        threshold: float
    ) -> List[RetrievalResult]:
        """
        Perform hybrid search using Reciprocal Rank Fusion (RRF).

        RRF combines rankings from different search methods more effectively
        than weighted scoring by considering relative rank positions.
        """
        # Get results from both strategies with larger pools for better fusion
        semantic_results = self._semantic_search(query, tenant_id, max_results * 2, threshold)
        bm25_results = self._bm25_search(query, tenant_id, max_results * 2) if BM25_AVAILABLE else self._keyword_search(query, tenant_id, max_results * 2)

        # Create rank mappings
        semantic_ranks = {result.chunk.chunk_id: i + 1 for i, result in enumerate(semantic_results)}
        bm25_ranks = {result.chunk.chunk_id: i + 1 for i, result in enumerate(bm25_results)}

        # RRF fusion with k=60 (standard parameter)
        rrf_k = 60
        rrf_scores = {}
        all_chunk_ids = set(semantic_ranks.keys()) | set(bm25_ranks.keys())

        for chunk_id in all_chunk_ids:
            rrf_score = 0.0

            # Add semantic contribution
            if chunk_id in semantic_ranks:
                rrf_score += 1.0 / (rrf_k + semantic_ranks[chunk_id])

            # Add BM25/keyword contribution
            if chunk_id in bm25_ranks:
                rrf_score += 1.0 / (rrf_k + bm25_ranks[chunk_id])

            rrf_scores[chunk_id] = rrf_score

        # Create final results with RRF scores
        final_results = []
        chunk_lookup = {}

        # Build chunk lookup
        for result in semantic_results + bm25_results:
            chunk_lookup[result.chunk.chunk_id] = result.chunk

        # Create results sorted by RRF score
        for chunk_id, rrf_score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
            if chunk_id in chunk_lookup:
                final_results.append(RetrievalResult(
                    chunk=chunk_lookup[chunk_id],
                    score=rrf_score,
                    strategy=RetrievalStrategy.HYBRID
                ))

        return final_results[:max_results]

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
        """Add chunks to the vector store and BM25 index."""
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

        # Build/update BM25 index
        self._update_bm25_index(chunks)

    def _update_bm25_index(self, new_chunks: List[DocumentChunk]):
        """Update the BM25 index with new chunks."""
        if not BM25_AVAILABLE:
            return

        # Add new chunks to corpus
        for chunk in new_chunks:
            # Tokenize the chunk content
            tokens = chunk.content.lower().split()
            self.bm25_corpus.append(tokens)
            self.bm25_chunk_mapping.append(chunk.chunk_id)

        # Rebuild BM25 index with all corpus
        if self.bm25_corpus:
            self.bm25_index = BM25Okapi(self.bm25_corpus)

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
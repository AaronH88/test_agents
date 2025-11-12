"""
Retrieval Engine adapted for AWS Strands integration.

This module provides the sophisticated two-stage retrieval pipeline from the
custom context manager, but adapted to work as Strands tools.
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from .tuning_profiles import TuningProfile, SearchStrategy

logger = logging.getLogger(__name__)


@dataclass
class RetrievalConfig:
    """Configuration for the retrieval engine."""
    vector_store_path: str = "./vector_db"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    enable_fallback: bool = True


class RetrievalEngine:
    """
    Two-stage retrieval engine with profile-aware reranking.

    This maintains the sophisticated retrieval capabilities from the custom
    implementation while being optimized for use as Strands tools.
    """

    def __init__(self, config: RetrievalConfig):
        self.config = config
        self.embedding_model = None
        self.vector_store = None
        self.bm25_index = None
        self.documents = []
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize the retrieval engine components."""
        if self._initialized:
            return

        logger.info("Initializing retrieval engine...")

        try:
            # Initialize embedding model
            self.embedding_model = SentenceTransformer(self.config.embedding_model)
            logger.info(f"Loaded embedding model: {self.config.embedding_model}")

            # Initialize vector store
            await self._initialize_vector_store()

            # Initialize BM25 index
            await self._initialize_bm25_index()

            self._initialized = True
            logger.info("Retrieval engine initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize retrieval engine: {e}")
            if not self.config.enable_fallback:
                raise

    async def _initialize_vector_store(self) -> None:
        """Initialize ChromaDB vector store."""
        try:
            # Configure ChromaDB
            settings = Settings(
                persist_directory=self.config.vector_store_path,
                anonymized_telemetry=False
            )

            self.vector_store = chromadb.Client(settings)
            logger.info(f"Connected to vector store at {self.config.vector_store_path}")

        except Exception as e:
            logger.warning(f"Failed to initialize vector store: {e}")
            if self.config.enable_fallback:
                # Use in-memory fallback
                self.vector_store = chromadb.Client()
                logger.info("Using in-memory vector store fallback")
            else:
                raise

    async def _initialize_bm25_index(self) -> None:
        """Initialize BM25 keyword search index."""
        try:
            # Load documents for BM25
            if self.documents:
                tokenized_docs = [doc["content"].split() for doc in self.documents]
                self.bm25_index = BM25Okapi(tokenized_docs)
                logger.info(f"Initialized BM25 index with {len(self.documents)} documents")
            else:
                logger.info("No documents available for BM25 index")

        except Exception as e:
            logger.warning(f"Failed to initialize BM25 index: {e}")

    async def add_documents(
        self,
        documents: List[Dict[str, Any]],
        tenant_id: str = "default"
    ) -> None:
        """Add documents to the retrieval engine with tenant isolation."""

        if not self._initialized:
            await self.initialize()

        logger.info(f"Adding {len(documents)} documents for tenant {tenant_id}")

        try:
            # Prepare documents with tenant isolation
            processed_docs = []
            embeddings = []

            for i, doc in enumerate(documents):
                # Add tenant metadata
                doc_with_tenant = {
                    **doc,
                    "metadata": {
                        **doc.get("metadata", {}),
                        "tenant_id": tenant_id,
                        "doc_index": len(self.documents) + i
                    }
                }

                processed_docs.append(doc_with_tenant)

                # Generate embedding
                embedding = self.embedding_model.encode(doc["content"])
                embeddings.append(embedding.tolist())

            # Add to vector store with tenant collection
            collection_name = f"tenant_{tenant_id}"
            try:
                collection = self.vector_store.get_collection(collection_name)
            except Exception:
                # Create collection if it doesn't exist
                collection = self.vector_store.create_collection(
                    name=collection_name,
                    metadata={"tenant_id": tenant_id}
                )

            # Prepare data for ChromaDB
            ids = [f"{tenant_id}_{i}" for i in range(len(processed_docs))]
            metadatas = [doc["metadata"] for doc in processed_docs]
            documents_text = [doc["content"] for doc in processed_docs]

            # Add to vector store
            collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents_text
            )

            # Update local documents list
            self.documents.extend(processed_docs)

            # Rebuild BM25 index
            await self._initialize_bm25_index()

            logger.info(f"Successfully added {len(documents)} documents for tenant {tenant_id}")

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise

    async def retrieve(
        self,
        query: str,
        tenant_id: str,
        profile: TuningProfile,
        max_results: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform two-stage retrieval with profile-aware reranking.

        Args:
            query: Search query
            tenant_id: Tenant identifier for data isolation
            profile: Tuning profile for behavior configuration
            max_results: Override max results (uses profile default if None)

        Returns:
            List of retrieved documents with scores and metadata
        """

        if not self._initialized:
            await self.initialize()

        max_results = max_results or profile.max_results
        logger.info(f"Retrieving documents for query: '{query[:50]}...' (tenant: {tenant_id})")

        try:
            # Stage 1: Candidate expansion
            candidates = await self._expand_candidates(query, tenant_id, profile)

            if not candidates:
                logger.warning(f"No candidates found for query: {query}")
                return []

            # Stage 2: Profile-aware reranking
            final_results = await self._rerank_candidates(
                query, candidates, profile, max_results
            )

            logger.info(f"Retrieved {len(final_results)} documents after reranking")
            return final_results

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            raise

    async def _expand_candidates(
        self,
        query: str,
        tenant_id: str,
        profile: TuningProfile
    ) -> List[Dict[str, Any]]:
        """Stage 1: Expand candidate pool using multiple search strategies."""

        candidates = []

        # Semantic search
        if profile.retrieval_strategy in [SearchStrategy.SEMANTIC, SearchStrategy.HYBRID, SearchStrategy.RRF]:
            semantic_candidates = await self._semantic_search(
                query, tenant_id, profile.candidate_count // 2
            )
            candidates.extend(semantic_candidates)

        # Keyword search
        if profile.retrieval_strategy in [SearchStrategy.KEYWORD, SearchStrategy.HYBRID, SearchStrategy.RRF]:
            keyword_candidates = await self._keyword_search(
                query, tenant_id, profile.candidate_count // 2
            )
            candidates.extend(keyword_candidates)

        # Remove duplicates while preserving scores
        seen_ids = set()
        unique_candidates = []
        for candidate in candidates:
            doc_id = candidate.get("id")
            if doc_id and doc_id not in seen_ids:
                seen_ids.add(doc_id)
                unique_candidates.append(candidate)

        logger.info(f"Expanded to {len(unique_candidates)} unique candidates")
        return unique_candidates

    async def _semantic_search(
        self,
        query: str,
        tenant_id: str,
        n_results: int
    ) -> List[Dict[str, Any]]:
        """Perform semantic search using vector similarity."""

        try:
            # Get tenant collection
            collection_name = f"tenant_{tenant_id}"
            collection = self.vector_store.get_collection(collection_name)

            # Generate query embedding
            query_embedding = self.embedding_model.encode(query).tolist()

            # Search
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, collection.count())
            )

            # Format results
            candidates = []
            for i in range(len(results["ids"][0])):
                candidates.append({
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1.0 - results["distances"][0][i],  # Convert distance to similarity
                    "search_type": "semantic"
                })

            return candidates

        except Exception as e:
            logger.warning(f"Semantic search failed: {e}")
            return []

    async def _keyword_search(
        self,
        query: str,
        tenant_id: str,
        n_results: int
    ) -> List[Dict[str, Any]]:
        """Perform keyword search using BM25."""

        if not self.bm25_index:
            return []

        try:
            # Tokenize query
            query_tokens = query.split()

            # Get BM25 scores
            scores = self.bm25_index.get_scores(query_tokens)

            # Get top results with tenant filtering
            candidate_indices = np.argsort(scores)[::-1]

            candidates = []
            for idx in candidate_indices:
                if len(candidates) >= n_results:
                    break

                if idx < len(self.documents):
                    doc = self.documents[idx]
                    # Check tenant isolation
                    if doc.get("metadata", {}).get("tenant_id") == tenant_id:
                        candidates.append({
                            "id": f"{tenant_id}_{idx}",
                            "content": doc["content"],
                            "metadata": doc["metadata"],
                            "score": float(scores[idx]),
                            "search_type": "keyword"
                        })

            return candidates

        except Exception as e:
            logger.warning(f"Keyword search failed: {e}")
            return []

    async def _rerank_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        profile: TuningProfile,
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Stage 2: Profile-aware reranking of candidates."""

        if not candidates:
            return []

        logger.info(f"Reranking {len(candidates)} candidates with profile: {profile.profile_name}")

        try:
            if profile.profile_name == "knowledge_heavy":
                return await self._knowledge_heavy_rerank(candidates, max_results)
            elif profile.profile_name == "precision_critical":
                return await self._precision_critical_rerank(candidates, profile, max_results)
            elif profile.profile_name == "conversational":
                return await self._conversational_rerank(candidates, max_results)
            elif profile.profile_name == "creative":
                return await self._creative_rerank(candidates, max_results)
            else:
                # Default reranking
                return await self._default_rerank(candidates, max_results)

        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            # Fallback to simple score-based ranking
            return sorted(candidates, key=lambda x: x["score"], reverse=True)[:max_results]

    async def _knowledge_heavy_rerank(
        self,
        candidates: List[Dict[str, Any]],
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Reranking strategy for knowledge-heavy profile: maximize source diversity."""

        # Group by source/type for diversity
        source_groups = {}
        for candidate in candidates:
            source = candidate.get("metadata", {}).get("source", "unknown")
            if source not in source_groups:
                source_groups[source] = []
            source_groups[source].append(candidate)

        # Round-robin selection from different sources
        selected = []
        source_iterators = {source: iter(docs) for source, docs in source_groups.items()}

        while len(selected) < max_results and source_iterators:
            for source in list(source_iterators.keys()):
                try:
                    candidate = next(source_iterators[source])
                    selected.append(candidate)
                    if len(selected) >= max_results:
                        break
                except StopIteration:
                    del source_iterators[source]

        return selected

    async def _precision_critical_rerank(
        self,
        candidates: List[Dict[str, Any]],
        profile: TuningProfile,
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Reranking strategy for precision-critical profile: high thresholds + exact match boost."""

        # Filter by similarity threshold
        filtered = [
            c for c in candidates
            if c["score"] >= profile.similarity_threshold
        ]

        # Boost exact matches
        for candidate in filtered:
            if profile.exact_match_bonus > 0:
                # Simple exact match detection (can be enhanced)
                content_lower = candidate["content"].lower()
                if any(word.lower() in content_lower for word in candidate.get("query", "").split()):
                    candidate["score"] += profile.exact_match_bonus

        # Sort by adjusted score
        filtered.sort(key=lambda x: x["score"], reverse=True)

        return filtered[:max_results]

    async def _conversational_rerank(
        self,
        candidates: List[Dict[str, Any]],
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Reranking strategy for conversational profile: prioritize readability and directness."""

        # Simple score-based ranking (fast)
        candidates.sort(key=lambda x: x["score"], reverse=True)

        # Prefer shorter, more direct content for conversation
        for candidate in candidates[:max_results * 2]:  # Consider top candidates
            content_length = len(candidate["content"])
            if content_length < 500:  # Shorter content bonus
                candidate["score"] += 0.1

        # Re-sort and return
        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:max_results]

    async def _creative_rerank(
        self,
        candidates: List[Dict[str, Any]],
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Reranking strategy for creative profile: novelty bonus + vocabulary diversity."""

        # Calculate vocabulary diversity scores
        all_words = set()
        for candidate in candidates:
            words = set(candidate["content"].lower().split())
            candidate["vocab_size"] = len(words)
            all_words.update(words)

        # Apply novelty bonus based on unique vocabulary
        avg_vocab = sum(c["vocab_size"] for c in candidates) / len(candidates)
        for candidate in candidates:
            if candidate["vocab_size"] > avg_vocab:
                candidate["score"] += 0.3  # Novelty bonus

        # Sort by adjusted score
        candidates.sort(key=lambda x: x["score"], reverse=True)

        return candidates[:max_results]

    async def _default_rerank(
        self,
        candidates: List[Dict[str, Any]],
        max_results: int
    ) -> List[Dict[str, Any]]:
        """Default reranking strategy: simple score-based ranking."""

        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:max_results]

    def get_stats(self) -> Dict[str, Any]:
        """Get retrieval engine statistics."""
        return {
            "initialized": self._initialized,
            "total_documents": len(self.documents),
            "embedding_model": self.config.embedding_model,
            "vector_store_path": self.config.vector_store_path,
            "has_bm25_index": self.bm25_index is not None
        }
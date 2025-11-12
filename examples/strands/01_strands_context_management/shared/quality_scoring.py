"""
Quality Scoring System adapted for AWS Strands integration.

This module provides the sophisticated quality metrics from the custom
context manager, adapted to work as Strands tools.
"""

import logging
import re
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
import numpy as np

from .tuning_profiles import TuningProfile

logger = logging.getLogger(__name__)


@dataclass
class QualityMetrics:
    """Container for quality assessment metrics."""
    grounding_score: float
    relevance_score: float
    confidence_score: float
    metadata: Dict[str, Any]


class QualityScorer:
    """
    Comprehensive quality scoring system for retrieval and generation.

    This maintains the sophisticated quality assessment capabilities from the
    custom implementation while being optimized for use with Strands.
    """

    def __init__(self, embedding_model: Optional[SentenceTransformer] = None):
        self.embedding_model = embedding_model
        self._initialized = False

    async def initialize(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Initialize the quality scorer."""
        if self._initialized:
            return

        try:
            if not self.embedding_model:
                self.embedding_model = SentenceTransformer(model_name)
            self._initialized = True
            logger.info("Quality scorer initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize quality scorer: {e}")
            raise

    async def score_retrieval_quality(
        self,
        query: str,
        retrieved_documents: List[Dict[str, Any]],
        profile: TuningProfile
    ) -> QualityMetrics:
        """
        Score the quality of retrieved documents.

        Args:
            query: Original search query
            retrieved_documents: List of retrieved documents with scores
            profile: Tuning profile for scoring configuration

        Returns:
            QualityMetrics with grounding, relevance, and confidence scores
        """

        if not self._initialized:
            await self.initialize()

        if not retrieved_documents:
            return QualityMetrics(
                grounding_score=0.0,
                relevance_score=0.0,
                confidence_score=0.0,
                metadata={"error": "No documents retrieved"}
            )

        try:
            # Calculate grounding score
            grounding_score = await self._calculate_grounding_score(
                retrieved_documents, profile
            )

            # Calculate relevance score
            relevance_score = await self._calculate_relevance_score(
                query, retrieved_documents, profile
            )

            # Calculate confidence score
            confidence_score = await self._calculate_confidence_score(
                grounding_score, relevance_score, profile
            )

            # Collect metadata
            metadata = {
                "document_count": len(retrieved_documents),
                "profile_name": profile.profile_name,
                "average_retrieval_score": np.mean([doc.get("score", 0.0) for doc in retrieved_documents]),
                "source_diversity": await self._calculate_source_diversity(retrieved_documents),
                "content_length": sum(len(doc.get("content", "")) for doc in retrieved_documents)
            }

            return QualityMetrics(
                grounding_score=grounding_score,
                relevance_score=relevance_score,
                confidence_score=confidence_score,
                metadata=metadata
            )

        except Exception as e:
            logger.error(f"Quality scoring failed: {e}")
            return QualityMetrics(
                grounding_score=0.0,
                relevance_score=0.0,
                confidence_score=0.0,
                metadata={"error": str(e)}
            )

    async def score_response_quality(
        self,
        query: str,
        response: str,
        retrieved_documents: List[Dict[str, Any]],
        profile: TuningProfile
    ) -> QualityMetrics:
        """
        Score the quality of a generated response.

        Args:
            query: Original query
            response: Generated response
            retrieved_documents: Documents used for generation
            profile: Tuning profile for scoring configuration

        Returns:
            QualityMetrics with comprehensive quality assessment
        """

        if not self._initialized:
            await self.initialize()

        try:
            # Calculate grounding (how well response is supported by sources)
            grounding_score = await self._calculate_response_grounding(
                response, retrieved_documents, profile
            )

            # Calculate relevance (how well response addresses query)
            relevance_score = await self._calculate_response_relevance(
                query, response, profile
            )

            # Calculate confidence
            confidence_score = await self._calculate_confidence_score(
                grounding_score, relevance_score, profile
            )

            # Additional quality checks
            quality_issues = await self._identify_quality_issues(
                response, retrieved_documents, profile
            )

            metadata = {
                "response_length": len(response),
                "profile_name": profile.profile_name,
                "quality_issues": quality_issues,
                "citations_found": await self._count_citations(response),
                "source_coverage": await self._calculate_source_coverage(response, retrieved_documents)
            }

            return QualityMetrics(
                grounding_score=grounding_score,
                relevance_score=relevance_score,
                confidence_score=confidence_score,
                metadata=metadata
            )

        except Exception as e:
            logger.error(f"Response quality scoring failed: {e}")
            return QualityMetrics(
                grounding_score=0.0,
                relevance_score=0.0,
                confidence_score=0.0,
                metadata={"error": str(e)}
            )

    async def _calculate_grounding_score(
        self,
        retrieved_documents: List[Dict[str, Any]],
        profile: TuningProfile
    ) -> float:
        """Calculate how well grounded the retrieval is in quality sources."""

        if not retrieved_documents:
            return 0.0

        # Base score from retrieval scores
        retrieval_scores = [doc.get("score", 0.0) for doc in retrieved_documents]
        base_score = np.mean(retrieval_scores)

        # Adjust based on profile requirements
        adjustments = 0.0

        # Source diversity bonus (for profiles that require it)
        if profile.require_source_diversity:
            source_diversity = await self._calculate_source_diversity(retrieved_documents)
            if source_diversity >= 0.7:
                adjustments += 0.1

        # Document count adjustment
        doc_count = len(retrieved_documents)
        if doc_count >= profile.min_source_count:
            adjustments += 0.05

        # Quality threshold compliance
        high_quality_docs = [
            doc for doc in retrieved_documents
            if doc.get("score", 0.0) >= profile.similarity_threshold
        ]
        quality_ratio = len(high_quality_docs) / len(retrieved_documents)
        adjustments += quality_ratio * 0.1

        final_score = min(1.0, base_score + adjustments)
        return final_score

    async def _calculate_relevance_score(
        self,
        query: str,
        retrieved_documents: List[Dict[str, Any]],
        profile: TuningProfile
    ) -> float:
        """Calculate relevance of retrieved documents to the query."""

        if not retrieved_documents:
            return 0.0

        try:
            # Generate embeddings
            query_embedding = self.embedding_model.encode(query)
            doc_embeddings = []

            for doc in retrieved_documents:
                content = doc.get("content", "")
                if content:
                    doc_embedding = self.embedding_model.encode(content)
                    doc_embeddings.append(doc_embedding)

            if not doc_embeddings:
                return 0.0

            # Calculate semantic similarities
            similarities = []
            for doc_embedding in doc_embeddings:
                similarity = np.dot(query_embedding, doc_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                )
                similarities.append(similarity)

            # Weight by document scores
            weighted_similarities = []
            for i, similarity in enumerate(similarities):
                doc_score = retrieved_documents[i].get("score", 1.0)
                weighted_similarities.append(similarity * doc_score)

            return float(np.mean(weighted_similarities))

        except Exception as e:
            logger.warning(f"Relevance calculation failed: {e}")
            # Fallback to retrieval scores
            return np.mean([doc.get("score", 0.0) for doc in retrieved_documents])

    async def _calculate_response_grounding(
        self,
        response: str,
        retrieved_documents: List[Dict[str, Any]],
        profile: TuningProfile
    ) -> float:
        """Calculate how well the response is grounded in the retrieved documents."""

        if not retrieved_documents or not response:
            return 0.0

        try:
            # Generate embeddings
            response_embedding = self.embedding_model.encode(response)
            doc_embeddings = []

            for doc in retrieved_documents:
                content = doc.get("content", "")
                if content:
                    doc_embedding = self.embedding_model.encode(content)
                    doc_embeddings.append(doc_embedding)

            if not doc_embeddings:
                return 0.0

            # Calculate maximum similarity to any document
            max_similarity = 0.0
            for doc_embedding in doc_embeddings:
                similarity = np.dot(response_embedding, doc_embedding) / (
                    np.linalg.norm(response_embedding) * np.linalg.norm(doc_embedding)
                )
                max_similarity = max(max_similarity, similarity)

            # Additional grounding checks
            grounding_bonus = 0.0

            # Citation bonus
            if profile.require_citations:
                citation_count = await self._count_citations(response)
                if citation_count > 0:
                    grounding_bonus += 0.1

            # Content overlap check
            content_overlap = await self._calculate_content_overlap(response, retrieved_documents)
            grounding_bonus += content_overlap * 0.1

            return min(1.0, max_similarity + grounding_bonus)

        except Exception as e:
            logger.warning(f"Grounding calculation failed: {e}")
            return 0.5  # Default moderate grounding

    async def _calculate_response_relevance(
        self,
        query: str,
        response: str,
        profile: TuningProfile
    ) -> float:
        """Calculate how well the response addresses the original query."""

        if not query or not response:
            return 0.0

        try:
            # Semantic similarity between query and response
            query_embedding = self.embedding_model.encode(query)
            response_embedding = self.embedding_model.encode(response)

            similarity = np.dot(query_embedding, response_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(response_embedding)
            )

            # Keyword overlap bonus
            query_words = set(query.lower().split())
            response_words = set(response.lower().split())
            overlap_ratio = len(query_words.intersection(response_words)) / len(query_words)

            # Combine semantic and keyword signals
            relevance_score = 0.7 * similarity + 0.3 * overlap_ratio

            return float(min(1.0, relevance_score))

        except Exception as e:
            logger.warning(f"Response relevance calculation failed: {e}")
            return 0.5  # Default moderate relevance

    async def _calculate_confidence_score(
        self,
        grounding_score: float,
        relevance_score: float,
        profile: TuningProfile
    ) -> float:
        """Calculate overall confidence score using profile-specific weighting."""

        confidence = (
            grounding_score * profile.grounding_weight +
            relevance_score * profile.relevance_weight
        )

        return min(1.0, confidence)

    async def _calculate_source_diversity(
        self,
        retrieved_documents: List[Dict[str, Any]]
    ) -> float:
        """Calculate diversity of sources in retrieved documents."""

        if not retrieved_documents:
            return 0.0

        sources = set()
        for doc in retrieved_documents:
            source = doc.get("metadata", {}).get("source", "unknown")
            sources.add(source)

        # Diversity as ratio of unique sources to total documents
        diversity = len(sources) / len(retrieved_documents)
        return diversity

    async def _count_citations(self, text: str) -> int:
        """Count citation patterns in text."""

        # Simple citation patterns
        patterns = [
            r'\[\d+\]',  # [1], [2], etc.
            r'\(\d+\)',  # (1), (2), etc.
            r'Source:',  # Source: mentions
            r'According to',  # According to mentions
        ]

        citation_count = 0
        for pattern in patterns:
            citation_count += len(re.findall(pattern, text, re.IGNORECASE))

        return citation_count

    async def _calculate_content_overlap(
        self,
        response: str,
        retrieved_documents: List[Dict[str, Any]]
    ) -> float:
        """Calculate content overlap between response and retrieved documents."""

        if not retrieved_documents:
            return 0.0

        response_words = set(response.lower().split())
        all_doc_words = set()

        for doc in retrieved_documents:
            content = doc.get("content", "")
            doc_words = set(content.lower().split())
            all_doc_words.update(doc_words)

        if not all_doc_words:
            return 0.0

        overlap = len(response_words.intersection(all_doc_words))
        return overlap / len(response_words) if response_words else 0.0

    async def _calculate_source_coverage(
        self,
        response: str,
        retrieved_documents: List[Dict[str, Any]]
    ) -> float:
        """Calculate how many sources are reflected in the response."""

        if not retrieved_documents:
            return 0.0

        response_lower = response.lower()
        covered_sources = 0

        for doc in retrieved_documents:
            content = doc.get("content", "").lower()
            # Simple overlap check - can be enhanced
            doc_words = set(content.split())
            response_words = set(response_lower.split())

            if len(doc_words.intersection(response_words)) > 5:  # Threshold for coverage
                covered_sources += 1

        return covered_sources / len(retrieved_documents)

    async def _identify_quality_issues(
        self,
        response: str,
        retrieved_documents: List[Dict[str, Any]],
        profile: TuningProfile
    ) -> List[str]:
        """Identify potential quality issues with the response."""

        issues = []

        # Check citation requirements
        if profile.require_citations:
            citation_count = await self._count_citations(response)
            if citation_count == 0:
                issues.append("Citations required but none found")

        # Check response length
        if len(response) < 50:
            issues.append("Response too short")
        elif len(response) > profile.max_tokens * 4:  # Rough character estimate
            issues.append("Response too long")

        # Check source diversity requirements
        if profile.require_source_diversity:
            source_coverage = await self._calculate_source_coverage(response, retrieved_documents)
            if source_coverage < 0.5:
                issues.append("Insufficient source diversity")

        return issues


# Convenience functions for direct use
async def calculate_grounding_score(
    retrieved_documents: List[Dict[str, Any]],
    profile: TuningProfile
) -> float:
    """Calculate grounding score for retrieved documents."""
    scorer = QualityScorer()
    await scorer.initialize()
    return await scorer._calculate_grounding_score(retrieved_documents, profile)


async def calculate_relevance_score(
    query: str,
    retrieved_documents: List[Dict[str, Any]],
    profile: TuningProfile
) -> float:
    """Calculate relevance score for retrieved documents."""
    scorer = QualityScorer()
    await scorer.initialize()
    return await scorer._calculate_relevance_score(query, retrieved_documents, profile)


async def calculate_confidence_score(
    grounding_score: float,
    relevance_score: float,
    profile: TuningProfile
) -> float:
    """Calculate overall confidence score."""
    scorer = QualityScorer()
    return await scorer._calculate_confidence_score(grounding_score, relevance_score, profile)
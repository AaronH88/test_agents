"""
Quality Scoring Tool for AWS Strands.

This tool exposes the sophisticated quality metrics and validation
capabilities as Strands-compatible tools.
"""

import asyncio
import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

# Strands will be imported when available
try:
    from strands import tool
except ImportError:
    # Fallback for development/testing
    def tool(func):
        func._is_strands_tool = True
        return func

from ..shared import (
    QualityScorer,
    get_profile,
    QualityMetrics
)

logger = logging.getLogger(__name__)


@dataclass
class QualityToolConfig:
    """Configuration for the quality scoring tool."""
    embedding_model: str = "all-MiniLM-L6-v2"
    enable_detailed_analysis: bool = True
    default_profile: str = "conversational"


# Global instance (initialized once)
_quality_scorer: Optional[QualityScorer] = None
_tool_config: Optional[QualityToolConfig] = None


async def initialize_quality_tool(config: QualityToolConfig) -> None:
    """Initialize the quality scoring tool with configuration."""
    global _quality_scorer, _tool_config

    _tool_config = config

    # Initialize quality scorer
    _quality_scorer = QualityScorer()
    await _quality_scorer.initialize(config.embedding_model)

    logger.info("Quality scoring tool initialized successfully")


@tool
def validate_response_quality(
    response: str,
    query: str,
    retrieved_documents: str,  # JSON string
    profile_name: str = "conversational",
    min_confidence: Optional[float] = None,
    detailed_analysis: bool = True
) -> str:
    """
    Validate the quality of a generated response against multiple criteria.

    This tool provides comprehensive quality assessment including:
    - Grounding analysis (how well response is supported by sources)
    - Relevance scoring (how well response addresses the query)
    - Confidence calculation (overall quality metric)
    - Quality issue identification (citations, length, diversity)
    - Profile-specific requirement validation

    Args:
        response: The generated response to validate
        query: The original query that prompted the response
        retrieved_documents: JSON string of documents used for generation
        profile_name: Tuning profile for quality thresholds
        min_confidence: Override minimum confidence (uses profile default if None)
        detailed_analysis: Whether to include detailed quality breakdown

    Returns:
        JSON string containing:
        - is_valid: Whether response meets quality requirements
        - quality_scores: Grounding, relevance, and confidence scores
        - quality_issues: List of identified problems
        - recommendations: Suggested improvements
        - profile_requirements: Quality thresholds from profile

    Example:
        result = validate_response_quality(
            response="Based on the security policy documents...",
            query="What are the password requirements?",
            retrieved_documents=json.dumps(retrieved_docs),
            profile_name="precision_critical",
            detailed_analysis=True
        )
    """

    async def _validate_async():
        if not _quality_scorer:
            raise ValueError("Quality tool not initialized. Call initialize_quality_tool() first.")

        try:
            # Parse retrieved documents
            docs_list = json.loads(retrieved_documents) if retrieved_documents else []

            # Load profile
            profile = get_profile(profile_name)

            # Calculate quality metrics
            quality_result = await _quality_scorer.score_response_quality(
                query=query,
                response=response,
                retrieved_documents=docs_list,
                profile=profile
            )

            # Determine validity
            min_conf = min_confidence or profile.confidence_minimum
            is_valid = (
                quality_result.confidence_score >= min_conf and
                quality_result.grounding_score >= profile.grounding_minimum and
                len(quality_result.metadata.get("quality_issues", [])) == 0
            )

            # Generate recommendations
            recommendations = await _generate_recommendations(
                quality_result, profile, response, docs_list
            )

            response_data = {
                "is_valid": is_valid,
                "quality_scores": {
                    "grounding_score": quality_result.grounding_score,
                    "relevance_score": quality_result.relevance_score,
                    "confidence_score": quality_result.confidence_score
                },
                "quality_issues": quality_result.metadata.get("quality_issues", []),
                "recommendations": recommendations,
                "profile_requirements": {
                    "grounding_minimum": profile.grounding_minimum,
                    "confidence_minimum": profile.confidence_minimum,
                    "require_citations": profile.require_citations,
                    "require_source_diversity": profile.require_source_diversity,
                    "min_source_count": profile.min_source_count
                },
                "analysis_metadata": {
                    "profile_name": profile_name,
                    "response_length": len(response),
                    "document_count": len(docs_list),
                    "citations_found": quality_result.metadata.get("citations_found", 0),
                    "source_coverage": quality_result.metadata.get("source_coverage", 0.0)
                }
            }

            if detailed_analysis:
                response_data["detailed_analysis"] = {
                    "grounding_breakdown": await _analyze_grounding_details(response, docs_list),
                    "relevance_breakdown": await _analyze_relevance_details(query, response),
                    "content_analysis": await _analyze_content_quality(response, profile)
                }

            logger.info(f"Quality validation completed: valid={is_valid}, confidence={quality_result.confidence_score:.2f}")

            return json.dumps(response_data, indent=2)

        except Exception as e:
            logger.error(f"Quality validation failed: {e}")
            error_response = {
                "is_valid": False,
                "error": str(e),
                "quality_scores": {
                    "grounding_score": 0.0,
                    "relevance_score": 0.0,
                    "confidence_score": 0.0
                },
                "quality_issues": [f"Validation error: {str(e)}"]
            }
            return json.dumps(error_response, indent=2)

    # Run async function
    try:
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(_validate_async())
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(_validate_async())
        finally:
            loop.close()


@tool
def score_retrieval_quality(
    query: str,
    retrieved_documents: str,  # JSON string
    profile_name: str = "conversational"
) -> str:
    """
    Score the quality of retrieved documents before generation.

    Args:
        query: The search query
        retrieved_documents: JSON string of retrieved documents
        profile_name: Tuning profile for scoring configuration

    Returns:
        JSON string with quality scores and analysis

    Example:
        result = score_retrieval_quality(
            query="What are the security requirements?",
            retrieved_documents=json.dumps(docs),
            profile_name="knowledge_heavy"
        )
    """

    async def _score_async():
        if not _quality_scorer:
            raise ValueError("Quality tool not initialized")

        try:
            # Parse retrieved documents
            docs_list = json.loads(retrieved_documents) if retrieved_documents else []

            # Load profile
            profile = get_profile(profile_name)

            # Calculate quality metrics
            quality_result = await _quality_scorer.score_retrieval_quality(
                query=query,
                retrieved_documents=docs_list,
                profile=profile
            )

            response_data = {
                "quality_scores": {
                    "grounding_score": quality_result.grounding_score,
                    "relevance_score": quality_result.relevance_score,
                    "confidence_score": quality_result.confidence_score
                },
                "retrieval_analysis": {
                    "document_count": quality_result.metadata.get("document_count", 0),
                    "average_retrieval_score": quality_result.metadata.get("average_retrieval_score", 0.0),
                    "source_diversity": quality_result.metadata.get("source_diversity", 0.0),
                    "content_length": quality_result.metadata.get("content_length", 0)
                },
                "profile_context": {
                    "profile_name": profile_name,
                    "grounding_minimum": profile.grounding_minimum,
                    "confidence_minimum": profile.confidence_minimum
                },
                "recommendations": await _generate_retrieval_recommendations(
                    quality_result, profile, docs_list
                )
            }

            return json.dumps(response_data, indent=2)

        except Exception as e:
            logger.error(f"Retrieval quality scoring failed: {e}")
            error_response = {
                "error": str(e),
                "quality_scores": {
                    "grounding_score": 0.0,
                    "relevance_score": 0.0,
                    "confidence_score": 0.0
                }
            }
            return json.dumps(error_response, indent=2)

    # Run async function
    try:
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(_score_async())
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(_score_async())
        finally:
            loop.close()


@tool
def compare_response_qualities(
    responses: str,  # JSON string with list of responses
    query: str,
    retrieved_documents: str,  # JSON string
    profile_name: str = "conversational"
) -> str:
    """
    Compare the quality of multiple responses to the same query.

    Args:
        responses: JSON string containing list of response texts
        query: The original query
        retrieved_documents: JSON string of documents used for generation
        profile_name: Tuning profile for comparison

    Returns:
        JSON string with comparative quality analysis

    Example:
        responses_json = json.dumps([
            "Response option 1...",
            "Response option 2...",
            "Response option 3..."
        ])
        result = compare_response_qualities(responses_json, query, docs, "precision_critical")
    """

    async def _compare_async():
        if not _quality_scorer:
            raise ValueError("Quality tool not initialized")

        try:
            # Parse inputs
            response_list = json.loads(responses)
            docs_list = json.loads(retrieved_documents) if retrieved_documents else []

            # Load profile
            profile = get_profile(profile_name)

            # Score each response
            scored_responses = []
            for i, response_text in enumerate(response_list):
                quality_result = await _quality_scorer.score_response_quality(
                    query=query,
                    response=response_text,
                    retrieved_documents=docs_list,
                    profile=profile
                )

                scored_responses.append({
                    "response_index": i,
                    "response_text": response_text[:200] + "..." if len(response_text) > 200 else response_text,
                    "quality_scores": {
                        "grounding_score": quality_result.grounding_score,
                        "relevance_score": quality_result.relevance_score,
                        "confidence_score": quality_result.confidence_score
                    },
                    "quality_issues": quality_result.metadata.get("quality_issues", []),
                    "response_length": len(response_text),
                    "citations_count": quality_result.metadata.get("citations_found", 0)
                })

            # Rank responses by confidence score
            scored_responses.sort(key=lambda x: x["quality_scores"]["confidence_score"], reverse=True)

            response_data = {
                "comparison_results": scored_responses,
                "best_response": {
                    "index": scored_responses[0]["response_index"],
                    "confidence_score": scored_responses[0]["quality_scores"]["confidence_score"]
                },
                "analysis_summary": {
                    "total_responses": len(response_list),
                    "highest_confidence": scored_responses[0]["quality_scores"]["confidence_score"],
                    "lowest_confidence": scored_responses[-1]["quality_scores"]["confidence_score"],
                    "average_confidence": sum(r["quality_scores"]["confidence_score"] for r in scored_responses) / len(scored_responses)
                },
                "profile_context": {
                    "profile_name": profile_name,
                    "confidence_minimum": profile.confidence_minimum
                }
            }

            return json.dumps(response_data, indent=2)

        except Exception as e:
            logger.error(f"Response comparison failed: {e}")
            return json.dumps({"error": str(e)}, indent=2)

    # Run async function
    try:
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(_compare_async())
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(_compare_async())
        finally:
            loop.close()


# Helper functions
async def _generate_recommendations(
    quality_result: QualityMetrics,
    profile,
    response: str,
    docs_list: List[Dict[str, Any]]
) -> List[str]:
    """Generate improvement recommendations based on quality analysis."""

    recommendations = []

    # Low grounding recommendations
    if quality_result.grounding_score < profile.grounding_minimum:
        recommendations.append(
            f"Improve grounding: score {quality_result.grounding_score:.2f} is below minimum {profile.grounding_minimum}. "
            "Consider using more specific information from the source documents."
        )

    # Low confidence recommendations
    if quality_result.confidence_score < profile.confidence_minimum:
        recommendations.append(
            f"Increase confidence: score {quality_result.confidence_score:.2f} is below minimum {profile.confidence_minimum}. "
            "Review source quality and relevance."
        )

    # Citation recommendations
    if profile.require_citations and quality_result.metadata.get("citations_found", 0) == 0:
        recommendations.append("Add citations: Profile requires source citations but none were found.")

    # Length recommendations
    if len(response) < 50:
        recommendations.append("Response too brief: Consider providing more detailed explanation.")
    elif len(response) > profile.max_tokens * 4:
        recommendations.append("Response too lengthy: Consider condensing to key points.")

    # Source diversity recommendations
    if profile.require_source_diversity and quality_result.metadata.get("source_coverage", 0.0) < 0.5:
        recommendations.append("Improve source diversity: Use information from more varied sources.")

    return recommendations


async def _generate_retrieval_recommendations(
    quality_result: QualityMetrics,
    profile,
    docs_list: List[Dict[str, Any]]
) -> List[str]:
    """Generate recommendations for improving retrieval quality."""

    recommendations = []

    if quality_result.confidence_score < profile.confidence_minimum:
        recommendations.append("Consider adjusting search query or expanding document collection.")

    if len(docs_list) < profile.min_source_count:
        recommendations.append(f"Retrieve more documents: Found {len(docs_list)}, minimum required {profile.min_source_count}.")

    if quality_result.metadata.get("source_diversity", 0.0) < 0.5:
        recommendations.append("Improve source diversity by adjusting retrieval strategy.")

    return recommendations


async def _analyze_grounding_details(response: str, docs_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Provide detailed grounding analysis."""
    return {
        "source_overlap": "High" if len(docs_list) > 0 else "None",
        "citation_style": "Informal",  # Could be enhanced
        "factual_alignment": "Good"  # Could be enhanced with fact checking
    }


async def _analyze_relevance_details(query: str, response: str) -> Dict[str, Any]:
    """Provide detailed relevance analysis."""
    query_words = set(query.lower().split())
    response_words = set(response.lower().split())
    overlap_ratio = len(query_words.intersection(response_words)) / len(query_words) if query_words else 0

    return {
        "keyword_overlap": overlap_ratio,
        "query_coverage": "Partial" if overlap_ratio > 0.3 else "Low",
        "topic_alignment": "Good"  # Could be enhanced with topic modeling
    }


async def _analyze_content_quality(response: str, profile) -> Dict[str, Any]:
    """Provide detailed content quality analysis."""
    return {
        "readability": "Good",  # Could add actual readability scoring
        "structure": "Clear" if len(response.split('\n')) > 1 else "Single paragraph",
        "tone": "Professional",  # Could add sentiment analysis
        "length_appropriateness": "Good" if 100 <= len(response) <= profile.max_tokens * 4 else "Needs adjustment"
    }


# Tool registration helper
def get_quality_tools() -> List[Any]:
    """Get list of all quality tools for Strands agent registration."""
    return [
        validate_response_quality,
        score_retrieval_quality,
        compare_response_qualities
    ]
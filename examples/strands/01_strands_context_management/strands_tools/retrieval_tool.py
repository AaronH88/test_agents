"""
Advanced Retrieval Tool for AWS Strands.

This tool exposes the sophisticated two-stage retrieval pipeline with
profile-aware reranking as a Strands-compatible tool.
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
    RetrievalEngine,
    RetrievalConfig,
    get_profile,
    QualityScorer
)

logger = logging.getLogger(__name__)


@dataclass
class RetrievalToolConfig:
    """Configuration for the retrieval tool."""
    vector_store_path: str = "./vector_db"
    embedding_model: str = "all-MiniLM-L6-v2"
    enable_fallback: bool = True
    default_profile: str = "conversational"


# Global instances (initialized once)
_retrieval_engine: Optional[RetrievalEngine] = None
_quality_scorer: Optional[QualityScorer] = None
_tool_config: Optional[RetrievalToolConfig] = None


async def initialize_retrieval_tool(config: RetrievalToolConfig) -> None:
    """Initialize the retrieval tool with configuration."""
    global _retrieval_engine, _quality_scorer, _tool_config

    _tool_config = config

    # Initialize retrieval engine
    retrieval_config = RetrievalConfig(
        vector_store_path=config.vector_store_path,
        embedding_model=config.embedding_model,
        enable_fallback=config.enable_fallback
    )

    _retrieval_engine = RetrievalEngine(retrieval_config)
    await _retrieval_engine.initialize()

    # Initialize quality scorer
    _quality_scorer = QualityScorer()
    await _quality_scorer.initialize(config.embedding_model)

    logger.info("Retrieval tool initialized successfully")


@tool
def advanced_retrieval(
    query: str,
    profile_name: str = "conversational",
    tenant_id: str = "default",
    max_results: Optional[int] = None,
    include_quality_scores: bool = True
) -> str:
    """
    Advanced two-stage retrieval with profile-aware reranking and quality scoring.

    This tool implements sophisticated RAG with:
    - Two-stage candidate expansion and reranking
    - Profile-specific retrieval strategies (knowledge_heavy, precision_critical, conversational, creative)
    - Quality scoring with grounding, relevance, and confidence metrics
    - Multi-tenant data isolation
    - Intelligent document deduplication and source diversity

    Args:
        query: The search query to find relevant documents
        profile_name: Tuning profile - one of: knowledge_heavy, precision_critical, conversational, creative
        tenant_id: Tenant identifier for data isolation (default: "default")
        max_results: Maximum documents to return (uses profile default if not specified)
        include_quality_scores: Whether to include quality metrics in response

    Returns:
        JSON string containing:
        - retrieved_documents: List of relevant documents with scores and metadata
        - quality_metrics: Grounding, relevance, and confidence scores (if enabled)
        - retrieval_metadata: Strategy used, candidate count, profile settings
        - performance_stats: Timing and efficiency metrics

    Example:
        result = advanced_retrieval(
            query="What are the latest security policies?",
            profile_name="knowledge_heavy",
            tenant_id="company_abc",
            max_results=8
        )
    """

    async def _retrieve_async():
        # Check initialization
        if not _retrieval_engine or not _quality_scorer:
            raise ValueError(
                "Retrieval tool not initialized. Call initialize_retrieval_tool() first."
            )

        try:
            # Load profile
            profile = get_profile(profile_name)

            # Perform retrieval
            logger.info(f"Starting retrieval: query='{query[:50]}...', profile={profile_name}, tenant={tenant_id}")

            retrieved_documents = await _retrieval_engine.retrieve(
                query=query,
                tenant_id=tenant_id,
                profile=profile,
                max_results=max_results
            )

            # Calculate quality metrics if requested
            quality_metrics = None
            if include_quality_scores and retrieved_documents:
                quality_result = await _quality_scorer.score_retrieval_quality(
                    query=query,
                    retrieved_documents=retrieved_documents,
                    profile=profile
                )
                quality_metrics = {
                    "grounding_score": quality_result.grounding_score,
                    "relevance_score": quality_result.relevance_score,
                    "confidence_score": quality_result.confidence_score,
                    "metadata": quality_result.metadata
                }

            # Prepare response
            response = {
                "retrieved_documents": retrieved_documents,
                "quality_metrics": quality_metrics,
                "retrieval_metadata": {
                    "profile_name": profile_name,
                    "retrieval_strategy": profile.retrieval_strategy.value,
                    "max_results": max_results or profile.max_results,
                    "candidate_count": profile.candidate_count,
                    "tenant_id": tenant_id,
                    "final_count": len(retrieved_documents)
                },
                "performance_stats": {
                    "documents_found": len(retrieved_documents),
                    "profile_optimized": True,
                    "quality_assured": include_quality_scores
                }
            }

            logger.info(f"Retrieval completed: {len(retrieved_documents)} documents, confidence: {quality_metrics['confidence_score']:.2f}" if quality_metrics else f"Retrieval completed: {len(retrieved_documents)} documents")

            return json.dumps(response, indent=2)

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            error_response = {
                "error": str(e),
                "retrieved_documents": [],
                "quality_metrics": None,
                "retrieval_metadata": {
                    "profile_name": profile_name,
                    "tenant_id": tenant_id,
                    "error": True
                }
            }
            return json.dumps(error_response, indent=2)

    # Run async function
    try:
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(_retrieve_async())
    except RuntimeError:
        # Create new event loop if none exists
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(_retrieve_async())
        finally:
            loop.close()


@tool
def add_documents_to_knowledge_base(
    documents: str,  # JSON string of documents
    tenant_id: str = "default",
    source: str = "user_upload"
) -> str:
    """
    Add documents to the knowledge base with tenant isolation.

    Args:
        documents: JSON string containing list of documents with 'content' and optional 'metadata'
        tenant_id: Tenant identifier for data isolation
        source: Source identifier for the documents

    Returns:
        JSON string with operation status and statistics

    Example:
        documents_json = json.dumps([
            {
                "content": "Company security policy document...",
                "metadata": {"title": "Security Policy v2.1", "type": "policy"}
            }
        ])
        result = add_documents_to_knowledge_base(documents_json, "company_abc", "policy_docs")
    """

    async def _add_documents_async():
        if not _retrieval_engine:
            raise ValueError("Retrieval tool not initialized")

        try:
            # Parse documents
            docs_list = json.loads(documents)

            # Add source metadata
            for doc in docs_list:
                if "metadata" not in doc:
                    doc["metadata"] = {}
                doc["metadata"]["source"] = source
                doc["metadata"]["uploaded_by"] = "strands_tool"

            # Add to retrieval engine
            await _retrieval_engine.add_documents(docs_list, tenant_id)

            response = {
                "success": True,
                "documents_added": len(docs_list),
                "tenant_id": tenant_id,
                "source": source,
                "message": f"Successfully added {len(docs_list)} documents to knowledge base"
            }

            return json.dumps(response, indent=2)

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            error_response = {
                "success": False,
                "error": str(e),
                "tenant_id": tenant_id,
                "source": source
            }
            return json.dumps(error_response, indent=2)

    # Run async function
    try:
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(_add_documents_async())
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(_add_documents_async())
        finally:
            loop.close()


@tool
def get_retrieval_stats() -> str:
    """
    Get statistics about the retrieval engine.

    Returns:
        JSON string with retrieval engine statistics and health information
    """

    if not _retrieval_engine:
        return json.dumps({
            "error": "Retrieval tool not initialized",
            "initialized": False
        })

    try:
        stats = _retrieval_engine.get_stats()
        stats["tool_config"] = {
            "embedding_model": _tool_config.embedding_model if _tool_config else "unknown",
            "vector_store_path": _tool_config.vector_store_path if _tool_config else "unknown",
            "enable_fallback": _tool_config.enable_fallback if _tool_config else "unknown"
        }

        return json.dumps(stats, indent=2)

    except Exception as e:
        return json.dumps({
            "error": str(e),
            "initialized": False
        })


# Tool registration helper
def get_retrieval_tools() -> List[Any]:
    """Get list of all retrieval tools for Strands agent registration."""
    return [
        advanced_retrieval,
        add_documents_to_knowledge_base,
        get_retrieval_stats
    ]
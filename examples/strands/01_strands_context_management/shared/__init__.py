"""
Shared components adapted from the custom context manager implementation.

This module provides the core functionality that powers the Strands tools,
including tuning profiles, retrieval engines, and quality scoring.
"""

from .tuning_profiles import (
    TuningProfile,
    get_profile,
    list_available_profiles,
    create_custom_profile
)

from .retrieval_engine import (
    RetrievalEngine,
    RetrievalConfig,
    SearchStrategy
)

from .quality_scoring import (
    QualityScorer,
    QualityMetrics,
    calculate_grounding_score,
    calculate_relevance_score,
    calculate_confidence_score
)

from .utils import (
    load_config,
    setup_logging,
    create_tenant_id,
    validate_tenant_access
)

__all__ = [
    # Tuning Profiles
    "TuningProfile",
    "get_profile",
    "list_available_profiles",
    "create_custom_profile",

    # Retrieval
    "RetrievalEngine",
    "RetrievalConfig",
    "SearchStrategy",

    # Quality Scoring
    "QualityScorer",
    "QualityMetrics",
    "calculate_grounding_score",
    "calculate_relevance_score",
    "calculate_confidence_score",

    # Utilities
    "load_config",
    "setup_logging",
    "create_tenant_id",
    "validate_tenant_access"
]
"""
Strands Tools for Custom Context Management Integration.

This module provides the Strands tool wrappers that expose the sophisticated
custom context management capabilities as Strands-compatible tools.
"""

from .retrieval_tool import (
    advanced_retrieval,
    RetrievalToolConfig,
    initialize_retrieval_tool
)

from .quality_tool import (
    validate_response_quality,
    score_retrieval_quality,
    QualityToolConfig,
    initialize_quality_tool
)

from .profile_tool import (
    configure_profile,
    get_profile_info,
    list_profiles,
    ProfileToolConfig
)

from .tenant_tool import (
    validate_tenant_access,
    create_tenant_session,
    get_tenant_stats,
    TenantToolConfig
)

__all__ = [
    # Retrieval Tool
    "advanced_retrieval",
    "RetrievalToolConfig",
    "initialize_retrieval_tool",

    # Quality Tool
    "validate_response_quality",
    "score_retrieval_quality",
    "QualityToolConfig",
    "initialize_quality_tool",

    # Profile Tool
    "configure_profile",
    "get_profile_info",
    "list_profiles",
    "ProfileToolConfig",

    # Tenant Tool
    "validate_tenant_access",
    "create_tenant_session",
    "get_tenant_stats",
    "TenantToolConfig"
]
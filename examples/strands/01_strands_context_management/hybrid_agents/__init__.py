"""
Hybrid Agents for AWS Strands + Custom Context Management.

This module provides factory functions and utilities for creating Strands agents
that leverage the sophisticated custom context management capabilities.
"""

from .profile_agents import (
    create_profile_agent,
    create_knowledge_heavy_agent,
    create_precision_critical_agent,
    create_conversational_agent,
    create_creative_agent,
    ProfileAgentConfig
)

from .multi_agent_workflows import (
    create_multi_agent_workflow,
    create_qa_workflow,
    create_research_workflow,
    create_validation_workflow,
    MultiAgentConfig
)

from .session_management import (
    create_tenant_session_manager,
    StrandsSessionConfig,
    get_session_info,
    cleanup_sessions
)

__all__ = [
    # Profile Agents
    "create_profile_agent",
    "create_knowledge_heavy_agent",
    "create_precision_critical_agent",
    "create_conversational_agent",
    "create_creative_agent",
    "ProfileAgentConfig",

    # Multi-Agent Workflows
    "create_multi_agent_workflow",
    "create_qa_workflow",
    "create_research_workflow",
    "create_validation_workflow",
    "MultiAgentConfig",

    # Session Management
    "create_tenant_session_manager",
    "StrandsSessionConfig",
    "get_session_info",
    "cleanup_sessions"
]
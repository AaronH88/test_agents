"""
Profile-Specific Agent Factories for AWS Strands Integration.

This module provides factory functions for creating Strands agents optimized
for specific use cases using tuning profiles and custom tools.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

# Strands will be imported when available
try:
    from strands import Agent
    from strands.session_managers import S3SessionManager, FileSessionManager
    STRANDS_AVAILABLE = True
except ImportError:
    # Fallback for development/testing
    STRANDS_AVAILABLE = False
    class Agent:
        def __init__(self, **kwargs):
            self.config = kwargs

from ..shared import get_profile, get_model_config_for_profile
from ..strands_tools import (
    advanced_retrieval,
    validate_response_quality,
    configure_profile,
    create_tenant_session,
    get_retrieval_tools,
    get_quality_tools,
    get_profile_tools,
    get_tenant_tools
)

logger = logging.getLogger(__name__)


@dataclass
class ProfileAgentConfig:
    """Configuration for profile-specific agents."""

    # Agent Identity
    agent_name: str = "context_agent"
    profile_name: str = "conversational"

    # Model Configuration
    model_name: str = "claude-3-5-sonnet-20241022"
    provider: str = "anthropic"

    # Session Management
    session_manager_type: str = "file"  # "file", "s3", "memory"
    session_storage_path: str = "./sessions"
    s3_bucket: Optional[str] = None
    s3_prefix: str = "sessions/"

    # Multi-tenancy
    tenant_id: str = "default"
    enable_tenant_isolation: bool = True

    # Tool Configuration
    enable_retrieval: bool = True
    enable_quality_validation: bool = True
    enable_profile_management: bool = True
    enable_tenant_management: bool = True

    # Custom Instructions
    custom_instructions: Optional[str] = None
    include_profile_instructions: bool = True


def create_profile_agent(config: ProfileAgentConfig) -> Any:
    """
    Create a Strands agent optimized for a specific tuning profile.

    This factory function creates a fully-configured Strands agent that combines:
    - Profile-specific behavior and parameters
    - Advanced retrieval with two-stage pipeline
    - Quality validation and scoring
    - Multi-tenant session management
    - Custom context management tools

    Args:
        config: Configuration for the agent

    Returns:
        Configured Strands agent ready for use

    Example:
        config = ProfileAgentConfig(
            agent_name="research_assistant",
            profile_name="knowledge_heavy",
            tenant_id="company_abc",
            session_manager_type="s3",
            s3_bucket="my-sessions"
        )
        agent = create_profile_agent(config)
    """

    if not STRANDS_AVAILABLE:
        logger.warning("Strands not available, returning mock agent")
        return MockAgent(config)

    try:
        # Load profile for configuration
        profile = get_profile(config.profile_name)
        model_config = profile.get_strands_model_config()

        # Prepare tools
        tools = []

        if config.enable_retrieval:
            tools.extend(get_retrieval_tools())

        if config.enable_quality_validation:
            tools.extend(get_quality_tools())

        if config.enable_profile_management:
            tools.extend(get_profile_tools())

        if config.enable_tenant_management:
            tools.extend(get_tenant_tools())

        # Create session manager
        session_manager = _create_session_manager(config)

        # Build system instructions
        instructions = _build_system_instructions(config, profile)

        # Create Strands agent
        agent = Agent(
            name=config.agent_name,
            model=config.model_name,
            tools=tools,
            instructions=instructions,
            session_manager=session_manager,
            # Apply profile-specific model parameters
            **model_config
        )

        # Store configuration in agent for reference
        agent._profile_config = config
        agent._profile = profile

        logger.info(f"Created profile agent: {config.agent_name} with profile {config.profile_name}")
        return agent

    except Exception as e:
        logger.error(f"Failed to create profile agent: {e}")
        raise


def create_knowledge_heavy_agent(
    agent_name: str = "research_agent",
    tenant_id: str = "default",
    session_config: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Create an agent optimized for comprehensive research and analysis.

    This agent is configured with the knowledge_heavy profile for:
    - Academic research and literature review
    - Legal document analysis and case research
    - Technical documentation and API reference
    - Medical research and clinical guidelines
    - Business intelligence and market research

    Args:
        agent_name: Name for the agent
        tenant_id: Tenant identifier for data isolation
        session_config: Optional session configuration overrides

    Returns:
        Configured Strands agent for research tasks
    """

    config = ProfileAgentConfig(
        agent_name=agent_name,
        profile_name="knowledge_heavy",
        tenant_id=tenant_id,
        **(session_config or {})
    )

    return create_profile_agent(config)


def create_precision_critical_agent(
    agent_name: str = "precision_agent",
    tenant_id: str = "default",
    session_config: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Create an agent optimized for high-accuracy, verification-focused tasks.

    This agent is configured with the precision_critical profile for:
    - Financial analysis and investment decisions
    - Medical diagnosis support
    - Legal compliance and regulatory analysis
    - Safety-critical system documentation
    - Audit and compliance reporting

    Args:
        agent_name: Name for the agent
        tenant_id: Tenant identifier for data isolation
        session_config: Optional session configuration overrides

    Returns:
        Configured Strands agent for precision-critical tasks
    """

    config = ProfileAgentConfig(
        agent_name=agent_name,
        profile_name="precision_critical",
        tenant_id=tenant_id,
        **(session_config or {})
    )

    return create_profile_agent(config)


def create_conversational_agent(
    agent_name: str = "chat_agent",
    tenant_id: str = "default",
    session_config: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Create an agent optimized for natural, engaging conversations.

    This agent is configured with the conversational profile for:
    - Customer support and help desk
    - General Q&A and information lookup
    - Interactive tutoring and education
    - Personal assistant tasks
    - Casual conversation and chat

    Args:
        agent_name: Name for the agent
        tenant_id: Tenant identifier for data isolation
        session_config: Optional session configuration overrides

    Returns:
        Configured Strands agent for conversational tasks
    """

    config = ProfileAgentConfig(
        agent_name=agent_name,
        profile_name="conversational",
        tenant_id=tenant_id,
        **(session_config or {})
    )

    return create_profile_agent(config)


def create_creative_agent(
    agent_name: str = "creative_agent",
    tenant_id: str = "default",
    session_config: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Create an agent optimized for creative tasks and innovation.

    This agent is configured with the creative profile for:
    - Content creation and copywriting
    - Brainstorming and ideation
    - Creative writing and storytelling
    - Design thinking and innovation
    - Marketing and advertising concepts

    Args:
        agent_name: Name for the agent
        tenant_id: Tenant identifier for data isolation
        session_config: Optional session configuration overrides

    Returns:
        Configured Strands agent for creative tasks
    """

    config = ProfileAgentConfig(
        agent_name=agent_name,
        profile_name="creative",
        tenant_id=tenant_id,
        **(session_config or {})
    )

    return create_profile_agent(config)


def create_multi_profile_agent(
    agent_name: str = "adaptive_agent",
    tenant_id: str = "default",
    session_config: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Create an agent that can dynamically switch between profiles.

    This agent includes all profile management tools and can adapt its behavior
    based on the task requirements by switching profiles during conversation.

    Args:
        agent_name: Name for the agent
        tenant_id: Tenant identifier for data isolation
        session_config: Optional session configuration overrides

    Returns:
        Configured Strands agent with multi-profile capabilities
    """

    config = ProfileAgentConfig(
        agent_name=agent_name,
        profile_name="conversational",  # Default starting profile
        tenant_id=tenant_id,
        enable_profile_management=True,  # Enable profile switching
        custom_instructions="""You are an adaptive AI assistant that can optimize your behavior for different types of tasks.

You have access to four specialized behavior profiles:
1. **knowledge_heavy** - For comprehensive research and analysis
2. **precision_critical** - For high-accuracy, verification-focused tasks
3. **conversational** - For natural, engaging conversations
4. **creative** - For innovative thinking and content creation

Use the configure_profile tool to switch your behavior profile based on the user's needs:
- For research questions → use knowledge_heavy profile
- For factual accuracy needs → use precision_critical profile
- For casual conversation → use conversational profile
- For creative tasks → use creative profile

Always use advanced_retrieval and validate_response_quality tools to ensure high-quality responses.""",
        **(session_config or {})
    )

    return create_profile_agent(config)


# Helper functions
def _create_session_manager(config: ProfileAgentConfig) -> Any:
    """Create appropriate session manager based on configuration."""

    if not STRANDS_AVAILABLE:
        return None

    if config.session_manager_type == "s3":
        if not config.s3_bucket:
            raise ValueError("S3 bucket required for S3 session manager")

        return S3SessionManager(
            bucket_name=config.s3_bucket,
            prefix=f"{config.s3_prefix}{config.tenant_id}/"
        )

    elif config.session_manager_type == "file":
        return FileSessionManager(
            sessions_dir=f"{config.session_storage_path}/{config.tenant_id}"
        )

    else:
        # Memory session manager (no persistence)
        return None


def _build_system_instructions(config: ProfileAgentConfig, profile) -> str:
    """Build comprehensive system instructions for the agent."""

    instructions = []

    # Profile-specific instructions
    if config.include_profile_instructions:
        instructions.append(profile.get_system_prompt_template())

    # Tool usage instructions
    if config.enable_retrieval:
        instructions.append("""
**Retrieval Guidelines:**
- Always use the advanced_retrieval tool when you need to find information from the knowledge base
- The tool provides sophisticated two-stage retrieval with quality scoring
- Pay attention to the confidence and grounding scores in the results
- Use the tenant_id parameter to ensure proper data isolation""")

    if config.enable_quality_validation:
        instructions.append("""
**Quality Validation:**
- Use validate_response_quality to check your responses before providing them to users
- Ensure responses meet the profile's quality requirements
- Address any quality issues identified by the validation tool""")

    if config.enable_tenant_management:
        instructions.append(f"""
**Multi-Tenancy:**
- You are operating in tenant context: {config.tenant_id}
- All operations should respect tenant data isolation
- Use tenant-specific session IDs for proper data separation""")

    # Custom instructions
    if config.custom_instructions:
        instructions.append(config.custom_instructions)

    # Combine all instructions
    return "\n\n".join(instructions)


# Mock agent for development/testing when Strands is not available
class MockAgent:
    """Mock agent for development when Strands is not available."""

    def __init__(self, config: ProfileAgentConfig):
        self.config = config
        self.profile = get_profile(config.profile_name)

    def __call__(self, message: str, **kwargs) -> str:
        return f"Mock response for profile {self.config.profile_name}: {message}"

    def invoke(self, message: str, **kwargs) -> str:
        return self(message, **kwargs)
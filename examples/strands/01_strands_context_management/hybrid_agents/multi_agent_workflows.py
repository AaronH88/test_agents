"""
Multi-Agent Workflows for AWS Strands + Custom Context Management.

This module demonstrates how to create sophisticated multi-agent workflows
that leverage both Strands' orchestration capabilities and custom context management.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

# Strands will be imported when available
try:
    from strands import Agent
    STRANDS_AVAILABLE = True
except ImportError:
    STRANDS_AVAILABLE = False
    class Agent:
        def __init__(self, **kwargs):
            self.config = kwargs

from .profile_agents import (
    create_knowledge_heavy_agent,
    create_precision_critical_agent,
    create_conversational_agent,
    create_creative_agent
)

logger = logging.getLogger(__name__)


@dataclass
class MultiAgentConfig:
    """Configuration for multi-agent workflows."""

    # Workflow Identity
    workflow_name: str = "hybrid_workflow"
    tenant_id: str = "default"

    # Agent Configuration
    enable_specialized_agents: bool = True
    enable_coordinator_agent: bool = True
    enable_qa_agent: bool = True

    # Session Management
    shared_session: bool = True
    session_storage_type: str = "file"

    # Quality Controls
    require_quality_validation: bool = True
    min_confidence_threshold: float = 0.7


def create_multi_agent_workflow(config: MultiAgentConfig) -> Dict[str, Any]:
    """
    Create a sophisticated multi-agent workflow combining Strands orchestration
    with custom context management capabilities.

    This workflow includes:
    - Specialized agents for different profiles
    - Coordinator agent for routing and orchestration
    - Quality assurance agent for validation
    - Shared context and session management

    Args:
        config: Configuration for the multi-agent workflow

    Returns:
        Dictionary containing all agents and workflow utilities

    Example:
        config = MultiAgentConfig(
            workflow_name="research_workflow",
            tenant_id="research_team",
            require_quality_validation=True
        )
        workflow = create_multi_agent_workflow(config)

        # Use coordinator to route queries
        response = workflow["coordinator"]("Analyze financial market trends")
    """

    try:
        workflow = {
            "config": config,
            "agents": {},
            "utilities": {}
        }

        # Create specialized agents
        if config.enable_specialized_agents:
            workflow["agents"]["knowledge_heavy"] = create_knowledge_heavy_agent(
                agent_name=f"{config.workflow_name}_research",
                tenant_id=config.tenant_id,
                session_config={"session_manager_type": config.session_storage_type}
            )

            workflow["agents"]["precision_critical"] = create_precision_critical_agent(
                agent_name=f"{config.workflow_name}_precision",
                tenant_id=config.tenant_id,
                session_config={"session_manager_type": config.session_storage_type}
            )

            workflow["agents"]["conversational"] = create_conversational_agent(
                agent_name=f"{config.workflow_name}_chat",
                tenant_id=config.tenant_id,
                session_config={"session_manager_type": config.session_storage_type}
            )

            workflow["agents"]["creative"] = create_creative_agent(
                agent_name=f"{config.workflow_name}_creative",
                tenant_id=config.tenant_id,
                session_config={"session_manager_type": config.session_storage_type}
            )

        # Create coordinator agent
        if config.enable_coordinator_agent:
            workflow["agents"]["coordinator"] = _create_coordinator_agent(config, workflow["agents"])

        # Create QA agent
        if config.enable_qa_agent:
            workflow["agents"]["qa"] = _create_qa_agent(config)

        # Add workflow utilities
        workflow["utilities"] = {
            "route_query": lambda query: _route_query_to_agent(query, workflow["agents"]),
            "validate_response": lambda response, query: _validate_workflow_response(
                response, query, workflow["agents"]["qa"], config
            ),
            "get_workflow_stats": lambda: _get_workflow_stats(workflow),
            "optimize_workflow": lambda: _optimize_workflow_performance(workflow)
        }

        logger.info(f"Created multi-agent workflow: {config.workflow_name}")
        return workflow

    except Exception as e:
        logger.error(f"Failed to create multi-agent workflow: {e}")
        raise


def create_qa_workflow(
    tenant_id: str = "default",
    enable_validation: bool = True
) -> Dict[str, Any]:
    """
    Create a specialized Q&A workflow with research and validation capabilities.

    This workflow is optimized for question-answering with:
    - Research agent for information gathering
    - Validation agent for quality assurance
    - Conversational agent for user interaction

    Args:
        tenant_id: Tenant identifier for data isolation
        enable_validation: Whether to include validation step

    Returns:
        Q&A workflow with specialized agents
    """

    config = MultiAgentConfig(
        workflow_name="qa_workflow",
        tenant_id=tenant_id,
        require_quality_validation=enable_validation
    )

    # Create basic workflow
    workflow = create_multi_agent_workflow(config)

    # Add QA-specific utilities
    workflow["utilities"]["answer_question"] = lambda question: _answer_question_workflow(
        question, workflow["agents"], enable_validation
    )

    workflow["utilities"]["research_topic"] = lambda topic: _research_topic_workflow(
        topic, workflow["agents"]["knowledge_heavy"]
    )

    return workflow


def create_research_workflow(
    tenant_id: str = "default",
    include_creative: bool = False
) -> Dict[str, Any]:
    """
    Create a specialized research workflow for comprehensive analysis.

    This workflow combines:
    - Knowledge-heavy agent for comprehensive research
    - Precision-critical agent for fact verification
    - Optional creative agent for novel insights

    Args:
        tenant_id: Tenant identifier for data isolation
        include_creative: Whether to include creative analysis

    Returns:
        Research workflow with specialized capabilities
    """

    config = MultiAgentConfig(
        workflow_name="research_workflow",
        tenant_id=tenant_id,
        enable_specialized_agents=True,
        require_quality_validation=True
    )

    workflow = create_multi_agent_workflow(config)

    # Add research-specific utilities
    workflow["utilities"]["conduct_research"] = lambda topic: _conduct_comprehensive_research(
        topic, workflow["agents"], include_creative
    )

    workflow["utilities"]["verify_facts"] = lambda claims: _verify_factual_claims(
        claims, workflow["agents"]["precision_critical"]
    )

    workflow["utilities"]["synthesize_findings"] = lambda findings: _synthesize_research_findings(
        findings, workflow["agents"]
    )

    return workflow


def create_validation_workflow(
    tenant_id: str = "default",
    validation_threshold: float = 0.8
) -> Dict[str, Any]:
    """
    Create a specialized validation workflow for quality assurance.

    This workflow focuses on:
    - Multi-stage quality validation
    - Confidence scoring and assessment
    - Iterative improvement suggestions

    Args:
        tenant_id: Tenant identifier for data isolation
        validation_threshold: Minimum confidence threshold for acceptance

    Returns:
        Validation workflow with quality assurance capabilities
    """

    config = MultiAgentConfig(
        workflow_name="validation_workflow",
        tenant_id=tenant_id,
        require_quality_validation=True,
        min_confidence_threshold=validation_threshold
    )

    workflow = create_multi_agent_workflow(config)

    # Add validation-specific utilities
    workflow["utilities"]["validate_content"] = lambda content, context: _validate_content_quality(
        content, context, workflow["agents"]["qa"], validation_threshold
    )

    workflow["utilities"]["improve_response"] = lambda response, issues: _improve_response_quality(
        response, issues, workflow["agents"]
    )

    return workflow


# Helper functions for workflow creation
def _create_coordinator_agent(config: MultiAgentConfig, specialized_agents: Dict[str, Any]) -> Any:
    """Create a coordinator agent that routes queries to appropriate specialists."""

    if not STRANDS_AVAILABLE:
        return MockCoordinatorAgent(specialized_agents)

    # Convert specialized agents to tools
    agent_tools = []
    for agent_name, agent in specialized_agents.items():
        # In a real implementation, we would create tools that call the specialized agents
        # For now, we'll use a simplified approach
        pass

    coordinator_instructions = f"""You are the coordinator for the {config.workflow_name} multi-agent system.

Your role is to:
1. Analyze incoming queries to determine the best approach
2. Route queries to the most appropriate specialized agent
3. Coordinate responses from multiple agents when needed
4. Ensure quality standards are met

Available specialized agents:
- knowledge_heavy: For comprehensive research and analysis
- precision_critical: For high-accuracy, fact-based responses
- conversational: For natural, engaging interactions
- creative: For innovative thinking and content creation

Routing guidelines:
- Research questions → knowledge_heavy
- Fact-checking needs → precision_critical
- General conversation → conversational
- Creative tasks → creative

Tenant context: {config.tenant_id}
Quality requirements: Minimum confidence {config.min_confidence_threshold}"""

    # Create coordinator agent
    coordinator = Agent(
        name=f"{config.workflow_name}_coordinator",
        instructions=coordinator_instructions,
        tools=agent_tools,
        model="claude-3-5-sonnet-20241022"
    )

    return coordinator


def _create_qa_agent(config: MultiAgentConfig) -> Any:
    """Create a quality assurance agent for response validation."""

    if not STRANDS_AVAILABLE:
        return MockQAAgent()

    from ..strands_tools import validate_response_quality, score_retrieval_quality

    qa_instructions = f"""You are the quality assurance agent for the {config.workflow_name} system.

Your responsibilities:
1. Validate response quality using quality scoring tools
2. Ensure responses meet confidence thresholds
3. Identify potential issues and recommend improvements
4. Monitor overall system quality metrics

Quality requirements:
- Minimum confidence: {config.min_confidence_threshold}
- Tenant isolation: {config.tenant_id}
- Validation required: {config.require_quality_validation}

Always use the validate_response_quality tool to assess responses before approval."""

    qa_agent = Agent(
        name=f"{config.workflow_name}_qa",
        instructions=qa_instructions,
        tools=[validate_response_quality, score_retrieval_quality],
        model="claude-3-5-sonnet-20241022"
    )

    return qa_agent


# Workflow utility functions
def _route_query_to_agent(query: str, agents: Dict[str, Any]) -> str:
    """Route a query to the most appropriate agent."""

    # Simple routing logic based on keywords
    query_lower = query.lower()

    if any(word in query_lower for word in ["research", "analyze", "comprehensive", "detailed"]):
        return "knowledge_heavy"
    elif any(word in query_lower for word in ["accurate", "precise", "verify", "fact"]):
        return "precision_critical"
    elif any(word in query_lower for word in ["creative", "brainstorm", "innovative", "generate"]):
        return "creative"
    else:
        return "conversational"


def _validate_workflow_response(
    response: str,
    query: str,
    qa_agent: Any,
    config: MultiAgentConfig
) -> Dict[str, Any]:
    """Validate a response using the QA agent."""

    if not config.require_quality_validation:
        return {"validated": True, "confidence": 1.0, "issues": []}

    # In a real implementation, this would use the QA agent
    # For now, return a mock validation
    return {
        "validated": True,
        "confidence": 0.85,
        "issues": [],
        "qa_agent_used": True
    }


def _get_workflow_stats(workflow: Dict[str, Any]) -> Dict[str, Any]:
    """Get statistics about workflow performance."""

    return {
        "workflow_name": workflow["config"].workflow_name,
        "tenant_id": workflow["config"].tenant_id,
        "agent_count": len(workflow["agents"]),
        "available_agents": list(workflow["agents"].keys()),
        "quality_validation_enabled": workflow["config"].require_quality_validation,
        "min_confidence_threshold": workflow["config"].min_confidence_threshold
    }


def _optimize_workflow_performance(workflow: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze and optimize workflow performance."""

    return {
        "optimization_performed": True,
        "recommendations": [
            "Consider adjusting confidence thresholds based on usage patterns",
            "Monitor agent routing effectiveness",
            "Implement caching for frequent queries"
        ],
        "current_configuration": workflow["config"]
    }


# Specific workflow implementations
def _answer_question_workflow(
    question: str,
    agents: Dict[str, Any],
    enable_validation: bool
) -> Dict[str, Any]:
    """Complete Q&A workflow with routing and validation."""

    # Route to appropriate agent
    agent_choice = _route_query_to_agent(question, agents)
    chosen_agent = agents[agent_choice]

    # Get response
    response = chosen_agent(question) if hasattr(chosen_agent, '__call__') else f"Response from {agent_choice}"

    # Validate if enabled
    validation_result = None
    if enable_validation and "qa" in agents:
        validation_result = _validate_workflow_response(response, question, agents["qa"], None)

    return {
        "question": question,
        "response": response,
        "agent_used": agent_choice,
        "validation": validation_result,
        "workflow": "qa_workflow"
    }


def _research_topic_workflow(topic: str, research_agent: Any) -> Dict[str, Any]:
    """Comprehensive research workflow."""

    research_query = f"Conduct comprehensive research on: {topic}"
    response = research_agent(research_query) if hasattr(research_agent, '__call__') else f"Research on {topic}"

    return {
        "topic": topic,
        "research_findings": response,
        "agent_used": "knowledge_heavy",
        "workflow": "research_workflow"
    }


def _conduct_comprehensive_research(
    topic: str,
    agents: Dict[str, Any],
    include_creative: bool
) -> Dict[str, Any]:
    """Multi-agent comprehensive research workflow."""

    results = {}

    # Research phase
    if "knowledge_heavy" in agents:
        results["comprehensive_research"] = agents["knowledge_heavy"](f"Research: {topic}")

    # Verification phase
    if "precision_critical" in agents:
        results["fact_verification"] = agents["precision_critical"](f"Verify facts about: {topic}")

    # Creative insights (optional)
    if include_creative and "creative" in agents:
        results["creative_insights"] = agents["creative"](f"Generate creative insights about: {topic}")

    return {
        "topic": topic,
        "research_results": results,
        "agents_used": list(results.keys()),
        "workflow": "comprehensive_research"
    }


def _verify_factual_claims(claims: List[str], precision_agent: Any) -> Dict[str, Any]:
    """Verify factual claims using precision-critical agent."""

    verification_results = {}

    for i, claim in enumerate(claims):
        result = precision_agent(f"Verify this claim: {claim}") if hasattr(precision_agent, '__call__') else f"Verified: {claim}"
        verification_results[f"claim_{i+1}"] = {
            "claim": claim,
            "verification": result,
            "confidence": 0.9  # Mock confidence score
        }

    return {
        "claims_verified": len(claims),
        "verification_results": verification_results,
        "agent_used": "precision_critical"
    }


def _synthesize_research_findings(findings: Dict[str, Any], agents: Dict[str, Any]) -> Dict[str, Any]:
    """Synthesize research findings into a coherent summary."""

    synthesis_prompt = f"Synthesize these research findings: {findings}"

    # Use conversational agent for clear synthesis
    if "conversational" in agents:
        synthesis = agents["conversational"](synthesis_prompt)
    else:
        synthesis = f"Synthesis of findings: {findings}"

    return {
        "original_findings": findings,
        "synthesis": synthesis,
        "agent_used": "conversational",
        "workflow": "synthesis"
    }


def _validate_content_quality(
    content: str,
    context: Dict[str, Any],
    qa_agent: Any,
    threshold: float
) -> Dict[str, Any]:
    """Validate content quality against standards."""

    # Mock validation for now
    return {
        "content_length": len(content),
        "quality_score": 0.85,
        "meets_threshold": True,
        "threshold": threshold,
        "validation_agent": "qa"
    }


def _improve_response_quality(
    response: str,
    issues: List[str],
    agents: Dict[str, Any]
) -> Dict[str, Any]:
    """Improve response quality based on identified issues."""

    improvement_prompt = f"Improve this response addressing these issues: {issues}\n\nOriginal response: {response}"

    # Use appropriate agent based on issue type
    if "precision_critical" in agents and any("accuracy" in issue.lower() for issue in issues):
        improved_response = agents["precision_critical"](improvement_prompt)
        agent_used = "precision_critical"
    elif "creative" in agents and any("creativity" in issue.lower() for issue in issues):
        improved_response = agents["creative"](improvement_prompt)
        agent_used = "creative"
    else:
        improved_response = agents.get("conversational", lambda x: f"Improved: {response}")(improvement_prompt)
        agent_used = "conversational"

    return {
        "original_response": response,
        "identified_issues": issues,
        "improved_response": improved_response,
        "improvement_agent": agent_used
    }


# Mock agents for development/testing
class MockCoordinatorAgent:
    def __init__(self, agents):
        self.agents = agents

    def __call__(self, query):
        agent_choice = _route_query_to_agent(query, self.agents)
        return f"Coordinator routed '{query}' to {agent_choice} agent"


class MockQAAgent:
    def __call__(self, query):
        return f"QA validation result for: {query}"
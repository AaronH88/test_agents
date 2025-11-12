"""
Profile Management Tool for AWS Strands.

This tool exposes the sophisticated tuning profiles system as
Strands-compatible tools for dynamic agent configuration.
"""

import json
import logging
from typing import Dict, List, Optional, Any

# Strands will be imported when available
try:
    from strands import tool
except ImportError:
    # Fallback for development/testing
    def tool(func):
        func._is_strands_tool = True
        return func

from ..shared import (
    get_profile,
    list_available_profiles,
    get_all_profiles,
    create_custom_profile,
    TuningProfile
)

logger = logging.getLogger(__name__)


class ProfileToolConfig:
    """Configuration for the profile management tool."""

    def __init__(self, enable_custom_profiles: bool = True):
        self.enable_custom_profiles = enable_custom_profiles


@tool
def configure_profile(
    profile_name: str,
    custom_overrides: Optional[str] = None  # JSON string
) -> str:
    """
    Load and configure a tuning profile for optimal agent behavior.

    This tool provides access to sophisticated behavior profiles:
    - knowledge_heavy: Comprehensive research and analysis with multiple sources
    - precision_critical: High-stakes scenarios requiring maximum accuracy
    - conversational: Natural, engaging conversations with quick responses
    - creative: Innovative thinking with novel connections and diverse sources

    Each profile optimizes 60+ parameters including retrieval strategy, quality thresholds,
    generation settings, and context management for specific use cases.

    Args:
        profile_name: Name of profile to load (knowledge_heavy, precision_critical, conversational, creative)
        custom_overrides: Optional JSON string with parameter overrides

    Returns:
        JSON string containing:
        - profile_name: Active profile name
        - description: Profile purpose and characteristics
        - use_cases: Recommended scenarios for this profile
        - settings: Complete configuration with all parameters
        - model_config: Strands-compatible model parameters

    Example:
        # Load precision-critical profile for financial analysis
        result = configure_profile("precision_critical")

        # Load conversational profile with custom temperature
        overrides = json.dumps({"temperature": 0.9})
        result = configure_profile("conversational", overrides)
    """

    try:
        # Load the profile
        profile = get_profile(profile_name)

        # Apply custom overrides if provided
        if custom_overrides:
            try:
                overrides_dict = json.loads(custom_overrides)

                # Create a new profile with overrides
                profile_dict = profile.to_dict()
                profile_dict.update(overrides_dict)
                profile = TuningProfile.from_dict(profile_dict)

                logger.info(f"Applied custom overrides to profile {profile_name}: {list(overrides_dict.keys())}")

            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON in custom_overrides: {e}")
                # Continue with original profile
            except Exception as e:
                logger.warning(f"Failed to apply overrides: {e}")
                # Continue with original profile

        # Prepare response
        response = {
            "profile_name": profile.profile_name,
            "description": profile.description,
            "use_cases": profile.use_cases,
            "settings": {
                "retrieval": {
                    "strategy": profile.retrieval_strategy.value,
                    "max_results": profile.max_results,
                    "candidate_count": profile.candidate_count,
                    "similarity_threshold": profile.similarity_threshold,
                    "enable_reranking": profile.enable_reranking,
                    "diversity_threshold": profile.diversity_threshold
                },
                "document_processing": {
                    "chunk_size": profile.chunk_size,
                    "chunk_overlap": profile.chunk_overlap,
                    "max_chunk_size": profile.max_chunk_size
                },
                "context_assembly": {
                    "retrieval_context_ratio": profile.retrieval_context_ratio,
                    "history_context_ratio": profile.history_context_ratio,
                    "system_context_ratio": profile.system_context_ratio
                },
                "history_management": {
                    "max_messages": profile.history_max_messages,
                    "max_tokens": profile.history_max_tokens,
                    "strategy": profile.history_strategy
                },
                "generation": {
                    "temperature": profile.temperature,
                    "top_p": profile.top_p,
                    "max_tokens": profile.max_tokens,
                    "prompt_template": profile.prompt_template.value
                },
                "quality_requirements": {
                    "grounding_minimum": profile.grounding_minimum,
                    "confidence_minimum": profile.confidence_minimum,
                    "require_citations": profile.require_citations,
                    "require_source_diversity": profile.require_source_diversity,
                    "min_source_count": profile.min_source_count
                },
                "scoring_weights": {
                    "grounding_weight": profile.grounding_weight,
                    "relevance_weight": profile.relevance_weight
                },
                "advanced_options": {
                    "enable_summarization": profile.enable_summarization,
                    "summarization_threshold": profile.summarization_threshold,
                    "novelty_bonus": profile.novelty_bonus,
                    "exact_match_bonus": profile.exact_match_bonus
                }
            },
            "model_config": profile.get_strands_model_config(),
            "system_prompt_template": profile.get_system_prompt_template(),
            "configuration_status": {
                "loaded_successfully": True,
                "custom_overrides_applied": custom_overrides is not None,
                "parameter_count": len(profile.to_dict())
            }
        }

        logger.info(f"Profile configured successfully: {profile_name}")
        return json.dumps(response, indent=2)

    except ValueError as e:
        # Profile not found
        error_response = {
            "error": str(e),
            "available_profiles": list_available_profiles(),
            "configuration_status": {
                "loaded_successfully": False,
                "error_type": "profile_not_found"
            }
        }
        return json.dumps(error_response, indent=2)

    except Exception as e:
        logger.error(f"Profile configuration failed: {e}")
        error_response = {
            "error": str(e),
            "profile_name": profile_name,
            "configuration_status": {
                "loaded_successfully": False,
                "error_type": "configuration_error"
            }
        }
        return json.dumps(error_response, indent=2)


@tool
def get_profile_info(profile_name: str) -> str:
    """
    Get detailed information about a specific tuning profile.

    Args:
        profile_name: Name of the profile to examine

    Returns:
        JSON string with comprehensive profile information

    Example:
        info = get_profile_info("knowledge_heavy")
    """

    try:
        profile = get_profile(profile_name)

        response = {
            "profile_name": profile.profile_name,
            "description": profile.description,
            "use_cases": profile.use_cases,
            "key_characteristics": {
                "retrieval_strategy": profile.retrieval_strategy.value,
                "max_results": profile.max_results,
                "temperature": profile.temperature,
                "grounding_minimum": profile.grounding_minimum,
                "confidence_minimum": profile.confidence_minimum,
                "require_citations": profile.require_citations
            },
            "optimization_focus": _get_optimization_focus(profile),
            "comparison_with_others": _compare_with_other_profiles(profile),
            "recommended_scenarios": _get_recommended_scenarios(profile)
        }

        return json.dumps(response, indent=2)

    except ValueError as e:
        error_response = {
            "error": str(e),
            "available_profiles": list_available_profiles()
        }
        return json.dumps(error_response, indent=2)


@tool
def list_profiles() -> str:
    """
    List all available tuning profiles with their descriptions.

    Returns:
        JSON string with all profiles and their key characteristics

    Example:
        profiles = list_profiles()
    """

    try:
        all_profiles = get_all_profiles()

        profiles_info = []
        for name, profile in all_profiles.items():
            profiles_info.append({
                "name": name,
                "description": profile.description,
                "primary_use_cases": profile.use_cases[:3],  # Top 3 use cases
                "key_settings": {
                    "retrieval_strategy": profile.retrieval_strategy.value,
                    "max_results": profile.max_results,
                    "temperature": profile.temperature,
                    "grounding_minimum": profile.grounding_minimum,
                    "require_citations": profile.require_citations
                },
                "optimization_focus": _get_optimization_focus(profile)
            })

        response = {
            "available_profiles": profiles_info,
            "total_count": len(profiles_info),
            "selection_guidance": {
                "for_research": "knowledge_heavy",
                "for_accuracy": "precision_critical",
                "for_chat": "conversational",
                "for_content": "creative"
            },
            "profile_comparison": _generate_profile_comparison_matrix()
        }

        return json.dumps(response, indent=2)

    except Exception as e:
        logger.error(f"Failed to list profiles: {e}")
        return json.dumps({"error": str(e)}, indent=2)


@tool
def create_custom_profile_tool(
    name: str,
    description: str,
    base_profile: str = "conversational",
    custom_settings: Optional[str] = None  # JSON string
) -> str:
    """
    Create a custom tuning profile based on an existing one.

    Args:
        name: Name for the new custom profile
        description: Description of the custom profile's purpose
        base_profile: Existing profile to use as starting point
        custom_settings: JSON string with custom parameter overrides

    Returns:
        JSON string with creation status and new profile information

    Example:
        settings = json.dumps({
            "temperature": 0.5,
            "max_results": 8,
            "require_citations": True
        })
        result = create_custom_profile_tool(
            "research_assistant",
            "Balanced profile for research with citations",
            "conversational",
            settings
        )
    """

    try:
        # Parse custom settings
        overrides = {}
        if custom_settings:
            try:
                overrides = json.loads(custom_settings)
            except json.JSONDecodeError as e:
                return json.dumps({
                    "error": f"Invalid JSON in custom_settings: {e}",
                    "success": False
                }, indent=2)

        # Create custom profile
        custom_profile = create_custom_profile(
            name=name,
            description=description,
            base_profile=base_profile,
            overrides=overrides
        )

        response = {
            "success": True,
            "profile_name": custom_profile.profile_name,
            "description": custom_profile.description,
            "base_profile": base_profile,
            "applied_overrides": list(overrides.keys()) if overrides else [],
            "profile_settings": {
                "retrieval_strategy": custom_profile.retrieval_strategy.value,
                "max_results": custom_profile.max_results,
                "temperature": custom_profile.temperature,
                "grounding_minimum": custom_profile.grounding_minimum,
                "confidence_minimum": custom_profile.confidence_minimum
            },
            "usage_instructions": f"Use configure_profile('{name}') to activate this custom profile"
        }

        logger.info(f"Custom profile created successfully: {name}")
        return json.dumps(response, indent=2)

    except Exception as e:
        logger.error(f"Failed to create custom profile: {e}")
        error_response = {
            "success": False,
            "error": str(e),
            "available_base_profiles": list_available_profiles()
        }
        return json.dumps(error_response, indent=2)


@tool
def compare_profiles(profile_names: str) -> str:  # JSON string list
    """
    Compare multiple tuning profiles side by side.

    Args:
        profile_names: JSON string containing list of profile names to compare

    Returns:
        JSON string with detailed comparison

    Example:
        profiles = json.dumps(["knowledge_heavy", "precision_critical", "conversational"])
        comparison = compare_profiles(profiles)
    """

    try:
        # Parse profile names
        names_list = json.loads(profile_names)

        if not isinstance(names_list, list) or len(names_list) < 2:
            return json.dumps({
                "error": "Please provide at least 2 profile names as a JSON list",
                "example": json.dumps(["knowledge_heavy", "conversational"])
            }, indent=2)

        # Load profiles
        profiles = {}
        for name in names_list:
            try:
                profiles[name] = get_profile(name)
            except ValueError:
                return json.dumps({
                    "error": f"Profile '{name}' not found",
                    "available_profiles": list_available_profiles()
                }, indent=2)

        # Generate comparison
        comparison = {
            "profiles_compared": list(profiles.keys()),
            "comparison_matrix": {},
            "key_differences": {},
            "use_case_recommendations": {}
        }

        # Compare key parameters
        parameters = [
            "retrieval_strategy", "max_results", "temperature",
            "grounding_minimum", "confidence_minimum", "require_citations"
        ]

        for param in parameters:
            comparison["comparison_matrix"][param] = {}
            for name, profile in profiles.items():
                if param == "retrieval_strategy":
                    comparison["comparison_matrix"][param][name] = profile.retrieval_strategy.value
                else:
                    comparison["comparison_matrix"][param][name] = getattr(profile, param)

        # Identify key differences
        for name, profile in profiles.items():
            comparison["key_differences"][name] = _get_optimization_focus(profile)
            comparison["use_case_recommendations"][name] = profile.use_cases[:2]

        return json.dumps(comparison, indent=2)

    except json.JSONDecodeError as e:
        return json.dumps({
            "error": f"Invalid JSON in profile_names: {e}",
            "expected_format": "JSON list of profile names"
        }, indent=2)
    except Exception as e:
        logger.error(f"Profile comparison failed: {e}")
        return json.dumps({"error": str(e)}, indent=2)


# Helper functions
def _get_optimization_focus(profile: TuningProfile) -> str:
    """Determine the main optimization focus of a profile."""

    if profile.profile_name == "knowledge_heavy":
        return "Comprehensive coverage and source diversity"
    elif profile.profile_name == "precision_critical":
        return "Maximum accuracy and verification"
    elif profile.profile_name == "conversational":
        return "Natural interaction and response speed"
    elif profile.profile_name == "creative":
        return "Innovation and novel connections"
    else:
        return "Custom optimization"


def _compare_with_other_profiles(profile: TuningProfile) -> Dict[str, str]:
    """Compare profile with others on key dimensions."""

    all_profiles = get_all_profiles()
    comparisons = {}

    for other_name, other_profile in all_profiles.items():
        if other_name != profile.profile_name:
            if profile.temperature > other_profile.temperature:
                temp_comp = "more creative"
            elif profile.temperature < other_profile.temperature:
                temp_comp = "more focused"
            else:
                temp_comp = "similar creativity"

            if profile.max_results > other_profile.max_results:
                results_comp = "more comprehensive"
            elif profile.max_results < other_profile.max_results:
                results_comp = "more selective"
            else:
                results_comp = "similar scope"

            comparisons[other_name] = f"{temp_comp}, {results_comp}"

    return comparisons


def _get_recommended_scenarios(profile: TuningProfile) -> List[str]:
    """Get specific scenarios where this profile excels."""

    scenarios = {
        "knowledge_heavy": [
            "Academic research papers",
            "Legal case analysis",
            "Technical documentation",
            "Market research reports"
        ],
        "precision_critical": [
            "Medical diagnosis support",
            "Financial analysis",
            "Safety-critical documentation",
            "Regulatory compliance"
        ],
        "conversational": [
            "Customer support chat",
            "General Q&A",
            "Educational tutoring",
            "Personal assistance"
        ],
        "creative": [
            "Content brainstorming",
            "Marketing campaigns",
            "Creative writing",
            "Design concepts"
        ]
    }

    return scenarios.get(profile.profile_name, ["Custom use cases"])


def _generate_profile_comparison_matrix() -> Dict[str, Dict[str, str]]:
    """Generate a comparison matrix for quick profile selection."""

    return {
        "speed": {
            "fastest": "conversational",
            "moderate": "creative",
            "comprehensive": "knowledge_heavy",
            "thorough": "precision_critical"
        },
        "accuracy": {
            "highest": "precision_critical",
            "high": "knowledge_heavy",
            "balanced": "conversational",
            "flexible": "creative"
        },
        "sources": {
            "most_diverse": "knowledge_heavy",
            "most_selective": "precision_critical",
            "balanced": "conversational",
            "most_creative": "creative"
        }
    }


# Tool registration helper
def get_profile_tools() -> List[Any]:
    """Get list of all profile tools for Strands agent registration."""
    return [
        configure_profile,
        get_profile_info,
        list_profiles,
        create_custom_profile_tool,
        compare_profiles
    ]
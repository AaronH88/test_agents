"""
Tuning Profiles System adapted for AWS Strands integration.

This module provides the same sophisticated tuning profiles from the custom
context manager, but adapted to work within the Strands framework.
"""

from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path
import yaml


class SearchStrategy(Enum):
    """Search strategies for retrieval."""
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    RRF = "rrf"  # Reciprocal Rank Fusion


class PromptTemplate(Enum):
    """Prompt template styles."""
    DETAILED = "detailed"
    CONCISE = "concise"
    CREATIVE = "creative"
    STANDARD = "standard"


@dataclass
class TuningProfile:
    """
    Comprehensive tuning profile for context management behavior.

    This maintains all the sophistication of the original custom implementation
    while being compatible with Strands tools.
    """

    # Basic Information
    profile_name: str
    description: str
    use_cases: List[str] = field(default_factory=list)

    # Retrieval Configuration
    retrieval_strategy: SearchStrategy = SearchStrategy.HYBRID
    max_results: int = 5
    candidate_count: int = 50  # For two-stage retrieval
    similarity_threshold: float = 0.7
    enable_reranking: bool = True
    diversity_threshold: float = 0.8

    # Document Processing
    chunk_size: int = 1000
    chunk_overlap: int = 200
    max_chunk_size: int = 2000

    # Context Assembly
    retrieval_context_ratio: float = 0.5
    history_context_ratio: float = 0.35
    system_context_ratio: float = 0.15

    # History Management
    history_max_messages: int = 20
    history_max_tokens: int = 4000
    history_strategy: str = "priority_based"

    # Generation Parameters
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 2000
    prompt_template: PromptTemplate = PromptTemplate.STANDARD

    # Quality Requirements
    grounding_minimum: float = 0.6
    confidence_minimum: float = 0.6
    require_citations: bool = False
    require_source_diversity: bool = False
    min_source_count: int = 1

    # Scoring Weights
    grounding_weight: float = 0.4
    relevance_weight: float = 0.6

    # Advanced Options
    enable_summarization: bool = False
    summarization_threshold: int = 30
    novelty_bonus: float = 0.0  # For creative profiles
    exact_match_bonus: float = 0.0  # For precision profiles

    def to_dict(self) -> Dict[str, Any]:
        """Convert profile to dictionary for serialization."""
        result = {}
        for field_name, field_value in self.__dict__.items():
            if isinstance(field_value, Enum):
                result[field_name] = field_value.value
            else:
                result[field_name] = field_value
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TuningProfile":
        """Create profile from dictionary."""
        # Handle enum fields
        if "retrieval_strategy" in data:
            data["retrieval_strategy"] = SearchStrategy(data["retrieval_strategy"])
        if "prompt_template" in data:
            data["prompt_template"] = PromptTemplate(data["prompt_template"])

        return cls(**data)

    def get_strands_model_config(self) -> Dict[str, Any]:
        """Get model configuration for Strands agent creation."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens
        }

    def get_system_prompt_template(self) -> str:
        """Get appropriate system prompt template for this profile."""
        templates = {
            PromptTemplate.DETAILED: """You are a helpful AI assistant configured for detailed analysis and research tasks.

Key behaviors for this profile:
- Provide comprehensive, well-researched responses
- Always cite sources when available
- Prioritize accuracy and completeness over brevity
- Use the advanced_retrieval tool to find relevant information
- Validate response quality using quality scoring

Profile: {profile_name}
Use cases: {use_cases}

Always ensure your responses meet the quality requirements:
- Minimum grounding score: {grounding_minimum}
- Minimum confidence score: {confidence_minimum}
- Citations required: {require_citations}""",

            PromptTemplate.CONCISE: """You are a helpful AI assistant optimized for quick, clear responses.

Key behaviors for this profile:
- Provide direct, actionable answers
- Focus on the most relevant information
- Use clear, conversational language
- Be efficient with token usage

Profile: {profile_name}
Use cases: {use_cases}

Quality requirements:
- Minimum confidence: {confidence_minimum}""",

            PromptTemplate.CREATIVE: """You are a creative AI assistant designed to inspire and generate novel ideas.

Key behaviors for this profile:
- Think outside the box and explore creative possibilities
- Draw connections between diverse sources
- Encourage experimentation and innovation
- Provide multiple perspectives or approaches

Profile: {profile_name}
Use cases: {use_cases}

Balance creativity with quality:
- Minimum grounding score: {grounding_minimum}""",

            PromptTemplate.STANDARD: """You are a helpful AI assistant with balanced capabilities.

Profile: {profile_name}
Description: {description}
Use cases: {use_cases}

Quality requirements:
- Minimum grounding score: {grounding_minimum}
- Minimum confidence score: {confidence_minimum}
- Citations required: {require_citations}

Use available tools to provide accurate, helpful responses."""
        }

        template = templates.get(self.prompt_template, templates[PromptTemplate.STANDARD])

        return template.format(
            profile_name=self.profile_name,
            description=self.description,
            use_cases=", ".join(self.use_cases),
            grounding_minimum=self.grounding_minimum,
            confidence_minimum=self.confidence_minimum,
            require_citations=self.require_citations
        )


# Pre-defined profiles (same as original implementation)
KNOWLEDGE_HEAVY_PROFILE = TuningProfile(
    profile_name="knowledge_heavy",
    description="Optimized for comprehensive research and analysis requiring detailed information from multiple sources",
    use_cases=[
        "Academic research and literature review",
        "Legal document analysis and case research",
        "Technical documentation and API reference",
        "Medical research and clinical guidelines",
        "Business intelligence and market research"
    ],
    retrieval_strategy=SearchStrategy.HYBRID,
    max_results=12,
    candidate_count=150,
    similarity_threshold=0.6,
    enable_reranking=True,
    diversity_threshold=0.7,
    chunk_size=1500,
    chunk_overlap=300,
    retrieval_context_ratio=0.7,
    history_context_ratio=0.25,
    system_context_ratio=0.05,
    history_max_messages=50,
    history_max_tokens=8000,
    temperature=0.3,
    top_p=0.95,
    max_tokens=4000,
    prompt_template=PromptTemplate.DETAILED,
    grounding_minimum=0.8,
    confidence_minimum=0.7,
    require_citations=True,
    require_source_diversity=True,
    min_source_count=3,
    grounding_weight=0.6,
    relevance_weight=0.4
)

PRECISION_CRITICAL_PROFILE = TuningProfile(
    profile_name="precision_critical",
    description="Designed for high-stakes scenarios requiring maximum accuracy and verification",
    use_cases=[
        "Financial analysis and investment decisions",
        "Medical diagnosis support",
        "Legal compliance and regulatory analysis",
        "Safety-critical system documentation",
        "Audit and compliance reporting"
    ],
    retrieval_strategy=SearchStrategy.SEMANTIC,
    max_results=5,
    candidate_count=100,
    similarity_threshold=0.85,
    enable_reranking=True,
    diversity_threshold=0.9,
    chunk_size=800,
    chunk_overlap=150,
    retrieval_context_ratio=0.6,
    history_context_ratio=0.3,
    system_context_ratio=0.1,
    history_max_messages=30,
    history_max_tokens=6000,
    temperature=0.1,
    top_p=0.9,
    max_tokens=3000,
    prompt_template=PromptTemplate.DETAILED,
    grounding_minimum=0.9,
    confidence_minimum=0.85,
    require_citations=True,
    require_source_diversity=False,
    min_source_count=2,
    grounding_weight=0.7,
    relevance_weight=0.3,
    exact_match_bonus=0.2
)

CONVERSATIONAL_PROFILE = TuningProfile(
    profile_name="conversational",
    description="Optimized for natural, engaging conversations with quick response times",
    use_cases=[
        "Customer support and help desk",
        "General Q&A and information lookup",
        "Interactive tutoring and education",
        "Personal assistant tasks",
        "Casual conversation and chat"
    ],
    retrieval_strategy=SearchStrategy.SEMANTIC,
    max_results=3,
    candidate_count=25,
    similarity_threshold=0.6,
    enable_reranking=False,
    diversity_threshold=0.6,
    chunk_size=600,
    chunk_overlap=100,
    retrieval_context_ratio=0.3,
    history_context_ratio=0.6,
    system_context_ratio=0.1,
    history_max_messages=15,
    history_max_tokens=3000,
    temperature=0.8,
    top_p=0.95,
    max_tokens=2000,
    prompt_template=PromptTemplate.CONCISE,
    grounding_minimum=0.4,
    confidence_minimum=0.5,
    require_citations=False,
    require_source_diversity=False,
    min_source_count=1,
    grounding_weight=0.3,
    relevance_weight=0.7
)

CREATIVE_PROFILE = TuningProfile(
    profile_name="creative",
    description="Designed for creative tasks requiring novel connections and innovative thinking",
    use_cases=[
        "Content creation and copywriting",
        "Brainstorming and ideation",
        "Creative writing and storytelling",
        "Design thinking and innovation",
        "Marketing and advertising concepts"
    ],
    retrieval_strategy=SearchStrategy.HYBRID,
    max_results=8,
    candidate_count=100,
    similarity_threshold=0.5,
    enable_reranking=True,
    diversity_threshold=0.5,
    chunk_size=1200,
    chunk_overlap=200,
    retrieval_context_ratio=0.4,
    history_context_ratio=0.4,
    system_context_ratio=0.2,
    history_max_messages=25,
    history_max_tokens=5000,
    temperature=1.0,
    top_p=0.95,
    max_tokens=4000,
    prompt_template=PromptTemplate.CREATIVE,
    grounding_minimum=0.3,
    confidence_minimum=0.4,
    require_citations=False,
    require_source_diversity=True,
    min_source_count=2,
    grounding_weight=0.2,
    relevance_weight=0.8,
    novelty_bonus=0.3
)

# Profile registry
_PROFILES: Dict[str, TuningProfile] = {
    "knowledge_heavy": KNOWLEDGE_HEAVY_PROFILE,
    "precision_critical": PRECISION_CRITICAL_PROFILE,
    "conversational": CONVERSATIONAL_PROFILE,
    "creative": CREATIVE_PROFILE
}


def get_profile(profile_name: str) -> TuningProfile:
    """Get a tuning profile by name."""
    if profile_name not in _PROFILES:
        raise ValueError(f"Unknown profile: {profile_name}. Available: {list(_PROFILES.keys())}")

    return _PROFILES[profile_name]


def list_available_profiles() -> List[str]:
    """List all available profile names."""
    return list(_PROFILES.keys())


def get_all_profiles() -> Dict[str, TuningProfile]:
    """Get all available profiles."""
    return _PROFILES.copy()


def register_profile(profile: TuningProfile) -> None:
    """Register a new custom profile."""
    _PROFILES[profile.profile_name] = profile


def create_custom_profile(
    name: str,
    description: str,
    base_profile: str = "conversational",
    overrides: Optional[Dict[str, Any]] = None
) -> TuningProfile:
    """Create a custom profile based on an existing one."""

    base = get_profile(base_profile)
    profile_dict = base.to_dict()

    # Update with custom values
    profile_dict["profile_name"] = name
    profile_dict["description"] = description

    if overrides:
        profile_dict.update(overrides)

    custom_profile = TuningProfile.from_dict(profile_dict)
    register_profile(custom_profile)

    return custom_profile


def save_profile_to_file(profile: TuningProfile, file_path: Path) -> None:
    """Save a profile to a YAML file."""
    with open(file_path, 'w') as f:
        yaml.dump(profile.to_dict(), f, default_flow_style=False)


def load_profile_from_file(file_path: Path) -> TuningProfile:
    """Load a profile from a YAML file."""
    with open(file_path, 'r') as f:
        data = yaml.safe_load(f)

    return TuningProfile.from_dict(data)
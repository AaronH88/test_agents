"""
Tuning profiles for the Context Manager.

This module provides different tuning configurations optimized for specific use cases:
- Knowledge-Heavy: Research, documentation, legal analysis
- Precision-Critical: Medical, financial, code generation
- Conversational: Chat, customer support, personal assistants
- Creative: Content generation, brainstorming, creative writing
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
from enum import Enum
import yaml
import os


class RetrievalStrategy(Enum):
    """Available retrieval strategies."""
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


class ContextPriority(Enum):
    """Context prioritization strategies."""
    RECENT = "recent"           # Prioritize recent messages
    RELEVANT = "relevant"       # Prioritize retrieval results
    BALANCED = "balanced"       # Balance between recent and relevant
    DIVERSE = "diverse"         # Maximize source diversity


class HistoryStrategy(Enum):
    """History management strategies."""
    FULL = "full"               # Keep full history within limits
    SUMMARIZED = "summarized"   # Summarize old conversations
    RECENT_ONLY = "recent_only" # Only keep recent messages
    SMART_TRUNCATION = "smart_truncation" # Priority-based truncation


class PromptTemplate(Enum):
    """Prompt template strategies."""
    STANDARD = "standard"       # Balanced detail level
    CONCISE = "concise"         # Minimal prompt structure
    DETAILED = "detailed"       # Extensive context and instructions
    CREATIVE = "creative"       # Encourages creative responses


@dataclass
class TuningProfile:
    """
    Comprehensive tuning profile for context manager optimization.

    This class contains all configurable parameters that affect context
    assembly, retrieval, and generation behavior.
    """

    # Profile metadata
    profile_name: str
    description: str
    use_cases: List[str] = field(default_factory=list)

    # === RETRIEVAL CONFIGURATION ===
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    semantic_weight: float = 0.7
    keyword_weight: float = 0.3
    max_results: int = 5
    candidate_count: int = 50  # New: expanded candidate pool for two-stage retrieval
    similarity_threshold: float = 0.7
    diversity_threshold: float = 0.3  # Minimum similarity difference between results
    enable_reranking: bool = False
    reranking_model: Optional[str] = None

    # Document chunking
    chunk_size: int = 500
    chunk_overlap: int = 50
    respect_boundaries: bool = True  # Respect sentence/paragraph boundaries

    # === CONTEXT ASSEMBLY ===
    context_window_size: int = 4000
    context_priority: ContextPriority = ContextPriority.BALANCED
    grounding_minimum: float = 0.5
    relevance_minimum: float = 0.5
    confidence_minimum: float = 0.6

    # Context composition ratios
    retrieval_context_ratio: float = 0.5  # 50% of context for retrieved docs
    history_context_ratio: float = 0.4    # 40% for conversation history
    system_context_ratio: float = 0.1     # 10% for system prompts

    # === HISTORY MANAGEMENT ===
    history_strategy: HistoryStrategy = HistoryStrategy.SMART_TRUNCATION
    max_history_messages: int = 50
    max_history_tokens: int = 2000
    recent_message_weight: float = 0.8
    critical_message_weight: float = 1.0
    enable_summarization: bool = False
    summarization_threshold: int = 20  # Messages before summarization kicks in

    # === GENERATION PARAMETERS ===
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: Optional[int] = None
    enable_streaming: bool = False
    prompt_template: PromptTemplate = PromptTemplate.STANDARD

    # === QUALITY REQUIREMENTS ===
    require_citations: bool = True
    citation_format: str = "inline"  # inline, footnotes, none
    require_source_diversity: bool = False
    min_source_count: int = 1
    fallback_on_low_confidence: bool = True
    enable_verification: bool = False

    # === SCORING WEIGHTS ===
    grounding_score_weight: float = 0.4
    relevance_score_weight: float = 0.4
    confidence_score_weight: float = 0.2

    # === PERFORMANCE OPTIMIZATION ===
    enable_caching: bool = True
    cache_ttl_seconds: int = 300
    parallel_retrieval: bool = False
    max_concurrent_requests: int = 3

    # === CUSTOM PARAMETERS ===
    custom_parameters: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate profile configuration."""
        # Validate weights sum to 1.0
        total_weight = (self.grounding_score_weight +
                       self.relevance_score_weight +
                       self.confidence_score_weight)
        if abs(total_weight - 1.0) > 0.01:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total_weight}")

        # Validate context ratios
        total_ratio = (self.retrieval_context_ratio +
                      self.history_context_ratio +
                      self.system_context_ratio)
        if abs(total_ratio - 1.0) > 0.01:
            raise ValueError(f"Context ratios must sum to 1.0, got {total_ratio}")

        # Validate threshold ranges
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        if not 0.0 <= self.top_p <= 1.0:
            raise ValueError("top_p must be between 0.0 and 1.0")

    def to_dict(self) -> Dict[str, Any]:
        """Convert profile to dictionary for serialization."""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Enum):
                result[key] = value.value
            elif isinstance(value, list):
                result[key] = value.copy()
            elif isinstance(value, dict):
                result[key] = value.copy()
            else:
                result[key] = value
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TuningProfile':
        """Create profile from dictionary."""
        # Convert enum strings back to enums
        if 'retrieval_strategy' in data:
            data['retrieval_strategy'] = RetrievalStrategy(data['retrieval_strategy'])
        if 'context_priority' in data:
            data['context_priority'] = ContextPriority(data['context_priority'])
        if 'history_strategy' in data:
            data['history_strategy'] = HistoryStrategy(data['history_strategy'])
        if 'prompt_template' in data:
            data['prompt_template'] = PromptTemplate(data['prompt_template'])

        return cls(**data)

    def save_to_file(self, filepath: str):
        """Save profile to YAML file."""
        with open(filepath, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def load_from_file(cls, filepath: str) -> 'TuningProfile':
        """Load profile from YAML file."""
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)


class TuningProfileManager:
    """Manager for tuning profiles with built-in presets."""

    def __init__(self, profiles_dir: Optional[str] = None):
        self.profiles_dir = profiles_dir or "tuning_configs"
        self._profiles: Dict[str, TuningProfile] = {}
        self._load_builtin_profiles()

    def _load_builtin_profiles(self):
        """Load built-in tuning profiles."""
        self._profiles.update({
            "knowledge_heavy": self.create_knowledge_heavy_profile(),
            "precision_critical": self.create_precision_critical_profile(),
            "conversational": self.create_conversational_profile(),
            "creative": self.create_creative_profile()
        })

    def create_knowledge_heavy_profile(self) -> TuningProfile:
        """
        Knowledge-Heavy Applications Profile

        Optimized for: Research, documentation, legal analysis, academic work
        Characteristics: High retrieval volume, extensive grounding, comprehensive citations
        """
        return TuningProfile(
            profile_name="knowledge_heavy",
            description="Optimized for research and documentation tasks requiring comprehensive information",
            use_cases=["legal research", "academic analysis", "technical documentation", "medical research"],

            # Retrieval: Cast wide net, get comprehensive results
            retrieval_strategy=RetrievalStrategy.HYBRID,
            semantic_weight=0.8,  # Favor conceptual understanding
            keyword_weight=0.2,
            max_results=12,  # More documents for comprehensive coverage
            candidate_count=150,  # Large candidate pool for comprehensive coverage
            similarity_threshold=0.5,  # Lower threshold for broader coverage
            diversity_threshold=0.2,  # Allow similar sources if relevant
            enable_reranking=True,

            # Chunking: Larger chunks for more context
            chunk_size=1000,
            chunk_overlap=100,

            # Context: Large context window, favor retrieval
            context_window_size=8000,
            context_priority=ContextPriority.RELEVANT,
            grounding_minimum=0.8,  # High grounding requirement
            relevance_minimum=0.6,
            confidence_minimum=0.7,

            # Context composition: Heavy on retrieval
            retrieval_context_ratio=0.7,  # 70% for documents
            history_context_ratio=0.25,   # 25% for conversation
            system_context_ratio=0.05,    # 5% for system

            # History: Keep substantial history for complex topics
            history_strategy=HistoryStrategy.SMART_TRUNCATION,
            max_history_messages=100,
            max_history_tokens=4000,
            recent_message_weight=0.6,  # Balance recent with important
            enable_summarization=True,
            summarization_threshold=30,

            # Generation: Conservative, factual
            temperature=0.3,  # Lower creativity for factual accuracy
            top_p=0.8,
            prompt_template=PromptTemplate.DETAILED,

            # Quality: High standards
            require_citations=True,
            citation_format="footnotes",
            require_source_diversity=True,
            min_source_count=3,
            fallback_on_low_confidence=True,
            enable_verification=True,

            # Scoring: Emphasize grounding
            grounding_score_weight=0.6,  # High grounding emphasis
            relevance_score_weight=0.3,
            confidence_score_weight=0.1,
        )

    def create_precision_critical_profile(self) -> TuningProfile:
        """
        Precision-Critical Applications Profile

        Optimized for: Medical diagnosis, financial analysis, code generation, safety-critical systems
        Characteristics: High confidence requirements, structured validation, conservative fallbacks
        """
        return TuningProfile(
            profile_name="precision_critical",
            description="Optimized for applications requiring high precision and verification",
            use_cases=["medical diagnosis", "financial analysis", "legal advice", "safety systems"],

            # Retrieval: High precision, fewer but better results
            retrieval_strategy=RetrievalStrategy.HYBRID,
            semantic_weight=0.5,  # Balance semantic and exact matches
            keyword_weight=0.5,   # High keyword weight for precision
            max_results=5,  # Fewer, higher-quality results
            candidate_count=100,  # Moderate candidate pool for precision
            similarity_threshold=0.85,  # Very high threshold
            diversity_threshold=0.4,  # Require distinct sources
            enable_reranking=True,

            # Chunking: Smaller, precise chunks
            chunk_size=300,
            chunk_overlap=30,
            respect_boundaries=True,

            # Context: Moderate size, high quality requirements
            context_window_size=4000,
            context_priority=ContextPriority.RELEVANT,
            grounding_minimum=0.9,  # Very high grounding requirement
            relevance_minimum=0.8,
            confidence_minimum=0.85,  # High confidence required

            # Context composition: Balanced but rigorous
            retrieval_context_ratio=0.6,
            history_context_ratio=0.3,
            system_context_ratio=0.1,

            # History: Moderate history, focus on recent precision
            history_strategy=HistoryStrategy.SMART_TRUNCATION,
            max_history_messages=30,
            max_history_tokens=2000,
            recent_message_weight=0.9,  # Strong recency bias
            critical_message_weight=1.2,  # Boost critical messages

            # Generation: Very conservative
            temperature=0.1,  # Minimal creativity
            top_p=0.7,        # Conservative sampling
            prompt_template=PromptTemplate.STANDARD,

            # Quality: Maximum verification
            require_citations=True,
            citation_format="inline",
            require_source_diversity=True,
            min_source_count=2,
            fallback_on_low_confidence=True,
            enable_verification=True,

            # Scoring: Balance all factors with slight confidence emphasis
            grounding_score_weight=0.35,
            relevance_score_weight=0.35,
            confidence_score_weight=0.3,  # Higher confidence weight
        )

    def create_conversational_profile(self) -> TuningProfile:
        """
        Conversational Applications Profile

        Optimized for: Customer support, personal assistants, chat applications
        Characteristics: Natural responses, conversation continuity, moderate retrieval
        """
        return TuningProfile(
            profile_name="conversational",
            description="Optimized for natural conversation and customer interaction",
            use_cases=["customer support", "personal assistant", "chat applications", "help desk"],

            # Retrieval: Moderate, focused on immediate relevance
            retrieval_strategy=RetrievalStrategy.SEMANTIC,
            semantic_weight=0.9,  # Heavy semantic for natural understanding
            keyword_weight=0.1,
            max_results=3,  # Fewer results to keep responses conversational
            candidate_count=75,  # Smaller candidate pool for speed
            similarity_threshold=0.6,
            diversity_threshold=0.3,
            enable_reranking=False,  # Keep it simple and fast

            # Chunking: Standard size for conversational context
            chunk_size=400,
            chunk_overlap=40,

            # Context: Favor conversation history
            context_window_size=3000,
            context_priority=ContextPriority.RECENT,
            grounding_minimum=0.4,  # Lower grounding for natural flow
            relevance_minimum=0.5,
            confidence_minimum=0.6,

            # Context composition: Heavy on conversation history
            retrieval_context_ratio=0.3,   # 30% for documents
            history_context_ratio=0.6,     # 60% for conversation flow
            system_context_ratio=0.1,      # 10% for system context

            # History: Extensive conversation memory
            history_strategy=HistoryStrategy.RECENT_ONLY,
            max_history_messages=50,
            max_history_tokens=3000,
            recent_message_weight=1.0,  # Strong recency focus
            enable_summarization=False,  # Keep actual conversation

            # Generation: Natural and engaging
            temperature=0.8,  # Higher creativity for natural responses
            top_p=0.9,
            prompt_template=PromptTemplate.CONCISE,

            # Quality: Balanced for conversation flow
            require_citations=False,  # Don't interrupt conversation flow
            citation_format="none",
            require_source_diversity=False,
            min_source_count=1,
            fallback_on_low_confidence=False,  # Keep conversation flowing

            # Scoring: Balance with emphasis on relevance
            grounding_score_weight=0.2,
            relevance_score_weight=0.6,  # High relevance to user's immediate need
            confidence_score_weight=0.2,

            # Performance: Optimize for speed
            enable_caching=True,
            cache_ttl_seconds=600,  # Longer cache for conversations
            parallel_retrieval=True,
        )

    def create_creative_profile(self) -> TuningProfile:
        """
        Creative Applications Profile

        Optimized for: Content generation, brainstorming, creative writing, marketing
        Characteristics: High creativity, diverse sources, experimental responses
        """
        return TuningProfile(
            profile_name="creative",
            description="Optimized for creative tasks and content generation",
            use_cases=["content creation", "brainstorming", "creative writing", "marketing"],

            # Retrieval: Diverse inspiration sources
            retrieval_strategy=RetrievalStrategy.SEMANTIC,
            semantic_weight=0.9,  # Semantic for creative connections
            keyword_weight=0.1,
            max_results=8,  # More diverse sources for inspiration
            candidate_count=50,  # Smaller pool but optimized for novelty
            similarity_threshold=0.4,  # Lower threshold for diverse inspiration
            diversity_threshold=0.5,  # Encourage diverse sources
            enable_reranking=True,  # Rerank for novelty

            # Chunking: Larger chunks for creative context
            chunk_size=800,
            chunk_overlap=80,

            # Context: Large context for creative exploration
            context_window_size=6000,
            context_priority=ContextPriority.DIVERSE,
            grounding_minimum=0.3,  # Lower grounding for creativity
            relevance_minimum=0.4,
            confidence_minimum=0.5,  # Allow experimental responses

            # Context composition: Balance retrieval and history
            retrieval_context_ratio=0.5,
            history_context_ratio=0.4,
            system_context_ratio=0.1,

            # History: Moderate history for creative continuity
            history_strategy=HistoryStrategy.SUMMARIZED,
            max_history_messages=40,
            max_history_tokens=2500,
            recent_message_weight=0.7,
            enable_summarization=True,
            summarization_threshold=15,

            # Generation: Maximum creativity
            temperature=1.0,  # High creativity
            top_p=0.95,      # Broader sampling
            prompt_template=PromptTemplate.CREATIVE,

            # Quality: Flexible for creativity
            require_citations=False,  # Don't constrain creativity
            citation_format="none",
            require_source_diversity=True,  # Encourage diverse inspiration
            min_source_count=3,
            fallback_on_low_confidence=False,  # Embrace experimental ideas

            # Scoring: Emphasize relevance and allow lower grounding
            grounding_score_weight=0.2,  # Lower grounding weight
            relevance_score_weight=0.5,  # Medium relevance
            confidence_score_weight=0.3,  # Allow uncertainty for creativity

            # Custom parameters for creative tasks
            custom_parameters={
                "enable_multiple_responses": True,
                "response_variants": 3,
                "novelty_bonus": 0.2,
                "encourage_metaphors": True,
                "allow_speculation": True
            }
        )

    def get_profile(self, profile_name: str) -> TuningProfile:
        """Get a tuning profile by name."""
        if profile_name not in self._profiles:
            # Try loading from file
            filepath = os.path.join(self.profiles_dir, f"{profile_name}.yaml")
            if os.path.exists(filepath):
                self._profiles[profile_name] = TuningProfile.load_from_file(filepath)
            else:
                raise ValueError(f"Profile '{profile_name}' not found")

        return self._profiles[profile_name]

    def list_profiles(self) -> List[str]:
        """List all available profile names."""
        profiles = list(self._profiles.keys())

        # Add profiles from files
        if os.path.exists(self.profiles_dir):
            for filename in os.listdir(self.profiles_dir):
                if filename.endswith('.yaml'):
                    profile_name = filename[:-5]  # Remove .yaml extension
                    if profile_name not in profiles:
                        profiles.append(profile_name)

        return sorted(profiles)

    def save_profile(self, profile: TuningProfile, overwrite: bool = False):
        """Save a profile to file."""
        os.makedirs(self.profiles_dir, exist_ok=True)
        filepath = os.path.join(self.profiles_dir, f"{profile.profile_name}.yaml")

        if os.path.exists(filepath) and not overwrite:
            raise FileExistsError(f"Profile file '{filepath}' already exists")

        profile.save_to_file(filepath)
        self._profiles[profile.profile_name] = profile

    def create_custom_profile(self, base_profile: str, **overrides) -> TuningProfile:
        """Create a custom profile based on an existing one with overrides."""
        base = self.get_profile(base_profile)

        # Create a new profile with overrides
        profile_dict = base.to_dict()
        profile_dict.update(overrides)

        # Ensure profile has a unique name
        if 'profile_name' not in overrides:
            profile_dict['profile_name'] = f"{base_profile}_custom"

        return TuningProfile.from_dict(profile_dict)


# Global profile manager instance
profile_manager = TuningProfileManager()

# Convenience functions
def get_profile(name: str) -> TuningProfile:
    """Get a tuning profile by name."""
    return profile_manager.get_profile(name)

def list_profiles() -> List[str]:
    """List all available tuning profiles."""
    return profile_manager.list_profiles()